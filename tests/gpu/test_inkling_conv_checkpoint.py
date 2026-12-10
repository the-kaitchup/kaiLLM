# SPDX-License-Identifier: Apache-2.0
"""In-step prefill checkpoints of the Inkling short convolution (inkling/triton_conv.py conv_checkpoint; prefix
caching in align mode: the state at a block boundary inside a prompt chunk is written during the step, so the
scheduler need not end a step there).  On random states and chunks of several requests:
  1. the checkpoint block's history columns == the 3 inputs before the checkpoint (torch), in the state's precision,
     for BF16 and float32 states, 3-column and wider (draft token) states, channel offsets inside the state, a subset
     of rows (request_rows) and all rows; requests without a checkpoint and every other block are left untouched;
  2. the checkpoint == the state the same convolution leaves when the chunk ends at the checkpoint (conv_prefill on
     the first part alone): what the split step that the checkpoint replaces would have cached.  The same bits.
  3. conv_reserved_states (shared-prefix junctions): every non-null block between a request's initial-state column
     and its running-state column gets the 3 inputs before that column's boundary, and so does the initial state's own
     column when the query starts inside a block (a fine-grained prefix hit), with the inputs before the query taken
     from that block's initial history (boundaries 1 and 2 tokens past the start); null columns, the columns outside
     that range, requests no longer than a block and every other block are left untouched.
GPU only.

    $PY tests/gpu/test_inkling_conv_checkpoint.py
"""

from __future__ import annotations

import itertools
import sys
from types import SimpleNamespace

import torch


def plan(lengths, slots, dev):
    """prefill_plan's tensors for requests of these lengths in these state slots, none with an initial state."""
    qlen = torch.tensor(lengths, device=dev)
    start = torch.cumsum(qlen, 0) - qlen
    sidx = torch.tensor(slots, device=dev)
    init = torch.zeros(len(lengths), dtype=torch.bool, device=dev)
    T = int(qlen.sum())
    req = torch.repeat_interleave(torch.arange(len(lengths), dtype=torch.int32, device=dev), qlen, output_size=T)
    tok_lp = (torch.arange(T, dtype=torch.int32, device=dev) - start[req].to(torch.int32)).contiguous()
    return (start.contiguous(), qlen.contiguous(), sidx.contiguous(), init, tok_lp, sidx[req].contiguous(),
            init[req].contiguous()), T


def main():
    from vllm_gguf_plugin.inkling.triton_conv import conv_checkpoint, conv_prefill
    torch.manual_seed(0)
    dev = "cuda"
    total, n_slots = 6656, 24
    lengths = [40, 17, 96, 5]                     # 4 requests in one chunk
    offs = [32, 0, 80, 0]                         # checkpoint offsets into each query (0: none)
    run_slots, ckpt_slots = [3, 9, 4, 11], [15, 0, 20, 0]
    ok = True
    for st_dtype, width, (C, offset), in_dt, subset in itertools.product(
            (torch.bfloat16, torch.float32), (3, 5), ((1024, 0), (1024, 1024), (2304, 2048), (2304, 4352)),
            (torch.float32, torch.bfloat16), (False, True)):
        p, T = plan(lengths, run_slots, dev)
        x = (torch.randn(T, C, device=dev) * 0.7).to(in_dt)
        weight = torch.randn(C, 4, device=dev) * 0.3
        st0 = (torch.randn(n_slots, total, width, device=dev) * 0.5).to(st_dtype)
        qsl = torch.zeros(len(lengths) + 1, dtype=torch.int32, device=dev)
        qsl[1:] = torch.cumsum(torch.tensor(lengths, device=dev), 0)
        rows = [0, 2] if subset else list(range(len(lengths)))
        ck = SimpleNamespace(
            checkpoint_offsets=torch.tensor([offs[r] for r in rows], dtype=torch.int32, device=dev),
            state_indices=torch.tensor([ckpt_slots[r] for r in rows], dtype=torch.int64, device=dev),
            request_rows=torch.tensor(rows, dtype=torch.int64, device=dev) if subset else None)
        # 1. against the definition
        st = st0.clone()
        conv_checkpoint(st, x, offset, ck, qsl)
        want = st0.clone()
        for r in rows:
            if offs[r]:
                first = int(qsl[r]) + offs[r] - 3
                want[ckpt_slots[r], offset:offset + C, :3] = x[first:first + 3].t().to(st_dtype)
        same = torch.equal(st, want)
        # 2. against the state of a chunk that ends at the checkpoint
        split_ok = True
        for r in rows:
            if not offs[r]:
                continue
            a = int(qsl[r])
            ps, Ts = plan([offs[r]], [run_slots[r]], dev)
            st_split = st0.clone()
            conv_prefill(st_split, x[a:a + offs[r]].contiguous(), weight, offset, *ps, Ts, None, 1, torch.float32)
            split_ok &= torch.equal(st_split[run_slots[r], offset:offset + C, :3],
                                    st[ckpt_slots[r], offset:offset + C, :3])
        good = same and split_ok
        ok &= good
        if not good:
            print(f"state {st_dtype} width {width} C {C} offset {offset} input {in_dt} subset {subset}: "
                  f"definition {same}, split step {split_ok}  BAD", flush=True)
    print("checkpoints equal the 3 inputs before them and the split step's state:", ok)

    # 3. every reserved block of a step (conv_reserved_states): requests (query length, sequence length), block 16
    from vllm_gguf_plugin.inkling.triton_conv import conv_reserved_states
    bs, reqs = 16, [(40, 40), (17, 17), (96, 160), (5, 37), (130, 200), (40, 71), (34, 64)]
    res_ok = True
    for st_dtype, width, (C, offset), in_dt in itertools.product(
            (torch.bfloat16, torch.float32), (3, 5), ((1024, 0), (2304, 4352)), (torch.float32, torch.bfloat16)):
        T = sum(q for q, _ in reqs)
        x = (torch.randn(T, C, device=dev) * 0.7).to(in_dt)
        st0 = (torch.randn(96, total, width, device=dev) * 0.5).to(st_dtype)
        qsl = torch.zeros(len(reqs) + 1, dtype=torch.int32, device=dev)
        qsl[1:] = torch.cumsum(torch.tensor([q for q, _ in reqs], device=dev), 0)
        seq = torch.tensor([L for _, L in reqs], dtype=torch.int32, device=dev)
        cols = max(-(-L // bs) for _, L in reqs)
        # every column holds a block except a few nulls; only the columns from the first boundary inside the query up
        # to the one before the running state's may be written
        table = (torch.randperm(95, device=dev)[:len(reqs) * cols] + 1).reshape(len(reqs), cols).to(torch.int32)
        table[0, 0] = 0
        table[2, 6] = 0
        table[4, 9] = 0
        want = st0.clone()
        written = 0
        for r, (q, L) in enumerate(reqs):
            start = L - q
            low = start // bs
            high = -(-L // bs) - 2
            if q <= bs:
                continue
            for c in range(low, high + 1):
                b = int(table[r, c])
                if b:
                    for j in range(3):
                        pos = (c + 1) * bs - 3 + j                        # the input's position in the sequence
                        if pos >= start:
                            want[b, offset:offset + C, j] = x[int(qsl[r]) + pos - start].to(st_dtype)
                        else:                                             # the initial history (entry k: start-3+k)
                            want[b, offset:offset + C, j] = st0[b, offset:offset + C, pos - start + 3]
                    written += 1
        st = st0.clone()
        conv_reserved_states(st, x, offset, table, qsl, seq, bs, max(q for q, _ in reqs) // bs + 2)
        good = torch.equal(st, want) and written >= 8
        res_ok &= good
        if not good:
            print(f"reserved states: state {st_dtype} width {width} C {C} offset {offset} input {in_dt}: "
                  f"{int((st != want).any(-1).any(-1).sum())} blocks differ, {written} expected writes  BAD", flush=True)
    print("every reserved block gets the 3 inputs before its boundary, nothing else is written:", res_ok)
    ok &= res_ok
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
