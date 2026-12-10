# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 short convolution of a decode-only batch (one token per request) in one Triton kernel: reads the token
and its state's n_conv - 1 history columns, writes `(x + conv(x) [+ dynamic taps]) / sqrt((2 if dynamic else 1)
n_conv + 1)` (ref.convolve) and shifts the history in place.  Rows whose state index is the null block (CUDA-graph
padding) compute garbage into it, as vLLM's own conv kernels do.  No host synchronisation (CUDA-graph safe).

AMD GPUs (ROCm): the kernels that update the state in place run with one thread layout for every tensor (ONE_LAYOUT).
Triton gives a load from a contiguous pointer (the token row) two elements a thread and a store through a strided
pointer (the state) one, and moves values between the two layouts through shared memory around a barrier.  The
thread that stores an element of the state is then not the thread that loaded it, and on AMD GPUs a barrier does not
wait for the other threads' pending loads (they complete at a later s_waitcnt), so a store could overtake the load of
the value it replaces: the history shifted wrongly, differently from run to run (32 requests: most calls).  With
the token-row pointers strided by a run-time 1 every tensor has the state's layout, no value changes threads, and
each element is loaded and stored by one thread, in order.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


def one_layout() -> bool:
    """One thread layout for the in-place state kernels (see the module comment): on AMD GPUs."""
    return bool(torch.version.hip)


@triton.jit(do_not_specialize=["step"])
def _conv_decode_kernel(X, W, DYN, ST, SIDX, SEQ, QSL, RES, OUT, C, offset, scale,
                        stride_x, stride_dyn, stride_sb, stride_sc, stride_sk, stride_sidx, stride_res, stride_out,
                        step,
                        NC: tl.constexpr, HAS_DYN: tl.constexpr, LIVE_METADATA: tl.constexpr, HAS_RES: tl.constexpr, CH: tl.constexpr, BLOCK_C: tl.constexpr,
                        ONE_LAYOUT: tl.constexpr):
    t = tl.program_id(0)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    cm = c < C
    cx = c * step if ONE_LAYOUT else c            # step is 1: the row pointers strided like the state's
    sidx = tl.load(SIDX + t * stride_sidx).to(tl.int64)
    live = cm
    init = cm
    if LIVE_METADATA:
        length = tl.load(QSL + t + 1) - tl.load(QSL + t)
        live = cm & (length > 0) & (sidx > 0)
        init = live & (tl.load(SEQ + t) > length)
    x = tl.load(X + t * stride_x + cx, mask=cm, other=0.0).to(tl.float32)
    st = ST + sidx * stride_sb + (offset + c) * stride_sc
    out = x * tl.load(W + c * NC + (NC - 1), mask=cm, other=0.0)            # tap n_conv - 1: the current token
    if HAS_DYN:
        head = c // CH
        out = tl.fma(x, tl.load(DYN + t * stride_dyn + head * NC, mask=cm, other=0.0).to(tl.float32), out)
    prev = x
    for j in tl.static_range(NC - 1):
        # history column NC - 2 - j holds x[t - 1 - j]
        h = tl.load(st + (NC - 2 - j) * stride_sk, mask=init, other=0.0).to(tl.float32)
        out = tl.fma(h, tl.load(W + c * NC + (NC - 2 - j), mask=cm, other=0.0), out)
        if HAS_DYN:
            out = tl.fma(h, tl.load(DYN + t * stride_dyn + head * NC + j + 1, mask=cm, other=0.0).to(tl.float32), out)
        # shift: column NC - 2 - j takes the newer value (the token for the last column)
        tl.store(st + (NC - 2 - j) * stride_sk, prev.to(ST.dtype.element_ty), mask=live)
        prev = h
    val = (x + out) * scale
    if HAS_RES:
        val = val + tl.load(RES + t * stride_res + cx, mask=cm, other=0.0).to(tl.float32)
    tl.store(OUT + t * stride_out + cx, val.to(OUT.dtype.element_ty), mask=cm)


def conv_decode(states: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, offset: int, sidx: torch.Tensor,
                dynamic: torch.Tensor | None = None, n_heads: int = 1, out_dtype=None, *, seq_lens=None, offsets=None,
                residual: torch.Tensor | None = None) -> torch.Tensor:
    """states [slots, channels, n_conv - 1] (oldest first, any strides), x [T, C] (T rows = T requests; bf16 / f16 /
    f32, widened in the kernel), weight [C, n_conv] float32, sidx [T] state index of each row, dynamic
    [T, n_heads * n_conv] (any float dtype) -> [T, C] out_dtype (default x.dtype)."""
    T, C = x.shape
    n_conv = weight.shape[-1]
    out = torch.empty((T, C), dtype=out_dtype or x.dtype, device=x.device)
    w = weight if (weight.dtype == torch.float32 and weight.is_contiguous()) else weight.float().contiguous()
    dyn = dynamic
    if dyn is not None and dyn.stride(-1) != 1:
        dyn = dyn.contiguous()
    xin = x if x.stride(-1) == 1 else x.contiguous()
    scale = 1.0 / math.sqrt((2 if dynamic is not None else 1) * n_conv + 1)
    BLOCK_C = 256
    res = residual if (residual is None or residual.stride(-1) == 1) else residual.contiguous()
    _conv_decode_kernel[(T, triton.cdiv(C, BLOCK_C))](
        xin, w, dyn if dyn is not None else w, states, sidx, seq_lens if seq_lens is not None else sidx,
        offsets if offsets is not None else sidx, res if res is not None else out, out, C, int(offset), scale,
        xin.stride(0), dyn.stride(0) if dyn is not None else 0, states.stride(0), states.stride(1), states.stride(2),
        sidx.stride(0), res.stride(0) if res is not None else 0, out.stride(0), 1,
        NC=n_conv, HAS_DYN=dynamic is not None, LIVE_METADATA=seq_lens is not None, HAS_RES=res is not None,
        CH=max(C // max(n_heads, 1), 1), BLOCK_C=BLOCK_C, ONE_LAYOUT=one_layout(), num_warps=4)
    return out


@triton.jit
def _conv_checkpoint_kernel(X, ST, OFFS, DST, ROWS, QSL, C, offset, stride_x, stride_sb, stride_sc, stride_sk,
                            HAS_ROWS: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    off = tl.load(OFFS + r).to(tl.int64)
    if off < 3:                                   # no checkpoint in this request's query
        return
    row = r
    if HAS_ROWS:
        row = tl.load(ROWS + r)
    first = tl.load(QSL + row).to(tl.int64) + off - 3
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    dst = ST + tl.load(DST + r).to(tl.int64) * stride_sb + (offset + c) * stride_sc
    for k in tl.static_range(3):
        value = tl.load(X + (first + k) * stride_x + c, mask=c < C, other=0.0)
        tl.store(dst + k * stride_sk, value.to(ST.dtype.element_ty), mask=c < C)


def conv_checkpoint(states, x, offset: int, checkpoint, query_start_loc) -> None:
    """The in-step prefill checkpoints of one convolution (vLLM's MambaPrefillCheckpointMetadata): for every request
    with a checkpoint offset, the state after that many tokens of its query = the 3 inputs before it, into the
    history columns of the checkpoint's block (channels [offset, offset + C)).  A checkpoint lies at least one hash
    block into its query, so the 3 inputs are this step's own."""
    rows = checkpoint.request_rows
    n = checkpoint.checkpoint_offsets.shape[0]
    C = x.shape[1]
    _conv_checkpoint_kernel[(n, triton.cdiv(C, 256))](
        x, states, checkpoint.checkpoint_offsets, checkpoint.state_indices, rows, query_start_loc, C, int(offset),
        x.stride(0), states.stride(0), states.stride(1), states.stride(2), HAS_ROWS=rows is not None, BLOCK=256,
        num_warps=4)


@triton.jit
def _conv_reserved_kernel(X, ST, BT, QSL, SEQ, C, offset, block_size, stride_x, stride_sb, stride_sc, stride_sk,
                          stride_bt, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    first = tl.load(QSL + r).to(tl.int64)
    length = tl.load(QSL + r + 1).to(tl.int64) - first
    if length <= block_size:
        return
    seq = tl.load(SEQ + r).to(tl.int64)
    start = seq - length
    # the first column whose boundary lies inside this query: the one after the initial state's when the query
    # starts on a block boundary, the initial state's own column when it starts inside a block (that column must
    # end up holding its boundary's state as well)
    low = start // block_size
    column = low + tl.program_id(1)
    if column > (seq + block_size - 1) // block_size - 2:          # up to the column before the running state's
        return
    block = tl.load(BT + r * stride_bt + column).to(tl.int64)
    if block == 0:                                                 # the null block: no state is kept there
        return
    c = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    rel = (column + 1) * block_size - start - 3                    # the first of the 3 inputs, in this query
    dst = ST + block * stride_sb + (offset + c) * stride_sc
    # an input before the query (a boundary under 3 tokens past a mid-block start) is in the initial state's
    # history, which this same block holds (entry k: input start - 3 + k): every value is loaded before any store
    v0 = tl.where(rel >= 0,
                  tl.load(X + (first + rel) * stride_x + c, mask=(c < C) & (rel >= 0), other=0.0)
                  .to(ST.dtype.element_ty),
                  tl.load(dst + (3 + rel) * stride_sk, mask=(c < C) & (rel < 0), other=0.0))
    v1 = tl.where(rel + 1 >= 0,
                  tl.load(X + (first + rel + 1) * stride_x + c, mask=(c < C) & (rel + 1 >= 0), other=0.0)
                  .to(ST.dtype.element_ty),
                  tl.load(dst + (4 + rel) * stride_sk, mask=(c < C) & (rel + 1 < 0), other=0.0))
    v2 = tl.load(X + (first + rel + 2) * stride_x + c, mask=c < C, other=0.0).to(ST.dtype.element_ty)
    tl.store(dst, v0, mask=c < C)
    tl.store(dst + stride_sk, v1, mask=c < C)
    tl.store(dst + 2 * stride_sk, v2, mask=c < C)


def conv_reserved_states(states, x, offset: int, block_table, query_start_loc, seq_lens, block_size: int,
                         columns: int) -> None:
    """Every state block vLLM reserved inside this step's queries (align mode): between the column of a request's
    initial state and that of its running state the block table is null except for blocks whose state the step must
    leave behind (the prompt's prefill checkpoint, a shared-prefix junction).  Column c gets the state after
    (c + 1) * block_size tokens: the 3 inputs before it.  A query that starts inside a block (a fine-grained prefix
    hit) also completes its initial state's column, whose boundary state vLLM caches like the others; its inputs
    before the query come from that column's initial history.  `columns`: the most block columns one query can
    span (conv_graph.reserved_columns: ceil(query / block_size) + 1, which covers a mid-block start)."""
    n = min(query_start_loc.shape[0] - 1, seq_lens.shape[0])
    C = x.shape[1]
    _conv_reserved_kernel[(n, int(columns), triton.cdiv(C, 256))](
        x, states, block_table, query_start_loc, seq_lens, C, int(offset), int(block_size), x.stride(0),
        states.stride(0), states.stride(1), states.stride(2), block_table.stride(0), BLOCK=256, num_warps=4)


@triton.jit
def _store_history_kernel(ST, SLOTS, LENS, NEW, offset, stride_sb, stride_sc, stride_sk,
                          stride_slot, C: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr):
    req = tl.program_id(0)
    slot = tl.load(SLOTS + req * stride_slot).to(tl.int64)
    if slot <= 0 or tl.load(LENS + req) <= 0:
        return
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    for k in tl.static_range(H):
        value = tl.load(NEW + (req * H + k) * C + c, mask=c < C, other=0)
        tl.store(ST + slot * stride_sb + (offset + c) * stride_sc + k * stride_sk, value, mask=c < C)


def store_conv_history(states, offset, slots, lengths, history):
    """Commit only live requests; padded rows may alias the null state."""
    requests, taps, channels = history.shape
    _store_history_kernel[(requests, triton.cdiv(channels, 128))](
        states, slots, lengths, history.contiguous(), offset, *states.stride(), slots.stride(0),
        C=channels, H=taps, BLOCK=128)


@triton.jit(do_not_specialize=["step"])
def _conv_verify_kernel(X, W, DYN, ST, SIDX, STARTS, ACCEPTED, VERIFY, SEQ, RES, OUT, C, offset, scale,
                        stride_x, stride_dyn, stride_sb, stride_sc, stride_sk, stride_sidx, stride_res, stride_out,
                        step,
                        NC: tl.constexpr, WIDTH: tl.constexpr, HAS_DYN: tl.constexpr, HAS_RES: tl.constexpr, CH: tl.constexpr,
                        HAS_STARTS: tl.constexpr, HAS_ACCEPTED: tl.constexpr, LIVE: tl.constexpr, BLOCK_C: tl.constexpr,
                        ONE_LAYOUT: tl.constexpr):
    request = tl.program_id(0)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < C
    cx = c * step if ONE_LAYOUT else c            # as _conv_decode_kernel
    slot = tl.load(SIDX + request * stride_sidx).to(tl.int64)
    state = ST + slot * stride_sb + (offset + c) * stride_sc
    if HAS_STARTS:
        start = tl.load(STARTS + request)
        length = tl.load(STARTS + request + 1) - start
    else:
        start = request
        length = 1
    if LIVE:
        if slot <= 0 or length <= 0 or not tl.load(VERIFY + request):
            return
        initial = tl.load(SEQ + request) > length
    else:
        initial = True
    history = 0
    if HAS_ACCEPTED:
        history = tl.minimum(WIDTH - NC + 1, tl.maximum(0, tl.load(ACCEPTED + request) - 1))
    for pos in range(length):
        t = start + pos
        x = tl.load(X + t * stride_x + cx, mask=mask, other=0.0).to(tl.float32)
        out = x * tl.load(W + c * NC + NC - 1, mask=mask, other=0.0)
        if HAS_DYN:
            out = tl.fma(x, tl.load(DYN + t * stride_dyn + (c // CH) * NC, mask=mask, other=0.0).to(tl.float32), out)
        # Match the single-token target's FMA order and state-dtype rounding.
        for lag in tl.static_range(1, NC):
            if pos >= lag:
                prior = tl.load(X + (t - lag) * stride_x + cx, mask=mask, other=0.0).to(ST.dtype.element_ty)
            else:
                prior = tl.load(state + (history + NC - 1 + pos - lag) * stride_sk, mask=mask & initial, other=0.0)
            h = prior.to(tl.float32)
            out = tl.fma(h, tl.load(W + c * NC + NC - 1 - lag, mask=mask, other=0.0), out)
            if HAS_DYN:
                out = tl.fma(h, tl.load(DYN + t * stride_dyn + (c // CH) * NC + lag, mask=mask, other=0.0).to(tl.float32), out)
        val = (x + out) * scale
        if HAS_RES:
            val = val + tl.load(RES + t * stride_res + cx, mask=mask, other=0.0).to(tl.float32)
        tl.store(OUT + t * stride_out + cx, val.to(OUT.dtype.element_ty), mask=mask)
    # The anchor always commits. Preserve every following candidate so the next
    # scheduler step can start after the accepted prefix. Ascending columns keep
    # the previous history readable while it shifts left in place.
    for col in tl.static_range(WIDTH):
        if col < NC - 2:
            value = tl.load(state + (history + col + 1) * stride_sk, mask=mask & initial, other=0.0)
        else:
            position = col - (NC - 2)
            value = tl.load(X + (start + position) * stride_x + cx, mask=mask & (position < length), other=0.0)
        tl.store(state + col * stride_sk, value, mask=mask)


def conv_verify(states, x, weight, offset, metadata, dynamic=None, n_heads=1, out_dtype=None, residual=None):
    channels, taps = weight.shape
    requests = int(metadata.num_decodes)
    indices = metadata.state_indices_tensor_d.reshape(requests, -1)[:, 0]
    starts = metadata.query_start_loc_d
    accepted = metadata.num_accepted_tokens
    xin = x if x.stride(-1) == 1 else x.contiguous()
    if dynamic is not None and dynamic.stride(-1) != 1:
        dynamic = dynamic.contiguous()
    res = residual if (residual is None or residual.stride(-1) == 1) else residual.contiguous()
    out = torch.empty(x.shape, dtype=out_dtype or x.dtype, device=x.device)
    if int(metadata.num_decode_tokens) < x.shape[0]:
        if res is None:
            out[int(metadata.num_decode_tokens):].zero_()
        else:
            out[int(metadata.num_decode_tokens):].copy_(res[int(metadata.num_decode_tokens):])
    scale = 1.0 / math.sqrt((2 if dynamic is not None else 1) * taps + 1)
    _conv_verify_kernel[(requests, triton.cdiv(channels, 256))](
        xin, weight.float().contiguous(), dynamic if dynamic is not None else xin, states, indices,
        starts if starts is not None else indices, accepted if accepted is not None else indices, indices, indices,
        res if res is not None else out, out, channels, int(offset), scale,
        xin.stride(0), dynamic.stride(0) if dynamic is not None else 0,
        states.stride(0), states.stride(1), states.stride(2), indices.stride(0),
        res.stride(0) if res is not None else 0, out.stride(0), 1,
        NC=taps, WIDTH=states.shape[-1], HAS_DYN=dynamic is not None, HAS_RES=res is not None, CH=channels // n_heads,
        HAS_STARTS=starts is not None, HAS_ACCEPTED=accepted is not None, LIVE=False, BLOCK_C=256,
        ONE_LAYOUT=one_layout(), num_warps=4)
    return out


def conv_verify_graph(states, x, weight, offset, md, out, dynamic, heads, residual=None):
    """Overwrite only verify rows, retaining the accepted prefix of the previous step."""
    channels, taps = weight.shape
    slots = md.slots()
    x = x if x.stride(-1) == 1 else x.contiguous()
    if dynamic is not None and dynamic.stride(-1) != 1:
        dynamic = dynamic.contiguous()
    res = residual if (residual is None or residual.stride(-1) == 1) else residual.contiguous()
    scale = 1.0 / math.sqrt((2 if dynamic is not None else 1) * taps + 1)
    _conv_verify_kernel[(slots.shape[0], triton.cdiv(channels, 256))](
        x, weight.float().contiguous(), dynamic if dynamic is not None else x, states, slots,
        md.offsets, md.accepted, md.verify, md.seq_lens, res if res is not None else out, out,
        channels, offset, scale, x.stride(0), dynamic.stride(0) if dynamic is not None else 0,
        *states.stride(), slots.stride(0), res.stride(0) if res is not None else 0, out.stride(0), 1,
        NC=taps, WIDTH=states.shape[-1], HAS_DYN=dynamic is not None, HAS_RES=res is not None,
        CH=channels // heads, HAS_STARTS=True, HAS_ACCEPTED=True,
        LIVE=True, BLOCK_C=256, ONE_LAYOUT=one_layout(), num_warps=4)


@triton.jit
def _conv_prefill_kernel(
    X, W, DYN, ST, TOK_LP, TOK_SIDX, TOK_INIT, RES, OUT,
    T, C, offset, scale,
    stride_x, stride_dyn, stride_sb, stride_sc, stride_sk, stride_res, stride_out,
    NC: tl.constexpr, HAS_DYN: tl.constexpr, HAS_RES: tl.constexpr, CH: tl.constexpr,
    BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_c = tl.program_id(1)
    t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    tm = t < T
    cm = c < C
    mask = tm[:, None] & cm[None, :]

    lp = tl.load(TOK_LP + t, mask=tm, other=NC)
    need_hist = tl.min(lp, axis=0) < (NC - 1)

    x0 = tl.load(X + t[:, None] * stride_x + c[None, :], mask=mask, other=0.0).to(tl.float32)
    w0 = tl.load(W + c * NC + (NC - 1), mask=cm, other=0.0)
    acc = x0 * w0[None, :]
    if HAS_DYN:
        head = c // CH
        d0 = tl.load(DYN + t[:, None] * stride_dyn + head[None, :] * NC, mask=mask, other=0.0).to(tl.float32)
        acc = tl.fma(x0, d0, acc)

    if need_hist:
        sidx = tl.load(TOK_SIDX + t, mask=tm, other=0).to(tl.int64)
        has_init = tl.load(TOK_INIT + t, mask=tm, other=0) != 0
        for lag in tl.static_range(1, NC):
            wl = tl.load(W + c * NC + (NC - 1 - lag), mask=cm, other=0.0)
            from_x = (lp >= lag) & tm
            t_src = tl.where(from_x, t - lag, 0)
            xv = tl.load(X + t_src[:, None] * stride_x + c[None, :], mask=from_x[:, None] & cm[None, :], other=0.0).to(tl.float32)
            from_h = (~from_x) & tm & has_init
            h_col = tl.where(from_h, (NC - 1) + lp - lag, 0).to(tl.int64)
            hv = tl.load(
                ST + sidx[:, None] * stride_sb + (offset + c[None, :]) * stride_sc + h_col[:, None] * stride_sk,
                mask=from_h[:, None] & cm[None, :], other=0.0,
            ).to(tl.float32)
            xl = tl.where(from_x[:, None], xv, hv)
            acc = tl.fma(xl, wl[None, :], acc)
            if HAS_DYN:
                dl = tl.load(DYN + t[:, None] * stride_dyn + head[None, :] * NC + lag, mask=mask, other=0.0).to(tl.float32)
                acc = tl.fma(xl, dl, acc)
    else:
        for lag in tl.static_range(1, NC):
            wl = tl.load(W + c * NC + (NC - 1 - lag), mask=cm, other=0.0)
            xl = tl.load(X + (t[:, None] - lag) * stride_x + c[None, :], mask=mask, other=0.0).to(tl.float32)
            acc = tl.fma(xl, wl[None, :], acc)
            if HAS_DYN:
                dl = tl.load(DYN + t[:, None] * stride_dyn + head[None, :] * NC + lag, mask=mask, other=0.0).to(tl.float32)
                acc = tl.fma(xl, dl, acc)

    val = (x0 + acc) * scale
    if HAS_RES:
        val = val + tl.load(RES + t[:, None] * stride_res + c[None, :], mask=mask, other=0.0).to(tl.float32)
    tl.store(OUT + t[:, None] * stride_out + c[None, :], val.to(OUT.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["step"])
def _conv_prefill_update_state_kernel(
    X, ST, START, QLEN, SIDX, INIT, C, offset,
    stride_x, stride_sb, stride_sc, stride_sk, step,
    H1: tl.constexpr, WIDTH: tl.constexpr, BLOCK_C: tl.constexpr, ONE_LAYOUT: tl.constexpr,
):
    r = tl.program_id(0)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    cm = c < C
    cx = c * step if ONE_LAYOUT else c            # as _conv_decode_kernel
    start = tl.load(START + r).to(tl.int64)
    qlen = tl.load(QLEN + r).to(tl.int64)
    sidx = tl.load(SIDX + r).to(tl.int64)
    has_init = tl.load(INIT + r) != 0
    st = ST + sidx * stride_sb + (offset + c) * stride_sc
    for col in tl.static_range(H1):
        ntime = qlen - H1 + col
        if ntime >= 0:
            v = tl.load(X + (start + ntime) * stride_x + cx, mask=cm, other=0.0).to(ST.dtype.element_ty)
        else:
            src_col = H1 + ntime
            v = tl.load(st + src_col * stride_sk, mask=cm & has_init, other=0.0).to(ST.dtype.element_ty)
        tl.store(st + col * stride_sk, v, mask=cm)
    for col in tl.static_range(H1, WIDTH):
        tl.store(st + col * stride_sk, tl.zeros([BLOCK_C], dtype=ST.dtype.element_ty), mask=cm)


def conv_prefill(
    states: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, offset: int,
    start: torch.Tensor, qlen: torch.Tensor, sidx: torch.Tensor, init: torch.Tensor,
    tok_lp: torch.Tensor, tok_sidx: torch.Tensor, tok_init: torch.Tensor,
    T: int, dynamic: torch.Tensor | None = None, n_heads: int = 1, out_dtype=None,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-pass Triton prefill short-conv (fuses optional dynamic taps + residual add) + state update."""
    C = x.shape[1]
    n_conv = weight.shape[-1]
    H1 = n_conv - 1
    width = states.shape[-1]
    odt = out_dtype or x.dtype
    out = torch.empty((x.shape[0], C), dtype=odt, device=x.device)
    if T == 0:
        if residual is None:
            out.zero_()
        else:
            out.copy_(residual)
        return out
    xin = x if x.stride(-1) == 1 else x.contiguous()
    w = weight if (weight.dtype == torch.float32 and weight.is_contiguous()) else weight.float().contiguous()
    dyn = dynamic
    if dyn is not None and dyn.stride(-1) != 1:
        dyn = dyn.contiguous()
    res = residual
    if res is not None and res.stride(-1) != 1:
        res = res.contiguous()
    scale = 1.0 / math.sqrt((2 if dyn is not None else 1) * n_conv + 1)
    BLOCK_T, BLOCK_C = 64, 64
    _conv_prefill_kernel[(triton.cdiv(T, BLOCK_T), triton.cdiv(C, BLOCK_C))](
        xin, w, dyn if dyn is not None else w, states, tok_lp, tok_sidx, tok_init,
        res if res is not None else out, out,
        T, C, int(offset), scale,
        xin.stride(0), dyn.stride(0) if dyn is not None else 0,
        states.stride(0), states.stride(1), states.stride(2),
        res.stride(0) if res is not None else 0, out.stride(0),
        NC=n_conv, HAS_DYN=dyn is not None, HAS_RES=res is not None,
        CH=max(C // max(n_heads, 1), 1), BLOCK_T=BLOCK_T, BLOCK_C=BLOCK_C, num_warps=4,
    )
    if x.shape[0] > T:
        if res is None:
            out[T:].zero_()
        else:
            out[T:].copy_(res[T:])
    npf = start.shape[0]
    _conv_prefill_update_state_kernel[(npf, triton.cdiv(C, 256))](
        xin, states, start, qlen, sidx, init, C, int(offset),
        xin.stride(0), states.stride(0), states.stride(1), states.stride(2), 1,
        H1=H1, WIDTH=width, BLOCK_C=256, ONE_LAYOUT=one_layout(), num_warps=4,
    )
    return out


@triton.jit
def _conv_prefill_graph_kernel(
    X, W, DYN, ST, TOK_LP, TOK_SIDX, TOK_INIT, TOK_PF, TOK_VALID, RES, OUT,
    T, C, offset, scale,
    stride_x, stride_dyn, stride_sb, stride_sc, stride_sk, stride_res, stride_out,
    NC: tl.constexpr, HAS_DYN: tl.constexpr, HAS_RES: tl.constexpr, CH: tl.constexpr,
    BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_c = tl.program_id(1)
    t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    tm = t < T
    cm = c < C

    is_pf = (tl.load(TOK_PF + t, mask=tm, other=0) != 0) & tm
    is_valid = (tl.load(TOK_VALID + t, mask=tm, other=0) != 0) & tm
    is_pad = tm & (~is_valid)

    any_pf = tl.max(is_pf.to(tl.int32), axis=0)
    if any_pf == 0:
        any_pad = tl.max(is_pad.to(tl.int32), axis=0)
        if any_pad != 0:
            pad_mask = is_pad[:, None] & cm[None, :]
            if HAS_RES:
                rv = tl.load(RES + t[:, None] * stride_res + c[None, :], mask=pad_mask, other=0.0).to(tl.float32)
            else:
                rv = tl.zeros([BLOCK_T, BLOCK_C], dtype=tl.float32)
            tl.store(OUT + t[:, None] * stride_out + c[None, :], rv.to(OUT.dtype.element_ty), mask=pad_mask)
        return

    pf_mask = is_pf[:, None] & cm[None, :]
    lp = tl.load(TOK_LP + t, mask=is_pf, other=NC)
    need_hist = tl.min(lp, axis=0) < (NC - 1)

    x0 = tl.load(X + t[:, None] * stride_x + c[None, :], mask=pf_mask, other=0.0).to(tl.float32)
    w0 = tl.load(W + c * NC + (NC - 1), mask=cm, other=0.0)
    acc = x0 * w0[None, :]
    if HAS_DYN:
        head = c // CH
        d0 = tl.load(DYN + t[:, None] * stride_dyn + head[None, :] * NC, mask=pf_mask, other=0.0).to(tl.float32)
        acc = tl.fma(x0, d0, acc)

    if need_hist:
        sidx = tl.load(TOK_SIDX + t, mask=is_pf, other=0).to(tl.int64)
        has_init = tl.load(TOK_INIT + t, mask=is_pf, other=0) != 0
        for lag in tl.static_range(1, NC):
            wl = tl.load(W + c * NC + (NC - 1 - lag), mask=cm, other=0.0)
            from_x = (lp >= lag) & is_pf
            t_src = tl.where(from_x, t - lag, 0)
            xv = tl.load(X + t_src[:, None] * stride_x + c[None, :], mask=from_x[:, None] & cm[None, :], other=0.0).to(tl.float32)
            from_h = (~from_x) & is_pf & has_init
            h_col = tl.where(from_h, (NC - 1) + lp - lag, 0).to(tl.int64)
            hv = tl.load(
                ST + sidx[:, None] * stride_sb + (offset + c[None, :]) * stride_sc + h_col[:, None] * stride_sk,
                mask=from_h[:, None] & cm[None, :], other=0.0,
            ).to(tl.float32)
            xl = tl.where(from_x[:, None], xv, hv)
            acc = tl.fma(xl, wl[None, :], acc)
            if HAS_DYN:
                dl = tl.load(DYN + t[:, None] * stride_dyn + head[None, :] * NC + lag, mask=pf_mask, other=0.0).to(tl.float32)
                acc = tl.fma(xl, dl, acc)
    else:
        for lag in tl.static_range(1, NC):
            wl = tl.load(W + c * NC + (NC - 1 - lag), mask=cm, other=0.0)
            xl = tl.load(X + (t[:, None] - lag) * stride_x + c[None, :], mask=pf_mask, other=0.0).to(tl.float32)
            acc = tl.fma(xl, wl[None, :], acc)
            if HAS_DYN:
                dl = tl.load(DYN + t[:, None] * stride_dyn + head[None, :] * NC + lag, mask=pf_mask, other=0.0).to(tl.float32)
                acc = tl.fma(xl, dl, acc)

    val = (x0 + acc) * scale
    if HAS_RES:
        val = val + tl.load(RES + t[:, None] * stride_res + c[None, :], mask=pf_mask, other=0.0).to(tl.float32)
    tl.store(OUT + t[:, None] * stride_out + c[None, :], val.to(OUT.dtype.element_ty), mask=pf_mask)

    any_pad = tl.max(is_pad.to(tl.int32), axis=0)
    if any_pad != 0:
        pad_mask = is_pad[:, None] & cm[None, :]
        if HAS_RES:
            rv = tl.load(RES + t[:, None] * stride_res + c[None, :], mask=pad_mask, other=0.0).to(tl.float32)
        else:
            rv = tl.zeros([BLOCK_T, BLOCK_C], dtype=tl.float32)
        tl.store(OUT + t[:, None] * stride_out + c[None, :], rv.to(OUT.dtype.element_ty), mask=pad_mask)


@triton.jit(do_not_specialize=["step"])
def _conv_prefill_graph_update_state_kernel(
    X, ST, OFFSETS, SLOTS, SEQ, VERIFY, C, offset,
    stride_x, stride_sb, stride_sc, stride_sk, step,
    H1: tl.constexpr, WIDTH: tl.constexpr, HAS_VERIFY: tl.constexpr, BLOCK_C: tl.constexpr, ONE_LAYOUT: tl.constexpr,
):
    r = tl.program_id(0)
    if HAS_VERIFY and tl.load(VERIFY + r) != 0:
        return
    slot = tl.load(SLOTS + r).to(tl.int64)
    if slot <= 0:
        return
    start = tl.load(OFFSETS + r).to(tl.int64)
    qlen = tl.load(OFFSETS + r + 1).to(tl.int64) - start
    if qlen <= 0:
        return
    has_init = tl.load(SEQ + r) > qlen
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    cm = c < C
    cx = c * step if ONE_LAYOUT else c            # as _conv_decode_kernel
    st = ST + slot * stride_sb + (offset + c) * stride_sc
    for col in tl.static_range(H1):
        ntime = qlen - H1 + col
        if ntime >= 0:
            v = tl.load(X + (start + ntime) * stride_x + cx, mask=cm, other=0.0).to(ST.dtype.element_ty)
        else:
            src_col = H1 + ntime
            v = tl.load(st + src_col * stride_sk, mask=cm & has_init, other=0.0).to(ST.dtype.element_ty)
        tl.store(st + col * stride_sk, v, mask=cm)
    for col in tl.static_range(H1, WIDTH):
        tl.store(st + col * stride_sk, tl.zeros([BLOCK_C], dtype=ST.dtype.element_ty), mask=cm)


def conv_prefill_graph(
    states: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, offset: int,
    md, slots: torch.Tensor, tok_lp: torch.Tensor, tok_sidx: torch.Tensor,
    tok_init: torch.Tensor, tok_pf: torch.Tensor, tok_valid: torch.Tensor,
    out: torch.Tensor, dynamic: torch.Tensor | None = None, n_heads: int = 1,
    residual: torch.Tensor | None = None, skip_verify: bool = True,
) -> None:
    """Single-pass CUDA-graph-safe Triton prefill conv over ConvGraphMetadata (zero 3D allocs)."""
    T, C = x.shape
    n_conv = weight.shape[-1]
    H1 = n_conv - 1
    width = states.shape[-1]
    xin = x if x.stride(-1) == 1 else x.contiguous()
    w = weight if (weight.dtype == torch.float32 and weight.is_contiguous()) else weight.float().contiguous()
    dyn = dynamic
    if dyn is not None and dyn.stride(-1) != 1:
        dyn = dyn.contiguous()
    res = residual
    if res is not None and res.stride(-1) != 1:
        res = res.contiguous()
    scale = 1.0 / math.sqrt((2 if dyn is not None else 1) * n_conv + 1)
    BLOCK_T = 32 if T <= 48 else 64
    BLOCK_C = 64
    _conv_prefill_graph_kernel[(triton.cdiv(T, BLOCK_T), triton.cdiv(C, BLOCK_C))](
        xin, w, dyn if dyn is not None else w, states, tok_lp, tok_sidx, tok_init, tok_pf, tok_valid,
        res if res is not None else out, out,
        T, C, int(offset), scale,
        xin.stride(0), dyn.stride(0) if dyn is not None else 0,
        states.stride(0), states.stride(1), states.stride(2),
        res.stride(0) if res is not None else 0, out.stride(0),
        NC=n_conv, HAS_DYN=dyn is not None, HAS_RES=res is not None,
        CH=max(C // max(n_heads, 1), 1), BLOCK_T=BLOCK_T, BLOCK_C=BLOCK_C, num_warps=4,
    )
    has_v = skip_verify and md.verify is not None
    _conv_prefill_graph_update_state_kernel[(slots.shape[0], triton.cdiv(C, 256))](
        xin, states, md.offsets, slots, md.seq_lens, md.verify if has_v else slots, C, int(offset),
        xin.stride(0), states.stride(0), states.stride(1), states.stride(2), 1,
        H1=H1, WIDTH=width, HAS_VERIFY=has_v, BLOCK_C=256, ONE_LAYOUT=one_layout(), num_warps=4,
    )
