# SPDX-License-Identifier: Apache-2.0
"""Qwen4's hyper-connection linears on their GGUF Q8_0 rows on AMD RDNA GPUs (qwen4/hc_q8_0.py,
KAILLM_QWEN4_HC_Q8_0=1), at the model's shapes (down + inject [256 + 4 + 12 alignment rows, 8192], up [8192, 256], the
final mixer's down [256, 8192]):
  1. attach(): every linear of a connection and of the mixer gets its stashed rows (down and inject in the module's row
     order, the alignment rows zero) and the BF16 weight is freed;
  2. decode sizes (1-16 rows) through the Q8_0 x BF16 GEMV (glue_rdna.q8_0_gemv, float32 sums, no activation
     quantization): every output within one BF16 rounding of the exact product of the file's weights (float64), or no
     further from it than the BF16 linear it replaces; the alignment columns 0; a row's bits the same alone and among
     2-9 rows;
  3. with TIMES=1, the time per call of the BF16 linear and the Q8_0 GEMV at 1 and 4 rows (CUDA graph of 50 calls).
AMD GPU only (ROCm).

    $PY tests/gpu/test_qwen4_hc_q8_0.py
"""

from __future__ import annotations

import os
import statistics
import sys

import torch

H, HC, LOW = 2048, 4, 256
D = H * HC  # 8192


def q8_0_rows(rows: int, cols: int, gen: torch.Generator) -> torch.Tensor:
    """Random Q8_0 rows with sane f16 scales: uint8 [rows, cols / 32 * 34]."""
    nb = cols // 32
    b = torch.randint(0, 256, (rows, nb, 34), generator=gen, dtype=torch.uint8)
    d = (torch.rand(rows, nb, generator=gen) * 0.004 + 0.001).to(torch.float16).view(torch.uint8).reshape(rows, nb, 2)
    b[..., 0:2] = d
    return b.reshape(rows, nb * 34)


def dequant(q: torch.Tensor, cols: int) -> torch.Tensor:
    nb = cols // 32
    b = q.reshape(q.shape[0], nb, 34)
    d = b[..., 0:2].contiguous().view(torch.float16).float()
    v = b[..., 2:].contiguous().view(torch.int8).float()
    return (v * d).reshape(q.shape[0], cols)


class _Linear(torch.nn.Module):
    """vLLM's linear as far as the hook needs it: a weight, a quant_method and forward = quant_method.apply."""

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.quant_method = None

    def forward(self, x):
        if self.quant_method is None:
            return torch.nn.functional.linear(x, self.weight)
        return self.quant_method.apply(self, x)


class _Connection(torch.nn.Module):
    def __init__(self, combine: bool, gen: torch.Generator, dev):
        super().__init__()
        self.hc_norm = torch.nn.Module()
        self.hc_norm.weight = torch.nn.Parameter(torch.ones(D, device=dev), requires_grad=False)
        self.q_down = q8_0_rows(LOW, D, gen)
        self.q_up = q8_0_rows(D, LOW, gen)
        if combine:
            self.q_inject = q8_0_rows(HC, D, gen)
            rows = torch.cat([dequant(self.q_down, D), dequant(self.q_inject, D), torch.zeros(12, D)])
            self.input_mix_weight_down_block_inject = _Linear(rows.to(torch.bfloat16).to(dev))
        else:
            self.input_mix_weight_down = _Linear(dequant(self.q_down, D).to(torch.bfloat16).to(dev))
        self.input_mix_weight_up = _Linear(dequant(self.q_up, LOW).to(torch.bfloat16).to(dev))


def graph_us(fn, reps=50):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    g.replay()
    out = []
    for _ in range(7):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        a.record()
        g.replay()
        b.record()
        torch.cuda.synchronize()
        out.append(a.elapsed_time(b) * 1000 / reps)
    return statistics.median(out)


def ulp(t: torch.Tensor) -> torch.Tensor:
    a = t.abs().double().clamp_min(torch.finfo(torch.bfloat16).tiny)
    return torch.exp2(torch.floor(torch.log2(a)) - 7)


def main():
    if not torch.version.hip:
        print("SKIP: AMD GPU on ROCm only")
        return 0
    os.environ.setdefault("KAILLM_QWEN4_HC_Q8_0", "1")
    from vllm_gguf_plugin.qwen4 import hc_q8_0

    if not hc_q8_0.enabled():
        print("SKIP: not an RDNA GPU, or KAILLM_QWEN4_HC_Q8_0 is not 1")
        return 0
    dev = torch.device("cuda")
    gen = torch.Generator().manual_seed(5)
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.layers[0].attn_hyper_connection = _Connection(True, gen, dev)
    model.hyper_connection_mixer = _Connection(False, gen, dev)
    for name, mod in model.named_modules():
        if isinstance(mod, _Connection):
            hc_q8_0.stash(f"{name}.input_mix_weight_up.weight", mod.q_up, 8)
            hc_q8_0.stash(f"{name}.input_mix_weight_down.weight", mod.q_down, 8)
            if hasattr(mod, "q_inject"):
                hc_q8_0.stash(f"{name}.block_inject_weight.weight", mod.q_inject, 8)
    conn, mixer = model.layers[0].attn_hyper_connection, model.hyper_connection_mixer
    exact_w = {"down_inject": torch.cat([dequant(conn.q_down, D), dequant(conn.q_inject, D), torch.zeros(12, D)]),
               "up": dequant(conn.q_up, LOW), "mixer_down": dequant(mixer.q_down, D)}
    lin = {"down_inject": conn.input_mix_weight_down_block_inject, "up": conn.input_mix_weight_up,
           "mixer_down": mixer.input_mix_weight_down}
    width = {"down_inject": D, "up": LOW, "mixer_down": D}
    xs = {k: (torch.randn(9, width[k], generator=gen) * 0.5).to(torch.bfloat16).to(dev) for k in lin}
    bf16 = {k: {M: lin[k](xs[k][:M]).float().cpu() for M in (1, 2, 4, 9)} for k in lin}
    t_bf = {}
    if os.getenv("TIMES", "0") == "1":
        for k in ("down_inject", "up"):
            for M in (1, 4):
                t_bf[(k, M)] = graph_us(lambda k=k, M=M: lin[k](xs[k][:M]))
    n = hc_q8_0.attach(model)
    freed = all(not hasattr(m, "weight") for m in lin.values())
    ok = n == 4 and freed
    print(f"attach: {n} linears on Q8_0 rows (the connection's down + inject and up, the mixer's down and up), "
          f"BF16 weights freed: {freed}", flush=True)
    for k, m in lin.items():
        worst = worst_ref = 0.0
        alone_ok = pad_zero = True
        alone = [m(xs[k][i:i + 1]).float().cpu() for i in range(9)]
        for M in (1, 2, 4, 9):
            got = m(xs[k][:M]).float().cpu()
            exact = xs[k][:M].double().cpu() @ exact_w[k].double().t()
            e = ((got.double() - exact).abs() / ulp(exact.to(torch.bfloat16))).max().item()
            er = ((bf16[k][M].double() - exact).abs() / ulp(exact.to(torch.bfloat16))).max().item()
            worst, worst_ref = max(worst, e), max(worst_ref, er)
            alone_ok &= all(torch.equal(got[i], alone[i][0]) for i in range(M))
            if k == "down_inject":
                pad_zero &= bool((got[:, LOW + HC:] == 0).all())
        good = (worst <= 1.0 or worst <= worst_ref) and alone_ok and pad_zero
        ok &= good
        print(f"{k:12s}: Q8_0 x BF16 within {worst:.2f} ulp of the exact product (the BF16 linear {worst_ref:.2f}); "
              f"rows alone == among others: {alone_ok}" + (f"; alignment columns 0: {pad_zero}" if k == "down_inject"
                                                          else "") + ("" if good else "  FAIL"), flush=True)
    # the mix's silu in the GEMV (silu_rows): the first 256 outputs within one BF16 step of the separate silu, the
    # injection rows the same bits
    from vllm_gguf_plugin.inkling import glue_rdna
    from vllm_gguf_plugin.qwen4.hc_q8_0 import _silu_rows

    q = conn.input_mix_weight_down_block_inject.hc_qweight
    silu_ok = True
    for M in (1, 2, 4, 9):
        xm = xs["down_inject"][:M]
        sep = _silu_rows(glue_rdna.q8_0_gemv(xm, q, q.shape[0]), (LOW, HC)).float().cpu()
        fused = glue_rdna.q8_0_gemv(xm, q, q.shape[0], silu_rows=LOW, hc=float(HC)).float().cpu()
        steps = ((fused[:, :LOW] - sep[:, :LOW]).abs() / ulp(sep[:, :LOW].to(torch.bfloat16))).max().item()
        silu_ok &= steps <= 1.0 and torch.equal(fused[:, LOW:], sep[:, LOW:])
    ok &= silu_ok
    print(f"silu in the GEMV: low-rank rows within one BF16 step of the separate silu, the rest the same bits: "
          f"{silu_ok}", flush=True)
    # the gate GEMV and the streams' gated mix in one launch (q8_0_up_gate_mix): against the GEMV, then the mix in
    # float32 on its 16-bit result (sigmoid(gate) * xn summed over the 4 streams in order, / 4): within one 16-bit
    # step (the sigmoid's last float32 bit), most values the same bits
    qu = conn.input_mix_weight_up.hc_qweight
    mix_ok = True
    for M in (1, 2, 4, 9):
        low = xs["up"][:M]
        xn = (torch.randn(M, qu.shape[0], generator=gen) * 0.8).to(torch.bfloat16).to(dev)
        gate = glue_rdna.q8_0_gemv(low, qu, qu.shape[0]).float().view(M, 4, -1)
        terms = torch.sigmoid(gate) * xn.float().view(M, 4, -1)
        ref = ((((terms[:, 0] + terms[:, 1]) + terms[:, 2]) + terms[:, 3]) / 4.0).to(torch.bfloat16)
        got = glue_rdna.q8_0_up_gate_mix(low, qu, xn)
        steps = ((got.float() - ref.float()).abs() / ulp(ref)).max().item() if got is not None else float("inf")
        same_bits = float((got.view(torch.int16) == ref.view(torch.int16)).float().mean()) if got is not None else 0.0
        mix_ok &= steps <= 1.0 and same_bits > 0.99
        if not (steps <= 1.0 and same_bits > 0.99):
            print(f"FAIL up + gate mix M={M}: {steps:.2f} steps, {same_bits:.4f} the same bits", flush=True)
    ok &= mix_ok
    print(f"gate GEMV + gated mix in one launch: within one BF16 step of the two, > 99 % the same bits: {mix_ok}",
          flush=True)
    for (k, M), tb in t_bf.items():
        tq = graph_us(lambda k=k, M=M: lin[k](xs[k][:M]))
        print(f"  TIME {k} M={M}: BF16 linear {tb:.1f} us -> Q8_0 x BF16 {tq:.1f} us per call", flush=True)
    ok &= check_dense(dev, gen, hc_q8_0, glue_rdna)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


def check_dense(dev, gen, hc_q8_0, glue_rdna) -> bool:
    """A connection the file stores in another format than Q8_0 (nothing stashed): its linears keep their BF16 weights
    and run through glue_rdna.gemv_16: against float64 products of those weights (half a BF16 step + the float32
    summation bound), the same row alone and among others, the silu and the gated mix as for the Q8_0 rows."""
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.layers[0].attn_hyper_connection = _Connection(True, gen, dev)
    conn = model.layers[0].attn_hyper_connection
    conn.hc_lowrank, conn.hc_count = LOW, HC
    w = {"down_inject": conn.input_mix_weight_down_block_inject.weight.double().cpu(),
         "up": conn.input_mix_weight_up.weight.double().cpu()}
    n = hc_q8_0.attach(model)
    lin = {"down_inject": conn.input_mix_weight_down_block_inject, "up": conn.input_mix_weight_up}
    ok = n == 2 and all(getattr(m, "hc_dense", False) for m in lin.values())
    ok &= getattr(lin["down_inject"], "hc_silu", None) == (LOW, HC)
    del lin["down_inject"].hc_silu                      # the plain product first
    xs = {"down_inject": (torch.randn(9, D, generator=gen) * 0.5).to(torch.bfloat16).to(dev),
          "up": (torch.randn(9, LOW, generator=gen) * 0.5).to(torch.bfloat16).to(dev)}
    for k, m in lin.items():
        alone = [m(xs[k][i:i + 1]).float().cpu() for i in range(9)]
        worst, same_rows = 0.0, True
        for M in (1, 2, 4, 9):
            got = m(xs[k][:M]).float().cpu()
            xd = xs[k][:M].double().cpu()
            exact = xd @ w[k].t()
            tol = 0.5 * ulp(exact) + 4e-6 * (xd.abs() @ w[k].abs().t())
            worst = max(worst, float(((got.double() - exact).abs() / tol.clamp_min(1e-30)).max()))
            same_rows &= all(torch.equal(got[i], alone[i][0]) for i in range(M))
        good = worst <= 1.0 and same_rows
        ok &= good
        print(f"{k:12s}: BF16 x BF16 within {worst:.2f} of half a step + the summation bound; rows alone == among "
              f"others: {same_rows}", flush=True)
    xm = xs["down_inject"][:4]
    plain = lin["down_inject"](xm)
    lin["down_inject"].hc_silu = (LOW, HC)
    fused = lin["down_inject"](xm).float().cpu()
    sep = _silu_rows_ref(plain, LOW, HC).float().cpu()
    silu_ok = (float(((fused[:, :LOW] - sep[:, :LOW]).abs() / ulp(sep[:, :LOW].to(torch.bfloat16))).max()) <= 1.0
               and torch.equal(fused[:, LOW:], sep[:, LOW:]))
    low = xs["up"][:4]
    xn = (torch.randn(4, D, generator=gen) * 0.8).to(torch.bfloat16).to(dev)
    gate = lin["up"](low).float().view(4, 4, -1)
    terms = torch.sigmoid(gate) * xn.float().view(4, 4, -1)
    ref = ((((terms[:, 0] + terms[:, 1]) + terms[:, 2]) + terms[:, 3]) / 4.0).to(torch.bfloat16)
    got = glue_rdna.gemv_16_up_gate_mix(low, lin["up"].weight, xn)
    mix_ok = (got is not None and float(((got.float() - ref.float()).abs() / ulp(ref)).max()) <= 1.0
              and float((got.view(torch.int16) == ref.view(torch.int16)).float().mean()) > 0.99)
    ok &= silu_ok and mix_ok
    print(f"BF16 weights: silu in the GEMV within one BF16 step: {silu_ok}; gate GEMV + gated mix within one BF16 "
          f"step, > 99 % the same bits: {mix_ok}", flush=True)
    if os.getenv("TIMES", "0") == "1":
        for k, m in lin.items():
            for M in (1, 4):
                x = xs[k][:M]
                t_t = graph_us(lambda: torch.nn.functional.linear(x, m.weight))
                t_g = graph_us(lambda: m(x))
                print(f"  TIME {k} M={M} (BF16 weights): torch linear {t_t:.1f} us -> gemv_16 {t_g:.1f} us", flush=True)
        t_two = graph_us(lambda: lin["up"](low[:1]))
        t_mix = graph_us(lambda: glue_rdna.gemv_16_up_gate_mix(low[:1], lin["up"].weight, xn[:1]))
        print(f"  TIME up M=1 (BF16 weights): GEMV alone {t_two:.1f} us, GEMV + gated mix {t_mix:.1f} us", flush=True)
    return ok


def _silu_rows_ref(out: torch.Tensor, low: int, hc: int) -> torch.Tensor:
    out = out.clone()
    h = out[:, :low].float() / hc
    out[:, :low] = (h * torch.sigmoid(h)).to(out.dtype)
    return out


if __name__ == "__main__":
    sys.exit(main())
