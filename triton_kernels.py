"""Inference kernels for NVIDIA SM120/121. Importing this module does not JIT or select a device.

Wrappers return None for unsupported inputs; a compiler/device fault is an error, not a
successful dispatch. Only the stock/reference functions below allocate full-size deltas.
"""

from functools import lru_cache
import json
import math

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
except (ImportError, OSError):
    triton = None

DTYPES = (torch.bfloat16, torch.float32)


@lru_cache(maxsize=16)
def _device_capability(device_index):
    return torch.cuda.get_device_capability(device_index)


def available(x):
    return (
        triton is not None
        and x.is_cuda
        and torch.version.cuda is not None
        and _device_capability(x.device.index) in ((12, 0), (12, 1))
    )


def reference_epilogue(base, updates, starts, scales, *, native=False):
    """Checked (including BF16 slices): wide running sum. Native: a typed add at each hook."""
    if native:
        if len(updates) != 1 or starts[0] != 0 or updates[0].shape != base.shape:
            raise ValueError("native epilogue is one whole-linear hook")
        return base + updates[0] * scales[0]
    acc = base.to(torch.float32, copy=True)
    for delta, start, scale in zip(updates, starts, scales, strict=True):
        acc.narrow(-1, start, delta.size(-1)).add_((delta * scale).float())
    return acc.to(base.dtype)


def reference_lora_b(base, lows, weights, starts, scales, *, native=False):
    deltas = [F.linear(low, b) for low, b in zip(lows, weights, strict=True)]
    return reference_epilogue(base, deltas, starts, scales, native=native)


def reference_situ(y):
    hidden, gate = y.chunk(2, dim=-1)
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


def reference_lora_a(x, down_weight):
    return F.linear(x, down_weight)


if triton is not None:

    @triton.jit
    def _b_epilogue(
        BASE,
        LOW,
        WEIGHT,
        OUT,
        M: tl.constexpr,
        N: tl.constexpr,
        TERMS: tl.constexpr,
        START: tl.constexpr,
        WIDTH: tl.constexpr,
        RANK: tl.constexpr,
        SCALE: tl.constexpr,
        B_ROW: tl.constexpr,
        B_COL: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BR: tl.constexpr,
    ):
        # One CTA owns every ordered contribution to its output tile, including overlaps.
        pid = tl.program_id(0)
        m = (pid // tl.cdiv(N, BN)).to(tl.int64) * BM + tl.arange(0, BM)
        n0 = (pid % tl.cdiv(N, BN)).to(tl.int64) * BN
        n = n0 + tl.arange(0, BN)
        address = m[:, None] * N + n[None, :]
        mask = (m[:, None] < M) & (n[None, :] < N)
        acc = tl.load(BASE + address, mask, 0).to(tl.float32)
        for j in tl.static_range(TERMS):
            if (n0 < START[j] + WIDTH[j]) & (n0 + BN > START[j]):
                col = n - START[j]
                within = (col >= 0) & (col < WIDTH[j])
                dot = tl.full((BM, BN), 0, tl.float32)
                for block in range(tl.cdiv(RANK[j], BR)):
                    k = tl.cast(block, tl.int64) * BR + tl.arange(0, BR)
                    a = tl.load(
                        LOW[j] + m[:, None] * RANK[j] + k[None, :],
                        (m[:, None] < M) & (k[None, :] < RANK[j]),
                        0,
                    )
                    b = tl.load(
                        WEIGHT[j] + col[:, None] * B_ROW[j] + k[None, :] * B_COL[j],
                        within[:, None] & (k[None, :] < RANK[j]),
                        0,
                    )
                    # IEEE FP32 for checked A/B. BF16 input stays BF16, with a FP32 accumulator.
                    dot = tl.dot(a, tl.trans(b), dot, input_precision="ieee")
                delta = dot.to(WEIGHT[j].dtype.element_ty).to(tl.float32)
                scaled = (delta * tl.cast(SCALE[j], tl.float32)).to(WEIGHT[j].dtype.element_ty).to(tl.float32)
                acc = tl.where(within[None, :], acc + scaled, acc)
        tl.store(OUT + address, acc, mask)

    @triton.jit
    def _exact_epilogue(
        BASE,
        UPDATES,
        OUT,
        TOTAL: tl.constexpr,
        N: tl.constexpr,
        TERMS: tl.constexpr,
        START: tl.constexpr,
        WIDTH: tl.constexpr,
        SCALE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        col = i % N
        acc = tl.load(BASE + i, i < TOTAL, 0).to(tl.float32)
        for j in tl.static_range(TERMS):
            k = col - START[j]
            valid = (k >= 0) & (k < WIDTH[j])
            d = tl.load(UPDATES[j] + (i // N) * WIDTH[j] + k, (i < TOTAL) & valid, 0)
            # Explicit IEEE mul.rn + add.rn prevents Triton 3.8 / ptxas from contracting into FMA.
            scaled = (
                libdevice.mul_rn(d.to(tl.float32), tl.full((BLOCK,), SCALE[j], tl.float32))
                .to(d.dtype)
                .to(tl.float32)
            )
            acc = tl.where(valid, libdevice.add_rn(acc, scaled), acc)
        tl.store(OUT + i, acc, i < TOTAL)

    @triton.jit
    def _situ(Y, OUT, TOTAL: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        addr = (i // H) * (2 * H) + i % H
        h = tl.load(Y + addr, i < TOTAL, 0).to(tl.float32)
        g = tl.load(Y + addr + H, i < TOTAL, 0).to(tl.float32)
        # Round at each eager ATen result, not just at the store. These conversions are registers.
        t: tl.constexpr = Y.dtype.element_ty
        gh = libdevice.tanh((g * 0.25).to(t).to(tl.float32)).to(t).to(tl.float32)
        sig = tl.div_rn(1.0, 1.0 + libdevice.exp(-g)).to(t).to(tl.float32)
        gate = ((4.0 * gh).to(t).to(tl.float32) * sig).to(t).to(tl.float32)
        hh = libdevice.tanh(tl.div_rn(h, 25.0).to(t).to(tl.float32)).to(t).to(tl.float32)
        hidden = (25.0 * hh).to(t).to(tl.float32)
        tl.store(OUT + i, gate * hidden, i < TOTAL)

    @triton.jit
    def _rms_mod(
        H,
        SHIFT,
        SCALE,
        OUT,
        D: tl.constexpr,
        SH0: tl.constexpr,
        SH1: tl.constexpr,
        SS0: tl.constexpr,
        SS1: tl.constexpr,
        SM0: tl.constexpr,
        SM1: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        valid = col < D
        t: tl.constexpr = H.dtype.element_ty
        h = tl.load(H + row * SH0 + col * SH1, valid, 0).to(tl.float32)
        s = tl.load(SHIFT + row * SS0 + col * SS1, valid, 0).to(t).to(tl.float32)
        m = tl.load(SCALE + row * SM0 + col * SM1, valid, 0).to(t).to(tl.float32)
        mul = libdevice.add_rn(1.0, m).to(t).to(tl.float32)
        prod = libdevice.mul_rn(h, mul).to(t).to(tl.float32)
        tl.store(OUT + row * D + col, libdevice.add_rn(prod, s).to(t), valid)

    @triton.jit
    def _exact_lora_a(
        X,
        W,
        OUT,
        M,
        K: tl.constexpr,
        R: tl.constexpr,
        SX0: tl.constexpr,
        SX1: tl.constexpr,
        SW0: tl.constexpr,
        SW1: tl.constexpr,
        SO0: tl.constexpr,
        SO1: tl.constexpr,
        BM: tl.constexpr,
        BR: tl.constexpr,
        BK: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_r = tl.program_id(1).to(tl.int64)
        m = pid_m * BM + tl.arange(0, BM)
        r = pid_r * BR + tl.arange(0, BR)
        m_mask = m < M
        r_mask = r < R
        acc = tl.full((BM, BR), 0.0, tl.float32)
        for k0 in range(0, K, BK):
            k = k0 + tl.arange(0, BK)
            k_mask = k < K
            a = tl.load(
                X + m[:, None] * SX0 + k[None, :] * SX1,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            b = tl.load(
                W + r[:, None] * SW0 + k[None, :] * SW1,
                mask=r_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(a, tl.trans(b), acc, input_precision="ieee")
        tl.store(
            OUT + m[:, None] * SO0 + r[None, :] * SO1,
            acc.to(OUT.dtype.element_ty),
            mask=m_mask[:, None] & r_mask[None, :],
        )


def _terms_valid(base, tensors, starts, scales, native):
    return (
        available(base)
        and base.ndim >= 1
        and base.dtype in DTYPES
        and base.is_contiguous()
        and base.size(-1) > 0
        and 0 < len(tensors) <= 16
        and len(tensors) == len(starts) == len(scales)
        and all(
            t.device == base.device and t.dtype == tensors[0].dtype and t.is_contiguous() for t in tensors
        )
        and tensors[0].dtype in DTYPES
        and all(math.isfinite(s) for s in scales)
        and (not native or (len(tensors) == 1 and starts[0] == 0 and tensors[0].dtype == base.dtype))
    )


def triton_fused_lora_b_epilogue(base, lows, weights, starts, scales, *, native=False):
    if not _terms_valid(base, lows, starts, scales, native) or len(lows) != len(weights):
        return None
    n = base.size(-1)
    widths, ranks = [], []
    for a, b, start in zip(lows, weights, starts, strict=True):
        if (
            a.shape[:-1] != base.shape[:-1]
            or a.ndim != base.ndim
            or b.ndim != 2
            or b.device != base.device
            or b.dtype != a.dtype
            or b.layout != torch.strided
        ):
            return None
        w, r = b.shape
        if r < 1 or a.size(-1) != r or w < 1 or not 0 <= start <= n - w or (native and w != n):
            return None
        widths.append(w)
        ranks.append(r)
    out = torch.empty_like(base)
    if out.numel():
        m = base.numel() // n
        # Small-K SIMT tiles for strict FP32; a wider N tile amortizes B reads on BF16 MMA.
        bm, bn = (16, 64) if lows[0].dtype == torch.float32 else (32, 128)
        br = max(16, min(64, triton.next_power_of_2(max(ranks))))
        with torch.cuda.device(base.device):
            _b_epilogue[(triton.cdiv(m, bm) * triton.cdiv(n, bn),)](
                base,
                tuple(lows),
                tuple(weights),
                out,
                m,
                n,
                len(weights),
                tuple(starts),
                tuple(widths),
                tuple(ranks),
                tuple(scales),
                tuple(b.stride(0) for b in weights),
                tuple(b.stride(1) for b in weights),
                bm,
                bn,
                br,
                num_warps=4,
                enable_fp_fusion=False,
            )
    return out


def triton_fused_epilogue_only(base, updates, starts, scales, *, native=False):
    if not _terms_valid(base, updates, starts, scales, native):
        return None
    n = base.size(-1)
    if any(
        d.ndim != base.ndim
        or d.shape[:-1] != base.shape[:-1]
        or d.size(-1) < 1
        or not 0 <= s <= n - d.size(-1)
        or (native and d.size(-1) != n)
        for d, s in zip(updates, starts, strict=True)
    ):
        return None
    out = torch.empty_like(base)
    if out.numel():
        with torch.cuda.device(base.device):
            _exact_epilogue[(triton.cdiv(out.numel(), 512),)](
                base,
                tuple(updates),
                out,
                out.numel(),
                n,
                len(updates),
                tuple(starts),
                tuple(d.size(-1) for d in updates),
                tuple(scales),
                512,
                enable_fp_fusion=False,
            )
    return out


def triton_fused_situ(y):
    if (
        not available(y)
        or not y.is_contiguous()
        or y.dtype not in DTYPES
        or y.ndim < 1
        or y.size(-1) % 2
        or not y.size(-1)
    ):
        return None
    h = y.size(-1) // 2
    out = y.new_empty((*y.shape[:-1], h))
    if out.numel():
        with torch.cuda.device(y.device):
            _situ[(triton.cdiv(out.numel(), 512),)](y, out, out.numel(), h, 512, enable_fp_fusion=False)
    return out


def triton_fused_h3_rms_modulate(x, weight, shift, scale, eps, *, out=None):
    if (
        not available(x)
        or x.ndim != 2
        or x.dtype not in DTYPES
        or not 0 < x.size(1) <= 65536
        or weight.shape != (x.size(1),)
        or weight.dtype != x.dtype
        or not all(v.device == x.device for v in (weight, shift, scale))
        or any(v.dtype not in DTYPES or v.shape not in ((1, x.size(1)), x.shape) for v in (shift, scale))
        or not math.isfinite(eps)
        or eps < 0
    ):
        return None
    out = x.new_empty(x.shape) if out is None else out
    if out.shape != x.shape or out.device != x.device or out.dtype != x.dtype or not out.is_contiguous():
        raise ValueError("invalid RMS output buffer")
    if out.numel():
        # Preserve exact PyTorch F.rms_norm so INT8 convrot64 per-row amax never sees 1-ULP flips,
        # while fusing the 5-op scale/shift modulation pass into one bit-exact Triton kernel.
        h = F.rms_norm(x, (x.size(1),), weight, eps)
        block = 1024
        with torch.cuda.device(x.device):
            _rms_mod[(x.size(0), triton.cdiv(x.size(1), block))](
                h,
                shift,
                scale,
                out,
                x.size(1),
                *h.stride(),
                0 if shift.size(0) == 1 else shift.stride(0),
                shift.stride(1),
                0 if scale.size(0) == 1 else scale.stride(0),
                scale.stride(1),
                block,
                num_warps=4,
                enable_fp_fusion=False,
            )
    return out


def triton_exact_lora_a(x, down_weight):
    """Deterministic non-split-K LoRA-A GEMM invariant to row count M across sharded ranks."""
    if (
        not available(x)
        or x.dtype not in DTYPES
        or down_weight.ndim != 2
        or down_weight.device != x.device
        or down_weight.dtype != x.dtype
        or down_weight.layout != torch.strided
    ):
        return None
    k = x.size(-1)
    r, wk = down_weight.shape
    if wk != k or r < 1:
        return None
    orig_shape = x.shape[:-1]
    x2 = x.reshape(-1, k).contiguous()
    w2 = down_weight.contiguous()
    m = x2.size(0)
    out = torch.empty((m, r), device=x.device, dtype=x.dtype)
    if m:
        bm = 32
        br = max(16, min(64, triton.next_power_of_2(r)))
        bk = 64
        with torch.cuda.device(x.device):
            _exact_lora_a[(triton.cdiv(m, bm), triton.cdiv(r, br))](
                x2,
                w2,
                out,
                m,
                k,
                r,
                x2.stride(0),
                x2.stride(1),
                w2.stride(0),
                w2.stride(1),
                out.stride(0),
                out.stride(1),
                bm,
                br,
                bk,
                num_warps=4,
                enable_fp_fusion=False,
            )
    return out.reshape(*orig_shape, r)


@torch.inference_mode()
def probe_triton(device="cuda"):
    """Explicit preflight; never benchmark, seed the sampler, or change its matmul policy."""
    if not torch.cuda.is_available():
        return {"status": "PENDING_GPU", "reason": "no CUDA device"}
    device = torch.device(device)
    if not available(torch.empty(0, device=device)):
        return {"status": "UNAVAILABLE", "reason": "need Triton CUDA and SM120/121"}
    if torch.get_float32_matmul_precision() != "highest":
        raise ValueError("probe requires IEEE FP32 stock matmul (highest)")
    if __package__ in (None, ""):
        from verify import rel_l2
    else:
        from .verify import rel_l2

    errors = {}
    stream = torch.cuda.Stream(device=device)
    rng = torch.Generator(device=device).manual_seed(712)

    def rand(*dims, dtype):
        return torch.randn(dims, device=device, dtype=dtype, generator=rng)

    def check(key, actual, expected, limit):
        if actual is None:
            raise RuntimeError("Triton did not dispatch: " + key)
        err = rel_l2(expected, actual)
        if not err <= limit or (
            limit == 0 and not torch.equal(expected.view(torch.uint8), actual.view(torch.uint8))
        ):
            raise RuntimeError(f"{key}: relL2={err} exceeds {limit}")
        errors[key] = err

    with torch.cuda.stream(stream):
        for dtype in DTYPES:
            for n, rank, starts, width in (
                (16384, 32, [0], 16384),
                (5376, 16, [0], 5376),
                (9216, 16, [0, 3072, 6144] * 2, 3072),
                (79, 19, [3, 9], 29),
                (57, 73, [0], 57),
            ):
                base = rand(35, n, dtype=torch.bfloat16)
                low = [rand(35, rank, dtype=dtype) for _ in starts]
                b = [
                    rand(rank, width, dtype=dtype).T if n == 79 else rand(width, rank, dtype=dtype)
                    for _ in starts
                ]
                scales = [0.73, -0.39, 1.01, -0.11, 0.87, 0.23][: len(starts)]
                native = n == width and dtype == base.dtype
                # For strided unaligned BF16 (n=79), compare fused_b against contiguous F.linear
                # because PyTorch 2.10 cuBLAS BF16 non-contiguous k=19 has ~3e-3 internal drift.
                ds = [F.linear(a, w) for a, w in zip(low, b, strict=True)]
                ds_b = [F.linear(a, w.contiguous()) for a, w in zip(low, b, strict=True)] if n == 79 else ds
                ref = reference_epilogue(base, ds, starts, scales, native=native)
                ref_b = reference_epilogue(base, ds_b, starts, scales, native=native) if n == 79 else ref
                check(
                    f"b/{dtype}/{n}",
                    triton_fused_lora_b_epilogue(base, low, b, starts, scales, native=native),
                    ref_b,
                    1e-3,
                )
                check(
                    f"exact/{dtype}/{n}",
                    triton_fused_epilogue_only(base, ds, starts, scales, native=native),
                    ref,
                    0,
                )
                if n == 79:
                    wide_base = base.float()
                    check(
                        f"exact/fp32-base/{dtype}",
                        triton_fused_epilogue_only(wide_base, ds, starts, scales),
                        reference_epilogue(wide_base, ds, starts, scales),
                        0,
                    )
            y = rand(17, 16384, dtype=dtype)
            check(f"situ/{dtype}", triton_fused_situ(y), reference_situ(y), 1e-4)
            x, w = rand(13, 5376, dtype=dtype), rand(5376, dtype=dtype)
            for mod in DTYPES:
                for rows in (1, 13):
                    s, m = rand(rows, 5376, dtype=mod), rand(rows, 5376, dtype=mod)
                    ref = F.rms_norm(x, (5376,), w, 1e-6).mul_(1 + m.to(dtype)).add_(s.to(dtype))
                    check(
                        f"rms/{dtype}/{mod}/{rows}", triton_fused_h3_rms_modulate(x, w, s, m, 1e-6), ref, 0
                    )
        # H3 high-dynamic-range outlier stress (|x| ~ 125, eps=1e-5, FP32 exact_adaln -> BF16).
        hx = (rand(19, 5376, dtype=torch.bfloat16).float() * 40.0).to(torch.bfloat16)
        hw = rand(5376, dtype=torch.bfloat16)
        hs, hm = rand(1, 5376, dtype=torch.float32), rand(1, 5376, dtype=torch.float32)
        href = F.rms_norm(hx, (5376,), hw, 1e-5).mul_(1 + hm.to(torch.bfloat16)).add_(hs.to(torch.bfloat16))
        check("rms/h3-outlier/bf16/fp32", triton_fused_h3_rms_modulate(hx, hw, hs, hm, 1e-5), href, 0)
    stream.synchronize()
    return {"status": "PASS", "triton": triton.__version__, "stream": "non-default", "relL2": errors}


if __name__ == "__main__":
    try:
        receipt = probe_triton()
    except Exception as exc:
        print(json.dumps({"status": "FAIL", "error": repr(exc)}, indent=2))
        raise SystemExit(1) from exc
    print(json.dumps(receipt, indent=2))
    raise SystemExit(0 if receipt["status"] == "PASS" else 2)
