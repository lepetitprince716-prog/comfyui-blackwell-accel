"""Inference-only, clone-scoped substitutions for ComfyUI v0.46.0.

No global forward/dispatcher monkeypatches. Base linears, activation dispatch,
attention, schedules and gated residuals remain owned by ComfyUI.
"""

from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
from functools import lru_cache
import hashlib
import json
import logging
import math
import os
from pathlib import Path
from threading import Lock
from weakref import WeakKeyDictionary

import torch
import torch.nn.functional as F

from . import triton_kernels as tk

KEY = "blackwell_phase1"
DTYPES = (torch.float32, torch.bfloat16)
EPILOGUE_MODES = ("fused_b", "exact_epilogue", "auto")
_busy = WeakKeyDictionary()
_lock = Lock()
_absent = object()


class Coverage:
    """Record completed calls, not registrations. Flush outside the measured region."""

    def __init__(self):
        self.counts = Counter()

    def hit(self, target, backend, detail="", adapter=()):
        self.counts[target, backend, detail, adapter] += 1

    def rows(self):
        rows = []
        for (t, b, d, adapter), n in sorted(self.counts.items()):
            row = dict(target=t, backend=b, detail=d, calls=n)
            if adapter:
                row["adapter"] = dict(zip(("dtype", "rank", "width", "scale"), adapter, strict=True))
            rows.append(row)
        return rows

    def on_model_patcher_clone(self):
        return Coverage()


@lru_cache(maxsize=4)
def extension(path, sm=None):
    if not path:
        return "no compiled library selected"
    try:
        manifest = Path(path).resolve().with_name("env.json")
        if sm is not None:
            info = json.loads(manifest.read_text(encoding="utf-8"))
            if (
                info.get("status") != "BUILT_AND_PROBED"
                or tuple(info.get("capability", ())) != tuple(sm)
                or info.get("torch") != str(torch.__version__)
                or info.get("torch_cuda") != torch.version.cuda
            ):
                return "build probe/SM/torch/CUDA mismatch"
            with Path(path).open("rb") as binary:
                if info.get("library_sha256") != hashlib.file_digest(binary, "sha256").hexdigest():
                    return "binary differs from the CUDA-probed build"
        torch.ops.load_library(path)
        for name in ("fused_qkv_lora_epilogue_fp32", "fused_qkv_lora_epilogue_bf16", "fused_h3_rms_modulate"):
            if not torch._C._dispatch_has_kernel_for_dispatch_key("blackwell_accel::" + name, "CUDA"):
                return "library lacks CUDA implementation: " + name
    except (OSError, RuntimeError, ValueError) as exc:
        logging.getLogger(__name__).warning("Using PyTorch: %s", exc)
        return f"extension unavailable: {exc}"
    return ""


@lru_cache(maxsize=16)
def _device_capability(device_index):
    return torch.cuda.get_device_capability(device_index)


def _backend(x):
    if not x.is_cuda:
        return "not CUDA"
    cap = _device_capability(x.device.index)
    if cap not in ((12, 0), (12, 1)):
        return "not a target SM"
    return extension(os.environ.get("BLACKWELL_ACCEL_LIBRARY", ""), cap)


def _version(tensor):
    # An inference tensor has no mutation counter. Never reuse stale packed factors.
    return None if torch.is_inference(tensor) else tensor._version


class PackedFactors:
    """One entry per active physical linear. No activation or output cache."""

    def __init__(self):
        self.key = self.value = None
        self.sources = ()
        self.builds = 0

    def get(self, entries, x, dtype, model_ver):
        sig, ups, downs, starts, scales = [], [], [], [], []
        cacheable = True
        for start, adapter in entries:
            up, down, alpha = adapter.weights[:3]
            scale = (alpha / down.shape[0] if alpha is not None else 1.0) * adapter.multiplier
            versions = _version(up), _version(down)
            cacheable &= None not in versions
            sig.append((start, id(adapter), id(up), id(down), versions, float(scale)))
            starts.append(start)
            scales.append(float(scale))
            ups.append(up)
            downs.append(down)
        key = model_ver, x.device, dtype, tuple(sig)
        if not cacheable or self.key != key:
            ds = [w.to(device=x.device, dtype=dtype) for w in downs]
            self.value = (
                ds,
                [w.to(device=x.device, dtype=dtype) for w in ups],
                tuple(w.size(0) for w in ds),
                starts,
                scales,
            )
            self.key = key if cacheable else None
            self.sources = tuple(
                (ad, up, down) for (_, ad), up, down in zip(entries, ups, downs, strict=True)
            )
            self.builds += 1
        return self.value


def _torch_epilogue(base, updates, starts, scales, *, native=False):
    return tk.reference_epilogue(base, updates, starts, scales, native=native)


def _entries(hook, module, x):
    from comfy.weight_adapter.lora import LoRAAdapter

    slices = getattr(hook, "slices", ())
    entries, dtypes = [], set()
    for offset, adapter in slices or [(None, hook.adapter)]:
        if (
            type(adapter) is not LoRAAdapter
            or "h" in vars(adapter)
            or "bypass_forward" in vars(adapter)
            or any(w is not None for w in adapter.weights[3:])
            or getattr(adapter, "is_conv", False)
        ):
            return None
        if getattr(adapter, "slice_zero", False):
            continue
        up, down, alpha = adapter.weights[:3]
        if alpha is not None and not isinstance(alpha, (int, float)):
            return None
        axis, start, size = offset if offset is not None else (0, 0, module.out_features)
        if (
            axis != 0
            or start < 0
            or size < 1
            or start + size > module.out_features
            or down.ndim != 2
            or down.size(0) < 1
            or down.size(1) != x.size(-1)
            or up.shape != (size, down.size(0))
            or not math.isfinite(adapter.multiplier)
        ):
            return None
        dtype = getattr(adapter, "slice_dtype", None)
        dtypes.add(dtype or (torch.float32 if slices and x.dtype != torch.bfloat16 else x.dtype))
        entries.append((start, adapter))
    if not entries or len(dtypes) != 1 or not dtypes <= set(DTYPES):
        return None
    return entries, dtypes.pop()


def _apply_lora_b(base, low, weights, entries, starts, scales, native, mode):
    dtype = low[0].dtype
    if native and len(entries) > 1:
        result = base
        for (_, adapter), v, b, scale in zip(entries, low, weights, scales, strict=True):
            result = adapter.g(result + F.linear(v, b) * scale)
        return result, "pytorch_fused", "native stacked g/add round points"

    compatible = len(low) <= 16 and base.dtype in DTYPES and (not native or base.dtype == dtype)
    if compatible and (mode == "fused_b" or (mode == "auto" and dtype == torch.bfloat16)):
        result = tk.triton_fused_lora_b_epilogue(base, low, weights, starts, scales, native=native)
        if result is not None:
            return result, "triton_fused", "fused_b"

    # Only an actual single-pass epilogue needs all deltas live together. On CPU/no backend,
    # stream each checked delta into the stock accumulator; the native add never widens base.
    reason = _backend(base) if compatible else "geometry/promotion"
    updates = (F.linear(v, b) for v, b in zip(low, weights, strict=True))
    if not reason:
        ns = torch.ops.blackwell_accel
        op = ns.fused_qkv_lora_epilogue_fp32 if dtype == torch.float32 else ns.fused_qkv_lora_epilogue_bf16
        return op(base, list(updates), starts, scales), "cuda_ext", "exact_epilogue"
    if compatible and tk.available(base):
        updates = list(updates)
        result = tk.triton_fused_epilogue_only(base, updates, starts, scales, native=native)
        if result is not None:
            return result, "triton_fused", "exact_epilogue"
    result = _torch_epilogue(base, list(updates) if native else updates, starts, scales, native=native)
    return result, "pytorch_fused", reason


def _linear_forward(patcher, name, module, hook, coverage, epilogue_mode="auto"):
    from comfy.weight_adapter.bypass import BypassForwardHook

    original = module.forward
    factors = PackedFactors()

    def forward(x, *args, **kwargs):
        valid = (
            not torch.is_grad_enabled()
            and x.numel() > 0
            and x.dtype in DTYPES
            and not torch.is_autocast_enabled(x.device.type)
        )
        if x.is_cuda and torch.get_float32_matmul_precision() != "highest":
            valid = False
        parts = _entries(hook, module, x) if valid else None
        base_forward = hook.original_forward
        native = not getattr(hook, "slices", ()) and getattr(hook.adapter, "slice_dtype", None) is None
        if native and parts is not None:
            # Nested whole-linear hooks see the same x, but EACH native add and g
            # is observable before the next adapter.
            entries, dtype = parts
            inner = getattr(base_forward, "__self__", None)
            while isinstance(inner, BypassForwardHook):
                nested = _entries(inner, module, x)
                if (
                    nested is None
                    or nested[1] != dtype
                    or getattr(inner, "slices", ())
                    or getattr(inner.adapter, "slice_dtype", None) is not None
                ):
                    break
                entries = nested[0] + entries
                base_forward = inner.original_forward
                inner = getattr(base_forward, "__self__", None)
            parts = entries, dtype
        if parts is None:
            result = original(x, *args, **kwargs)
            coverage.hit(name, "fallback", "unsupported adapter, empty arm, dtype or grad mode")
            return result
        entries, dtype = parts
        base = base_forward(x, *args, **kwargs)
        with torch.autocast(x.device.type, enabled=False):
            prior_builds = factors.builds
            a, bs, ranks, starts, scales = factors.get(
                entries, x, dtype, (patcher.patches_uuid, patcher.model.current_weight_patches_uuid)
            )
            cache = (
                "unversioned" if factors.key is None else "hit" if factors.builds == prior_builds else "miss"
            )
            # EXACT stock A: identical activation shape, weight layout and F.linear dispatch.
            # A batched or concatenated GEMM changes checked-FP32 rounding on SM120.
            shared = x.to(dtype)
            low = [F.linear(shared, down) for down in a]
            result, backend, reason = _apply_lora_b(
                base, low, bs, entries, starts, scales, native, epilogue_mode
            )
            if native and len(entries) == 1:
                result = hook.adapter.g(result)
        slices = getattr(hook, "slices", ())
        indices = (
            [j for j, (_, ad) in enumerate(slices) if not getattr(ad, "slice_zero", False)]
            if slices
            else range(len(entries))
        )
        for idx, (start, _), b, rank, scale in zip(indices, entries, bs, ranks, scales, strict=True):
            coverage.hit(
                f"{name}@{idx}:{start}+{b.shape[0]}",
                backend,
                f"{dtype};r={rank};scale={scale};cache={cache};{reason}",
                (str(shared.dtype), rank, b.shape[0], scale),
            )
        return result

    forward.bypass_hook = hook  # read-only provenance for the benchmark observer
    return forward


def modulated_norm(x, norm, shift, scale, segments, coverage, name):
    """Segment rows may be scalars or a per-token LongTensor, including reference tokens."""
    import comfy.ops
    from comfy.ldm.minimax.model import _mod_scale_shift

    reason = _backend(x)
    known_norm = type(norm) in (
        torch.nn.RMSNorm,
        comfy.ops.manual_cast.RMSNorm,
        comfy.ops.disable_weight_init.RMSNorm,
    )
    native = (
        not torch.is_grad_enabled()
        and x.ndim == 2
        and x.dtype in DTYPES
        and known_norm
        and not norm._forward_hooks
        and not norm._forward_pre_hooks
        and "forward" not in vars(norm)
        and not torch.is_autocast_enabled(x.device.type)
    )

    def stock(detail):
        result = _mod_scale_shift(norm(x), shift, scale, segments)
        coverage.hit(name, "fallback", detail)
        return result

    if not native or (reason and not tk.available(x)):
        return stock(reason or "preserved norm module")
    if (
        shift.dtype not in DTYPES
        or scale.dtype not in DTYPES
        or shift.device != x.device
        or scale.device != x.device
        or shift.shape != scale.shape
        or shift.ndim != 2
        or shift.size(1) != x.size(1)
        or tuple(norm.normalized_shape) != (x.size(1),)
        or norm.eps is None
    ):
        return stock("modulation dtype/shape/device")
    # Noncanonical segment layouts belong to stock (it permits sequential overlap).
    end = 0
    for a, b, row in segments:
        if a != end or not a <= b <= x.size(0):
            return stock("noncanonical segments")
        if not isinstance(row, int) and not (
            isinstance(row, torch.Tensor) and row.dtype == torch.long and row.shape in ((), (b - a,))
        ):
            return stock("noncanonical row indices")
        end = b
    if not x.numel() or end != x.size(0):
        return stock("noncanonical segments")
    cuda_ext = not reason and scale.dtype == shift.dtype
    if not cuda_ext and (not tk.available(x) or x.size(1) > 65536):
        return stock("unsupported RMS geometry")
    comfy.ops.run_every_op()
    cast = norm.cast_weight(x) if hasattr(norm, "cast_weight") else nullcontext((norm.weight, None))
    with cast as (w, _):
        if w is not None and w.device == x.device and w.dtype == x.dtype and w.shape == (x.size(1),):
            pieces = []
            out = None if cuda_ext else x.new_empty(x.shape)
            for a, b, row in segments:
                if b == a:
                    continue
                s = shift[row].reshape(-1, x.size(1))
                m = scale[row].reshape(-1, x.size(1))
                if cuda_ext:
                    pieces.append(torch.ops.blackwell_accel.fused_h3_rms_modulate(x[a:b], w, s, m, norm.eps))
                elif tk.triton_fused_h3_rms_modulate(x[a:b], w, s, m, norm.eps, out=out[a:b]) is None:
                    break
            else:
                coverage.hit(name, "cuda_ext" if cuda_ext else "triton_fused")
                return out if not cuda_ext else pieces[0] if len(pieces) == 1 else torch.cat(pieces)
    return stock("unsupported norm weight or kernel layout")


def _moss_forward(block, name, coverage):
    import comfy.ops
    import comfy.model_management
    from comfy.ldm.moss_image.model import attention, modulate, residual

    original = block.forward

    def forward(x, mod, pe, transformer_options=None, ref=None, ref_kv=None, kv_out=None, mask=None):
        opts = {} if transformer_options is None else transformer_options
        down = block.proj["ffn_down"]
        if (
            not tk.available(x)
            or not x.numel()
            or torch.is_grad_enabled()
            or comfy.model_management.in_training
            or torch.is_autocast_enabled(x.device.type)
            or not getattr(down, "comfy_force_forward", False)
            or comfy.ops.INPUT_ACT_EAGER.get("situ") is not comfy.ops._situ_eager
        ):
            value = original(x, mod, pe, opts, ref, ref_kv, kv_out, mask)
            coverage.hit(name + ".situ", "fallback", "stock Block.forward")
            return value
        y = modulate(x, block.norm1, mod, 0, ref)
        if block.fused_qkv:
            q, k, v = block.proj["qkv"](y).chunk(3, dim=-1)
        else:
            q, k, v = block.proj["q"](y), block.proj["k"](y), block.proj["v"](y)
        del y
        attended = attention(
            q,
            k,
            v,
            block.q_norm,
            block.k_norm,
            pe,
            block.num_heads,
            block.comfy_attention,
            opts,
            ref_kv,
            kv_out,
            mask,
        )
        del q, k, v
        x = residual(x, block.proj["o"](attended), mod, 2, ref)
        del attended
        y = block.proj["ffn_up_gate"](modulate(x, block.norm2, mod, 3, ref))
        act = tk.triton_fused_situ(y)
        if act is None:
            out = comfy.ops.linear_input_act(down, y, "situ")
            backend = "fallback"
        else:
            del y
            comfy.ops.run_every_op()
            out = down(act)  # call the MODULE, including the installed bypass and forward hooks
            backend = "triton_fused"
        value = residual(x, out, mod, 5, ref)
        coverage.hit(name + ".situ", backend)
        return value

    return forward


def _h3_forward(block, name, coverage):
    from comfy.ldm.minimax.model import _mod_gate

    def forward(x, t_emb, mod_segments, rope_freqs, transformer_options=None, attention=None):
        opts = transformer_options if transformer_options is not None else {}
        attention = block.attn if attention is None else attention
        sa, ma, ga, sf, mf, gf = block.adaln_proj(t_emb)
        h = modulated_norm(x, block.norm1, sa, ma, mod_segments, coverage, name + ".norm1")
        x = _mod_gate(x, ga, attention(h, rope_freqs=rope_freqs, transformer_options=opts), mod_segments)
        h = modulated_norm(x, block.norm2, sf, mf, mod_segments, coverage, name + ".norm2")
        return _mod_gate(x, gf, block.mlp(h), mod_segments)

    return forward


def _restore(obj, key, prior):
    if prior is _absent:
        vars(obj).pop(key, None)
    else:
        setattr(obj, key, prior)


def accelerate(
    model, *, bypass=False, h3_norm=False, moss_situ=None, epilogue_mode="auto", coverage_path=None
):
    """Compose around the actual loaded bypass injection, never infer missing factors.

    The checked node needs its upstream slice patch. A stock v0.46 loader
    which silently omitted split MOSS keys is not a valid QKV control.
    """
    if epilogue_mode not in EPILOGUE_MODES:
        raise ValueError(f"unknown epilogue_mode: {epilogue_mode}")
    moss_situ = bypass if moss_situ is None else moss_situ
    if not (bypass or h3_norm or moss_situ):
        return model
    coverage_path = coverage_path or os.environ.get("BLACKWELL_ACCEL_COVERAGE")
    import comfyui_version
    from comfy import ops as comfy_ops
    from comfy.ldm.minimax.model import DiTBlock
    from comfy.ldm.moss_image.model import Block
    from comfy.patcher_extension import PatcherInjection
    from comfy.weight_adapter.bypass import BypassForwardHook

    if comfyui_version.__version__ != "0.46.0":
        raise ValueError(
            f"Blackwell Accelerate needs ComfyUI 0.46.0, but this is ComfyUI {comfyui_version.__version__}"
        )
    if model.is_injected or model.get_attachment(KEY) is not None:
        raise ValueError(
            "This model is already accelerated or is running now. Use one Blackwell Accelerate node per model"
        )
    child = model.clone()
    child.set_attachments(KEY, Coverage())
    injection_key = "bypass_lora" if (bypass or moss_situ) and "bypass_lora" in child.injections else KEY
    wrapped = tuple(child.injections.get(injection_key, ()))
    if bypass and not wrapped:
        raise ValueError(
            "bypass found no LoRA. Load it with LoraLoaderBypassModelOnly and connect this node after it"
        )
    if set(child.injections) - {injection_key, "bypass_lora"}:
        raise ValueError("conflicting injection owners: accelerate only understood native hooks")
    stacks = {}

    def inject(p):
        with _lock:
            if p.model in _busy:
                raise RuntimeError("physical model already active on another prototype clone")
            _busy[p.model] = p
        stack = ExitStack()
        stack.callback(_busy.pop, p.model)
        coverage = p.get_attachment(KEY)
        try:
            modules = dict(p.model.named_modules())
            # The stock manager can create instance attrs even when ejecting. Put
            # back the exact pre-injection state (including an absent attribute).
            for m in modules.values():
                if wrapped and hasattr(m, "in_features"):
                    if isinstance(getattr(m.forward, "__self__", None), BypassForwardHook):
                        raise RuntimeError("stock bypass still active; eject the other clone first")
                    for attr in ("forward", "comfy_force_forward"):
                        stack.callback(_restore, m, attr, vars(m).get(attr, _absent))
            for inj in wrapped:
                stack.callback(inj.eject, p)
                # Native transfers create ordinary versioned tensors, even if
                # Comfy invoked the entire sampler under inference_mode().
                with torch.inference_mode(False), torch.no_grad():
                    inj.inject(p)
            for name, m in modules.items():
                owner = getattr(m.forward, "__self__", None)
                if bypass and isinstance(owner, BypassForwardHook) and owner.module is m:
                    replacement = _linear_forward(p, name, m, owner, coverage, epilogue_mode)
                elif (
                    moss_situ
                    and type(m) is Block
                    and getattr(m.forward, "__func__", None) is Block.forward
                    and getattr(m.proj["ffn_down"], "comfy_force_forward", False)
                    and not isinstance(m.proj["ffn_down"], comfy_ops.CombinedLinear)
                ):
                    replacement = _moss_forward(m, name, coverage)
                elif (
                    h3_norm
                    and type(m) is DiTBlock
                    and getattr(m.forward, "__func__", None) is DiTBlock.forward
                ):
                    replacement = _h3_forward(m, name, coverage)
                else:
                    continue
                stack.callback(_restore, m, "forward", vars(m).get("forward", _absent))
                m.forward = replacement
            if bypass and wrapped:
                for name, m in modules.items():
                    if isinstance(m, Block) and m.fused_qkv:
                        q = m.proj["qkv"]
                        fn = q.forward
                        hook = getattr(fn, "bypass_hook", getattr(fn, "__self__", None))
                        slices = getattr(hook, "slices", ())
                        if slices:
                            w = q.out_features // 3
                            counts = Counter(off for off, _ in slices)
                            if (
                                set(counts) != {(0, j * w, w) for j in range(3)}
                                or len(set(counts.values())) != 1
                            ):
                                raise ValueError(
                                    f"the LoRA covers only some of Q, K and V at {name}: {counts}"
                                )
                        if any(
                            getattr(v, "comfy_force_forward", False) for v in m.proj.values()
                        ) and not getattr(q, "comfy_force_forward", False):
                            raise ValueError(f"bypass cannot run: no LoRA was applied to the Q/K/V layer at {name}")
            stacks[p] = stack.pop_all()
        finally:
            stack.close()

    def eject(p):
        stack = stacks.pop(p, None)
        if stack is not None:
            stack.close()
            if coverage_path is not None:
                with Path(coverage_path).open("a", encoding="utf-8") as stream:
                    for row in p.get_attachment(KEY).rows():
                        stream.write(json.dumps(row) + "\n")
                p.get_attachment(KEY).counts.clear()

    child.set_injections(injection_key, [PatcherInjection(inject, eject)])
    return child


@contextmanager
def active(patcher):
    """Standalone runner lifecycle. Comfy normally calls these itself."""
    if patcher.is_injected:
        raise RuntimeError("patcher already active")
    try:
        patcher.inject_model()
        yield patcher
    finally:
        patcher.eject_model()


def exact_lora_a(x, down_weight, *, mode="stock", rank=0, world=1, chunk_m=2048, scratch=None):
    """Row-count-invariant LoRA-A projection for multi-rank sequence-parallel inference."""
    if mode == "stock":
        return F.linear(x, down_weight)
    if mode == "aligned_full_m":
        if world <= 1:
            return F.linear(x, down_weight)
        orig_shape = x.shape[:-1]
        k = x.size(-1)
        x2 = x.reshape(-1, k)
        m_local = x2.size(0)
        m_full = m_local * world
        buf_key = (m_full, k, x.device, x.dtype)
        buf = scratch.get(buf_key) if scratch is not None else None
        if buf is None:
            buf = torch.zeros((m_full, k), device=x.device, dtype=x.dtype)
            if scratch is not None:
                scratch.clear()
                scratch[buf_key] = buf
        else:
            buf.zero_()
        start = rank * m_local
        buf[start : start + m_local].copy_(x2)
        return F.linear(buf, down_weight)[start : start + m_local].contiguous().reshape(*orig_shape, down_weight.size(0))
    if mode == "chunk_m":
        orig_shape = x.shape[:-1]
        k = x.size(-1)
        x2 = x.reshape(-1, k)
        m = x2.size(0)
        r = down_weight.size(0)
        if m <= chunk_m:
            return F.linear(x2, down_weight).reshape(*orig_shape, r)
        out = torch.empty((m, r), device=x.device, dtype=x.dtype)
        for lo in range(0, m, chunk_m):
            hi = min(lo + chunk_m, m)
            out[lo:hi] = F.linear(x2[lo:hi], down_weight)
        return out.reshape(*orig_shape, r)
    if mode == "triton_exact":
        out = tk.triton_exact_lora_a(x, down_weight)
        if out is not None:
            return out
        return exact_lora_a(x, down_weight, mode="chunk_m", chunk_m=chunk_m)
    raise ValueError(f"unsupported lora_a mode: {mode}")


def stack_bypass_lora_injections(patcher, new_injections, key="bypass_lora"):
    """Append bypass LoRA injections and wrap with LIFO ejection for ComfyUI <= v0.46.0."""
    from comfy.patcher_extension import PatcherInjection

    prev = list(patcher.get_injections(key) or [])
    combined = tuple(prev + list(new_injections))

    def _inject(p):
        for inj in combined:
            inj.inject(p)

    def _eject(p):
        for inj in reversed(combined):
            inj.eject(p)

    patcher.set_injections(key, [PatcherInjection(_inject, _eject)])
    return patcher
