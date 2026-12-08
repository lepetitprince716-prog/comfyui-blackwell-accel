"""Mixed-precision ViT VAE decoder for MiniMax-H3-Image.

Keeps the residual stream, RMSNorm/LayerNorm, input/output projections, and tile
blending in FP32 while executing the 24-layer transformer GEMMs (to_qkv, to_out,
SwiGLU w1/w2) and scaled dot-product attention in FP16 with FP32 accumulation.
"""

from __future__ import annotations

import contextlib
import copy
from typing import Iterator

import torch
import torch.nn.functional as F


@contextlib.contextmanager
def _fp32_accumulation_guard() -> Iterator[None]:
    """Temporarily disable FP16 matmul accumulation (e.g. ComfyUI --fast fp16_accumulation)."""
    matmul = getattr(torch.backends.cuda, "matmul", None)
    had_attr = matmul is not None and hasattr(matmul, "allow_fp16_accumulation")
    prev = bool(getattr(matmul, "allow_fp16_accumulation", False)) if had_attr else False
    if had_attr and prev:
        matmul.allow_fp16_accumulation = False
    try:
        yield
    finally:
        if had_attr and prev:
            matmul.allow_fp16_accumulation = prev


def _cast_opt(t: torch.Tensor | None, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
    if t is None:
        return None
    return t.detach().to(device=device, dtype=dtype).contiguous()


def prepare_h3_mixed_vae_module(vae_mod, device=None):
    """Pre-caches contiguous FP16 GEMM weights and FP32 norm/residual weights on MiniMax-H3-Image decoder blocks."""
    dec = getattr(vae_mod, "decoder", None)
    blocks = getattr(dec, "transformer_blocks", None)
    if blocks is None:
        raise TypeError("Expected a MiniMax-H3-Image VAE module with decoder.transformer_blocks")
    for blk in blocks:
        tgt = torch.device(device) if device is not None else blk.attn.to_qkv.weight.device
        blk._blackwell_v2_fp16 = {
            "device": tgt,
            "qkv_w": _cast_opt(blk.attn.to_qkv.weight, device=tgt, dtype=torch.float16),
            "qkv_b": _cast_opt(blk.attn.to_qkv.bias, device=tgt, dtype=torch.float16),
            "qks": _cast_opt(getattr(blk.attn, "qk_norm_scale", None), device=tgt, dtype=torch.float16),
            "out_w": _cast_opt(blk.attn.to_out.weight, device=tgt, dtype=torch.float16),
            "out_b": _cast_opt(blk.attn.to_out.bias, device=tgt, dtype=torch.float16),
            "w1_w": _cast_opt(blk.ff.w1.weight, device=tgt, dtype=torch.float16),
            "w1_b": _cast_opt(blk.ff.w1.bias, device=tgt, dtype=torch.float16),
            "w2_w": _cast_opt(blk.ff.w2.weight, device=tgt, dtype=torch.float16),
            "w2_b": _cast_opt(blk.ff.w2.bias, device=tgt, dtype=torch.float16),
            "norm1_w": _cast_opt(getattr(blk.norm1, "weight", None), device=tgt, dtype=torch.float32),
            "scale1": _cast_opt(blk.scale1, device=tgt, dtype=torch.float32),
            "norm2_w": _cast_opt(getattr(blk.norm2, "weight", None), device=tgt, dtype=torch.float32),
            "scale2": _cast_opt(blk.scale2, device=tgt, dtype=torch.float32),
            "norm_q_w": _cast_opt(getattr(blk.attn.norm_q, "weight", None), device=tgt, dtype=torch.float32),
            "norm_k_w": _cast_opt(getattr(blk.attn.norm_k, "weight", None), device=tgt, dtype=torch.float32),
        }
    vae_mod._blackwell_v2_rope_cache = {}
    return vae_mod


def clear_h3_mixed_vae_cache(vae_mod) -> None:
    """Release cached FP16/FP32 block weights and RoPE tables so ComfyUI offload frees all VRAM."""
    dec = getattr(vae_mod, "decoder", None)
    blocks = getattr(dec, "transformer_blocks", None) or ()
    for blk in blocks:
        if hasattr(blk, "_blackwell_v2_fp16"):
            delattr(blk, "_blackwell_v2_fp16")
    if hasattr(vae_mod, "_blackwell_v2_rope_cache"):
        vae_mod._blackwell_v2_rope_cache.clear()
        delattr(vae_mod, "_blackwell_v2_rope_cache")


def _ensure_prepared_for_device(vae_mod, device: torch.device) -> None:
    blocks = vae_mod.decoder.transformer_blocks
    w16 = getattr(blocks[0], "_blackwell_v2_fp16", None)
    if w16 is None or w16.get("device") != device:
        prepare_h3_mixed_vae_module(vae_mod, device=device)


def _apply_split_half_rope(x: torch.Tensor, rope: torch.Tensor, rot_dim: int) -> torch.Tensor:
    """Apply split-half 2x2 rotary table [B, S, 1, pairs, 2, 2] to x[..., :rot_dim]."""
    half = rot_dim // 2
    if half <= 0:
        return x
    x_rot = x[..., :rot_dim].float()
    x1, x2 = x_rot[..., :half], x_rot[..., half:]
    r = rope.float()
    cos = r[..., 0, 0]
    sin = r[..., 1, 0]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    rotated = torch.cat((y1, y2), dim=-1).to(x.dtype)
    if rot_dim < x.shape[-1]:
        return torch.cat((rotated, x[..., rot_dim:]), dim=-1)
    return rotated


def _apply_rms_rope(q: torch.Tensor, k: torch.Tensor, rope_f16: torch.Tensor, blk, w16: dict, rot_dim: int):
    try:
        import comfy_kitchen as ck

        if w16["qks"] is not None and q.is_cuda:
            return ck.rms_rope_split_half_(
                q, k, rope_f16, w16["qks"], epsilon=blk.attn.norm_q.eps, rot_dim=rot_dim
            )
    except ImportError:
        pass
    # Pure PyTorch fallback for CPU / non-comfy_kitchen environments.
    q_n = F.rms_norm(q.float(), (q.shape[-1],), w16.get("norm_q_w"), blk.attn.norm_q.eps).to(q.dtype)
    k_n = F.rms_norm(k.float(), (k.shape[-1],), w16.get("norm_k_w"), blk.attn.norm_k.eps).to(k.dtype)
    if rope_f16 is not None and rot_dim > 0:
        if hasattr(blk.attn, "apply_rope"):
            return blk.attn.apply_rope(q_n, rope_f16), blk.attn.apply_rope(k_n, rope_f16)
        return _apply_split_half_rope(q_n, rope_f16, rot_dim), _apply_split_half_rope(k_n, rope_f16, rot_dim)
    return q_n, k_n


def decode_block_mixed_fp32_residual(blk, h: torch.Tensor, rope_f16: torch.Tensor, rot_dim: int) -> torch.Tensor:
    """Single transformer block step: FP32 residual + RMSNorm, FP16 GEMMs + SDPA."""
    if getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False):
        raise RuntimeError(
            "torch.backends.cuda.matmul.allow_fp16_accumulation must be False for mixed-precision H3 VAE decoding"
        )
    w16 = getattr(blk, "_blackwell_v2_fp16", None)
    if w16 is None:
        raise RuntimeError("Call prepare_h3_mixed_vae_module() before decoding")
    B, S, _ = h.shape
    h_n1 = F.rms_norm(h, (h.shape[-1],), w16["norm1_w"], blk.norm1.eps)
    qkv16 = F.linear(h_n1.to(torch.float16), w16["qkv_w"], w16["qkv_b"])
    qkv16 = qkv16.view(B, S, -1, 3 * blk.attn.dim_head)
    q, k, v = torch.chunk(qkv16, 3, dim=-1)
    q, k = _apply_rms_rope(q.contiguous(), k.contiguous(), rope_f16, blk, w16, rot_dim)
    a_out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    a_out = torch.nan_to_num(a_out.transpose(1, 2).reshape(B, S, -1))
    attn_proj = F.linear(a_out, w16["out_w"], w16["out_b"]).float()
    h = torch.addcmul(h, w16["scale1"], attn_proj)

    h_n2 = F.rms_norm(h, (h.shape[-1],), w16["norm2_w"], blk.norm2.eps)
    ff1 = F.linear(h_n2.to(torch.float16), w16["w1_w"], w16["w1_b"])
    fa, fb = ff1.chunk(2, dim=-1)
    ff_out = F.linear(F.silu(fa) * fb, w16["w2_w"], w16["w2_b"]).float()
    return torch.addcmul(h, w16["scale2"], ff_out)


def _fp32_conv2d(mod, x: torch.Tensor) -> torch.Tensor:
    w = mod.weight.detach().to(device=x.device, dtype=torch.float32)
    b = mod.bias.detach().to(device=x.device, dtype=torch.float32) if mod.bias is not None else None
    return F.conv2d(x, w, b, stride=mod.stride, padding=mod.padding, dilation=mod.dilation, groups=mod.groups)


def _fp32_linear(mod, x: torch.Tensor) -> torch.Tensor:
    w = mod.weight.detach().to(device=x.device, dtype=torch.float32)
    b = mod.bias.detach().to(device=x.device, dtype=torch.float32) if mod.bias is not None else None
    return F.linear(x, w, b)


def _fp32_layer_norm(mod, x: torch.Tensor) -> torch.Tensor:
    w = mod.weight.detach().to(device=x.device, dtype=torch.float32) if getattr(mod, "weight", None) is not None else None
    b = mod.bias.detach().to(device=x.device, dtype=torch.float32) if getattr(mod, "bias", None) is not None else None
    return F.layer_norm(x, mod.normalized_shape, w, b, mod.eps)


def decode_h3_vae_mixed(
    vae_mod,
    z_norm: torch.Tensor,
    *,
    batch_tiles: int = 4,
    rank: int = 0,
    world: int = 1,
    strict_fp16_acc: bool = False,
):
    """Exact-geometry tile decoder for MiniMax-H3-Image VAE (supports world=1 and world=2)."""
    if z_norm.shape[0] > 1:
        outs = [
            decode_h3_vae_mixed(
                vae_mod,
                z_norm[b : b + 1],
                batch_tiles=batch_tiles,
                rank=rank,
                world=world,
                strict_fp16_acc=strict_fp16_acc,
            )
            for b in range(z_norm.shape[0])
        ]
        return None if (world == 2 and rank == 1) else torch.cat(outs, dim=0)
    if strict_fp16_acc and getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False):
        raise RuntimeError(
            "torch.backends.cuda.matmul.allow_fp16_accumulation must be False for mixed-precision H3 VAE decoding"
        )
    from comfy.ldm.minimax.vae import unpatchify

    dec = vae_mod.decoder
    dev = z_norm.device
    _ensure_prepared_for_device(vae_mod, dev)
    rope_cache = getattr(vae_mod, "_blackwell_v2_rope_cache", None)
    if rope_cache is None:
        rope_cache = {}
        vae_mod._blackwell_v2_rope_cache = rope_cache

    with _fp32_accumulation_guard(), torch.no_grad():
        z = z_norm.to(dtype=torch.float32)
        latents_mean = vae_mod.latents_mean.view(1, -1, 1, 1, 1).to(z)
        latents_std = vae_mod.latents_std.view(1, -1, 1, 1, 1).to(z)
        z = z * latents_std + latents_mean

        ratio = vae_mod.vae_ratio
        height, width = z.shape[-2] * ratio, z.shape[-1] * ratio
        y_idx, y_len, y_overlap = vae_mod.split_tiles(height)
        x_idx, x_len, x_overlap = vae_mod.split_tiles(width)
        ny, nx = len(y_idx), len(x_idx)
        total_tiles = ny * nx

        all_slices = []
        for i_pos, i_len in zip(y_idx, y_len):
            zi, zl = i_pos // ratio, i_len // ratio
            for j_pos, j_len in zip(x_idx, x_len):
                zj, zlj = j_pos // ratio, j_len // ratio
                all_slices.append(z[..., zi : zi + zl, zj : zj + zlj])

        if world <= 1:
            my_start, my_end = 0, total_tiles
        else:
            split_idx = (total_tiles + 1) // 2
            my_start, my_end = (0, split_idx) if rank == 0 else (split_idx, total_tiles)

        buckets: dict[tuple[int, int], list[int]] = {}
        for idx in range(my_start, my_end):
            sh = (all_slices[idx].shape[-2], all_slices[idx].shape[-1])
            buckets.setdefault(sh, []).append(idx)

        reg_tokens_f32 = dec.register_tokens.detach().to(device=dev, dtype=torch.float32)

        decoded_map: dict[int, torch.Tensor] = {}
        for _, idxs in buckets.items():
            for k in range(0, len(idxs), batch_tiles):
                sub = idxs[k : k + batch_tiles]
                z_b = torch.cat([all_slices[ii] for ii in sub], dim=0)
                x = _fp32_conv2d(vae_mod.post_quant_conv, z_b.squeeze(2)).unsqueeze(2)
                B, _, lT, lH, lW = x.shape
                h = _fp32_linear(dec.x_embedder, x.flatten(2).transpose(1, 2))
                num_patches = h.shape[1]
                num_suffix = 1 + dec.num_register_tokens
                h = torch.cat([h, reg_tokens_f32.expand(B, -1, -1), torch.zeros_like(h[:, 0:1, :])], dim=1)
                rkey = (B, lT, lH, lW, dev)
                rope_f16 = rope_cache.get(rkey)
                if rope_f16 is None:
                    img_ids = dec._token_ids(lT, lH, lW, dev, torch.float32).expand(B, -1, -1)
                    suffix_ids = torch.zeros((B, num_suffix, dec.pos_embed.n_dim), device=dev, dtype=torch.float32)
                    rope_f16 = dec.pos_embed(torch.cat([img_ids, suffix_ids], dim=1)).to(torch.float16)
                    rope_cache[rkey] = rope_f16
                rot_dim = rope_f16.shape[-3] * 2

                for blk in dec.transformer_blocks:
                    h = decode_block_mixed_fp32_residual(blk, h, rope_f16, rot_dim)

                out = _fp32_linear(dec.proj_out, _fp32_layer_norm(dec.norm_out, h))
                out_b = unpatchify(
                    out[:, :num_patches, :], B, lT, lH, lW, dec.out_channels, dec.patch_size_t, dec.patch_size
                )[:, :, 0:1]
                for loc_j, ii in enumerate(sub):
                    decoded_map[ii] = out_b[loc_j : loc_j + 1]

        if world == 2:
            import torch.distributed as dist

            split_idx = (total_tiles + 1) // 2
            if rank == 1:
                for ii in range(split_idx, total_tiles):
                    dist.send(decoded_map[ii].contiguous(), dst=0)
                return None
            for ii in range(split_idx, total_tiles):
                sh_z = all_slices[ii].shape
                buf = torch.empty((1, 3, 1, sh_z[-2] * ratio, sh_z[-1] * ratio), device=dev, dtype=torch.float32)
                dist.recv(buf, src=1)
                decoded_map[ii] = buf

        full_tiles_list = [decoded_map[ii] for ii in range(total_tiles)]
        canvas = None
        strip = None
        out_y = 0
        idx_t = 0
        for i in range(ny):
            new_strip = None
            left_tail = None
            out_x = 0
            for j in range(nx):
                tile = full_tiles_list[idx_t]
                idx_t += 1
                if i > 0:
                    tile = vae_mod.blend(strip[..., :, x_idx[j] : x_idx[j] + x_len[j]], tile, y_overlap[i - 1], dim=-2)
                if j > 0:
                    tile = vae_mod.blend(left_tail, tile, x_overlap[j - 1], dim=-1)
                left_tail = tile[..., :, -x_overlap[j] :].clone() if j < nx - 1 else None
                if j < nx - 1:
                    tile = tile[..., :, : -x_overlap[j]]
                if canvas is None:
                    canvas = torch.empty(*tile.shape[:-2], height, width, dtype=tile.dtype, device=tile.device)
                if i < ny - 1:
                    if new_strip is None:
                        new_strip = torch.empty(
                            *tile.shape[:-2], y_overlap[i], width, dtype=tile.dtype, device=tile.device
                        )
                    new_strip[..., :, out_x : out_x + tile.shape[-1]] = tile[..., -y_overlap[i] :, :]
                    tile = tile[..., : -y_overlap[i], :]
                canvas[..., out_y : out_y + tile.shape[-2], out_x : out_x + tile.shape[-1]].copy_(tile)
                tile_height = tile.shape[-2]
                out_x += tile.shape[-1]
            strip = new_strip
            out_y += tile_height

        return vae_mod._finalize_pixels(canvas)


def _is_h3_image_vae_module(mod) -> bool:
    dec = getattr(mod, "decoder", None)
    pqc = getattr(mod, "post_quant_conv", None)
    pqc_w = getattr(pqc, "weight", None)
    return (
        dec is not None
        and hasattr(dec, "transformer_blocks")
        and pqc_w is not None
        and pqc_w.ndim == 4
        and getattr(mod, "still_frame", None) == 0
    )


def wrap_comfy_vae(vae, *, enabled: bool = True, batch_tiles: int = 4):
    """Return a shallow clone of a ComfyUI MiniMax-H3-Image VAE configured for mixed-precision decoding."""
    if not enabled:
        return vae
    mod = getattr(vae, "first_stage_model", None)
    if mod is None or not _is_h3_image_vae_module(mod):
        return vae
    cloned = copy.copy(vae)
    orig_decode = vae.decode

    def _decode(samples_in, *args, **kwargs):
        z_in = samples_in.unsqueeze(2) if samples_in.ndim == 4 else samples_in
        if z_in.ndim != 5 or z_in.shape[2] != 1:
            return orig_decode(samples_in, *args, **kwargs)
        target_device = getattr(vae, "device", z_in.device)
        if isinstance(target_device, str):
            target_device = torch.device(target_device)
        if target_device.type != "cuda":
            return orig_decode(samples_in, *args, **kwargs)

        patcher = getattr(vae, "patcher", None)
        if patcher is not None:
            try:
                import comfy.model_management as mm

                mem_fn = getattr(vae, "memory_used_decode", None)
                mem_req = mem_fn(z_in.shape, getattr(vae, "vae_dtype", torch.float16)) if callable(mem_fn) else 0
                mm.load_models_gpu(
                    [patcher],
                    memory_required=mem_req,
                    force_full_load=getattr(vae, "disable_offload", False),
                )
            except ImportError:
                pass

        output_device = getattr(vae, "output_device", torch.device("cpu"))
        outs = []
        try:
            for b in range(z_in.shape[0]):
                z_b = z_in[b : b + 1].to(device=target_device, dtype=torch.float32)
                pix = decode_h3_vae_mixed(mod, z_b, batch_tiles=batch_tiles)
                outs.append(pix.to(device=output_device).movedim(1, -1))
        finally:
            clear_h3_mixed_vae_cache(mod)
        return torch.cat(outs, dim=0)

    cloned.decode = _decode
    return cloned
