"""Mixed-precision ViT VAE decoder for MiniMax-H3-Image (FP32 residual stream + FP16 GEMMs).

Keeps latents scaling, post_quant_conv, x_embedder, register tokens, rotary position
embeddings, norm_out, proj_out, tile overlap blending, and all 24 transformer block
residual streams + RMSNorms + residual scales in FP32 while executing the four heavy
per-block matrix multiplications (to_qkv, to_out, w1, w2) and SDPA in FP16 with
FP32 accumulation (`allow_fp16_accumulation=False`).
"""

from __future__ import annotations

import copy
import torch
import torch.nn.functional as F


def prepare_h3_mixed_vae_module(vae_mod, device=None):
    """Pre-caches contiguous FP16 weight views on MiniMax-H3-Image decoder transformer blocks."""
    dec = getattr(vae_mod, "decoder", None)
    blocks = getattr(dec, "transformer_blocks", None)
    if blocks is None:
        raise TypeError("Expected a MiniMax-H3-Image VAE module with decoder.transformer_blocks")
    for blk in blocks:
        tgt = device if device is not None else blk.attn.to_qkv.weight.device
        blk._blackwell_v2_fp16 = {
            "qkv_w": blk.attn.to_qkv.weight.detach().to(device=tgt, dtype=torch.float16).contiguous(),
            "qkv_b": blk.attn.to_qkv.bias.detach().to(device=tgt, dtype=torch.float16).contiguous()
            if blk.attn.to_qkv.bias is not None
            else None,
            "qks": blk.attn.qk_norm_scale.detach().to(device=tgt, dtype=torch.float16).contiguous()
            if hasattr(blk.attn, "qk_norm_scale") and blk.attn.qk_norm_scale is not None
            else None,
            "out_w": blk.attn.to_out.weight.detach().to(device=tgt, dtype=torch.float16).contiguous(),
            "out_b": blk.attn.to_out.bias.detach().to(device=tgt, dtype=torch.float16).contiguous()
            if blk.attn.to_out.bias is not None
            else None,
            "w1_w": blk.ff.w1.weight.detach().to(device=tgt, dtype=torch.float16).contiguous(),
            "w1_b": blk.ff.w1.bias.detach().to(device=tgt, dtype=torch.float16).contiguous()
            if blk.ff.w1.bias is not None
            else None,
            "w2_w": blk.ff.w2.weight.detach().to(device=tgt, dtype=torch.float16).contiguous(),
            "w2_b": blk.ff.w2.bias.detach().to(device=tgt, dtype=torch.float16).contiguous()
            if blk.ff.w2.bias is not None
            else None,
        }
    vae_mod._blackwell_v2_rope_cache = {}
    return vae_mod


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
    q_n = F.rms_norm(q.float(), (q.shape[-1],), blk.attn.norm_q.weight.float(), blk.attn.norm_q.eps).to(q.dtype)
    k_n = F.rms_norm(k.float(), (k.shape[-1],), blk.attn.norm_k.weight.float(), blk.attn.norm_k.eps).to(k.dtype)
    if hasattr(blk.attn, "apply_rope"):
        return blk.attn.apply_rope(q_n, rope_f16), blk.attn.apply_rope(k_n, rope_f16)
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
    h_n1 = F.rms_norm(h, (h.shape[-1],), blk.norm1.weight, blk.norm1.eps)
    qkv16 = F.linear(h_n1.to(torch.float16), w16["qkv_w"], w16["qkv_b"])
    qkv16 = qkv16.view(B, S, -1, 3 * blk.attn.dim_head)
    q, k, v = torch.chunk(qkv16, 3, dim=-1)
    q, k = _apply_rms_rope(q.contiguous(), k.contiguous(), rope_f16, blk, w16, rot_dim)
    a_out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    a_out = torch.nan_to_num(a_out.transpose(1, 2).reshape(B, S, -1))
    attn_proj = F.linear(a_out, w16["out_w"], w16["out_b"]).float()
    h = torch.addcmul(h, blk.scale1, attn_proj)

    h_n2 = F.rms_norm(h, (h.shape[-1],), blk.norm2.weight, blk.norm2.eps)
    ff1 = F.linear(h_n2.to(torch.float16), w16["w1_w"], w16["w1_b"])
    fa, fb = ff1.chunk(2, dim=-1)
    ff_out = F.linear(F.silu(fa) * fb, w16["w2_w"], w16["w2_b"]).float()
    return torch.addcmul(h, blk.scale2, ff_out)


def decode_h3_vae_mixed(vae_mod, z_norm: torch.Tensor, *, batch_tiles: int = 4, rank: int = 0, world: int = 1):
    """Exact-geometry tile decoder for MiniMax-H3-Image VAE (supports world=1 and world=2)."""
    if getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False):
        raise RuntimeError(
            "torch.backends.cuda.matmul.allow_fp16_accumulation must be False for mixed-precision H3 VAE decoding"
        )
    from comfy.ldm.minimax.vae import unpatchify

    dec = vae_mod.decoder
    if not hasattr(dec.transformer_blocks[0], "_blackwell_v2_fp16"):
        prepare_h3_mixed_vae_module(vae_mod, device=z_norm.device)
    rope_cache = getattr(vae_mod, "_blackwell_v2_rope_cache", None)
    if rope_cache is None:
        rope_cache = {}
        vae_mod._blackwell_v2_rope_cache = rope_cache

    with torch.no_grad():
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

        decoded_map: dict[int, torch.Tensor] = {}
        for _, idxs in buckets.items():
            for k in range(0, len(idxs), batch_tiles):
                sub = idxs[k : k + batch_tiles]
                z_b = torch.cat([all_slices[ii] for ii in sub], dim=0)
                x = vae_mod.post_quant_conv(z_b.squeeze(2)).unsqueeze(2)
                B, _, lT, lH, lW = x.shape
                h = dec.x_embedder(x.flatten(2).transpose(1, 2))
                num_patches = h.shape[1]
                num_suffix = 1 + dec.num_register_tokens
                h = torch.cat([h, dec.register_tokens.expand(B, -1, -1), torch.zeros_like(h[:, 0:1, :])], dim=1)
                rkey = (B, lT, lH, lW, x.device)
                rope_f16 = rope_cache.get(rkey)
                if rope_f16 is None:
                    img_ids = dec._token_ids(lT, lH, lW, x.device, torch.float32).expand(B, -1, -1)
                    suffix_ids = torch.zeros((B, num_suffix, dec.pos_embed.n_dim), device=x.device, dtype=torch.float32)
                    rope_f16 = dec.pos_embed(torch.cat([img_ids, suffix_ids], dim=1)).to(torch.float16)
                    rope_cache[rkey] = rope_f16
                rot_dim = rope_f16.shape[-3] * 2

                for blk in dec.transformer_blocks:
                    h = decode_block_mixed_fp32_residual(blk, h, rope_f16, rot_dim)

                out = dec.proj_out(dec.norm_out(h))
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
                buf = torch.empty((1, 3, 1, sh_z[-2] * ratio, sh_z[-1] * ratio), device=z.device, dtype=torch.float32)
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


def wrap_comfy_vae(vae, *, enabled: bool = True, batch_tiles: int = 4):
    """Return a shallow clone of a ComfyUI VAE configured for mixed-precision H3 decoding."""
    if not enabled:
        return vae
    mod = getattr(vae, "first_stage_model", None)
    if mod is None or not hasattr(getattr(mod, "decoder", None), "transformer_blocks"):
        return vae
    cloned = copy.copy(vae)
    orig_decode = vae.decode

    def _decode(samples_in, *args, **kwargs):
        if samples_in.ndim == 4:
            samples_in = samples_in.unsqueeze(2)
        if not samples_in.is_cuda or samples_in.ndim != 5:
            return orig_decode(samples_in, *args, **kwargs)
        pix = decode_h3_vae_mixed(mod, samples_in, batch_tiles=batch_tiles)
        return pix[:, :, 0].movedim(1, -1).clamp(0.0, 1.0)

    cloned.decode = _decode
    return cloned
