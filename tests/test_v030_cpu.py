import importlib.util
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

PKG_ROOT = Path(__file__).resolve().parents[1]


def _load_pkg():
    spec = importlib.util.spec_from_file_location(
        "blackwell_accel_pkg",
        PKG_ROOT / "__init__.py",
        submodule_search_locations=[str(PKG_ROOT)],
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["blackwell_accel_pkg"] = mod
    spec.loader.exec_module(mod)
    return mod


pkg = _load_pkg()
from blackwell_accel_pkg import h3_vae, ops, triton_kernels as tk  # noqa: E402


class _TinyNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps


class _TinyAttn(nn.Module):
    def __init__(self, d=32, heads=2):
        super().__init__()
        self.dim_head = d // heads
        self.to_qkv = nn.Linear(d, 3 * d)
        self.to_out = nn.Linear(d, d)
        self.norm_q = _TinyNorm(self.dim_head)
        self.norm_k = _TinyNorm(self.dim_head)
        self.qk_norm_scale = None


class _TinyFF(nn.Module):
    def __init__(self, d=32, hidden=64):
        super().__init__()
        self.w1 = nn.Linear(d, 2 * hidden)
        self.w2 = nn.Linear(hidden, d)


class _TinyH3Block(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.norm1 = _TinyNorm(d)
        self.norm2 = _TinyNorm(d)
        self.attn = _TinyAttn(d)
        self.ff = _TinyFF(d)
        self.scale1 = nn.Parameter(torch.full((d,), 0.25))
        self.scale2 = nn.Parameter(torch.full((d,), 0.25))


def _make_rope_table(B: int, S: int, pairs: int) -> torch.Tensor:
    angles = torch.linspace(0.0, 1.5, B * S * pairs, dtype=torch.float32).reshape(B, S, pairs)
    c, s = torch.cos(angles), torch.sin(angles)
    return torch.stack([c, -s, s, c], dim=-1).reshape(B, S, 1, pairs, 2, 2).to(torch.float16)


def _fp32_block_ref(blk, h, rope=None, rot_dim: int = 0):
    B, S, _ = h.shape
    h_n1 = F.rms_norm(h, (h.shape[-1],), blk.norm1.weight, blk.norm1.eps)
    qkv = blk.attn.to_qkv(h_n1).view(B, S, -1, 3 * blk.attn.dim_head)
    q, k, v = torch.chunk(qkv, 3, dim=-1)
    w_q = blk.attn.norm_q.weight.float() if blk.attn.norm_q.weight is not None else None
    w_k = blk.attn.norm_k.weight.float() if blk.attn.norm_k.weight is not None else None
    q = F.rms_norm(q, (q.shape[-1],), w_q, blk.attn.norm_q.eps)
    k = F.rms_norm(k, (k.shape[-1],), w_k, blk.attn.norm_k.eps)
    if rope is not None and rot_dim > 0:
        q = h3_vae._apply_split_half_rope(q, rope, rot_dim)
        k = h3_vae._apply_split_half_rope(k, rope, rot_dim)
    a_out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    a_out = a_out.transpose(1, 2).reshape(B, S, -1)
    h = torch.addcmul(h, blk.scale1, blk.attn.to_out(a_out))

    h_n2 = F.rms_norm(h, (h.shape[-1],), blk.norm2.weight, blk.norm2.eps)
    fa, fb = blk.ff.w1(h_n2).chunk(2, dim=-1)
    return torch.addcmul(h, blk.scale2, blk.ff.w2(F.silu(fa) * fb))


def test_node_exports_and_identity_passthrough():
    assert pkg.__version__ == "0.3.0"
    assert "BlackwellPhaseOne" in pkg.NODE_CLASS_MAPPINGS
    assert "BlackwellH3MixedVAE" in pkg.NODE_CLASS_MAPPINGS
    sentinel_vae = SimpleNamespace(decode=lambda x: x)
    (out_vae,) = pkg.BlackwellH3MixedVAE().apply(sentinel_vae, enabled=False)
    assert out_vae is sentinel_vae


def test_h3_mixed_vae_block_preserves_fp32_residual_parity():
    torch.manual_seed(123)
    blk = _TinyH3Block(d=32).eval()
    fake_mod = SimpleNamespace(decoder=SimpleNamespace(transformer_blocks=[blk]))
    h3_vae.prepare_h3_mixed_vae_module(fake_mod)
    assert blk._blackwell_v2_fp16["qkv_w"].dtype == torch.float16
    assert blk.norm1.weight.dtype == torch.float32

    h = torch.randn((2, 16, 32), dtype=torch.float32)
    rope = _make_rope_table(2, 16, 8)
    with torch.no_grad():
        ref = _fp32_block_ref(blk, h, rope=rope, rot_dim=16)
        got = h3_vae.decode_block_mixed_fp32_residual(blk, h, rope, rot_dim=16)

    assert got.dtype == torch.float32
    torch.testing.assert_close(got, ref, rtol=1e-2, atol=2e-3)


def test_h3_mixed_vae_refuses_fp16_accumulation(monkeypatch):
    blk = _TinyH3Block(d=32).eval()
    fake_mod = SimpleNamespace(decoder=SimpleNamespace(transformer_blocks=[blk]))
    h3_vae.prepare_h3_mixed_vae_module(fake_mod)
    h = torch.randn((1, 8, 32), dtype=torch.float32)
    rope = _make_rope_table(1, 8, 8)
    fake_matmul = SimpleNamespace(allow_fp16_accumulation=True)
    monkeypatch.setattr(torch.backends.cuda, "matmul", fake_matmul)
    with pytest.raises(RuntimeError, match="allow_fp16_accumulation"):
        h3_vae.decode_block_mixed_fp32_residual(blk, h, rope, rot_dim=16)
    with h3_vae._fp32_accumulation_guard():
        assert fake_matmul.allow_fp16_accumulation is False
        out = h3_vae.decode_block_mixed_fp32_residual(blk, h, rope, rot_dim=16)
        assert out.dtype == torch.float32
    assert fake_matmul.allow_fp16_accumulation is True


def test_h3_mixed_vae_handles_fp16_weights_and_non_affine_qk_norm():
    torch.manual_seed(456)
    blk = _TinyH3Block(d=32).eval()
    blk.attn.norm_q = nn.RMSNorm(blk.attn.dim_head, eps=1e-5, elementwise_affine=False)
    blk.attn.norm_k = nn.RMSNorm(blk.attn.dim_head, eps=1e-5, elementwise_affine=False)
    h = torch.randn((2, 16, 32), dtype=torch.float32)
    rope = _make_rope_table(2, 16, 8)
    with torch.no_grad():
        ref = _fp32_block_ref(blk, h, rope=rope, rot_dim=16)
    # Simulate ComfyUI loading minimax_h3_image_vae_fp16.safetensors in float16.
    blk.half()
    fake_mod = SimpleNamespace(decoder=SimpleNamespace(transformer_blocks=[blk]))
    h3_vae.prepare_h3_mixed_vae_module(fake_mod)
    with torch.no_grad():
        got = h3_vae.decode_block_mixed_fp32_residual(blk, h, rope, rot_dim=16)
    assert got.dtype == torch.float32
    torch.testing.assert_close(got, ref, rtol=1e-2, atol=3e-3)


def test_is_h3_image_vae_module_distinguishes_2d_image_from_3d_video():
    img_mod = SimpleNamespace(
        decoder=SimpleNamespace(transformer_blocks=[]),
        post_quant_conv=nn.Conv2d(24, 24, 1),
        still_frame=0,
    )
    vid_mod = SimpleNamespace(
        decoder=SimpleNamespace(transformer_blocks=[]),
        post_quant_conv=nn.Conv3d(24, 24, 1),
        still_frame=None,
    )
    assert h3_vae._is_h3_image_vae_module(img_mod) is True
    assert h3_vae._is_h3_image_vae_module(vid_mod) is False


def test_exact_lora_a_aligned_full_m_invariance():
    torch.manual_seed(5)
    x = torch.randn((10850, 128), dtype=torch.bfloat16)
    down = torch.randn((16, 128), dtype=torch.bfloat16) * 0.1
    ref = tk.reference_lora_a(x, down)
    s0, s1 = {}, {}
    r0 = ops.exact_lora_a(x[:5425], down, mode="aligned_full_m", rank=0, world=2, scratch=s0)
    r1 = ops.exact_lora_a(x[5425:], down, mode="aligned_full_m", rank=1, world=2, scratch=s1)
    got = torch.cat([r0, r1], dim=0)
    assert torch.equal(got.view(torch.uint8), ref.view(torch.uint8))


def test_triton_exact_lora_a_declines_cpu_gracefully():
    x = torch.randn((16, 32), dtype=torch.float32)
    down = torch.randn((8, 32), dtype=torch.float32)
    assert tk.triton_exact_lora_a(x, down) is None


def test_fallback_rms_rope_rotates_split_half():
    blk = SimpleNamespace(attn=SimpleNamespace(norm_q=nn.RMSNorm(8, eps=1e-5, elementwise_affine=False), norm_k=nn.RMSNorm(8, eps=1e-5, elementwise_affine=False)))
    w16 = {"qks": None, "norm_q_w": None, "norm_k_w": None}
    q = torch.tensor([[[[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]]]], dtype=torch.float16)
    k = torch.tensor([[[[2.0, 1.0, 4.0, 3.0, 6.0, 5.0, 8.0, 7.0]]]], dtype=torch.float16)
    # 90-degree rotation (cos=0, sin=1): [[0, -1], [1, 0]] @ [x1, x2] = [-x2, x1] on rot_dim=4 (pairs=2)
    angles = torch.full((1, 1, 2), torch.pi / 2.0, dtype=torch.float32)
    c, s = torch.cos(angles), torch.sin(angles)
    rope = torch.stack([c, -s, s, c], dim=-1).reshape(1, 1, 1, 2, 2, 2).to(torch.float16)

    q_out, k_out = h3_vae._apply_rms_rope(q, k, rope, blk, w16, rot_dim=4)
    q_norm = torch.nn.functional.rms_norm(q.float(), (8,), None, 1e-5).to(torch.float16)
    expected_q = torch.cat([-q_norm[..., 2:4], q_norm[..., 0:2], q_norm[..., 4:]], dim=-1)
    assert torch.allclose(q_out, expected_q, atol=1e-2)
    assert not torch.allclose(q_out[..., :4], q_norm[..., :4], atol=1e-2)
    assert torch.allclose(k_out[..., 4:], torch.nn.functional.rms_norm(k.float(), (8,), None, 1e-5).to(torch.float16)[..., 4:], atol=1e-2)


def test_clear_h3_mixed_vae_cache_and_wrap_release(monkeypatch):
    blk = SimpleNamespace(
        norm1=nn.RMSNorm(8, eps=1e-5),
        norm2=nn.RMSNorm(8, eps=1e-5),
        scale1=torch.ones(8),
        scale2=torch.ones(8),
        attn=SimpleNamespace(
            dim_head=4,
            to_qkv=nn.Linear(8, 24),
            to_out=nn.Linear(8, 8),
            norm_q=nn.RMSNorm(4, eps=1e-5, elementwise_affine=False),
            norm_k=nn.RMSNorm(4, eps=1e-5, elementwise_affine=False),
            qk_norm_scale=torch.ones(4),
        ),
        ff=SimpleNamespace(w1=nn.Linear(8, 32), w2=nn.Linear(16, 8)),
    )
    mod = SimpleNamespace(
        decoder=SimpleNamespace(transformer_blocks=[blk]),
        post_quant_conv=nn.Conv2d(4, 4, 1),
        still_frame=0,
    )
    h3_vae.prepare_h3_mixed_vae_module(mod)
    assert hasattr(blk, "_blackwell_v2_fp16") and hasattr(mod, "_blackwell_v2_rope_cache")
    h3_vae.clear_h3_mixed_vae_cache(mod)
    assert not hasattr(blk, "_blackwell_v2_fp16") and not hasattr(mod, "_blackwell_v2_rope_cache")

    class _Shim:
        ndim = 5
        shape = (1, 4, 1, 2, 2)
        device = torch.device("cpu")

        def __getitem__(self, item):
            return self

        def to(self, **kwargs):
            return torch.zeros((1, 4, 1, 2, 2), dtype=torch.float32)

    def _fake_decode(m, z_b, *, batch_tiles=4):
        h3_vae.prepare_h3_mixed_vae_module(m)
        m._blackwell_v2_rope_cache[("k",)] = torch.ones(1)
        return torch.zeros((1, 3, 1, 4, 4), dtype=torch.float32)

    fake_vae = SimpleNamespace(
        first_stage_model=mod,
        device=SimpleNamespace(type="cuda"),
        output_device=torch.device("cpu"),
        patcher=None,
        decode=lambda x: x,
    )
    wrapped = h3_vae.wrap_comfy_vae(fake_vae, enabled=True)

    monkeypatch.setattr(h3_vae, "decode_h3_vae_mixed", _fake_decode)
    out = wrapped.decode(_Shim())
    assert tuple(out.shape) == (1, 1, 4, 4, 3)
    assert not hasattr(blk, "_blackwell_v2_fp16") and not hasattr(mod, "_blackwell_v2_rope_cache")

    def _boom_decode(m, z_b, *, batch_tiles=4):
        h3_vae.prepare_h3_mixed_vae_module(m)
        raise RuntimeError("boom")

    monkeypatch.setattr(h3_vae, "decode_h3_vae_mixed", _boom_decode)
    try:
        wrapped.decode(_Shim())
    except RuntimeError as e:
        assert "boom" in str(e)
    else:
        raise AssertionError("expected RuntimeError")
    assert not hasattr(blk, "_blackwell_v2_fp16") and not hasattr(mod, "_blackwell_v2_rope_cache")


def test_decode_h3_vae_mixed_preserves_batch_dim_gt_1(monkeypatch):
    seen_vals = []
    orig = h3_vae.decode_h3_vae_mixed

    def _spy(vae_mod, z_norm, *, batch_tiles=4, rank=0, world=1, strict_fp16_acc=False):
        if z_norm.shape[0] > 1:
            return orig(
                vae_mod,
                z_norm,
                batch_tiles=batch_tiles,
                rank=rank,
                world=world,
                strict_fp16_acc=strict_fp16_acc,
            )
        v = float(z_norm[0, 0, 0, 0, 0])
        seen_vals.append(v)
        return None if (world == 2 and rank == 1) else torch.full((1, 3, 1, 2, 2), v)

    monkeypatch.setattr(h3_vae, "decode_h3_vae_mixed", _spy)
    z = torch.stack([torch.full((4, 1, 2, 2), 1.0), torch.full((4, 1, 2, 2), 2.0)], dim=0)
    out = h3_vae.decode_h3_vae_mixed(SimpleNamespace(), z)
    assert seen_vals == [1.0, 2.0]
    assert tuple(out.shape) == (2, 3, 1, 2, 2)
    assert torch.all(out[0] == 1.0) and torch.all(out[1] == 2.0)

    seen_vals.clear()
    out_r1 = h3_vae.decode_h3_vae_mixed(SimpleNamespace(), z, rank=1, world=2)
    assert out_r1 is None and seen_vals == [1.0, 2.0]
