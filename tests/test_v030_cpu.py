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


def _fp32_block_ref(blk, h):
    B, S, _ = h.shape
    h_n1 = F.rms_norm(h, (h.shape[-1],), blk.norm1.weight, blk.norm1.eps)
    qkv = blk.attn.to_qkv(h_n1).view(B, S, -1, 3 * blk.attn.dim_head)
    q, k, v = torch.chunk(qkv, 3, dim=-1)
    q = F.rms_norm(q, (q.shape[-1],), blk.attn.norm_q.weight, blk.attn.norm_q.eps)
    k = F.rms_norm(k, (k.shape[-1],), blk.attn.norm_k.weight, blk.attn.norm_k.eps)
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
    rope = torch.zeros((2, 16, 1, 8, 2), dtype=torch.float16)
    with torch.no_grad():
        ref = _fp32_block_ref(blk, h)
        got = h3_vae.decode_block_mixed_fp32_residual(blk, h, rope, rot_dim=16)

    assert got.dtype == torch.float32
    torch.testing.assert_close(got, ref, rtol=1e-2, atol=2e-3)


def test_h3_mixed_vae_refuses_fp16_accumulation(monkeypatch):
    blk = _TinyH3Block(d=32).eval()
    fake_mod = SimpleNamespace(decoder=SimpleNamespace(transformer_blocks=[blk]))
    h3_vae.prepare_h3_mixed_vae_module(fake_mod)
    h = torch.randn((1, 8, 32), dtype=torch.float32)
    rope = torch.zeros((1, 8, 1, 8, 2), dtype=torch.float16)
    monkeypatch.setattr(torch.backends.cuda, "matmul", SimpleNamespace(allow_fp16_accumulation=True))
    with pytest.raises(RuntimeError, match="allow_fp16_accumulation"):
        h3_vae.decode_block_mixed_fp32_residual(blk, h, rope, rot_dim=16)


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
