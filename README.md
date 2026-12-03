# comfyui-blackwell-accel (v0.2.1)

Optional, bit-exact ComfyUI acceleration node (`Blackwell Accelerate (v0.2.1)`) and Linux `O_DIRECT` safetensors loader targeting NVIDIA Blackwell (`SM120` desktop GPUs such as RTX 5080 16GB and `SM121` UMA systems such as GB10 128GB).

Inspired by [@yu_ichi_suzuki's Rust/CUDA benchmark](https://x.com/yu_ichi_suzuki/status/2128092175967879648), this package keeps acceleration inside native ComfyUI with pure Triton kernels (zero MSVC or system `nvcc` build required on Windows) so LoRA stacks, Skip Layer Guidance (SLG), and attention/reference overrides stay untouched.

## What Is Included

- **Drop-in ComfyUI Node (`BlackwellPhaseOne` / `Blackwell Accelerate (v0.2.1)`)** for ComfyUI `v0.46.0`:
  - All toggles (`bypass`, `h3_norm`, `moss_situ`) default to `False` (identity pass-through when off).
  - Default `epilogue_mode="auto"` dispatches strict IEEE-rounded `exact_epilogue` for FP32 LoRA branches and single-pass `fused_b` for BF16 LoRA branches.
  - `moss_situ` fuses the `SiTU` gated activation on MOSS-Image-Base blocks whose `ffn_down` runs with bypass hooks.
  - `h3_norm` preserves stock `F.rms_norm` (avoiding 1-ULP rounding shifts that amplify through INT8 `convrot64` rowwise quantization) while fusing the 5-op scale/shift modulation into one Triton pass.
- **Linux `O_DIRECT` Safetensors Loader (`direct_loader.py`)** for large UMA weights (`>= 256 MiB`):
  - Streams large `.safetensors` files with aligned buffers and `O_DIRECT` to prevent page-cache thrashing and swap pressure on 128 GB UMA hosts.
  - Exposes `load_safetensors_direct()` and a reversible `patch_comfy_direct_loader()` context manager.

## Measured Results (Bit-Exact vs Stock ComfyUI)

All warm speedups below are paired `pre -> cand -> post` triplets under strict IEEE FP32 (`torch.set_float32_matmul_precision("highest")`).

| Hardware | Workload | Speedup (`min(pre,post)/cand`) | Wall / GPU Time | Parity vs Stock |
|---|---|---:|---|---|
| **RTX 5080 16GB (SM120)** | MOSS-Image-Base INT8 + `r=32` Checked FP32 LoRA + SLG 22 (`832x1248`, 50 steps, `n=6` formal triplets) | **1.7456x** median (`1.7450-1.7460x`, drift <=0.025%) | `49.25s -> 28.22s` | `0.0` relL2, `1.0` latent cos, `inf dB` PSNR (identical PNG SHA-256) |
| **RTX 5080 16GB (SM120)** | MOSS-Image-Base INT8 + `r=32` Native BF16 LoRA + SLG 22 (`832x1248`, 50 steps, `n=2`) | **2.225x-2.309x** | `48.0s -> 20.0-20.8s` | `0.0` relL2, `1.0` latent cos, `99.99 dB` PSNR |
| **RTX 5080 16GB (SM120)** | MOSS-Image-Base INT8 + 4-Ref Moodboard + Checked FP32 LoRA + SLG 22 (`n=2`) | **1.602x-1.603x** | `56.4s -> 35.2s` | `0.0` relL2, `1.0` latent cos, `99.99 dB` PSNR (identical PNG SHA-256) |
| **RTX 5080 16GB (SM120)** | MiniMax-H3-Image INT8 + `r=16` LoRA + `h3_norm` (`1664x2432`, 6-step PDD, `n=2`) | **1.1454x** median (`1.142-1.149x`) | `5.21s -> 4.53s` | `0.0` relL2 (50 blocks cascaded), `1.0` cos, `99.99 dB` (identical PNG SHA-256) |
| **GB10 128GB UMA (SM121)** | Cold-to-PNG MiniMax-H3-Image BF16 (`40.3 GB` DiT + `51.5 GB` TE + `2.3 GB` VAE, `1664x2432`, 6-step PDD) | **2.013x** true-cold / **1.811x-1.859x** interleaved (mean **1.938x**) | `969.1s -> 481.3s` | 5/5 pairs `0.0` latent relL2, `99.99 dB` PSNR (identical PNG SHA-256), `mincore_delta <= 0` |

## Installation (ComfyUI Custom Node)

```bash
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/lepetitprince716-prog/comfyui-blackwell-accel.git
```

Restart ComfyUI, then insert **`Blackwell Accelerate (v0.2.1)`** (`experimental/blackwell`) on the `MODEL` line after your LoRA loader:

- **MOSS-Image-Base**: enable `bypass = True`, `moss_situ = True`, keep `epilogue_mode = "auto"`.
- **MiniMax-H3-Image**: enable `bypass = True`, `h3_norm = True`, keep `epilogue_mode = "auto"`.

## Self-Check & Standalone Tools

```bash
# Run the 33-case non-default-stream Triton bit-exact preflight on SM120/SM121
python triton_kernels.py

# Linux UMA: verify O_DIRECT loading + stock byte parity on a large safetensors weight
python direct_loader.py /path/to/model.safetensors --device cuda --require-direct --verify-stock
```

## Requirements & Scope

- ComfyUI `v0.46.0` for the inference node (`direct_loader.py` works standalone and with ComfyUI `v0.45.0+` on Linux).
- PyTorch with CUDA 13.0+ and Triton (`triton 3.7+` / `3.8+`) on `SM120` or `SM121`.
- Optional CUDA C++ extension sources live in `csrc/` (`build.py`), though the default pure-Triton path requires no C++ toolchain.

## License

MIT
