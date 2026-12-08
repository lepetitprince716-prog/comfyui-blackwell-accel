# comfyui-blackwell-accel (v0.3.0)

Optional ComfyUI acceleration nodes (`Blackwell Accelerate (v0.3.0)` and `Blackwell H3 Mixed-Precision VAE (v0.3.0)`) and Linux `O_DIRECT` safetensors loader targeting NVIDIA Blackwell (`SM120` desktop GPUs such as RTX 5080 16GB and `SM121` UMA systems such as DGX Spark GB10 128GB).

Inspired by [@yu_ichi_suzuki's Rust/CUDA benchmark](https://x.com/yu_ichi_suzuki/status/2128092175967879648), this package keeps acceleration inside native ComfyUI with pure Triton kernels (zero MSVC or system `nvcc` build required on Windows) so LoRA stacks, Skip Layer Guidance (SLG), and attention/reference overrides stay untouched.

## What Is Included

- **Drop-in DiT Node (`BlackwellPhaseOne` / `Blackwell Accelerate (v0.3.0)`)** for ComfyUI `v0.46.0`:
  - All toggles (`bypass`, `h3_norm`, `moss_situ`) default to `False` (identity pass-through when off).
  - Default `epilogue_mode="auto"` dispatches strict IEEE-rounded `exact_epilogue` for FP32 LoRA branches and single-pass `fused_b` for BF16 LoRA branches.
  - `moss_situ` fuses the `SiTU` gated activation on MOSS-Image-Base blocks whose `ffn_down` runs with bypass hooks.
  - `h3_norm` preserves stock `F.rms_norm` while fusing the 5-op scale/shift modulation into one Triton pass.
  - `triton_kernels.triton_exact_lora_a` and `ops.exact_lora_a` provide row-count-invariant LoRA-A projections for sequence-parallel multi-node inference.
  - `ops.stack_bypass_lora_injections` provides an opt-in LIFO stacking helper for ComfyUI `<= v0.46.0`.
- **Mixed-Precision MiniMax-H3-Image ViT VAE Node (`BlackwellH3MixedVAE` / `Blackwell H3 Mixed-Precision VAE (v0.3.0)`)** (`h3_vae.py`):
  - Keeps latents scaling, boundary layers, rotary embeddings, tile overlap blending, and all 24 transformer residual streams + RMSNorms in FP32 while running the heavy per-block GEMMs and SDPA in FP16 with FP32 accumulation (`allow_fp16_accumulation=False`).
  - Defaults to `enabled=False` (identity pass-through).
- **Linux `O_DIRECT` Safetensors Loader (`direct_loader.py`)** for large UMA weights (`>= 256 MiB`):
  - Streams large `.safetensors` files with aligned buffers and `O_DIRECT` to avoid page-cache thrashing and swap pressure on 128 GB UMA hosts.
  - Cuts MiniMax-H3-Image BF16 DiT cold load from 5–6 minutes to ~5 seconds on DGX Spark.

## Measured Results

### Native 4K MiniMax-H3-Image on NVIDIA DGX Spark (GB10)

Full details, per-stage breakdowns, and supported configurations: [`docs/h3-4k-acceleration.md`](docs/h3-4k-acceleration.md).

| Configuration (4096×4096, cached text embeddings) | Baseline (1 node) | Accelerated | Speedup | Denoising Parity |
|---|---:|---:|---:|---|
| **2× DGX Spark (200G RoCE), to RGB** | `89.75 s` (`76.95` DiT + `12.80` VAE) | **`44.44 s`** (`43.07` DiT + `1.37` VAE) | **2.02×** | Bit-identical (`28/28` scenes, `65.49–71.07 dB` PSNR) |
| **2× DGX Spark (200G RoCE), to PNG** | `92.34 s` | **`46.70 s`** | **1.98×** | Bit-identical |
| **1× DGX Spark, to RGB** | `89.40 s` (`76.78` DiT + `12.62` VAE) | **`79.09 s`** (`76.47` DiT + `2.62` VAE) | **1.13×** | Bit-identical (`1.020×` blank-paper noise) |
| **1× DGX Spark, to PNG** | `91.99 s` | **`81.99 s`** | **1.12×** | Bit-identical |

Dual-node inference is supported for square images, standard non-square resolutions, and square images with LoRAs. Dual-node portrait inference with LoRAs is not supported in this release.

### Single-GPU RTX 5080 16GB (SM120): MiniMax-H3-Image & Mixed-Precision VAE

Measured on a single consumer NVIDIA GeForce RTX 5080 16GB (`SM 12.0`, PyTorch `2.10.0+cu130`, ComfyUI `v0.46.0`):

- **`BlackwellH3MixedVAE` (`minimax_h3_image_vae_fp16.safetensors`, `batch_tiles=4`, tested with `--fast fp16_accumulation` active)**:
  - **`2048x2048`**: `1.227 s` (stock FP32, `2.31 GiB`) -> **`0.400 s`** (**3.07x** vs FP32, faster than stock FP16 `0.471 s`), **`73.03 dB` PSNR** (vs `69.27 dB` stock FP16), `1.32 GiB` peak VRAM.
  - **`4096x4096`**: `4.573 s` (stock FP32, `3.34 GiB`) -> **`1.488 s`** (**3.07x** vs FP32, faster than stock FP16 `1.668 s`), **`78.55 dB` PSNR** (vs `70.20 dB` stock FP16), `1.85 GiB` peak VRAM (lower than stock FP16 `2.15 GiB`).
- **`triton_exact_lora_a` (`K=3072, r=16`, BF16)**: bit-identical across split vs full `M` (`10850` vs `2x5425` and `16450` vs `2x8225`), running at `0.0232 ms` vs stock `0.0269 ms` (`1.16x`) on portrait shapes and `0.0253 ms` vs `0.0351 ms` (`1.39x`) on square shapes.
- **End-to-end NVFP4 MiniMax-H3-Image (`minimax_h3_image_exact_adaln_nvfp4.safetensors` + `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`, 6 steps, ComfyUI warm weights)**: `1024x1024` in **`1.02 s`** (cached text conditioning; `8.77 s` cold load + TE), `2048x2048` in **`5.95 s`** (`6.18 s` to PNG, fresh 32B TE), `2688x4096` in **`13.56 s`** fresh TE / **`11.47 s`** cached TE (isolating `2.09 s` for Qwen3-VL-32B NVFP4-AWQ encoding) and **`16.69 s`** with a full-block style Bypass LoRA, and native `4096x4096` in **`21.71 s`** (`22.08 s` to PNG, fresh TE), **`22.87 s`** with a late-block r32 Bypass LoRA, or **`26.40 s`** with a full-block style Bypass LoRA on 16 GB VRAM. Interactive benchmark charts and bilingual writeup: [h3-4k-accel.pages.dev](https://h3-4k-accel.pages.dev/).

### Single-GPU Bit-Exact Kernels (v0.2.1 Baseline Suite)

All warm speedups below are paired `pre -> cand -> post` triplets under strict IEEE FP32 (`torch.set_float32_matmul_precision("highest")`).

| Hardware | Workload | Speedup (`min(pre,post)/cand`) | Wall / GPU Time | Parity vs Stock |
|---|---|---:|---|---|
| **RTX 5080 16GB (SM120)** | MOSS-Image-Base INT8 + `r=32` Checked FP32 LoRA + SLG 22 (`832x1248`, 50 steps, `n=6`) | **1.7456x** median | `49.25s -> 28.22s` | `0.0` relL2, `1.0` cos, `inf dB` PSNR |
| **RTX 5080 16GB (SM120)** | MOSS-Image-Base INT8 + `r=32` Native BF16 LoRA + SLG 22 (`832x1248`, 50 steps, `n=2`) | **2.225x-2.309x** | `48.0s -> 20.0-20.8s` | `0.0` relL2, `1.0` cos, `99.99 dB` PSNR |
| **RTX 5080 16GB (SM120)** | MOSS-Image-Base INT8 + 4-Ref Moodboard + Checked FP32 LoRA + SLG 22 (`n=2`) | **1.602x-1.603x** | `56.4s -> 35.2s` | `0.0` relL2, `1.0` cos, `99.99 dB` PSNR |
| **RTX 5080 16GB (SM120)** | MiniMax-H3-Image INT8 + `r=16` LoRA + `h3_norm` (`1664x2432`, 6-step PDD, `n=2`) | **1.1454x** median | `5.21s -> 4.53s` | `0.0` relL2, `1.0` cos, `99.99 dB` PSNR |
| **GB10 128GB UMA (SM121)** | Cold-to-PNG MiniMax-H3-Image BF16 (`40.3 GB` DiT + `51.5 GB` TE + `2.3 GB` VAE, `1664x2432`) | **2.013x** true-cold / **1.938x** mean | `969.1s -> 481.3s` | 5/5 `0.0` latent relL2, `mincore_delta <= 0` |

## Installation (ComfyUI Custom Node)

```bash
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/lepetitprince716-prog/comfyui-blackwell-accel.git
```

Restart ComfyUI, then insert:
- **`Blackwell Accelerate (v0.3.0)`** (`experimental/blackwell`) on the `MODEL` line after your LoRA loader:
  - **MOSS-Image-Base**: enable `bypass = True`, `moss_situ = True`, keep `epilogue_mode = "auto"`.
  - **MiniMax-H3-Image**: enable `bypass = True`, `h3_norm = True`, keep `epilogue_mode = "auto"`.
- **`Blackwell H3 Mixed-Precision VAE (v0.3.0)`** (`experimental/blackwell`) on the `VAE` line with `enabled = True` for MiniMax-H3-Image decoding.

## Self-Check & Tests

```bash
# CPU unit tests (no GPU required)
pytest -v tests/test_v030_cpu.py

# Run the Triton bit-exact preflight on SM120/SM121
python triton_kernels.py

# Linux UMA: verify O_DIRECT loading + stock byte parity on a large safetensors weight
python direct_loader.py /path/to/model.safetensors --device cuda --require-direct --verify-stock
```

## Requirements & Scope

- ComfyUI `v0.46.0` for inference nodes (`direct_loader.py` works standalone and with ComfyUI `v0.45.0+` on Linux).
- PyTorch with CUDA 13.0+ and Triton (`triton 3.7+` / `3.8+`) on `SM120` or `SM121`.
- Optional CUDA C++ extension sources live in `csrc/` (`build.py`), though the default pure-Triton path requires no C++ toolchain.

## License

MIT
