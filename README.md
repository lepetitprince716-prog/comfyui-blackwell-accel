# comfyui-blackwell-accel (v0.3.0)

ComfyUI nodes that speed up LoRA sampling and MiniMax-H3-Image decoding on RTX 50-series GPUs and DGX Spark, plus a faster Linux loader for large model files. The kernels are written in Triton, so Windows needs no C++ compiler.

Inspired by [@yu_ichi_suzuki's Rust/CUDA benchmark](https://x.com/yu_ichi_suzuki/status/2128092175967879648).

## What is included

**Node `Blackwell Accelerate (v0.3.0)`**, on the `MODEL` line. Every switch is off by default, and the node changes nothing until you turn one on. LoRA stacks, Skip Layer Guidance and attention overrides keep working.

| Switch | What it speeds up |
|---|---|
| `bypass` | LoRAs loaded with `LoraLoaderBypassModelOnly` |
| `moss_situ` | the activation function of MOSS-Image-Base, when a LoRA is loaded |
| `h3_norm` | the normalization layers of MiniMax-H3-Image |

Leave `epilogue_mode` at `auto`. It uses a kernel with the same rounding as ComfyUI for FP32 LoRAs and a faster one for BF16 LoRAs.

**Node `Blackwell H3 Mixed-Precision VAE (v0.3.0)`**, on the `VAE` line. It decodes MiniMax-H3-Image with FP16 matrix multiplications and keeps the sensitive parts in FP32. It is off until you set `enabled = True`.

**Linux loader `direct_loader.py`**, for `.safetensors` files of 256 MiB and more. It reads with `O_DIRECT`, so a large file does not fill the page cache of a machine with shared memory. It loads the 40.3 GB MiniMax-H3-Image BF16 model in about 5 seconds on DGX Spark. This is a Python module, not a node: `load_safetensors_direct(path, device)` returns the tensors, and inside `with patch_comfy_direct_loader():` ComfyUI's own loader uses it.

## Installation

```bash
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/lepetitprince716-prog/comfyui-blackwell-accel.git
```

Restart ComfyUI, then add the nodes from `experimental/blackwell`:

- **`Blackwell Accelerate (v0.3.0)`** after `LoraLoaderBypassModelOnly` on the `MODEL` line. With an ordinary LoRA loader, `bypass` stops with an error.
  - MOSS-Image-Base: set `bypass = True` and `moss_situ = True`.
  - MiniMax-H3-Image: set `bypass = True` and `h3_norm = True`. Without a LoRA, set only `h3_norm = True`.
- **`Blackwell H3 Mixed-Precision VAE (v0.3.0)`** on the `VAE` line with `enabled = True`.

## Requirements

- ComfyUI 0.46.0. `Blackwell Accelerate` stops with an error on any other version. The loader works on its own, or with ComfyUI 0.45.0 and later on Linux.
- An RTX 50-series GPU (SM120) or a DGX Spark (SM121).
- PyTorch with CUDA 13.0 or later, and Triton 3.7 or later.
- Optional: `build.py` compiles the CUDA C++ versions of the kernels in `csrc/`.

## Results

### RTX 5080 16 GB

PyTorch `2.10.0+cu130`, ComfyUI `0.46.0`.

VAE decoding with `minimax_h3_image_vae_fp16.safetensors`, `batch_tiles=4` and `--fast fp16_accumulation`:

| Image | Stock FP32 | Stock FP16 | This node | Speedup over FP32 | PSNR, stock FP16 | PSNR, this node | Peak VRAM, this node |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2048×2048 | 1.227 s | 0.471 s | **0.400 s** | 3.07× | 69.27 dB | 73.03 dB | 1.32 GiB |
| 4096×4096 | 4.573 s | 1.668 s | **1.488 s** | 3.07× | 70.20 dB | 78.55 dB | 1.85 GiB |

A whole MiniMax-H3-Image picture with the NVFP4 model and text encoder, 6 steps, weights already loaded: 2048×2048 in 5.95 s, 4096×4096 in 21.71 s. More timings are at [h3-4k-accel.pages.dev](https://h3-4k-accel.pages.dev/).

LoRA kernels:

| Workload | Before | After | Speedup | Final latents |
|---|---:|---:|---:|---|
| MOSS-Image-Base INT8, rank 32 BF16 LoRA, SLG on block 22, 832×1248, 50 steps | 48.0 s | 20.0 to 20.8 s | 2.23× to 2.31× | identical |
| MiniMax-H3-Image INT8, rank 16 LoRA, `h3_norm`, 1664×2432, 6 steps | 5.21 s | 4.53 s | 1.15× | identical |

### DGX Spark

MiniMax-H3-Image BF16 on one DGX Spark:

| Workload | Before | After | Speedup |
|---|---:|---:|---:|
| 4096×4096, text already encoded, to pixels | 89.40 s | **79.09 s** | 1.13× |
| 4096×4096, text already encoded, to PNG | 91.99 s | **81.99 s** | 1.12× |
| 1664×2432, cold start to PNG, including loading 94 GB of model files | 969.1 s | **481.3 s** | 2.01× |

The latents are identical to stock ComfyUI. In the first two rows the time saved is in decoding: 12.62 s before, 2.62 s after. [`docs/h3-4k-acceleration.md`](docs/h3-4k-acceleration.md) has the details, and results for two linked DGX Sparks that this package alone cannot repeat.

## Checks

```bash
# CPU unit tests, no GPU needed
pytest -v tests/test_v030_cpu.py

# Compare the Triton kernels with PyTorch on your GPU
python triton_kernels.py

# Linux: load a file with O_DIRECT and compare every byte with the stock loader
python direct_loader.py /path/to/model.safetensors --device cuda --require-direct --verify-stock
```

## License

MIT
