# 2.02× Faster Native 4K Inference for MiniMax-H3-Image

Generating a single 4096×4096 image with the stock MiniMax-H3-Image pipeline takes 89.75 seconds on one NVIDIA DGX Spark. Splitting diffusion across two Sparks and moving the decoder to mixed precision brings that down to 44.44 seconds, with bit-identical denoising output compared to the single-node baseline.

These timings cover cached text embeddings through decoded RGB output. On a single Spark, the speedup is 1.13×.

This repository contains the decoder and the model loader. It does not contain the script that splits denoising across two Sparks, so the two-node results on this page cannot be repeated with it.

## Where the time goes

A 4096×4096 image holds 16.8 million pixels. MiniMax-H3-Image runs six sampling steps through a 50-layer diffusion Transformer (DiT), then decodes the latents into pixels with a 24-layer ViT decoder. In the stock configuration (BF16 DiT and FP32 decoder), 76.95 seconds of the 89.75-second total go to denoising, and 12.80 seconds go to decoding.

The two stages respond to different fixes. Decoding can be accelerated on a single machine, while denoising accounts for most of the runtime and requires a second node to cut down substantially.

## Two changes

### Mixed-precision decoding (`h3_vae.py`)

We keep residual streams and normalization layers in FP32 while moving the heavy matrix multiplications to FP16 (`allow_fp16_accumulation=False`). Single-node decode drops from 12.62 seconds to 2.62 seconds, and dual-node decode finishes in 1.37 seconds. Measured separately on blank paper regions, noise stays at 1.020× the baseline.

### Two-node denoising

Connecting two Sparks directly over 200G RoCE cuts denoising from 76.95 seconds to 43.07 seconds. Speed could not come at the cost of drift: across all 28 test scenes, dual-node denoising matches the single-node baseline bit for bit.

Startup is faster as well. Cold loading the DiT drops from roughly 5 to 6 minutes in the stock path to about 5 seconds via `direct_loader.py`.

## Measured latency

| Configuration | Baseline | Accelerated | Speedup |
|---|---:|---:|---:|
| 2 nodes, to RGB | 89.75 s | 44.44 s | 2.02× |
| 2 nodes, to PNG | 92.34 s | 46.70 s | 1.98× |
| 1 node, to RGB | 89.40 s | 79.09 s | 1.13× |
| 1 node, to PNG | 91.99 s | 81.99 s | 1.12× |

With LoRAs or portrait aspect ratios, single-node baseline and dual-node generation times are below. Denoising output remains bit-identical in all three cases.

| Scene | Resolution | LoRAs | Baseline (1 node) | Dual-node | Speedup |
|---|---|---|---:|---:|---:|
| Alchemist | 4096×4096 | Two stacked | 127.6 s | 55.2 s | 2.31× |
| Painterly portrait | 4096×4096 | One | 109.4 s | 49.7 s | 2.20× |
| Violin portrait | 2688×4096 | None | 52.8 s | 28.9 s | 1.83× |

## Visual fidelity

Across 28 test scenes, both single-node and dual-node denoising produce bit-identical latents to the baseline. Any pixel difference comes solely from mixed-precision decoding, with full-image PSNR between 65.49 and 71.07 dB. All 112 inspected 512×512 crops pass without visible artifacts.

## Supported configurations

This pipeline targets NVIDIA DGX Spark (GB10). A single Spark gets the decoder speedup via `BlackwellH3MixedVAE`. The two-node results were measured on two Sparks linked directly over 200G RoCE.

## Methodology

Baseline refers to the single-node stock pipeline with a BF16 DiT and FP32 decoder. In the first table, "to RGB" starts from cached text embeddings and ends at decoded image output; "to PNG" includes file encoding and write. Single-node and dual-node runs were benchmarked separately against their own baseline passes, which accounts for the small difference between the two baseline figures.
