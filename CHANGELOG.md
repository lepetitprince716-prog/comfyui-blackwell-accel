# Changelog

## v0.3.0 (Staging)
- **MiniMax-H3-Image Mixed-Precision ViT VAE (`h3_vae.py`, `BlackwellH3MixedVAE`)**: Keeps latents scaling, `post_quant_conv`, `x_embedder`, rotary embeddings, `norm_out`, `proj_out`, tile overlap blending, and all 24 transformer residual streams and RMSNorms in FP32 while executing the four heavy per-block GEMMs and SDPA in FP16 with FP32 accumulation (`allow_fp16_accumulation=False`). Reduces single-node NVIDIA DGX Spark 4096×4096 decode time from 12.62 s to 2.62 s (1.37 s across two nodes) at 65.49–71.07 dB full-image PSNR and 1.020× blank-paper noise.
- **Row-Count-Invariant LoRA-A Projection (`triton_kernels.triton_exact_lora_a`, `ops.exact_lora_a`)**: Adds deterministic non-split-K Triton LoRA-A and `aligned_full_m` / `chunk_m` helpers to avoid skinny-GEMM accumulation drift across sequence-parallel ranks.
- **Stacked Bypass LoRA Helper (`ops.stack_bypass_lora_injections`)**: Opt-in LIFO wrapper preserving stacked bypass LoRA injections on ComfyUI `<= v0.46.0`.
- **Native 4K Technical Note (`docs/h3-4k-acceleration.md`)**: Documents the 2.02× dual-node DGX Spark native 4096×4096 MiniMax-H3-Image results, measured latency breakdown, visual fidelity verification, and supported configurations.

## v0.2.1
- Initial public release of `BlackwellPhaseOne` (`Blackwell Accelerate (v0.2.1)`) Triton kernels (`bypass`, `h3_norm`, `moss_situ`) and Linux `O_DIRECT` safetensors loader (`direct_loader.py`).
