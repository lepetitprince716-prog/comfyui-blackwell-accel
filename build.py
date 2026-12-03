"""Build on the target GPU host; importing this module does not start a build."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import torch


def environment():
    cuda = torch.cuda.is_available()
    return dict(
        python=sys.version,
        platform=platform.platform(),
        torch=str(torch.__version__),
        torch_cuda=torch.version.cuda,
        device=torch.cuda.get_device_name() if cuda else "cpu",
        capability=list(torch.cuda.get_device_capability()) if cuda else None,
        float32_matmul_precision=torch.get_float32_matmul_precision(),
    )


@torch.inference_mode()
def probe_cuda():
    """Test the loaded binary on a non-default stream before enabling it."""
    import torch.nn.functional as F

    ns = torch.ops.blackwell_accel
    stream = torch.cuda.Stream()
    metrics = {}
    with torch.cuda.stream(stream):
        rng = torch.Generator(device="cuda").manual_seed(1927)
        for dtype in (torch.float32, torch.bfloat16):
            x = torch.randn(13, 5376, device="cuda", dtype=dtype, generator=rng)
            w = torch.randn(5376, device="cuda", dtype=dtype, generator=rng)
            for mod_dtype in (torch.float32, torch.bfloat16):
                for n in (1, 13):
                    s = torch.randn(n, 5376, device="cuda", dtype=mod_dtype, generator=rng)
                    m = torch.randn_like(s)
                    raw = F.rms_norm(x, (5376,), w, 1e-6)
                    ref = raw.mul_(1.0 + m.to(dtype)).add_(s.to(dtype))
                    y = ns.fused_h3_rms_modulate(x, w, s, m, 1e-6)
                    error = ((y.double() - ref.double()).norm() / ref.double().norm()).item()
                    if not error <= (1e-5 if dtype == torch.float32 and mod_dtype == torch.float32 else 1e-3):
                        raise RuntimeError(
                            f"CUDA RMS/modulate parity failed: x={dtype}, mod={mod_dtype}, rows={n}, relL2={error}"
                        )
                    metrics[f"{dtype}/{mod_dtype}/rms/{n}"] = error
            for branch, op in (
                (torch.float32, ns.fused_qkv_lora_epilogue_fp32),
                (torch.bfloat16, ns.fused_qkv_lora_epilogue_bf16),
            ):
                base = x[:, :11]
                vs = [torch.randn(13, 3, device="cuda", dtype=branch, generator=rng) for _ in range(6)]
                offsets = [1, 4, 7, 1, 4, 7]
                scales = [0.73, -0.39, 1.1, 0.011, 0.79, -0.98]
                ref = base.float().clone()
                for v, i, k in zip(vs, offsets, scales, strict=True):
                    ref[:, i : i + 3].add_((v * k).float())
                torch.testing.assert_close(op(base, vs, offsets, scales), ref.to(dtype), rtol=0, atol=0)
                metrics[f"{dtype}/{branch}/overlapping_slices"] = "bit_exact"
    stream.synchronize()
    return metrics


def main():
    from torch.utils.cpp_extension import CUDA_HOME, load

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True, help="new output directory")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = environment()
    cc = env["capability"]
    root = Path(__file__).resolve().parent / "csrc"
    cxx = ["/O2", "/std:c++20", "/fp:precise"] if os.name == "nt" else ["-O3", "-std=c++20"]
    cxx.append(("/D" if os.name == "nt" else "-D") + "BLACKWELL_WITH_CUDA")
    flags = ["-O3", "-std=c++20", "--fmad=false"]

    def save():
        (out / "env.json").write_text(json.dumps(env, indent=2), encoding="utf-8")

    env.update(status="BUILD_FAILED", cuda_home=str(CUDA_HOME), cxx_flags=cxx, cuda_flags=flags)
    save()
    try:
        if not CUDA_HOME or cc not in ([12, 0], [12, 1]):
            raise RuntimeError("need the target SM120/SM121 GPU and its matching CUDA toolkit")
        arch = f"{cc[0]}{cc[1]}"
        flags.append(f"-gencode=arch=compute_{arch},code=sm_{arch}")
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{cc[0]}.{cc[1]}"
        env["target_sm"] = "sm_" + arch
        env["torch_cuda_arch_list"] = os.environ["TORCH_CUDA_ARCH_LIST"]
        nvcc = Path(CUDA_HOME) / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")
        env["nvcc"] = subprocess.check_output([nvcc, "--version"], text=True).strip()
        compiler = os.environ.get("CXX", "cl" if os.name == "nt" else "c++")
        env["compiler"] = shutil.which(compiler)
        env["compiler_version"] = subprocess.run(
            [compiler, *([] if os.name == "nt" else ["--version"])],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        ).stdout.strip()
        env["driver"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).strip()
        library = load(
            name="blackwell_accel_kernels",
            sources=[str(root / "ops.cpp"), str(root / "kernels.cu")],
            extra_cflags=cxx,
            extra_cuda_cflags=flags,
            with_cuda=True,
            is_python_module=False,
            build_directory=str(out),
            verbose=True,
        )
        env.update(library=str(library), status="CUDA_PROBE_FAILED")
        with Path(library).open("rb") as binary:
            env["library_sha256"] = hashlib.file_digest(binary, "sha256").hexdigest()
        env.update(probe=probe_cuda(), status="BUILT_AND_PROBED")
    except Exception as exc:
        env["error"] = str(exc)
        raise
    finally:
        ninja = out / "build.ninja"
        if ninja.is_file():
            env["ninja_sha256"] = hashlib.sha256(ninja.read_bytes()).hexdigest()
            env["effective_flags"] = [
                line for line in ninja.read_text(encoding="utf-8").splitlines() if "flags =" in line
            ]
        save()
    print("BLACKWELL_ACCEL_LIBRARY=" + env["library"])


if __name__ == "__main__":
    main()
