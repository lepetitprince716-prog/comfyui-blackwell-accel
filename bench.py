"""Six independent stock/candidate/stock triplets. Exactly 18 measured images.

Use an absolute, host-local fixture. No completed image can be reused. A cold
cell launches one fresh process per arm; it does not claim a cold disk cache.
"""

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build import environment
    from verify import (
        FILES,
        ROLES,
        direct_enabled,
        load_counts,
        need,
        sha,
        validate,
        verify,
    )
else:
    from .build import environment
    from .verify import (
        FILES,
        ROLES,
        direct_enabled,
        load_counts,
        need,
        sha,
        validate,
        verify,
    )


def write_json(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def append(path, row):
    with path.open("a", encoding="utf8") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")


def target_runtime():
    # Standalone benchmark process only. Do not mutate a running Comfy service.
    need(
        not os.environ.get("BLACKWELL_ACCEL_COVERAGE"),
        "unset BLACKWELL_ACCEL_COVERAGE; bench owns its coverage file",
    )
    if os.environ.get("COMFYUI_PATH"):
        sys.path.insert(0, os.environ["COMFYUI_PATH"])
    if torch.cuda.is_available():
        if hasattr(torch.backends, "fp32_precision"):
            torch.backends.fp32_precision = "ieee"
            torch.backends.cuda.matmul.fp32_precision = "ieee"
            torch.backends.cudnn.conv.fp32_precision = "ieee"
        else:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False


def schedule(seeds):
    need(len(seeds) == len(set(seeds)) == 6, "six distinct seeds required")
    for i, seed in enumerate(seeds):
        for role in ROLES:
            yield f"{i:02d}-{role}", "cand" if role == "cand" else "ctl", seed


def record(out, spec, run_one, *, cleanup=None):
    """All 18 invocations, including void triplets, are retained. Never select good runs."""
    for ident, arm, seed in schedule(spec["seeds"]):
        directory = out / ident
        directory.mkdir()
        try:
            timing, cov = run_one(arm, seed, directory)
            timing["seconds"] = (
                timing["cold_png_s"] if spec["mode"] == "cold_png" else timing["gpu_ms"] / 1000
            )
            common = dict(id=ident, arm=arm, seed=seed)
            evidence = {n: sha(directory / n) for n in FILES}
            append(out / "timings.jsonl", dict(timing, **common))
            append(out / "coverage.jsonl", dict(cov, **common))
            append(out / "quality.journal.jsonl", dict(sha256=evidence, **common))
        except Exception as exc:
            write_json(out / "failure.json", dict(id=ident, arm=arm, seed=seed, error=repr(exc)))
            raise
    if cleanup is not None:
        cleanup()
    # Retain the append-only hashes if a later arm fails. Never reread models
    # or compute host-side quality metrics between the three timed arms.
    report = verify(out, _sealing_journal=True)
    triplets = {row["seed"]: row for row in report["triplets"]}
    for line in (out / "quality.journal.jsonl").read_text().splitlines():
        row = json.loads(line)
        role = row["id"].split("-", 1)[1]
        comparisons = triplets.get(row["seed"], {}).get("comparisons", {})
        row["comparisons"] = {pair: values for pair, values in comparisons.items() if role in pair.split(":")}
        append(out / "quality.jsonl", row)
    return report


@torch.inference_mode()
def prepare(plan, out):
    """A separate, unscored stock run seals actual inputs/counters before the 18 timing runs."""
    from PIL import Image
    from safetensors import safe_open
    if __package__ in (None, ""):
        from workflow import native_sources, run_single_arm
    else:
        from .workflow import native_sources, run_single_arm

    target_runtime()
    need(
        environment()["capability"] in ([12, 0], [12, 1]),
        "capture full production probes on the target GPU host only",
    )
    f = json.loads(plan.read_text())
    need(len(set(f["seeds"])) == len(f["seeds"]) == 6, "need six distinct seeds before capture")
    files = {Path(p).resolve() for p in f["assets"]} | native_sources(f["features"])
    asset_sha = sha
    if direct_enabled(f):
        import comfy.utils
        import comfy.storage
        if __package__ in (None, ""):
            from direct_loader import cold_asset_sha as asset_sha
        else:
            from .direct_loader import cold_asset_sha as asset_sha

        files.update(Path(m.__file__).resolve() for m in (comfy.utils, comfy.storage))
    f["assets"] = {str(p): asset_sha(p) for p in sorted(files)}
    f["workflow"] = str(Path(f["workflow"]).resolve())
    out.mkdir(parents=True, exist_ok=False)
    trace, cov = run_single_arm(f, "ctl", f["seeds"][0], out, capture=True)
    if direct_enabled(f):
        f["direct_targets"] = {
            path: dict(bytes=size, calls=n) for (path, size), n in load_counts(cov["loads"], "stock").items()
        }
    for path in {d["file"] for d in f["probes"].values()}:
        f["assets"][path] = sha(Path(path))
    with Image.open(out / "image.png") as im:
        need(list(im.size) == f["size"], "stock output does not have the planned size")
    with safe_open(str(out / "latent.safetensors"), framework="pt") as sf:
        f["latent_shape"] = sf.get_slice("latent").get_shape()
    f.update(
        sigmas=trace["sigmas"],
        nfe=trace["nfe"],
        block_calls=trace["block_calls"],
        targets=cov["features"],
        adapters=cov["adapters"],
    )
    validate(f)
    write_json(out / "fixtures.json", f)
    return out / "fixtures.json"


@torch.inference_mode()
def run(fixtures, out):
    if __package__ in (None, ""):
        from workflow import NativeGraph
    else:
        from .workflow import NativeGraph

    spec = json.loads(fixtures.read_text())
    validate(spec)
    target_runtime()
    env = environment()
    need(
        env["capability"] in ([12, 0], [12, 1]) and env["float32_matmul_precision"] == "highest",
        "PENDING_GPU: require SM120/SM121 with IEEE FP32; CPU is not a speed cell",
    )
    # Hash once on the GPU host, outside the experiment. Process-cold != disk-cold.
    asset_sha = sha
    if direct_enabled(spec):
        if __package__ in (None, ""):
            from direct_loader import cold_asset_sha as asset_sha
        else:
            from .direct_loader import cold_asset_sha as asset_sha
    assets = {p: asset_sha(Path(p)) for p in spec["assets"]}
    need(assets == spec["assets"], "frozen asset SHA mismatch")
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "fixtures.json", spec)
    lib = os.environ.get("BLACKWELL_ACCEL_LIBRARY")
    import comfyui_version
    if __package__ in (None, ""):
        from __init__ import __version__
        import triton_kernels
    else:
        from . import __version__, triton_kernels

    env.update(
        prototype_version=__version__,
        triton=getattr(triton_kernels.triton, "__version__", None),
        direct_load=direct_enabled(spec),
        fixture_sha256=sha(out / "fixtures.json"),
        assets=assets,
        comfyui=comfyui_version.__version__,
        extension=lib,
        extension_sha256=sha(Path(lib)) if lib and Path(lib).is_file() else None,
        mode=spec["mode"],
        cache="no sampler/output cache; OS page cache uncontrolled",
        driver=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).strip(),
        code={p.name: sha(p) for p in Path(__file__).resolve().parent.glob("*.py")},
    )
    write_json(out / "env.json", env)
    cleanup = None
    if spec["mode"] == "cold_png":

        def one(arm, seed, directory):
            start = time.perf_counter_ns()
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--fixtures",
                    str(out / "fixtures.json"),
                    "--out",
                    str(directory),
                    "--one",
                    arm,
                    str(seed),
                ],
                check=True,
            )
            end = time.perf_counter_ns()
            timing, cov = json.loads((directory / "child.json").read_text())
            need(start <= timing["png_complete_ns"] <= end, "invalid child process clock")
            timing["cold_png_s"] = (timing["png_complete_ns"] - start) * 1e-9
            timing["process_started_ns"] = start
            return timing, cov
    else:
        try:
            runner = NativeGraph(spec)
            for arm in ("ctl", "cand"):
                warm = out / ("warmup-" + arm)
                warm.mkdir()
                runner.run(arm, spec["seeds"][0], warm)
        except Exception as exc:
            write_json(out / "failure.json", dict(id="warmup", error=repr(exc)))
            raise
        holder = [runner]

        def one(arm, seed, directory):
            return holder[0].run(arm, seed, directory)

        def cleanup():
            holder.clear()
            try:
                import comfy.model_management

                comfy.model_management.unload_all_models()
                comfy.model_management.soft_empty_cache()
            except Exception:
                pass
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        del runner
    report = record(out, spec, one, cleanup=cleanup)
    write_json(out / "verdict.json", report)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fixtures", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument(
        "--prepare",
        action="store_true",
        help="seal fixed-input probes and observed targets from one unscored stock image",
    )
    ap.add_argument("--one", nargs=2, metavar=("ARM", "SEED"), help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.prepare:
        print(prepare(a.fixtures, a.out.resolve()))
    elif a.one:
        if __package__ in (None, ""):
            from workflow import run_single_arm
        else:
            from .workflow import run_single_arm

        target_runtime()
        with torch.inference_mode():
            value = run_single_arm(json.loads(a.fixtures.read_text()), a.one[0], int(a.one[1]), a.out)
            write_json(a.out / "child.json", value)
    else:
        result = run(a.fixtures.resolve(), a.out.resolve())
        print(json.dumps(result, indent=2, allow_nan=False))
        raise SystemExit({"PASS": 0, "FAIL": 1, "NOT_TESTED": 2}[result["status"]])
