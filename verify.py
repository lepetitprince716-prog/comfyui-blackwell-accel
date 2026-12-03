"""Recompute gates from independent artifacts, not from runner-supplied scores."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch
from safetensors import SafetensorError

PASS, FAIL, NT = "PASS", "FAIL", "NOT_TESTED"
ROLES = ("pre", "cand", "post")
FEATURES = ("lora", "slg22", "moodboard")
FILES = ("blocks.safetensors", "latent.safetensors", "image.png")
ACCEL_BACKENDS = ("cuda_ext", "triton_fused", "pytorch_fused")


def direct_enabled(f):
    value = f.get("direct_load", f["candidate"].get("direct_load", False))
    need(type(value) is bool and f["candidate"].get("direct_load", value) is value, "invalid direct_load")
    need(not value or f.get("mode") == "cold_png", "direct_load requires cold_png")
    return value


def load_counts(rows, arm):
    counts = Counter()
    for r in rows:
        need(r["arm"] == arm and r["o_direct_used"] is (arm == "direct"), "wrong loader arm or fallback")
        need(type(r["bytes"]) is int and r["bytes"] > 0, "invalid load byte count")
        counts[r["path"], r["bytes"]] += 1
    return counts


def block_calls(f):
    depth, steps = (42, 50) if f["model"] == "moss" else (50, 6)
    default = [
        {"0": steps, "1": steps} if f["model"] == "moss" and i != 22 else {"0": steps} for i in range(depth)
    ]
    plan = f.get("block_calls", default)
    need(
        len(plan) == depth
        and all(
            set(p) == set(d) and all(type(v) is int and v >= d[k] for k, v in p.items())
            for p, d in zip(plan, default, strict=True)
        ),
        "missing required block/CFG branch",
    )
    return plan


def probe_plan(f):
    family = "layers" if f["model"] == "moss" else "blocks"
    depth = len(block_calls(f))
    required = {0, 22, depth - 1}
    if f["candidate"].get("h3_norm") and f["model"] == "h3":
        required.update(range(depth))
    responses = set()
    if "lora" in f["features"]:
        for target in f["targets"]["lora"]:
            m = re.fullmatch(r"(.+)@\d+:(\d+)", target)
            need(m is not None, "invalid expected adapter target")
            module, offset = m.groups()
            responses.add(("diffusion_model." + module, int(offset)))
            layer = re.match(family + r"\.(\d+)\.", module)
            if layer:
                required.add(int(layer[1]))
    descriptors = list(f["probes"].values())
    for i in required:
        phases = {
            d.get("phase")
            for d in descriptors
            if d["kind"] == f["model"] and d["module"] == f"diffusion_model.{family}.{i}"
        }
        need({"first", "last"} <= phases, f"missing first/last fixed input for block {i}")
    actual = {(d["module"], d.get("slice", [0])[0]) for d in descriptors if d.get("response")}
    need(responses <= actual, "missing nonzero response probe for an expected LoRA slice")
    return {"base:" + k for k, d in f["probes"].items() if d.get("response")}


def dispatch_complete(f, rows, executed, *, direct_covered=False):
    actual = {}
    for row in rows:
        if row["backend"] in ACCEL_BACKENDS:
            target = row["target"].split("+", 1)[0]
            if target.endswith(".situ") and row["backend"] != "triton_fused":
                return False
            if target.endswith((".norm1", ".norm2")) and row["backend"] == "pytorch_fused":
                return False
            if "@" in target:
                oracle = f["adapters"].get(target.removeprefix("diffusion_model."))
                if (
                    oracle is None
                    or row.get("adapter") != oracle
                    or row["target"] != f"{target}+{oracle['width']}"
                ):
                    return False
            actual[target] = actual.get(target, 0) + row["calls"]
        else:
            return False
    expected = {}
    if f["candidate"].get("bypass"):
        expected.update({"diffusion_model." + k: v for k, v in f["targets"].get("lora", {}).items()})
    if f["candidate"].get("h3_norm") and f["model"] == "h3":
        for i, branches in enumerate(executed):
            for norm in ("norm1", "norm2"):
                expected[f"diffusion_model.blocks.{i}.{norm}"] = sum(branches.values())
    if f["model"] == "moss" and f["candidate"].get("moss_situ", f["candidate"].get("bypass", False)):
        for target in f["targets"].get("lora", {}):
            match = re.fullmatch(r"layers\.(\d+)\.proj\.ffn_down@\d+:\d+", target)
            if match:
                i = int(match[1])
                expected[f"diffusion_model.layers.{i}.situ"] = sum(executed[i].values())
    return actual == expected and (bool(expected) or (direct_enabled(f) and direct_covered))


def need(test, message):
    if not test:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate(f):
    need(f["model"] in ("moss", "h3") and f["mode"] in ("warm_bare", "warm_lora", "cold_png"), "unknown cell")
    need(
        len(f["seeds"]) == len(set(f["seeds"])) == 6 and all(type(s) is int for s in f["seeds"]),
        "six independent seeds required",
    )
    steps = {"moss": 50, "h3": 6}[f["model"]]
    grid = f["sigmas"]
    need(
        len(grid) == steps + 1
        and grid[-1] == 0
        and all(math.isfinite(x) and x > y for x, y in zip(grid, grid[1:])),
        "invalid frozen sigma grid",
    )
    need(len(f["size"]) == 2 and all(type(v) is int and v > 0 for v in f["size"]), "bad PNG dimensions")
    need(
        f["latent_shape"] and all(type(v) is int and v > 0 for v in f["latent_shape"]),
        "expected full latent shape",
    )
    need(f["probes"] and isinstance(f["probes"], dict), "missing frozen block probes")
    need(
        set(f["features"]) <= set(FEATURES) and len(set(f["features"])) == len(f["features"]),
        "unknown L4 feature",
    )
    need(f["mode"] != "warm_lora" or "lora" in f["features"], "missing LoRA requirement")
    need(f["model"] != "moss" or "slg22" in f["features"], "MOSS Base requires SLG 22")
    for feature in f["features"]:
        expected = f["targets"][feature]
        need(
            expected and all(type(n) is int and n > 0 for n in expected.values()),
            "missing expected " + feature,
        )
    need(set(f["adapters"]) == set(f["targets"].get("lora", {})), "missing native adapter signatures")
    for sig in f["adapters"].values():
        need(
            sig["dtype"] in ("torch.float32", "torch.bfloat16")
            and all(type(sig[k]) is int and sig[k] > 0 for k in ("rank", "width"))
            and math.isfinite(sig["scale"])
            and sig["scale"] != 0,
            "invalid native LoRA branch/geometry/scale",
        )
    need(type(f["nfe"]) is int and f["nfe"] >= steps, "missing expected DiT calls")
    if f["model"] == "h3":
        need(
            grid
            == [
                1.0,
                0.9675236940383911,
                0.8875485062599182,
                0.75,
                0.5327739119529724,
                0.23200887441635132,
                0.0,
            ],
            "wrong six-head PDD grid",
        )
    need(
        f["assets"]
        and all(isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s) for s in f["assets"].values()),
        "unfrozen assets",
    )
    if direct_enabled(f):
        targets = f.get("direct_targets")
        need(
            isinstance(targets, dict)
            and targets
            and all(
                p in f["assets"]
                and Path(p).suffix.lower() == ".safetensors"
                and type(v["bytes"]) is int
                and v["bytes"] >= 256 << 20
                and type(v["calls"]) is int
                and v["calls"] > 0
                for p, v in targets.items()
            ),
            "missing frozen stock direct-load targets",
        )
    probe_plan(f)


def rel_l2(ref, cand):
    need(
        ref.shape == cand.shape and ref.dtype == cand.dtype and ref.numel() and ref.is_floating_point(),
        "L1 shape/dtype",
    )
    r, c = ref.double(), cand.double()
    need(torch.isfinite(r).all() and torch.isfinite(c).all(), "L1 nonfinite")
    norm, err = r.norm().item(), (r - c).norm().item()
    return err / norm if norm else (0.0 if err == 0 else math.inf)


def cosine(ref, cand):
    need(ref.shape == cand.shape and ref.dtype == cand.dtype and ref.is_floating_point(), "L2 shape/dtype")
    r, c = ref.double().flatten(), cand.double().flatten()
    norm = r.norm().item() * c.norm().item()
    need(norm > 0 and math.isfinite(norm), "L2 nonfinite or zero norm")
    value = (r @ c).item() / norm
    need(math.isfinite(value), "L2 nonfinite cosine")
    return max(-1.0, min(1.0, value))  # a rounded dot/norm ratio may exceed 1 by a few ulps


def png(path, size):
    with Image.open(path) as im:
        need(
            im.format == "PNG" and im.mode == "RGB" and im.size == tuple(size) and im.n_frames == 1,
            "L3 requires full-resolution RGB8 PNG",
        )
        # Pillow can expose a 16-bit RGB PNG as 8-bit. Verify IHDR as well.
        with path.open("rb") as f:
            need(f.read(26)[24:26] == bytes((8, 2)), "not RGB8 IHDR")
        profile = tuple(
            im.info.get(k) for k in ("icc_profile", "srgb", "gamma", "chromaticity", "transparency")
        )
        return np.array(im), profile


def psnr(ref, cand):
    need(ref[0].shape == cand[0].shape and ref[1] == cand[1], "L3 size/color interpretation")
    mse = np.square(ref[0].astype(np.float64) - cand[0]).mean()
    return math.inf if mse == 0 else 10 * math.log10(255**2 / mse)


def ratio(pre, cand, post):
    need(
        all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in (pre, cand, post)),
        "invalid duration",
    )
    drift = abs(pre - post) / ((pre + post) / 2)
    return drift, None if drift > 0.02 else min(pre, post) / cand


def aggregate(states):
    return FAIL if FAIL in states else (PASS if states and all(s == PASS for s in states) else NT)


def verify(run, fixtures=None, *, _sealing_journal=False):
    root = Path(run)
    gate = {k: NT for k in ("protocol", "drift", "L1", "L2", "L3", "L4", "speed")}
    results, issues, scores = [], [], []
    summary = dict(
        cell=None,
        status=NT,
        scoped_status=NT,
        gates=gate,
        triplets=results,
        issues=issues,
        median_speedup=None,
        timing_p95_s=None,
    )

    def flag(key, message):
        gate[key] = FAIL
        issues.append(message)

    try:
        if not (root / "fixtures.json").is_file():
            return summary
        spec = json.loads((root / "fixtures.json").read_text())
        if fixtures is not None:
            need(json.loads(Path(fixtures).read_text()) == spec, "different preregistered fixture")
        validate(spec)
        summary["cell"] = spec["cell"]
        if not (root / "env.json").exists():
            return summary
        if (root / "failure.json").exists():
            flag("protocol", f"arm execution failed: {json.loads((root / 'failure.json').read_text())}")
        env = json.loads((root / "env.json").read_text())
        need(
            env["capability"] in ([12, 0], [12, 1])
            and env["torch_cuda"]
            and env["float32_matmul_precision"] == "highest",
            "non-target device/precision",
        )
        need(
            env["fixture_sha256"] == sha(root / "fixtures.json") and env["assets"] == spec["assets"],
            "fixture/asset fingerprint mismatch",
        )
        slots = [f"{i:02d}-{role}" for i in range(6) for role in ROLES]
        tables = []
        for filename in ("timings.jsonl", "coverage.jsonl", "quality.jsonl"):
            path = root / filename
            if filename == "quality.jsonl" and not path.exists():
                path = root / "quality.journal.jsonl"  # raw hashes, including interrupted runs
            rows = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
            need(
                [r["id"] for r in rows] == slots[: len(rows)],
                f"{filename}: duplicate, missing, or out-of-order arm",
            )
            tables.append(rows)
        complete = all(len(t) == 18 for t in tables) and (
            _sealing_journal or (root / "quality.jsonl").is_file()
        )
        checked = 0
        inodes = set()
        noise_panel = set()
        feature_status = {k: NT for k in FEATURES}
        summary["features"] = feature_status
        for i in range(6):
            group = []
            for j, role in enumerate(ROLES):
                ix = 3 * i + j
                if any(ix >= len(t) for t in tables):
                    break
                timing, cov, evidence = (t[ix] for t in tables)
                ident = slots[ix]
                arm = "cand" if role == "cand" else "ctl"
                need(
                    all(
                        row["arm"] == arm and row["seed"] == spec["seeds"][i]
                        for row in (timing, cov, evidence)
                    ),
                    f"{ident}: arm/seed mismatch",
                )
                need(
                    timing["sigmas"] == spec["sigmas"]
                    and timing["nfe"] == spec["nfe"]
                    and timing["step_ids"] == list(range(len(spec["sigmas"]) - 1))
                    and timing["steps"] == len(spec["sigmas"]) - 1
                    and math.isfinite(timing["wall_s"])
                    and timing["wall_s"] > 0,
                    f"{ident}: grid, steps, NFE or timer mismatch",
                )
                events = timing["dit_events_ms"]
                need(
                    len(events) == timing["nfe"]
                    and all(math.isfinite(v) and v > 0 for v in events)
                    and sum(events) == timing["gpu_ms"],
                    f"{ident}: invalid DiT events",
                )
                if spec["model"] == "h3":
                    need(
                        timing["pdd_spans"] == [[k, k + 1] for k in range(6)],
                        f"{ident}: PDD head span mismatch",
                    )
                if spec["mode"] == "cold_png":
                    need(
                        timing["cold_png_s"]
                        == (timing["png_complete_ns"] - timing["process_started_ns"]) * 1e-9
                        and timing["cold_png_s"] >= timing["wall_s"],
                        f"{ident}: wrong cold process/PNG boundary",
                    )
                metric = timing["cold_png_s"] if spec["mode"] == "cold_png" else timing["gpu_ms"] / 1000
                need(
                    math.isfinite(metric) and metric > 0 and timing["seconds"] == metric,
                    f"{ident}: wrong timing boundary",
                )
                work = timing["work"]
                need(timing["block_calls"] == block_calls(spec), f"{ident}: altered block/branch execution")
                need(
                    all(
                        isinstance(work.get(k), str) and re.fullmatch("[0-9a-f]{64}", work[k])
                        for k in ("noise", "conditioning", "initial_latent")
                    ),
                    f"{ident}: missing work fingerprint",
                )
                dispatch = cov["dispatch"]
                if cov["adapters"] != spec["adapters"]:
                    feature_status["lora"] = FAIL
                    flag("L4", f"{ident}: native LoRA branch/geometry/scale changed")
                need(
                    all(
                        r["backend"] in (*ACCEL_BACKENDS, "fallback")
                        and type(r["calls"]) is int
                        and r["calls"] > 0
                        for r in dispatch
                    ),
                    f"{ident}: invalid dispatch counts",
                )
                direct_covered = False
                if direct_enabled(spec):
                    expected_loads = Counter(
                        {(p, v["bytes"]): v["calls"] for p, v in spec["direct_targets"].items()}
                    )
                    try:
                        loads = cov.get("loads", [])
                        direct_covered = (
                            load_counts(loads, "stock" if arm == "ctl" else "direct") == expected_loads
                        )
                        direct_covered = direct_covered and all(
                            timing["process_started_ns"] <= r["completed_ns"] <= timing["png_complete_ns"]
                            for r in loads
                        )
                    except ValueError:
                        direct_covered = False
                    if not direct_covered:
                        flag("L4", f"{ident}: missing, late, extra or fallback model loads")
                else:
                    need(not cov.get("loads"), f"{ident}: unrequested loader")
                if arm == "ctl":
                    need(not dispatch, f"{ident}: candidate op in stock control")
                elif not dispatch_complete(
                    spec, dispatch, timing["block_calls"], direct_covered=direct_covered
                ):
                    flag("L4", f"{ident}: missing or incomplete accelerated calls")
                for k in spec["features"]:
                    observed = cov["features"].get(k, {})
                    if observed != spec["targets"][k] or not all(
                        type(v) is int and v > 0 for v in observed.values()
                    ):
                        feature_status[k] = FAIL
                        flag("L4", f"{ident}: missing/extra/wrong nonzero {k} coverage")
                    elif feature_status[k] != FAIL:
                        feature_status[k] = PASS
                folder = root / ident
                for filename in FILES:
                    path = folder / filename
                    stat = path.stat()
                    inode = (stat.st_dev, stat.st_ino)
                    need(
                        not path.is_symlink()
                        and path.resolve().parent == folder.absolute()
                        and inode not in inodes,
                        f"{ident}: repeated/aliased evidence {filename}",
                    )
                    inodes.add(inode)
                    need(sha(path) == evidence["sha256"][filename], f"{ident}: altered {filename}")
                blocks = load_file(str(folder / FILES[0]))
                lat = load_file(str(folder / FILES[1]))
                need(set(blocks) == set(spec["probes"]) | probe_plan(spec), f"{ident}: wrong L1 probe set")
                for k, d in spec["probes"].items():
                    if d.get("response") and torch.equal(blocks[k], blocks["base:" + k]):
                        feature_status["lora"] = FAIL
                        flag("L4", f"{ident}: zero observed LoRA response for {k}")
                need(
                    set(lat) == {"latent"} and list(lat["latent"].shape) == spec["latent_shape"],
                    f"{ident}: wrong latent",
                )
                group.append((metric, work, blocks, lat["latent"], png(folder / FILES[2], spec["size"])))
            if not group:
                continue
            need(all(g[1] == group[0][1] for g in group), f"triplet {i}: different inputs/branches")
            need(group[0][1]["noise"] not in noise_panel, f"triplet {i}: reused another seed's noise")
            noise_panel.add(group[0][1]["noise"])
            drift, score = ratio(*(g[0] for g in group)) if len(group) == 3 else (None, None)
            item = dict(seed=spec["seeds"][i], drift=drift, speedup=score, comparisons={})
            results.append(item)
            if len(group) == 3:
                checked += 1
                if score is None:
                    flag("drift", f"triplet {i}: VOID (>2%); all three raw arms retained")
                else:
                    scores.append(score)
            for a, b in ((0, 2), (0, 1), (2, 1)):  # both controls and their independent stability
                if max(a, b) >= len(group):
                    continue
                r, c = group[a], group[b]
                l1 = max(rel_l2(r[2][k], c[2][k]) for k in r[2])
                l2, l3 = cosine(r[3], c[3]), psnr(r[4], c[4])
                pair = f"{ROLES[a]}:{ROLES[b]}"
                item["comparisons"][pair] = dict(
                    max_relL2=l1 if math.isfinite(l1) else "inf",
                    cosine=l2,
                    psnr_db=l3 if math.isfinite(l3) else "inf",
                )
                for key, ok in (("L1", l1 <= 1e-3), ("L2", l2 >= 0.9998), ("L3", l3 >= 42.0)):
                    if not ok:
                        flag(key, f"triplet {i} {pair}: {key} below gate")
        if complete and checked == 6:
            for k in ("protocol", "drift", "L1", "L2", "L3"):
                if gate[k] != FAIL:
                    gate[k] = PASS
            if gate["L4"] != FAIL:
                gate["L4"] = aggregate(list(feature_status.values()))
            if len(scores) == 6:
                med = statistics.median(scores)
                summary["median_speedup"] = med
                summary["timing_p95_s"] = {
                    role: float(np.percentile([t["seconds"] for t in tables[0][j::3]], 95))
                    for j, role in enumerate(ROLES)
                }
                gate["speed"] = PASS if med >= (2.0 if spec["mode"] == "cold_png" else 1.5) else FAIL
            else:
                gate["speed"] = FAIL
            selected = [feature_status[k] for k in spec["features"]]
            scoped_l4 = FAIL if gate["L4"] == FAIL else aggregate(selected) if selected else PASS
            summary["scoped_status"] = aggregate([v for k, v in gate.items() if k != "L4"] + [scoped_l4])
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        IndexError,
        OverflowError,
        SafetensorError,
    ) as exc:
        flag("protocol", str(exc))
    summary["status"] = aggregate(list(gate.values()))
    if summary["status"] == FAIL:
        summary["scoped_status"] = FAIL
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--fixtures", type=Path)
    a = ap.parse_args()
    report = verify(a.run, a.fixtures)
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit({PASS: 0, FAIL: 1, NT: 2}[report["status"]])
