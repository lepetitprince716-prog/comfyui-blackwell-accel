"""Offline: validate *all* physical matrices before emitting any budget."""

import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLAN = HERE.parents[1] / "ops-20261202/h3_quant_plan_v1/tensor_plan.json"
MOSS = HERE / "tests/moss_base.header.json"
MOSS_SHA = "b823edaa8fbfa67d5594a793a0212e8081922b2e59f7dd25a1a217527f0c9192"
REVIEW_F1 = 93_384
H3_DIMS = {
    "attn.qkv_proj": (21504, 5376),
    "attn.out_proj": (5376, 7168),
    "mlp.fc1": (28672, 5376),
    "mlp.fc2": (5376, 14336),
}
MOSS_DIMS = {
    "proj.qkv": (9216, 3072),
    "proj.o": (3072, 3072),
    "proj.ffn_up_gate": (16384, 3072),
    "proj.ffn_down": (3072, 8192),
}


def require(ok, message):
    if not ok:  # runs under python -O too
        raise ValueError(message)


def checked(h, key, shape, dtype):
    spec = h[key]
    require(
        spec["shape"] == list(shape) and spec["dtype"] == dtype,
        f"{key}: expected {shape} {dtype}, got {spec}",
    )
    a, b = spec["data_offsets"]
    require(
        a >= 0 and b - a == math.prod(shape) * {"I8": 1, "BF16": 2, "F32": 4}[dtype],
        f"{key}: inconsistent byte range",
    )
    return spec["shape"]


def projections(h, prefix, dims, depth, dtype):
    shapes = []
    for suffix, shape in dims.items():
        names = {f"{prefix}.{i}.{suffix}.weight" for i in range(depth)}
        require(
            names == {k for k in h if k.startswith(prefix + ".") and k.endswith("." + suffix + ".weight")},
            f"{prefix}.{suffix}: missing or extra block",
        )
        for name in sorted(names):
            actual = checked(h, name, shape, dtype)
        shapes.append(actual)  # each block was independently checked in both orientations
    return shapes


def check(plan=PLAN, moss=MOSS, expect_h3_sum=93_184):
    sources = json.loads(Path(plan).read_text())["sources"]
    for tag, size, dtype in [("bf16", 40302541134, "BF16"), ("int8", 21047198790, "I8")]:
        src = sources[tag]
        h = src["header"]
        require(src["stat_bytes"] == size, f"wrong H3 {tag} file size")
        hs = projections(h, "blocks", H3_DIMS, 50, dtype)
        checked(h, "adaln_t_table", (1025, 7), "F32")
        for i in range(50):
            checked(h, f"blocks.{i}.adaln_proj.linear.weight", (96768, 7), "F32")
            checked(h, f"blocks.{i}.adaln_proj.linear.bias", (96768,), "F32")
        checked(h, "final_layer.adaln_proj.linear.weight", (10752, 7), "F32")
        checked(h, "final_layer.adaln_proj.linear.bias", (10752,), "F32")
        dimsum = sum(map(sum, hs))
        require(dimsum == expect_h3_sum, f"{tag} header din+dout={dimsum}, requested {expect_h3_sum}")
    blob = Path(moss).read_bytes()
    mh = json.loads(blob)
    ms = projections(mh, "layers", MOSS_DIMS, 42, "I8")
    require(hashlib.sha256(blob).hexdigest() == MOSS_SHA, "unexpected MOSS raw safetensors header")
    qo, qi = ms[0]
    moss_sum = 3 * (qo // 3 + qi) + sum(map(sum, ms[1:]))
    require(moss_sum == 55296, "wrong MOSS six-target LoRA dim sum")
    rows = {}
    for v, t in [(3952, 336), (1536, 336), (3952, 57), (3952, 47)]:
        n = v + t
        lin = 300 * 2 * n * sum(map(math.prod, hs))
        attn = 300 * 4 * hs[1][1] * n * n
        rows[f"h3_{v}_{t}"] = dict(
            linear=lin,
            attention=attn,
            lora=300 * 2 * 16 * n * dimsum,
            ideal_int8_s=lin / 410e12 + attn / 120.4e12,
        )
    for v, pos, neg in [(4056, 200, 62), (4096, 96, 48)]:
        e = 42 * (v + pos) + 41 * (v + neg)
        lin = 2 * e * sum(map(math.prod, ms))
        attn = 4 * qi * (42 * (v + pos) ** 2 + 41 * (v + neg) ** 2)
        rows[f"moss_{v}_per_step"] = dict(
            linear=lin, attention=attn, lora=2 * 8 * e * moss_sum, ideal_all_410_s=(lin + attn) / 410e12
        )
    return dict(
        header_check="PASS",
        h3_dim_sum=dimsum,
        moss_dim_sum=moss_sum,
        f1_claim=REVIEW_F1,
        f1_verdict="FAIL" if REVIEW_F1 != dimsum else "PASS",
        rows=rows,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tensor-plan", type=Path, default=PLAN)
    ap.add_argument("--moss-header", type=Path, default=MOSS)
    ap.add_argument("--expect-h3-sum", type=int, default=93184)
    a = ap.parse_args()
    try:
        print(json.dumps(check(a.tensor_plan, a.moss_header, a.expect_h3_sum), indent=2))
    except (KeyError, OSError, ValueError) as exc:
        ap.exit(1, f"FAIL: {exc}\n")
