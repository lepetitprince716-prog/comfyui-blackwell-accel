"""Read-only, bounded staging diagnostic; NOT an end-to-end cold-load benchmark.

Run one arm per fresh process. Cache state is supplied by the operator; this
tool never evicts OS caches. Disk-service time for mmap is not observable
separately from faults. Linux read_bytes is a process I/O counter, not a timer.
"""

import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
import ctypes
import errno
import hashlib
import json
import mmap
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

import numpy as np
import torch


def _counters():
    minor = major = physical = None
    total = logical = None
    if os.name == "posix":
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF)
        minor, major = usage.ru_minflt, usage.ru_majflt
        total = minor + major
    elif os.name == "nt":
        import psutil  # ComfyUI dependency; Windows does not split soft/hard faults here

        proc = psutil.Process()
        total = proc.memory_info().num_page_faults
        logical = proc.io_counters().read_bytes
    if sys.platform.startswith("linux"):
        try:
            physical = int(
                dict(line.split(": ") for line in Path("/proc/self/io").read_text().splitlines())[
                    "read_bytes"
                ]
            )
        except (OSError, KeyError):
            pass
    return dict(
        page_faults=total,
        minor_faults=minor,
        major_faults=major,
        os_read_bytes=physical,
        logical_read_bytes=logical,
    )


def _layout(path):
    size = path.stat().st_size
    with path.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError("truncated header")
        (n,) = struct.unpack("<Q", prefix)
        if not 2 <= n <= min(size - 8, 100_000_000):
            raise ValueError("invalid header length")
        header = json.loads(f.read(n))
    spans = sorted(
        (s["data_offsets"][0], s["data_offsets"][1], k) for k, s in header.items() if k != "__metadata__"
    )
    end = 0
    for a, b, _ in spans:
        if a != end or b < a:
            raise ValueError("unordered/overlapping/gapped payload")
        end = b
    if not spans or 8 + n + end != size:
        raise ValueError("incomplete payload")
    return 8 + n, spans


@contextmanager
def direct_span(fd, buffer, pad, pos, end, size, alignment, stage):
    lo = pos // alignment * alignment
    length = (end - lo + alignment - 1) // alignment * alignment
    with memoryview(buffer)[pad : pad + length] as dst:
        with stage("direct_read"):
            got = os.preadv(fd, [dst], lo)
        if got != min(length, size - lo):
            raise OSError(f"short direct read at {lo}: {got}")
        with dst[pos - lo : end - lo] as view:
            yield view, got


def diagnose(path, arm, *, chunk=64 << 20, alignment=4096, device="cpu", cache_state="uncontrolled"):
    path = Path(path)
    if (
        path.suffix.lower() not in (".safetensors", ".sft")
        or chunk < 1
        or alignment < 1
        or alignment & (alignment - 1)
    ):
        raise ValueError("expected a safetensors file, positive span and power-of-two alignment")
    if arm not in ("safetensors", "comfy", "mmap", "direct"):
        raise ValueError("unknown arm")
    if arm == "direct" and not (
        sys.platform.startswith("linux") and hasattr(os, "O_DIRECT") and hasattr(os, "preadv")
    ):
        return dict(arm=arm, status="NOT_TESTED", reason="Linux O_DIRECT/preadv required")
    target = torch.device(device)
    if target.type not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    stages = defaultdict(dict)

    @contextmanager
    def stage(key):
        before = _counters()
        start = time.perf_counter_ns()
        yield
        elapsed = time.perf_counter_ns() - start
        dest = stages[key]
        dest["ns"] = dest.get("ns", 0) + elapsed
        for k, value in _counters().items():
            dest[k] = None if value is None or before[k] is None else dest.get(k, 0) + value - before[k]

    with stage("header"):
        base, spans = _layout(path)
    payload = spans[-1][1]
    scratch = np.empty(min(chunk, payload), dtype=np.uint8)
    digest = hashlib.sha256()
    copied = io_returned = chunks = 0

    def consume(src, mapped):
        nonlocal copied, chunks
        n = len(src)
        if not n:
            return
        raw = np.frombuffer(src, dtype=np.uint8, count=n)
        if mapped:
            with stage("mapped_first_touch"):
                # Force demand paging before measuring the separate staging copy.
                int(raw[:: mmap.PAGESIZE].sum(dtype=np.uint64)) + int(raw[-1])
        with stage("cpu_copy"):
            np.copyto(scratch[:n], raw)
        if target.type == "cuda":
            with stage("gpu_materialization"):
                tensor = torch.from_numpy(scratch[:n]).to(target)
                torch.cuda.synchronize(target)
                del tensor
        with stage("integrity"):
            digest.update(scratch[:n])
        copied += n
        chunks += 1

    if target.type == "cuda":
        torch.cuda.synchronize(target)
    try:
        with ExitStack() as stack:
            with stage("open_or_stock_load"):
                if arm in ("comfy", "safetensors"):
                    if arm == "comfy":
                        from comfy.utils import load_torch_file

                        sd = load_torch_file(str(path), safe_load=True, device=torch.device("cpu"))
                    else:
                        from safetensors.torch import load_file

                        sd = load_file(str(path), device="cpu")
                elif arm == "mmap":
                    file = stack.enter_context(path.open("rb"))
                    mapped = stack.enter_context(mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ))
                else:
                    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
                    stack.callback(os.close, fd)
                    buffer = stack.enter_context(mmap.mmap(-1, chunk + 3 * alignment))
                    pad = -ctypes.addressof(ctypes.c_char.from_buffer(buffer)) % alignment
            if arm in ("comfy", "safetensors"):
                if set(sd) != {k for _, _, k in spans}:
                    raise ValueError("stock loader changed tensor set")
                for a, b, k in spans:
                    data = sd[k].reshape(-1).view(torch.uint8).numpy()
                    if data.size != b - a:
                        raise ValueError(f"{k}: storage length mismatch")
                    for i in range(0, b - a, chunk):
                        consume(data[i : i + chunk], True)
            else:
                for pos in range(base, base + payload, chunk):
                    end = min(pos + chunk, base + payload)
                    if arm == "mmap":
                        with memoryview(mapped)[pos:end] as view:
                            consume(view, True)
                    else:
                        with direct_span(fd, buffer, pad, pos, end, base + payload, alignment, stage) as (
                            view,
                            got,
                        ):
                            io_returned += got
                            consume(view, False)
    except OSError as exc:
        if arm == "direct" and exc.errno in (errno.EINVAL, errno.EOPNOTSUPP, errno.EPERM):
            return dict(status="NOT_TESTED", arm=arm, reason=str(exc), alignment=alignment)
        raise
    if copied != payload:
        raise ValueError("incomplete staging")
    return dict(
        status="PASS",
        arm=arm,
        cache_state=cache_state,
        device=str(target),
        alignment=alignment,
        span_bytes=chunk,
        chunks=chunks,
        payload_bytes=copied,
        tensor_count=len(spans),
        sha256=digest.hexdigest(),
        direct_bytes_returned=io_returned if arm == "direct" else None,
        stages=dict(stages),
        scope="bounded payload staging, not model residency or Load-to-PNG",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("file", type=Path)
    ap.add_argument("--arm", default="all", choices=["all", "comfy", "safetensors", "mmap", "direct"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--span-mib", type=int, default=64)
    ap.add_argument("--alignment", type=int, default=4096)
    ap.add_argument("--cache-state", default="uncontrolled")
    a = ap.parse_args()
    if a.arm == "all":
        rows = []
        for arm in ("safetensors", "comfy", "mmap", "direct"):
            proc = subprocess.run(
                [
                    sys.executable,
                    __file__,
                    str(a.file),
                    "--arm",
                    arm,
                    "--span-mib",
                    str(a.span_mib),
                    "--alignment",
                    str(a.alignment),
                    "--device",
                    a.device,
                    "--cache-state",
                    a.cache_state,
                ],
                capture_output=True,
                text=True,
            )
            rows.append(
                json.loads(proc.stdout)
                if proc.returncode == 0
                else dict(arm=arm, status="FAIL", reason=proc.stderr[-2000:])
            )
        keys = {(r["sha256"], r["payload_bytes"]) for r in rows if r["status"] == "PASS"}
        ok = len(keys) == 1 and not any(r["status"] == "FAIL" for r in rows)
        print(json.dumps(dict(integrity="PASS" if ok else "FAIL", arms=rows), indent=2))
        raise SystemExit(0 if ok else 1)
    print(
        json.dumps(
            diagnose(
                a.file,
                a.arm,
                chunk=a.span_mib << 20,
                device=a.device,
                alignment=a.alignment,
                cache_state=a.cache_state,
            ),
            indent=2,
        )
    )
