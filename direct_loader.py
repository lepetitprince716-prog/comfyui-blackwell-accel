"""Opt-in Linux safetensors reader. File data is never mapped on the direct arm.

load_safetensors_direct returns a state dict with .metadata and .receipt. Only the
optional mincore observation maps the file's address range; it never touches its pages.
The reusable host buffer is the only payload staging, including for CUDA destinations.
"""

import argparse
from contextlib import contextmanager
from contextvars import ContextVar
import ctypes
import errno
from functools import wraps
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import struct
import sys
from threading import Lock
from time import perf_counter

from safetensors import safe_open
from safetensors.torch import load_file
import torch

if __package__ in (None, ""):
    from span_loader import direct_span
else:
    from .span_loader import direct_span

MIN_BYTES = 256 << 20
CHUNK = 16 << 20
ALIGN = 4096
DTYPES = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "C64": torch.complex64,
    "U64": torch.uint64,
    "U32": torch.uint32,
    "U16": torch.uint16,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


class LoadedTensors(dict):
    """Compatible with safetensors.torch.load_file; metadata is not a fake tensor key."""

    def __init__(self, values, metadata, receipt):
        super().__init__(values)
        self.metadata = metadata
        self.receipt = receipt


def _direct_supported():
    return (
        sys.platform.startswith("linux")
        and sys.byteorder == "little"
        and hasattr(os, "O_DIRECT")
        and hasattr(os, "preadv")
    )


def _resident_bytes(path):
    if not sys.platform.startswith("linux"):
        return None
    try:
        # Linux may return artificial all-resident bits for a non-owned, non-writable file.
        if path.stat().st_uid != os.geteuid() and not os.access(path, os.W_OK):
            return None
        with path.open("rb", buffering=0) as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as region:
            pages = (len(region) + mmap.PAGESIZE - 1) // mmap.PAGESIZE
            vec = (ctypes.c_ubyte * pages)()
            addr = ctypes.addressof(ctypes.c_char.from_buffer(region))
            status = ctypes.CDLL(None).mincore(ctypes.c_void_p(addr), ctypes.c_size_t(len(region)), vec)
            if status == 0:
                # mincore only specifies the low bit. No iteration over the mapped file.
                import numpy as np

                return int((np.ctypeslib.as_array(vec) & 1).sum()) * mmap.PAGESIZE
    except (AttributeError, ValueError, OSError, OverflowError, MemoryError):
        pass
    return None


def _bounce(chunk):
    buf = bytearray(chunk + 3 * ALIGN)
    return buf, -ctypes.addressof(ctypes.c_char.from_buffer(buf)) % ALIGN


def cold_asset_sha(path):
    """Keep the mandatory full-file SHA check WITHOUT first putting the model in GB10's page cache."""
    from contextlib import nullcontext

    path = Path(path)
    if _direct_supported() and path.suffix.lower() == ".safetensors" and path.stat().st_size >= MIN_BYTES:
        try:
            fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
            try:
                size = os.fstat(fd).st_size
                buf, pad = _bounce(min(CHUNK, size))
                digest = hashlib.sha256()
                for lo in range(0, size, CHUNK):
                    with direct_span(fd, buf, pad, lo, min(lo + CHUNK, size), size, ALIGN, nullcontext) as (
                        v,
                        _,
                    ):
                        digest.update(v)
                return digest.hexdigest()
            finally:
                os.close(fd)
        except OSError as exc:
            if exc.errno not in (errno.EINVAL, errno.EOPNOTSUPP):
                raise
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _unique(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"duplicate safetensors header key: {k}")
        obj[k] = v
    return obj


def _plan(raw, payload):
    # Validate the ENTIRE header before allocating even the first destination tensor.
    if not raw.startswith(b"{"):
        raise ValueError("invalid safetensors header")
    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    metadata = obj.pop("__metadata__", None)
    if metadata is not None and not (
        isinstance(metadata, dict) and all(isinstance(v, str) for v in metadata.values())
    ):
        raise ValueError("invalid safetensors metadata")
    spans = []
    for key, spec in obj.items():
        shape, offsets = spec["shape"], spec["data_offsets"]
        dtype = DTYPES.get(spec["dtype"])
        if dtype is None:
            raise ValueError(f"{key}: unsupported safetensors dtype {spec['dtype']}")
        if (
            not isinstance(shape, list)
            or any(type(i) is not int or not 0 <= i <= sys.maxsize for i in shape)
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(type(i) is int for i in offsets)
        ):
            raise ValueError(f"{key}: invalid shape/offsets")
        a, b = offsets
        if not 0 <= a <= b <= payload or b - a != math.prod(shape) * dtype.itemsize:
            raise ValueError(f"{key}: tensor byte length mismatch")
        spans.append((a, b, key, shape, dtype))
    spans.sort()
    end = 0
    for a, b, key, _, _ in spans:
        if a != end:
            raise ValueError(f"{key}: overlapping or gapped payload")
        end = b
    if end != payload:
        raise ValueError("incomplete safetensors payload")
    return spans, metadata


def _direct_tensors(path, device, chunk, receipt):
    start = perf_counter()
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    try:
        stat = os.fstat(fd)
        size = stat.st_size
        if size < 10:
            raise ValueError("truncated safetensors header")
        chunk = min(chunk, size)
        buffer, pad = _bounce(chunk)
        receipt["open_s"] = perf_counter() - start

        @contextmanager
        def read_timer(_):
            t = perf_counter()
            try:
                yield
            finally:
                receipt["read_s"] += perf_counter() - t

        def span(lo, hi):
            return direct_span(fd, buffer, pad, lo, hi, size, ALIGN, read_timer)

        with span(0, 8) as (view, _):
            (n,) = struct.unpack("<Q", view)
        if not 2 <= n <= min(100_000_000, size - 8):
            raise ValueError("invalid safetensors header length")
        head = bytearray(n)
        for i in range(0, n, chunk):
            with span(8 + i, 8 + min(i + chunk, n)) as (view, _):
                head[i : i + len(view)] = view
        base = n + 8
        spans, metadata = _plan(head, size - base)
        del head
        tensors = {k: torch.empty(shape, dtype=dtype, device=device) for _, _, k, shape, dtype in spans}
        payloads = [(a, b, tensors[k].reshape(-1).view(torch.uint8)) for a, b, k, _, _ in spans if a < b]
        j = 0
        # One sequential read per window, even when it contains hundreds of tiny tensors.
        pos = base
        while pos < size:
            end = min(size, pos + chunk)
            if end < size and chunk >= ALIGN:
                end -= end % ALIGN
            with span(pos, end) as (view, _):
                src = torch.frombuffer(view, dtype=torch.uint8)
                t = perf_counter()
                cur = pos
                while cur < end:
                    a, b, dst = payloads[j]
                    stop = min(end, base + b)
                    # A blocking copy on the current CUDA stream is intentional: the next read
                    # overwrites this exact memory. No model-sized CPU mirror for device=cuda.
                    dst[cur - base - a : stop - base - a].copy_(
                        src[cur - pos : stop - pos], non_blocking=False
                    )
                    cur = stop
                    if cur == base + b:
                        j += 1
                receipt["copy_s"] += perf_counter() - t
                del src
            pos = end
        after = os.fstat(fd)
        if (after.st_size, after.st_mtime_ns) != (size, stat.st_mtime_ns) or j != len(payloads):
            raise OSError("file changed or incomplete during direct load")
        receipt.update(bytes=size, payload_bytes=size - base)
        return tensors, metadata
    finally:
        os.close(fd)


def _stock(path, device):
    data = load_file(str(path), device=str(device))
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return data, f.metadata()


def _load(path, device, min_bytes, chunk, require_direct, stock):
    start = perf_counter()
    path, device = Path(path), torch.device(device)
    if path.suffix.lower() != ".safetensors" or device.type not in ("cpu", "cuda"):
        raise ValueError("expected a .safetensors file and cpu or cuda device")
    if chunk < 1 or min_bytes < 0:
        raise ValueError("invalid chunk_bytes or min_bytes")
    size = path.stat().st_size
    before = _resident_bytes(path)
    r = dict(
        path=str(path.resolve()),
        device=str(device),
        bytes=size,
        open_s=0.0,
        read_s=0.0,
        copy_s=0.0,
        arm="fallback",
        o_direct_used=False,
        mincore_before_bytes=before,
    )
    reason = (
        "below min_bytes"
        if size < min_bytes
        else "Linux O_DIRECT/preadv unavailable"
        if not _direct_supported()
        else ""
    )
    if not reason:
        try:
            data, metadata = _direct_tensors(path, device, chunk, r)
            r.update(arm="direct", o_direct_used=True)
        except OSError as exc:
            if require_direct or exc.errno not in (errno.EINVAL, errno.EOPNOTSUPP):
                raise
            reason = str(exc)
    if reason:
        if require_direct:
            raise OSError(errno.EOPNOTSUPP, reason)
        # Outside the exception handler: a partial direct result cannot stay alive via its traceback.
        t = perf_counter()
        data, metadata = stock(path, device)
        r.update(reason=reason, stock_s=perf_counter() - t, open_s=None, read_s=None, copy_s=None)
    after = _resident_bytes(path)
    r.update(
        mincore_after_bytes=after,
        mincore_delta_bytes=None if before is None or after is None else after - before,
        total_s=perf_counter() - start,
        tensor_count=len(data),
    )
    return LoadedTensors(data, metadata, r)


def load_safetensors_direct(
    path, device="cpu", *, min_bytes=MIN_BYTES, chunk_bytes=CHUNK, require_direct=False
):
    return _load(path, device, min_bytes, chunk_bytes, require_direct, _stock)


def _emit(sink, row):
    if callable(sink):
        sink(row)
    elif isinstance(sink, list):
        sink.append(row)
    elif sink is not None:
        with Path(sink).open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")


_options = ContextVar("blackwell_comfy_loader", default=None)
_lock = Lock()
_users = 0
_wrapper = None


def _wrap(original):
    @wraps(original)
    def wrapped(ckpt, safe_load=False, device=None, return_metadata=False, **kwargs):
        opts = _options.get()
        if (
            opts is None
            or kwargs
            or not isinstance(ckpt, (str, os.PathLike))
            or type(safe_load) is not bool
            or type(return_metadata) is not bool
            or not os.fspath(ckpt).lower().endswith(".safetensors")
            or torch.device(device or "cpu").type not in ("cpu", "cuda")
        ):
            return original(ckpt, safe_load, device, return_metadata, **kwargs)
        min_bytes, sink, direct = opts
        path = Path(ckpt)
        size = path.stat().st_size
        if size < min_bytes:
            return original(ckpt, safe_load, device, return_metadata)
        if not direct:
            before = _resident_bytes(path)
            t = perf_counter()
            result = original(ckpt, safe_load, device, return_metadata)
            elapsed = perf_counter() - t
            after = _resident_bytes(path)
            _emit(
                sink,
                dict(
                    path=str(path.resolve()),
                    bytes=size,
                    arm="stock",
                    o_direct_used=False,
                    total_s=elapsed,
                    mincore_before_bytes=before,
                    mincore_after_bytes=after,
                    mincore_delta_bytes=None if before is None or after is None else after - before,
                ),
            )
            return result

        def native(_path, _device):
            return original(ckpt, safe_load, device, True)

        result = _load(path, device or "cpu", min_bytes, CHUNK, False, native)
        if result.receipt["o_direct_used"]:
            try:
                import comfy.storage

                comfy.storage.annotate_state_dict(result, ckpt)
            except (ImportError, AttributeError):
                pass
            # v0.46's AIMDO loader returns {} rather than None for an absent metadata section.
            try:
                import comfy.memory_management

                if result.metadata is None and getattr(comfy.memory_management, "aimdo_enabled", False):
                    result.metadata = {}
            except ImportError:
                pass
        _emit(sink, result.receipt)
        return (result, result.metadata) if return_metadata else result

    return wrapped


@contextmanager
def _comfy_scope(min_bytes, stats_out, *, direct):
    """Install once, scope behavior to this context. Unrelated threads call the original."""
    import comfy.utils

    global _users, _wrapper
    if min_bytes < 0:
        raise ValueError("invalid min_bytes")
    sink = [] if stats_out is None else stats_out
    with _lock:
        if not _users:
            _wrapper = _wrap(comfy.utils.load_torch_file)
            comfy.utils.load_torch_file = _wrapper
        elif comfy.utils.load_torch_file is not _wrapper:
            raise RuntimeError("another extension replaced the active Comfy loader")
        _users += 1
    token = _options.set((min_bytes, sink, direct))
    try:
        yield sink
    finally:
        _options.reset(token)
        with _lock:
            _users -= 1
            if not _users:
                if comfy.utils.load_torch_file is _wrapper:
                    comfy.utils.load_torch_file = _wrapper.__wrapped__
                _wrapper = None


def patch_comfy_direct_loader(min_bytes=MIN_BYTES, stats_out=None):
    return _comfy_scope(min_bytes, stats_out, direct=True)


def _verify_stock(path, data):
    with safe_open(str(path), framework="pt", device="cpu") as stock:
        if set(stock.keys()) != set(data) or stock.metadata() != data.metadata:
            raise ValueError("stock keys or metadata differ")
        for k in stock.keys():
            a, b = data[k], stock.get_tensor(k)
            if a.shape != b.shape or a.dtype != b.dtype:
                raise ValueError(f"{k}: shape or dtype differs")
            left, right = (t.reshape(-1).view(torch.uint8) for t in (a, b))
            for i in range(0, left.numel(), CHUNK):
                if not torch.equal(left[i : i + CHUNK].cpu(), right[i : i + CHUNK]):
                    raise ValueError(f"{k}: payload differs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--verify-stock", action="store_true")
    parser.add_argument("--require-direct", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--min-bytes", type=int, default=MIN_BYTES)
    parser.add_argument("--chunk-bytes", type=int, default=CHUNK)
    args = parser.parse_args()
    value = load_safetensors_direct(
        args.file,
        args.device,
        min_bytes=args.min_bytes,
        chunk_bytes=args.chunk_bytes,
        require_direct=args.require_direct,
    )
    if args.verify_stock:
        _verify_stock(args.file, value)
        value.receipt["stock_byte_parity"] = "PASS"
    print(json.dumps(value.receipt, indent=2, allow_nan=False))
