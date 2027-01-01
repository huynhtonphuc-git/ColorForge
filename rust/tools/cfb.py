"""CFB: the small named-array container the Rust app reads (crates/core/src/cfb.rs).
Layout: b"CFB1", u32 header length, JSON header {"meta": {...}, "arrays": {name: [dtype, shape, offset]}}, then little-endian array data."""
import json
import struct
from pathlib import Path

import numpy as np

KINDS = {"float16": "f2", "float32": "f4", "float64": "f8", "uint16": "u2", "uint8": "u1", "int32": "i4"}


def write(path, arrays, meta=None):
    head = {}; body = b""
    for name, a in arrays.items():
        a = np.ascontiguousarray(a); body += b"\0" * (-len(body) % 8)
        head[name] = [KINDS[a.dtype.name], list(a.shape), len(body)]; body += a.astype(a.dtype.newbyteorder("<")).tobytes()
    h = json.dumps(dict(meta=meta or {}, arrays=head)).encode(); h += b" " * (-(len(h) + 8) % 8)
    Path(path).parent.mkdir(parents=True, exist_ok=True); Path(path).write_bytes(b"CFB1" + struct.pack("<I", len(h)) + h + body)


def read(path):
    """-> ({name: array}, meta)"""
    b = Path(path).read_bytes(); n = int.from_bytes(b[4:8], "little"); head = json.loads(b[8:8 + n]); body = memoryview(b)[8 + n:]
    return {k: np.frombuffer(body, "<" + t, int(np.prod(s)), o).reshape(s) for k, (t, s, o) in head["arrays"].items()}, head["meta"]
