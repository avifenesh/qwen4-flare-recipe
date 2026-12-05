#!/usr/bin/env python3
"""Print a short content key for the routed-expert tensors of a checkpoint.

Flare caches packed expert weights in the extents directory and reuses them when the layer shapes match, without
looking at the bytes. A re-quantized checkpoint with the same layout would be served with the earlier weights.
export.sh therefore keeps one extents directory per key. Checkpoints with identical experts share a directory.
"""
import hashlib
import json
import struct
import sys
from pathlib import Path


def main(checkpoint: str) -> None:
    tensors = []
    for path in sorted(Path(checkpoint).glob("*.safetensors")):
        with path.open("rb") as handle:
            (size,) = struct.unpack("<Q", handle.read(8))
            header = json.loads(handle.read(size))
        for name, meta in header.items():
            if ".mlp.experts." in name:
                tensors.append((name, meta["dtype"], meta["shape"], path, 8 + size + meta["data_offsets"][0],
                                meta["data_offsets"][1] - meta["data_offsets"][0]))
    if not tensors:
        sys.exit(f"no expert tensors under {checkpoint}")
    digest = hashlib.sha256()
    for name, dtype, shape, path, offset, length in sorted(tensors, key=lambda item: item[0]):
        digest.update(f"{name} {dtype} {shape} {length}\n".encode())
        with path.open("rb") as handle:
            handle.seek(offset)
            while length:
                chunk = handle.read(min(length, 16 << 20))
                if not chunk:
                    sys.exit(f"short read in {path}")
                digest.update(chunk)
                length -= len(chunk)
    print(digest.hexdigest()[:16])


if __name__ == "__main__":
    main(sys.argv[1])
