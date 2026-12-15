"""Extract a pack's raw PLE table to a standalone file (`--ple-file`).

The pack keeps `per_layer_token_embd.weight` in its `gguf` section.  A standalone copy lets
`--ple-io direct` open a file that nothing maps or reads cached, so Windows keeps
FILE_FLAG_NO_BUFFERING on and its 4 KiB row reads run in parallel (issue #57).  The bytes
are copied verbatim; no re-quantization.

    python tools/convert/extract_ple.py --pack PACK.basalt --out PACK.ple [--tensor NAME]
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from model_file import ModelFile  # noqa: E402

COPY = 32 << 20


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tensor", default="per_layer_token_embd.weight")
    a = ap.parse_args()

    t0 = time.time()
    mf = ModelFile(a.pack)
    meta = json.loads(mf.read("meta").decode("utf-8"))
    t = (meta.get("tensors") or {}).get(a.tensor)
    if not t:
        raise SystemExit(f"{a.pack}: no {a.tensor} in meta.tensors")
    off = int(t["offset"])
    size = int(t["bytes"])
    g_off, g_size, _ = mf.sections["gguf"]
    if off + size > g_size:
        raise SystemExit(f"{a.tensor} runs past the gguf section")
    print(f"{a.tensor}: {size/1e9:.2f} GB at gguf+{off}", flush=True)

    with open(a.pack, "rb") as src, open(a.out, "wb") as dst:
        src.seek(g_off + off)
        left = size
        while left > 0:
            b = src.read(min(COPY, left))
            if not b:
                raise IOError("short read from the pack")
            dst.write(b)
            left -= len(b)
    print(f"wrote {a.out} ({os.path.getsize(a.out)} B) in {time.time()-t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
