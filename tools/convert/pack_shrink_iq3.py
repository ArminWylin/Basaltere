"""Rewrite an IQ3_XXS pack without the BF16 hyper-connection down-matrices the single-GPU loader never reads.

The 0.5.7 loader holds `hc_{attn,ffn}_down/up` as the `hc8` 8-bit copies on one GPU: `layer_plan.cpp` adds those
rows to its skip set and `weights.cpp` adopts the hc8 table.  The BF16 copies in `dense` are therefore dead weight
(162 rows, 679 MiB here).  This tool drops their bytes from the `dense` pool, zeroes their `dense.index` rows, and
packs everything else byte for byte.  It can also append the vision sections from another pack of the same model.

  python tools/convert/pack_shrink_iq3.py --in IQ3.basalt --out IQ3-opt.basalt [--vision-from V3.basalt]

NOTE: the result is a single-GPU pack.  A split keeps the BF16 form by design; this tool's zeroed rows would leave
that path without them, so do not use it for `--gpu-mode split`.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from model_file import ModelFile, ModelWriter  # noqa: E402

ALIGN = 64
HC_DOWN = (".hc_attn_down.weight", ".hc_attn_up.weight", ".hc_ffn_down.weight", ".hc_ffn_up.weight")
HC_SHARED = ("output_hc_down.weight", "output_hc_up.weight")
FIELDS = 19


def is_dead_hc(name: str, kind: int, dst_bytes: int) -> bool:
    return kind in (4, 5) and dst_bytes > 0 and (name.endswith(HC_DOWN) or name in HC_SHARED)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="out", required=True)
    ap.add_argument("--vision-from", default="")
    a = ap.parse_args()

    t0 = time.time()
    mf = ModelFile(a.src)
    lines = mf.read("dense.index").decode("utf-8").splitlines()
    header = next(ln for ln in lines if ln.startswith("# align "))
    rows = [ln.split() for ln in lines if ln and not ln.startswith("#")]
    for r in rows:
        if len(r) != FIELDS:
            raise SystemExit(f"row with {len(r)} fields: {r[0]}")
    before = int(header.split()[4])

    dead = [r for r in rows if is_dead_hc(r[0], int(r[2]), int(r[6]))]
    dropped = sum(int(r[6]) for r in dead)
    at = 0
    for r in rows:
        if is_dead_hc(r[0], int(r[2]), int(r[6])):
            r[3], r[5], r[6] = "0", "0", "0"
            continue
        if int(r[6]) == 0:
            continue   # a native GGUF row: its fields are not dense offsets
        r[3] = str(at)   # src offset in the new dense section
        r[5] = str(at)   # arena offset
        at += (int(r[6]) + ALIGN - 1) // ALIGN * ALIGN
    print(f"dense: {before} -> {at} B, dropped {len(dead)} rows / {dropped} B", flush=True)

    index_text = "\n".join(["# dense index v3", f"# align {ALIGN} pool {at} tensors {len(rows)}"] +
                           [" ".join(r) for r in rows]) + "\n"

    dense_off, dense_size = mf.section("dense")
    src_f = open(a.src, "rb")

    # Walk kept rows in index order, reading each from its OLD offset (which the loop above replaced): keep a copy.
    old_offsets = {}
    src_rows = [ln.split() for ln in lines if ln and not ln.startswith("#")]
    for r in src_rows:
        if int(r[6]) > 0 and not is_dead_hc(r[0], int(r[2]), int(r[6])):
            old_offsets[r[0]] = int(r[3])   # the source offset inside the old dense section

    def chunks():
        for r in rows:
            n = int(r[6])
            if n == 0:
                continue
            src_f.seek(dense_off + old_offsets[r[0]])
            left = n
            while left > 0:
                b = src_f.read(min(16 << 20, left))
                if not b:
                    raise IOError("short read in dense")
                yield b
                left -= len(b)
            pad = (-n) % ALIGN
            if pad:
                yield b"\0" * pad

    vision_meta = None
    vision_sections: list[tuple[str, int, int]] = []
    if a.vision_from:
        vm = ModelFile(a.vision_from)
        vmeta = json.loads(vm.read("meta").decode("utf-8"))
        vision_meta = vmeta.get("vision")
        for name in ("vision/mmproj", "vision/text_vocab"):
            if name in vm.sections:
                off, size, _ = vm.sections[name]
                vision_sections.append((name, off, size))

    out = ModelWriter(a.out)
    order = [n for n in mf.names() if n not in ("dense", "dense.index", "meta")]
    for name in order:
        off, size, _ = mf.sections[name]
        out.add_file(name, a.src, off, size)
    # Keep the pack's section order roughly: dense + index then the rest is fine for the loader's table.
    out.add_chunks("dense", chunks())
    out.add_bytes("dense.index", index_text.encode("utf-8"))
    for name, off, size in vision_sections:
        out.add_file(name, a.vision_from, off, size)

    meta = json.loads(mf.read("meta").decode("utf-8"))
    if vision_meta is not None:
        meta["vision"] = vision_meta
    conv = meta.get("conversions")
    note = {"tool": "tools/convert/pack_shrink_iq3.py",
            "from": "dense: the BF16 hc down/up rows the single-GPU loader skips (hc8 is the copy it reads)",
            "bytes": dropped, "date": time.strftime("%Y-%m-%d")}
    if isinstance(conv, list):
        meta["conversions"] = conv + [note]
    else:
        meta["conversions_shrink"] = note
    out.add_bytes("meta", json.dumps(meta, separators=(",", ":")).encode("utf-8"))
    out.close()
    src_f.close()
    print(f"wrote {a.out} in {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
