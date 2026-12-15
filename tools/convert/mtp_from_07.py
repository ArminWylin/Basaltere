"""Attach a 0.7 pack's `mtp/*` sections to a pack this engine's MTP drafter can load.

The draft layer's weights are already in this engine's formats: `mtp/dense.index` is the same six-field
`name kind rows cols off bytes` text, `mtp/experts` is 256 Q2_0 blobs (18 bytes per 64 values, the
`ModelGeometry::s2_blob_bytes` the drafter reads), and `mtp/draft_vocab` is the ascending int32 token subset the
draft head screens.  What is missing is the six hyper-connection `input_mix_weight_down/up` matrices: 0.7 keeps
them only in `hc_fp8`, while this engine's MTP loader (hc8-only builds) wants a `mtp/dense.index` row and an hc8
table entry named `mtp.<name>`.  This tool adds both, quantized from hc_fp8 exactly as tools/convert/hc8.py
quantizes a BF16 matrix, then appends the four sections and rewrites `hc8` in place.

    python tools/convert/mtp_from_07.py --into PACK-v3.basalt --from PACK-0.7.basalt [--undo-root DIR]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import hc8 as HC8  # noqa: E402
import numpy as np  # noqa: E402
from model_file import ModelFile, append_section, undo_append  # noqa: E402
from pack_from_07 import Reads, hc8_copy  # noqa: E402


def hc8_from_bf16(rd: Reads, section: str, off: int, rows: int, cols: int) -> tuple[int, int, bytes]:
    """One BF16 matrix as hc8's copy, quantized exactly as tools/convert/hc8.py.quantize."""
    w = np.frombuffer(rd.read(section, off, rows * cols * 2), "<u2").reshape(rows, cols)
    x = (w.astype(np.uint32) << 16).view(np.float32).reshape(rows, cols // 32, 32)
    amax = np.abs(x).max(axis=2)
    h = (amax / np.float32(127.0)).astype(np.float16)
    s = h.astype(np.float32)[:, :, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.clip(np.rint(x / s), np.float32(-127.0), np.float32(127.0))
    q = np.where(s > 0, v, np.float32(0.0)).astype(np.int8)
    srow = HC8.srow_of(cols)
    scales = np.zeros((rows, srow), np.uint16)
    scales[:, : cols // 32] = h.view(np.uint16)
    return rows, cols, q.tobytes() + scales.astype("<u2").tobytes()


def dump(src: str, off: int, size: int, dst: str) -> None:
    with open(src, "rb") as s, open(dst, "wb") as d:
        s.seek(off)
        left = size
        while left > 0:
            b = s.read(min(64 << 20, left))
            if not b:
                raise IOError(f"{src}: short read")
            d.write(b)
            left -= len(b)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--into", required=True, help="the pack gaining mtp/* (rewritten in place)")
    ap.add_argument("--from", dest="src", required=True, help="the 0.7 pack with mtp/* and hc_fp8")
    ap.add_argument("--undo-root", required=True, help="directory for the undo records (created)")
    a = ap.parse_args()

    t0 = time.time()
    src, into, undo_root = ModelFile(a.src), ModelFile(a.into), a.undo_root
    for need in ("mtp/dense", "mtp/dense.index", "mtp/experts", "mtp/draft_vocab", "meta"):
        if need not in src.sections:
            raise SystemExit(f"{a.src}: no {need} section")
    if not src.verify("meta") or not into.verify("meta"):
        raise SystemExit("a meta section does not match its hash")
    meta = json.loads(into.read("meta"))
    sm = json.loads(src.read("meta"))
    if "hc8" not in into.sections:
        raise SystemExit(f"{a.into}: no hc8 section (this engine reads the drafter's matrices from it)")
    if "mtp/dense" in into.sections:
        raise SystemExit(f"{a.into}: already has mtp/*")

    # ---- the index: 0.7's 23 rows plus the six input_mix matrices only hc_fp8 holds
    lines = [ln for ln in src.read("mtp/dense.index").decode("utf-8").splitlines() if ln.strip()]
    rows = [ln.split() for ln in lines]
    have = {r[0] for r in rows}
    hc = (sm.get("hc_fp8") or {}).get("tensors") or {}
    added = []
    for name in sorted(hc):
        if not (name.startswith("mtp.") and "input_mix_weight_" in name):
            continue
        short = name[len("mtp."):]
        if short in have:
            continue
        r, c = int(hc[name]["rows"]), int(hc[name]["cols"])
        rows.append([short, "bf16", str(r), str(c), "0", str(r * c * 2)])
        added.append(name)
    if len(added) != 6:
        raise SystemExit(f"expected six mtp input_mix matrices in hc_fp8, found {len(added)}")
    index_bytes = ("\n".join(" ".join(r) for r in rows) + "\n").encode()

    # ---- hc8: every existing entry, then the drafter's matrices
    old_hc8 = into.read("hc8")
    table = HC8.read_table(old_hc8)
    rd = Reads(a.src, src.sections)
    copies = [(n, table[n][0], table[n][1], table[n][3]) for n in table]
    for name in added:
        if name in table:
            continue
        rr, cc, blob = hc8_copy(rd, "hc_fp8", hc[name])
        copies.append((name, rr, cc, blob))
    # the injections are plain bf16 rows of mtp/dense: bind() adopts them from their bytes in the blob
    for r in rows:
        name, kind, rr, cc, off = r[0], r[1], int(r[2]), int(r[3]), int(r[4])
        if kind != "bf16" or not name.endswith("hyper_connection.block_inject_weight.weight"):
            continue
        full = "mtp." + name
        if full in table:
            continue
        copies.append((full,) + hc8_from_bf16(rd, "mtp/dense", off, rr, cc))
    rd.close()
    new_hc8 = HC8.table(copies)
    print(f"hc8: {len(table)} entries + {len(added)} drafter matrices -> {len(copies)} ({len(new_hc8)} bytes)")

    # ---- temporary section files
    os.makedirs(undo_root, exist_ok=True)
    tmp = os.path.join(undo_root, "sections")
    os.makedirs(tmp, exist_ok=True)
    files = {}
    for name in ("mtp/dense", "mtp/experts", "mtp/draft_vocab"):
        off, size, _ = src.sections[name]
        p = os.path.join(tmp, name.replace("/", "-"))
        dump(a.src, off, size, p)
        files[name] = p
    p = os.path.join(tmp, "mtp-dense.index")
    open(p, "wb").write(index_bytes)
    files["mtp/dense.index"] = p
    p = os.path.join(tmp, "hc8")
    open(p, "wb").write(new_hc8)
    files["hc8"] = p

    meta["mtp"] = sm.get("mtp")
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode()

    # ---- replace hc8 (append new bytes past the end, rewrite the table, zero the old copy)
    from replace_section import replace as replace_section
    replace_section(a.into, "hc8", files["hc8"], 0, os.path.getsize(files["hc8"]),
                    os.path.join(undo_root, "undo-hc8"))

    for name in ("mtp/dense", "mtp/dense.index", "mtp/experts", "mtp/draft_vocab"):
        append_section(a.into, name, files[name], meta_bytes,
                       os.path.join(undo_root, "undo-" + name.replace("/", "-")))
        print(f"appended {name}: {os.path.getsize(files[name])} bytes")

    out = ModelFile(a.into)
    ok = all(out.verify(n) for n in ("hc8", "meta", "mtp/dense", "mtp/dense.index", "mtp/experts", "mtp/draft_vocab"))
    print(f"{a.into}: {len(out.sections)} sections, {os.path.getsize(a.into)} bytes, hashes {'ok' if ok else 'BAD'}, "
          f"{time.time() - t0:.0f} s")
    shutil.rmtree(tmp, ignore_errors=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
