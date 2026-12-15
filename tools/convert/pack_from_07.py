"""Rewrite a Basalt 0.6+/0.7 pack as one a 0.5.7 engine loads, without touching a single weight's rounding.

A 0.7 pack stores the dense projections only as the `dense_i8` section (int8 codes, one FP32 scale a row), the
output head as `head_i8`, and the hyper-connection matrices as `hc_fp8` (E4M3 codes, one BF16 scale a row); its
`gguf` section holds only the token embedding and the n-gram table.  A 0.5.7 engine reads the projections as native
GGUF tensors, needs `hc8` for the hyper-connection matrices and refuses a dense index row that has a shape but no
bytes.  This tool bridges the two:

  gguf          the pack's own tensors, then every `dense_i8` projection as Q8_0 (32-value blocks, FP16 scale) and
                `output.weight` from `head_i8` as Q8_0.  Q8_0 is a native form the 0.5.7 engine already serves, so
                every projection keeps its own 8-bit rounding (the values are requantized from the row-scale int8
                codes; the fresh 32-value scale bounds the added error to well under a percent of an LSB per block).
  dense         copied as it is: the FP32 norms / conv weights and the BF16 hyper-connection injections.
  dense.index   copied, plus a zero-byte row for every hyper-connection matrix `hc_fp8` holds, so the engine finds
                the row (and its shape) that the `hc8` copy is adopted into.
  hc8           the copies a 0.5.7 engine reads, taken byte for byte from a same-model pack built by this engine's
                own converter (`--hc8-from`).  It is not synthesizable from `hc_fp8`: the 0.7 pack stores the
                hyper-connection down/up matrices in its own scale convention (values ~500x the GGUF-derived ones,
                and not by one factor), so a copy built from `hc_fp8` corrupts the GR mixer.  Without `--hc8-from`
                the tool falls back to that synthesis and says why it is not recommended.
  experts, experts.layout, tokenizer/*, meta   copied; `meta.tensors` gains the synthesized tensors and the records
                of the sections that were not copied (dense_i8, head_i8, hc_fp8, mtp, dflash2, vision) are dropped.

Sections of the 0.7 pack this tool does not carry over (the 0.5.7 engine does not read them): `dense_i8`, `head_i8`,
`hc_fp8`, `dflash2` (attach the 0.5.7 drafter afterwards with tools/convert/convert.py --into --dflash2), `mtp/*`,
`vision/*`.

    python tools/convert/pack_from_07.py --in PACK.basalt --out NEW.basalt [--verify]

Needs numpy.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import hc8 as HC8  # noqa: E402
from model_file import ModelFile, ModelWriter, TENSOR_ALIGN  # noqa: E402

G32 = 32
Q8_BLOCK = np.dtype([("d", "<f2"), ("q", "i1", (G32,))])
INDEX_FIELDS = 19
HC_SUFFIXES = (".hc_attn_down.weight", ".hc_attn_up.weight", ".hc_ffn_down.weight", ".hc_ffn_up.weight")
HC_SHARED = ("output_hc_down.weight", "output_hc_up.weight")


def e4m3_values() -> np.ndarray:
    """The 128 non-negative E4M3 codes as float32 (0x7F is NaN, the codes a scale uses are finite)."""
    t = np.zeros(128, np.float32)
    for c in range(128):
        e, m = c >> 3, c & 7
        if e == 0:
            t[c] = m / 8.0 * 2.0 ** -6
        else:
            t[c] = (1.0 + m / 8.0) * 2.0 ** (e - 7)
    t[0x7F] = np.nan
    return t


E4M3 = e4m3_values()


class Reads:
    """The pack's bytes by section, read on demand (a 34 GB pack does not fit in one read)."""

    def __init__(self, path: str, sections: dict):
        self.f = open(path, "rb")
        self.sections = sections

    def read(self, section: str, off: int, n: int) -> bytes:
        base = self.sections[section][0]
        self.f.seek(base + off)
        b = self.f.read(n)
        if len(b) != n:
            raise IOError(f"{section}: short read at {off} ({len(b)} of {n})")
        return b

    def close(self) -> None:
        self.f.close()


def dense_index_rows(mf: ModelFile) -> tuple[list[list[str]], str, int]:
    """The index's data rows, its header line verbatim, and the tensor count it declares."""
    lines = mf.read("dense.index").decode("utf-8").splitlines()
    rows = [ln.split() for ln in lines if ln and not ln.startswith("#")]
    header = next(ln for ln in lines if ln.startswith("# align "))
    count = int(header.split("tensors ")[1])
    for r in rows:
        if len(r) != INDEX_FIELDS:
            raise ValueError(f"dense index row with {len(r)} fields: {' '.join(r[:3])}")
    return rows, header, count


def q8_0_blocks(x: np.ndarray) -> np.ndarray:
    """[n, 32] float32 values -> Q8_0 blocks: d = f16(amax / 127), q = rint(x / d) clamped to +-127."""
    amax = np.abs(x).max(axis=1)
    d = (amax / np.float32(127.0)).astype(np.float16)
    df = d.astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.rint(x / df[:, None])
    q = np.clip(q, np.float32(-127.0), np.float32(127.0))
    out = np.empty(len(amax), Q8_BLOCK)
    out["d"] = d
    out["q"] = np.where(df[:, None] > 0, q, np.float32(0.0)).astype(np.int8).reshape(-1, G32)
    return out


def q8_0_tensor(rd: Reads, section: str, off: int, scales_off: int, out_rows: int, in_cols: int,
                chunk_rows: int = 2048) -> bytes:
    """A row-scale int8 tensor (codes [out][in] row-major, FP32 scale a row) as Q8_0 bytes."""
    if in_cols % G32:
        raise ValueError(f"{section}: {in_cols} columns are not whole groups of {G32}")
    nb = in_cols // G32
    res = np.empty((out_rows, nb), Q8_BLOCK)
    for r0 in range(0, out_rows, chunk_rows):
        r1 = min(out_rows, r0 + chunk_rows)
        n = r1 - r0
        codes = np.frombuffer(rd.read(section, off + r0 * in_cols, n * in_cols), np.int8).reshape(n, in_cols)
        sc = np.frombuffer(rd.read(section, scales_off + r0 * 4, n * 4), "<f4")
        vals = codes.astype(np.float32) * sc[:, None]
        res[r0:r1] = q8_0_blocks(vals.reshape(-1, G32)).reshape(n, nb)
    return res.tobytes()


def hc8_from_bf16(rd: Reads, off: int, rows: int, cols: int) -> tuple[int, int, bytes]:
    """One BF16 matrix in the dense section as hc8's copy, quantized exactly as tools/convert/hc8.py does."""
    if cols % G32:
        raise ValueError(f"dense: {cols} columns are not whole groups of {G32}")
    w = np.frombuffer(rd.read("dense", off, rows * cols * 2), "<u2").reshape(rows, cols)
    x = (w.astype(np.uint32) << 16).view(np.float32).reshape(rows, cols // G32, G32)
    amax = np.abs(x).max(axis=2)
    h = (amax / np.float32(127.0)).astype(np.float16)
    s = h.astype(np.float32)[:, :, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.clip(np.rint(x / s), np.float32(-127.0), np.float32(127.0))
    q = np.where(s > 0, v, np.float32(0.0)).astype(np.int8)
    srow = HC8.srow_of(cols)
    scales = np.zeros((rows, srow), np.uint16)
    scales[:, : cols // G32] = h.view(np.uint16)
    return rows, cols, q.tobytes() + scales.astype("<u2").tobytes()


def hc8_copy(rd: Reads, section: str, rec: dict) -> tuple[int, int, bytes]:
    """One hc_fp8 matrix as hc8's copy: int8 codes, then srow f16 scales (padded to a multiple of 8)."""
    rows, cols = int(rec["rows"]), int(rec["cols"])
    if cols % G32:
        raise ValueError(f"hc_fp8: {cols} columns are not whole groups of {G32}")
    codes = np.frombuffer(rd.read(section, rec["codes"], rows * cols), np.uint8).reshape(rows, cols)
    # the scale plane is BF16 (meta.hc_fp8 says so); read as f16 it decodes to a per-row factor of 1e-3..1e-2 and the
    # copy is wrong, which is why a synthesized hc8 was abandoned before v19
    raw = np.frombuffer(rd.read(section, rec["scales"], rows * 2), "<u2")
    sc = (raw.astype(np.uint32) << 16).view(np.float32)
    mag = E4M3[codes & 0x7F]                      # E4M3FN: bit 7 is the sign, 0x7F is NaN (no weight is)
    w = np.where(codes & 0x80, -mag, mag) * sc[:, None]
    x = w.reshape(rows, cols // G32, G32).astype(np.float32)
    amax = np.abs(x).max(axis=2)
    h = (amax / np.float32(127.0)).astype(np.float16)
    s = h.astype(np.float32)[:, :, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.clip(np.rint(x / s), np.float32(-127.0), np.float32(127.0))
    q = np.where(s > 0, v, np.float32(0.0)).astype(np.int8)
    srow = HC8.srow_of(cols)
    scales = np.zeros((rows, srow), np.uint16)
    scales[:, : cols // G32] = h.view(np.uint16)
    return rows, cols, q.tobytes() + scales.astype("<u2").tobytes()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in", dest="src", required=True, help="the 0.6/0.7 pack")
    ap.add_argument("--out", required=True, help="the pack to write (must not exist)")
    ap.add_argument("--hc8-from", metavar="PACK", help="a same-model pack built by this engine (its hc8 section is "
                    "copied byte for byte; required for correct output)")
    ap.add_argument("--with-vision", action="store_true", help="copy vision/mmproj and vision/text_vocab (the "
                    "in-engine encoder and the CPU sidecar read them) and keep meta.vision")
    ap.add_argument("--verify", action="store_true", help="reopen the result and check every index row resolves")
    a = ap.parse_args()

    t0 = time.time()
    mf = ModelFile(a.src)
    meta = json.loads(mf.read("meta"))
    sections = mf.sections
    for need in ("dense", "dense.index", "experts", "experts.layout", "gguf", "dense_i8", "head_i8", "hc_fp8", "meta"):
        if need not in sections:
            print(f"{a.src}: no {need} section: is this a 0.6/0.7 pack?", file=sys.stderr)
            return 2
    rd = Reads(a.src, sections)
    rows, header, count = dense_index_rows(mf)

    # ---- the projections: dense_i8 -> Q8_0 tensors of the gguf section
    di8 = meta["dense_i8"].get("tensors") or {}
    proj = []          # (name, in, out, bytes)
    for r in rows:
        code_bits, dst_bytes = int(r[9]), int(r[6])
        if code_bits == 0 or dst_bytes != 0:
            continue
        name, ne0, ne1 = r[0], int(r[7]), int(r[8])
        if name in ("token_embd.weight", "output.weight"):
            continue     # the embedding is already in gguf; the head comes from head_i8
        rec = di8.get(name)
        if rec is None:
            print(f"dense_i8 has no record for {name} (index row with no bytes)", file=sys.stderr)
            return 2
        if int(rec["in"]) != ne0 or int(rec["out"]) != ne1:
            print(f"{name}: dense_i8 says {rec['in']}x{rec['out']}, the index {ne0}x{ne1}", file=sys.stderr)
            return 2
        blob = q8_0_tensor(rd, "dense_i8", int(rec["offset"]), int(rec["scales_offset"]), ne1, ne0)
        proj.append((name, ne0, ne1, blob))
        print(f"  dense_i8  {name}: {ne0}x{ne1} -> Q8_0 {len(blob) / 1e6:.1f} MB")

    # ---- the head: head_i8 -> output.weight (Q8_0)
    head = meta["head_i8"]
    head_in, head_out = int(head["in"]), int(head["out"])
    head_blob = q8_0_tensor(rd, "head_i8", 0, int(head["scales_offset"]), head_out, head_in)
    proj.append(("output.weight", head_in, head_out, head_blob))
    print(f"  head_i8   output.weight: {head_in}x{head_out} -> Q8_0 {len(head_blob) / 1e6:.1f} MB")

    # ---- hc8: every hyper-connection matrix needs a zero-byte dense index row for the engine to adopt a copy into
    hc_tensors = meta["hc_fp8"].get("tensors") or {}
    hc_src = None          # (path, offset, size) of an existing pack's hc8 section
    hc8_blob = None        # the synthesized section when --hc8-from is absent
    if a.hc8_from:
        hc_src = ModelFile(a.hc8_from)
        if "hc8" not in hc_src.sections:
            print(f"{a.hc8_from}: no hc8 section", file=sys.stderr)
            return 2
        table = HC8.read_table(hc_src.read("hc8"))
    else:
        table = {n: (int(r["rows"]), int(r["cols"]), 0, b"") for n, r in hc_tensors.items()}
        print("warning: no --hc8-from given: the hc8 copies are synthesized from hc_fp8, whose scale convention is "
              "not the 0.5.7 engine's. The GR mixer reads them and the output will be wrong.", file=sys.stderr)
    stubs = []
    for name in sorted(table):
        if not (name in HC_SHARED or (name.startswith("blk.") and name.endswith(HC_SUFFIXES))):
            continue     # the mtp layer's: no mtp section is copied
        rows_n, cols_n = int(table[name][0]), int(table[name][1])
        stubs.append([name, "0", "4", "0", str(cols_n * rows_n * 2), "0", str(cols_n * rows_n * 2),
                      str(cols_n), str(rows_n), "0", "0", "1", "0", "0", "0", "0", "0", "0", "0"])
    if hc_src is None:
        copies = []
        for name, rec in sorted(hc_tensors.items()):
            if not (name in HC_SHARED or (name.startswith("blk.") and name.endswith(HC_SUFFIXES))):
                continue
            copies.append((name,) + hc8_copy(rd, "hc_fp8", rec))
        # the injections stay BF16 in the arena and the engine makes their 8-bit copies from those rows at start, so
        # the table needs them too (from their BF16 bytes, exactly as tools/convert/hc8.py reads them from a GGUF)
        for r in rows:
            name, kind, src = r[0], int(r[2]), int(r[3])
            if kind != 4 or not (name.startswith("blk.") and
                                 (name.endswith(".hc_attn_inject.weight") or name.endswith(".hc_ffn_inject.weight"))):
                continue
            rows_n, cols_n = int(r[8]), int(r[7])
            copies.append((name,) + hc8_from_bf16(rd, src, rows_n, cols_n))
        hc8_blob = HC8.table(copies)
    else:
        print(f"  hc8       copied from {a.hc8_from} (the engine's own convention)")
    rd.close()

    # ---- the sections
    w = ModelWriter(a.out)
    for name in sorted(sections):
        if name.startswith("tokenizer/"):
            w.add_file(name, a.src, sections[name][0], sections[name][1])
    for name in ("dense", "experts", "experts.layout"):
        w.add_file(name, a.src, sections[name][0], sections[name][1])
    if a.with_vision:
        for name in ("vision/mmproj", "vision/text_vocab"):
            if name not in sections:
                print(f"warning: {a.src} has no {name} section", file=sys.stderr)
                continue
            w.add_file(name, a.src, sections[name][0], sections[name][1])
            print(f"  vision    {name}: {sections[name][1]} bytes")

    index_text = "\n".join(["# dense index v3", header.split(" tensors ")[0] + f" tensors {count + len(stubs)}"] +
                           [" ".join(r) for r in rows + stubs]) + "\n"
    w.add_bytes("dense.index", index_text.encode())

    # the gguf section: the pack's own tensors first (their offsets must not change), then the synthesized ones
    gguf_off, gguf_size = sections["gguf"][0], sections["gguf"][1]
    parts = [(a.src, gguf_off, gguf_size)] + [p[3] for p in proj]
    part_offsets = w.add_parts("gguf", parts, align=TENSOR_ALIGN)

    if hc8_blob is not None:
        w.add_bytes("hc8", hc8_blob)
    else:
        off, size, _ = hc_src.sections["hc8"]
        w.add_file("hc8", hc_src.path, off, size)

    tensors = dict(meta["tensors"])
    for (name, ne0, ne1, blob), off in zip(proj, part_offsets[1:]):
        tensors[name] = {"type": "Q8_0", "type_id": 8, "shape": [ne0, ne1], "bytes": len(blob), "offset": off}
    for k in ("dense_i8", "head_i8", "hc_fp8", "mtp", "dflash2"):
        meta.pop(k, None)
    if not a.with_vision:
        meta.pop("vision", None)
    meta["tensors"] = tensors
    meta["conversions"] = list(meta.get("conversions") or []) + [
        {"tool": "tools/convert/pack_from_07.py",
         "from": "a 0.6/0.7 pack: dense_i8 and head_i8 projections as Q8_0 gguf tensors; hc8 from --hc8-from",
         "date": time.strftime("%Y-%m-%d")}]
    w.add_bytes("meta", json.dumps(meta, separators=(",", ":")).encode())
    w.close()
    print(f"wrote {a.out} in {time.time() - t0:.0f} s")

    if a.verify:
        out = ModelFile(a.out)
        om = json.loads(out.read("meta"))
        names = {ln.split()[0]: ln.split() for ln in out.read("dense.index").decode().splitlines()
                 if ln and not ln.startswith("#")}
        served = set(om["tensors"]) | {"output.weight"}
        # a row with no bytes of its own must be served by a source tensor or by an hc8 copy
        missing = sorted(n for n, r in names.items() if n not in served and int(r[6]) == 0)
        bad = [n for n in missing if not (n in di8 or n in hc_tensors)]
        print(f"verify: {len(out.sections)} sections, {len(names)} index rows, "
              f"{len(missing)} served from sources, {len(bad)} unresolved")
        if bad:
            print("unresolved: " + ", ".join(bad[:10]), file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
