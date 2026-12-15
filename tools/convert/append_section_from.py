"""Append one section to a .basalt whose bytes come from a range of another file (e.g. a section of another pack).

The bytes are streamed into a temporary file beside --into, `model_file.append_section` appends them (2 MiB
aligned, new meta at the end, header rewritten, old meta zeroed), and the temporary file is removed.  Any other
section keeps its offset and size, so this is how a 33 GB pack gains a vision/mtp section without a rewrite.

    python tools/convert/append_section_from.py --into PACK-v3.basalt --name vision/mmproj \\
        --from PACK-0.7.basalt --section vision/mmproj --meta-set 'vision={"mmproj": "vision/mmproj", ...}'

`--meta-set KEY=JSON` replaces one top-level key of the meta object; repeatable.  Without --from/--section,
`--file PATH` appends a whole file.  --undo-dir keeps what --roll-back restores.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model_file import ModelFile, append_section, undo_append  # noqa: E402

COPY_CHUNK = 64 << 20


def _dump(src_path: str, off: int, size: int, dst: str) -> None:
    with open(src_path, "rb") as s, open(dst, "wb") as d:
        s.seek(off)
        left = size
        while left > 0:
            b = s.read(min(COPY_CHUNK, left))
            if not b:
                raise IOError(f"{src_path}: short read")
            d.write(b)
            left -= len(b)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--into", required=True)
    ap.add_argument("--name", required=True, help="the section to add (must not exist in --into)")
    ap.add_argument("--from", dest="src", help="another .basalt holding --section")
    ap.add_argument("--section", help="the section of --from to take (default: --name)")
    ap.add_argument("--file", help="a whole file to append instead")
    ap.add_argument("--meta-set", action="append", default=[], metavar="KEY=JSON",
                    help="set one top-level meta key (JSON value)")
    ap.add_argument("--undo-dir", help="keep the old header and meta here")
    ap.add_argument("--roll-back", action="store_true", help="restore --undo-dir's header")
    a = ap.parse_args()

    if a.roll_back:
        undo_append(a.into, a.undo_dir)
        print(f"{a.into}: header restored")
        return 0

    m = ModelFile(a.into)
    if a.name in m.sections:
        raise SystemExit(f"{a.into} already has a section {a.name}")
    meta = json.loads(m.read("meta"))
    for item in a.meta_set:
        key, eq, value = item.partition("=")
        if not eq:
            raise SystemExit(f"--meta-set needs KEY=JSON, got {item!r}")
        meta[key] = json.loads(value)
    new_meta = json.dumps(meta, separators=(",", ":")).encode()

    tmp = a.into + ".append-src"
    try:
        if a.src:
            s = ModelFile(a.src)
            sec = a.section or a.name
            if sec not in s.sections:
                raise SystemExit(f"{a.src} has no section {sec}")
            off, size, _ = s.sections[sec]
            print(f"{a.name}: {size} bytes from {a.src}:{sec} at {off}")
            _dump(a.src, off, size, tmp)
        elif a.file:
            size = os.path.getsize(a.file)
            print(f"{a.name}: {size} bytes from {a.file}")
            shutil.copyfile(a.file, tmp)
        else:
            raise SystemExit("one of --from or --file is required")
        append_section(a.into, a.name, tmp, new_meta, a.undo_dir)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    out = ModelFile(a.into)
    print(f"{a.into}: {len(out.sections)} sections, {os.path.getsize(a.into)} bytes")
    if not out.verify(a.name):
        raise SystemExit(f"{a.name}: hash mismatch after append")
    return 0


if __name__ == "__main__":
    sys.exit(main())
