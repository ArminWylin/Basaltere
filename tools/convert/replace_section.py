"""Replace one section of a .basalt in place, without moving or changing any other section.

The new bytes are appended past the file's end, then one write replaces the header and its table, then the old
bytes are zeroed.  Until that write the file reads as it did; an old table entry that is overwritten keeps its
data in the gap, so pass --undo-dir to keep the old header and section for `undo_replace` (the same idea as
model_file.append_section).

    python tools/convert/replace_section.py --into PACK.basalt --name hc8 --from OTHER.basalt [--undo-dir DIR]

`--from` names another .basalt and `--name` the section taken from it; `--file PATH` takes raw bytes from any file
instead (then --name is the section in --into that they replace).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model_file import HEADER, HEADER_BYTES, SECTION_ALIGN, ModelFile  # noqa: E402

COPY_CHUNK = 64 << 20


def _sync(f) -> None:
    f.flush()
    os.fsync(f.fileno())


def _align(n: int) -> int:
    return (n + SECTION_ALIGN - 1) // SECTION_ALIGN * SECTION_ALIGN


def replace(into: str, name: str, src_path: str, src_off: int, src_size: int, undo_dir: str | None) -> None:
    m = ModelFile(into)
    if name not in m.sections:
        raise ValueError(f"{into} has no section {name}")
    old_off, old_size, _ = m.sections[name]
    if src_size <= 0:
        raise ValueError(f"{name}: empty section")
    with open(into, "r+b") as f:
        head = f.read(HEADER_BYTES)
        magic, version, n, file_bytes, reserved = HEADER.unpack_from(head, 0)
        if os.path.getsize(into) != file_bytes:
            raise ValueError(f"{into}: {os.path.getsize(into)} bytes, its table says {file_bytes}")
        if not m.verify("meta"):
            raise ValueError(f"{into}: its meta section does not match its hash")
        if undo_dir:
            os.makedirs(undo_dir, exist_ok=True)
            with open(os.path.join(undo_dir, "name.txt"), "w", encoding="utf-8") as u:
                u.write(name)
            with open(os.path.join(undo_dir, "header.bin"), "wb") as u:
                u.write(head)
                _sync(u)
            with open(os.path.join(undo_dir, "old-section.bin"), "wb") as u:
                f.seek(old_off)
                left = old_size
                while left > 0:
                    b = f.read(min(COPY_CHUNK, left))
                    u.write(b)
                    left -= len(b)
                _sync(u)

        off = _align(file_bytes)
        f.seek(file_bytes)
        f.write(b"\0" * (off - file_bytes))
        h = hashlib.sha256()
        size = 0
        with open(src_path, "rb") as s:
            s.seek(src_off)
            left = src_size
            while left > 0:
                b = s.read(min(COPY_CHUNK, left))
                if not b:
                    raise IOError(f"{src_path}: short read")
                h.update(b)
                f.write(b)
                size += len(b)
                left -= len(b)
        end = off + size
        _sync(f)

        table = []
        for k, (o, b, d) in m.sections.items():
            table.append((k.encode(), off, size, h.digest()) if k == name else (k.encode(), o, b, d))
        new_head = HEADER.pack(magic, version, len(table), end, reserved)
        entries = []
        from model_file import ENTRY
        new_head += b"".join(ENTRY.pack(k, o, b, d, b"\0" * 16) for k, o, b, d in table)
        f.seek(0)
        f.write(new_head + b"\0" * (HEADER_BYTES - len(new_head)))
        _sync(f)
        # the old bytes are unreachable now
        f.seek(old_off)
        left = old_size
        while left > 0:
            b = min(COPY_CHUNK, left)
            f.write(b"\0" * b)
            left -= b
        _sync(f)
    print(f"{into}: {name} replaced with {size} bytes (was {old_size})")


def undo(into: str, undo_dir: str) -> None:
    with open(os.path.join(undo_dir, "header.bin"), "rb") as u:
        head = u.read(HEADER_BYTES)
    magic, version, n, file_bytes, reserved = HEADER.unpack_from(head, 0)
    with open(into, "r+b") as f:
        f.seek(0)
        f.write(head)
        _sync(f)
        f.truncate(file_bytes)
        # replace() zeroed the old section after the table moved: put its bytes back where the header says
        old = os.path.join(undo_dir, "old-section.bin")
        if os.path.exists(old):
            from model_file import ENTRY
            wanted = None
            name_file = os.path.join(undo_dir, "name.txt")
            if os.path.exists(name_file):
                wanted = open(name_file, encoding="utf-8").read().strip().encode()
            for i in range(n):
                name, off, size, digest, _ = ENTRY.unpack_from(head, HEADER.size + i * ENTRY.size)
                raw = name.rstrip(b"\0")
                if wanted is not None and raw != wanted:
                    continue
                if wanted is None and raw != b"hc8":
                    continue
                with open(old, "rb") as u:
                    data = u.read()
                if len(data) != size:
                    raise ValueError(f"{old}: {len(data)} bytes, the header says {size}")
                f.seek(off)
                f.write(data)
                _sync(f)
                break
    print(f"{into}: header restored ({file_bytes} bytes)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--into", required=True)
    ap.add_argument("--name", required=True, help="the section to replace (in --into)")
    ap.add_argument("--from", dest="src", help="another .basalt holding the section named --name")
    ap.add_argument("--file", help="raw bytes to use instead of --from")
    ap.add_argument("--undo-dir", help="keep the old header and section here")
    ap.add_argument("--roll-back", action="store_true", help="restore --undo-dir's header")
    a = ap.parse_args()
    if a.roll_back:
        undo(a.into, a.undo_dir)
        return 0
    if a.src:
        m = ModelFile(a.src)
        if a.name not in m.sections:
            raise SystemExit(f"{a.src} has no section {a.name}")
        off, size, _ = m.sections[a.name]
        replace(a.into, a.name, a.src, off, size, a.undo_dir)
        return 0
    if a.file:
        replace(a.into, a.name, a.file, 0, os.path.getsize(a.file), a.undo_dir)
        return 0
    raise SystemExit("one of --from or --file is required")


if __name__ == "__main__":
    sys.exit(main())
