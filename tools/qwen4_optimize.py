#!/usr/bin/env python3
"""Qwen4 feasibility, pack audit and configuration sweep for Basalt.

    tools/qwen4_optimize.py --pack MODEL.basalt --context 262144 [--plan-only] [--sweep]
    tools/qwen4_optimize.py --pack MODEL.basalt --context 262144 --sweep --out basalt_config.json

What it does, in order:

  A. Validates the pack is a Qwen4 (`qwen4exp`) `.basalt` pack and checks whether the requested context fits the
     local GPU's VRAM and system RAM from the pack's own geometry.  A context that cannot fit is refused with the
     largest context that does and the KV format it recommends; no config is written.
  B. Audits the pack read-only (never writes to the pack) for optional sections: DFlash 2 / MTP drafter, vision
     tower, `hc8` vs legacy `hc_fp8`, expert quant mix and expert blob size.  Prints upgrade/conversion advice.
  C. With `--sweep`, starts one server at a time on port 8080 with a bounded, hardware-aware grid of configs derived
     from the recommendation (a base config plus one-axis variants, never a full Cartesian product), probes a
     ~4096-token prompt and a reused-prefix decode, records wall/token rates, peak VRAM/RAM and pack writes, stops
     the server gracefully, prints a comparison table and plain-English KV/spec trade-offs, and lets you pick the
     row to save (`--pick N`, `--auto`, or an interactive prompt; default = the recommended row) as `basalt_config.json`.

`--plan-only` (alias `--dry-run`) stops after A+B and prints the plan (text or `--json`).

The feasibility estimate uses the Qwen4 geometry read from the pack (QSA layers, KV heads, head width) and these
measured reference constants, stated here so they can be tuned: a ~3.3 GiB fixed VRAM overhead (dense trunk, draft,
working buffers), a 1.25 GiB expert-cache keep, the elastic KV's indexer/RoPE arena (`idx_dim * 4 / idx_block` bytes
per cell per QSA layer plus the rope rows), and a 3.5 GiB minimum RAM expert tier.  The engine's own start log
(`expert cache auto`, `elastic KV`) is the exact source once a server starts; this tool is conservative and refuses
rather than emitting a config the machine cannot back.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

GIB = 1 << 30
MIB = 1 << 20
PORT = 8080
PACK_ARCH = "qwen4exp"
KV_FORMATS = ("int8", "nvfp4", "k8v4", "fp16")
KV_TRADEOFFS = {
    "int8": "best quality and the default KV when RAM fits (1 byte per value plus fp16 scales)",
    "nvfp4": "about 50% less host KV RAM than int8 with a minor PPL dip; best for 512K+ contexts",
    "k8v4": "asymmetric K8/V4 (slower prefill); pushes the maximum context ceiling",
    "fp16": "full precision at twice int8's memory; only for short contexts on roomy cards",
}
PROBE_PROMPT_TOKENS = 4096
PROBE_DECODE_TOKENS = 128
NVFP4_NOISE_MARGIN = 1.08       # below 512K, nvfp4 must beat int8 by more than this to be recommended
DUAL_GPU_NOTE = ("dual-GPU: `--gpu 0,1 --gpu-mode peer` (peer-capable build) uses a second card for the expert tier; "
                 "not swept on single GPU here")
# VRAM/RAM planning constants for Qwen4-35B-A3B on an Ampere/Ada card (see module docstring).
FIXED_VRAM = 3.3 * GIB
CACHE_KEEP = 1.25 * GIB
MIN_RAM_EXPERTS = 3.5 * GIB
RAM_OVERHEAD = 2.0 * GIB
HEADROOM_ROOM = 0.0
DEFAULT_VRAM_RESERVE_MIB = 256
DEFAULT_RAM_RESERVE_MIB = 768


class PackError(Exception):
    """A pack path that cannot be used by this tool (missing, not .basalt, or not a Qwen4 pack)."""


@dataclass
class Qwen4Pack:
    path: str
    name: str
    architecture: str
    block_count: int
    n_qsa: int
    n_kv: int
    head_dim: int
    idx_dim: int
    idx_block: int
    n_rot: int
    max_context: int
    sections: dict[str, int]
    drafter: str | None
    has_vision: bool
    hc: str | None
    expert_blob_bytes: int
    expert_formats: dict[str, int]
    upgrades: list[str] = field(default_factory=list)

    @property
    def total_bytes(self) -> int:
        return sum(self.sections.values())


def _parse_experts_layout(raw: bytes) -> tuple[int, dict[str, int]]:
    """(median blob bytes, {gu/d_type pair -> layers}) from the experts.layout header and rows."""
    lines = raw.decode("utf-8", errors="replace").splitlines()
    blobs: list[int] = []
    fmts: dict[str, int] = {}
    for line in lines:
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        _layer, gu, dt, _off, blob = parts[:5]
        try:
            blobs.append(int(blob))
        except ValueError:
            continue
        key = f"gu={gu}/down={dt}"
        fmts[key] = fmts.get(key, 0) + 1
    median = int(statistics.median(blobs)) if blobs else 0
    return median, fmts


def read_pack(path: str) -> Qwen4Pack:
    """Open a `.basalt` pack read-only, verify it is a Qwen4 pack and extract the geometry and section audit."""
    p = Path(path)
    if not p.is_file():
        raise PackError(f"pack not found: {path}")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import model_file as MF  # tools/model_file.py
    except Exception as exc:  # pragma: no cover - broken checkout
        raise PackError(f"cannot import tools/model_file.py: {exc}") from exc
    try:
        m = MF.ModelFile(str(p))
    except Exception as exc:
        raise PackError(f"{path}: not a readable .basalt pack ({exc})") from exc
    try:
        meta = json.loads(m.read("meta").decode("utf-8"))
    except Exception as exc:
        raise PackError(f"{path}: missing or unreadable meta section ({exc})") from exc
    gk = meta.get("gguf_kv") or {}
    arch = str(gk.get("general.architecture", "")).strip()
    if arch != PACK_ARCH:
        raise PackError(f"{path}: not a Qwen4 pack (general.architecture={arch!r}; this tool only tunes Qwen4 'qwen4exp' packs)")
    sections = {name: m.section(name)[1] for name in m.names()}

    def gv(key: str, default):
        return gk.get(key, default)

    def as_list(v):
        if isinstance(v, list):
            return v
        if isinstance(v, str) and v.startswith("["):
            try:
                return json.loads(v.replace("True", "true").replace("False", "false"))
            except Exception:
                return []
        return []

    block_count = int(gv("qwen4exp.block_count", 40))
    nextn = int(gv("qwen4exp.nextn_predict_layers", 0))
    target_layers = max(1, block_count - max(0, nextn))
    recurrent = as_list(gv("qwen4exp.attention.recurrent_layers", []))
    if recurrent:
        n_qsa = sum(1 for i, r in enumerate(recurrent[:target_layers]) if not r)
    else:
        n_qsa = max(1, target_layers // 4)
    n_kv = int(gv("qwen4exp.attention.head_count_kv", 2))
    head_dim = int(gv("qwen4exp.attention.key_length", 256))
    idx_dim = int(gv("qwen4exp.attention.indexer.key_length", 128))
    max_context = int(gv("qwen4exp.context_length", 1048576))
    blob, fmts = _parse_experts_layout(m.read("experts.layout")) if "experts.layout" in sections else (0, {})
    drafter = "dflash2" if "dflash2" in meta and meta.get("dflash2") else None
    if drafter is None and "dflash2/data" in sections:
        drafter = "dflash2"
    if drafter is None and any(n.startswith("mtp/") for n in sections):
        drafter = "mtp"
    has_vision = "vision/mmproj" in sections and bool(sections.get("vision/mmproj"))
    hc = "hc8" if "hc8" in sections else ("hc_fp8" if "hc_fp8" in sections else None)
    pack = Qwen4Pack(
        path=str(p), name=str(meta.get("name", p.stem)), architecture=arch, block_count=block_count, n_qsa=n_qsa,
        n_kv=n_kv, head_dim=head_dim, idx_dim=idx_dim, idx_block=4, n_rot=64, max_context=max_context,
        sections=sections, drafter=drafter, has_vision=has_vision, hc=hc, expert_blob_bytes=blob,
        expert_formats=fmts,
    )
    pack.upgrades = audit_pack(pack)
    return pack


# ---------------------------------------------------------------- geometry math
def kv_bytes_per_cell(pack: Qwen4Pack, kv: str) -> int:
    """VRAM/RAM bytes of one context cell across all QSA layers for `kv` (K and V)."""
    elems = 2 * pack.n_kv * pack.head_dim          # K and V elements per layer per cell
    k = pack.n_kv * pack.head_dim
    per_layer = {
        "fp16": elems * 2,
        "int8": elems + (elems // 64) * 2,         # one byte per element + fp16 scale per 64 values
        "nvfp4": elems // 2 + elems // 16,         # E2M1 codes + E4M3 scale per 16 values
        "k8v4": (k + (k // 64) * 2) + (k // 2 + (k // 32) * 2),   # INT8 K + rotated Q4_0 V
    }.get(kv)
    if per_layer is None:
        raise PackError(f"unknown KV format {kv!r} (expected one of {', '.join(KV_FORMATS)})")
    return pack.n_qsa * per_layer


def elastic_bytes_per_cell(pack: Qwen4Pack) -> int:
    """Indexer pooled keys (one row per idx_block cells) plus the shared RoPE cos/sin rows, per cell."""
    pooled = pack.n_qsa * (pack.idx_dim * 4 // max(pack.idx_block, 1))
    rope = 2 * (pack.n_rot // 2) * 4
    return pooled + rope


def audit_pack(pack: Qwen4Pack) -> list[str]:
    """Read-only upgrade advice (never mutates the pack)."""
    out: list[str] = []
    if pack.drafter is None:
        out.append("No drafter section: attach DFlash 2 with `tools/convert/convert.py --drafter DFLASH2_DIR --into PACK.basalt --undo-dir UNDO` (or keep `spec: 0`).")
    elif pack.drafter == "mtp":
        out.append("MTP drafter present (no DFlash 2): spec windows are small; DFlash 2 attaches with `--drafter DFLASH2_DIR`.")
    if not pack.has_vision:
        out.append("No `vision/mmproj` section: vision requests will not work; convert with `--mmproj MMPROJ.gguf` or keep `vision: false`.")
    if pack.hc == "hc_fp8":
        out.append("Legacy `hc_fp8` hyper-connections only: the engine reads them into RAM hc8 on load (0 B written). A repack with `tools/convert/convert.py --hc-fp8` replaced by an `hc8` section removes the load-time conversion.")
    elif pack.hc is None:
        out.append("No `hc8` or `hc_fp8` section found: this does not look like a standard Qwen4 pack.")
    if not pack.expert_blob_bytes:
        out.append("Could not read `experts.layout`: expert-cache sizing falls back to defaults.")
    return out


# ---------------------------------------------------------------- feasibility
@dataclass
class Hardware:
    os: str
    wddm: bool
    cpu_logical: int
    ram_total_gib: float
    ram_avail_gib: float
    gpu_name: str
    gpu_arch: str
    vram_total_gib: float
    vram_free_gib: float = 0.0


def detect_hardware(basalt_exe: str) -> Hardware:
    """Ask `basalt doctor --json` for the GPU/RAM view; fall back to OS files and nvidia-smi."""
    osname = platform.system()
    is_win = osname == "Windows"
    ram_total = ram_avail = 0.0
    gpu_name, arch, vram = "unknown", "", 0.0
    doctor = None
    try:
        import subprocess
        r = subprocess.run([basalt_exe, "doctor", "--json"], capture_output=True, text=True, timeout=120)
        if r.stdout.strip().startswith("{"):
            doctor = json.loads(r.stdout)
    except Exception:
        doctor = None
    if doctor:
        gpus = doctor.get("gpus") or []
        if gpus:
            gpu_name = str(gpus[0].get("name", gpu_name))
            arch = str(gpus[0].get("arch", arch))
            vram = float(gpus[0].get("vram_mib", 0)) / 1024.0
        ram = doctor.get("ram") or {}
        ram_total = float(ram.get("total_mib", 0)) / 1024.0
        ram_avail = float(ram.get("available_mib", 0)) / 1024.0
    if ram_total <= 0:
        try:
            if is_win:
                import ctypes

                class MEM(ctypes.Structure):
                    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
                m = MEM()
                m.dwLength = ctypes.sizeof(m)
                ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
                ram_total, ram_avail = m.ullTotalPhys / GIB, m.ullAvailPhys / GIB
            else:
                info = {}
                with open("/proc/meminfo", encoding="utf-8") as fh:
                    for line in fh:
                        k, _, v = line.partition(":")
                        info[k] = int(v.split()[0]) * 1024
                ram_total = info.get("MemTotal", 0) / GIB
                ram_avail = info.get("MemAvailable", 0) / GIB
        except Exception:
            pass
    if vram <= 0:
        try:
            import subprocess
            r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,compute_cap",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
            first = (r.stdout or "").strip().splitlines()[0].split(",")
            if len(first) >= 4:
                gpu_name = first[0].strip()
                vram = float(first[1]) / 1024.0
                arch = first[3].strip()
        except Exception:
            pass
    if not gpu_name or vram <= 0:
        raise PackError("could not detect the GPU (run `basalt doctor --json` or nvidia-smi)")
    return Hardware(os=osname, wddm=is_win, cpu_logical=os.cpu_count() or 8, ram_total_gib=ram_total,
                    ram_avail_gib=ram_avail, gpu_name=gpu_name, gpu_arch=arch, vram_total_gib=vram)


def vram_reserve_mib_for(hw: Hardware) -> int:
    return DEFAULT_VRAM_RESERVE_MIB


def check_config(pack: Qwen4Pack, hw: Hardware, max_context: int, kv: str, kv_resident: int,
                 drafter: str | None, vram_reserve_mib: int = DEFAULT_VRAM_RESERVE_MIB,
                 ram_reserve_mib: int = DEFAULT_RAM_RESERVE_MIB,
                 ram_avail_gib: float | None = None) -> tuple[bool, list[str], dict]:
    """Whether this context/KV/residency fits VRAM and (when streamed) system RAM, with the numbers behind it."""
    reasons: list[str] = []
    if max_context <= 0:
        reasons.append(f"max-context {max_context} is not positive")
    if max_context > pack.max_context:
        reasons.append(f"max-context {max_context} exceeds the pack's context length {pack.max_context}")
    if kv not in KV_FORMATS:
        reasons.append(f"kv {kv!r} is not supported for Qwen4 (use {', '.join(KV_FORMATS)})")
    if kv_resident < 0 or (0 < kv_resident < 20480):
        reasons.append(f"kv-resident {kv_resident} is invalid for Qwen4 (0, or at least 20480 cells)")
    if kv == "k8v4" and kv_resident > 0 and max_context > 0 and kv_resident < max_context:
        pass  # k8v4 accepts --kv-resident on Qwen4
    if kv == "fp16" and kv_resident > 0:
        pass
    bpc = kv_bytes_per_cell(pack, kv if kv in KV_FORMATS else "int8")
    ebpc = elastic_bytes_per_cell(pack)
    streamed = 0 < kv_resident < max_context
    kv_vram_base = (min(kv_resident, max_context) if kv_resident > 0 else max_context) * bpc
    elastic = max_context * ebpc
    draft_vram = max_context * 1200 if drafter == "mtp" else 0
    need_vram = FIXED_VRAM + vram_reserve_mib * MIB + CACHE_KEEP + kv_vram_base + elastic + draft_vram
    avail_vram = hw.vram_total_gib * GIB
    if need_vram > avail_vram and max_context > 0:
        reasons.append(
            f"VRAM: needs about {need_vram / GIB:.2f} GiB (fixed {FIXED_VRAM / GIB:.2f} + reserve "
            f"{vram_reserve_mib / 1024:.2f} + cache keep {CACHE_KEEP / GIB:.2f} + KV {kv_vram_base / GIB:.2f} + "
            f"elastic {elastic / GIB:.2f}) of the {avail_vram / GIB:.2f} GiB card")
    kv_host = (max_context - min(max_context, kv_resident)) * bpc if streamed else 0
    avail_ram = (ram_avail_gib if ram_avail_gib is not None else hw.ram_avail_gib) * GIB
    need_ram = kv_host + MIN_RAM_EXPERTS + RAM_OVERHEAD + ram_reserve_mib * MIB
    if streamed and need_ram > avail_ram and max_context > 0:
        reasons.append(
            f"RAM: streamed KV {kv_host / GIB:.2f} GiB + expert tier floor {MIN_RAM_EXPERTS / GIB:.2f} + overhead "
            f"{RAM_OVERHEAD / GIB:.2f} + reserve {ram_reserve_mib / 1024:.2f} = {need_ram / GIB:.2f} GiB exceeds the "
            f"{avail_ram / GIB:.2f} GiB available")
    metrics = {"need_vram_gib": round(need_vram / GIB, 2), "avail_vram_gib": round(avail_vram / GIB, 2),
               "kv_vram_gib": round((kv_vram_base + elastic) / GIB, 2), "kv_host_gib": round(kv_host / GIB, 2),
               "need_ram_gib": round(need_ram / GIB, 2), "avail_ram_gib": round(avail_ram / GIB, 2),
               "kv_bytes_per_cell": bpc, "elastic_bytes_per_cell": ebpc, "streamed": streamed}
    return (not reasons), reasons, metrics


def _suggest_kv(pack: Qwen4Pack, hw: Hardware, ctx: int, drafter: str | None) -> str:
    """Highest-quality KV that fits with headroom; large contexts prefer nvfp4 (smaller streamed reservoir)."""
    order = ("int8", "nvfp4", "k8v4")
    for kv in order:
        res = 32768 if ctx > 32768 else 0
        ok, _, _ = check_config(pack, hw, ctx, kv, res, drafter)
        if ok:
            # keep the RAM expert tier large on deep contexts: nvfp4 reservoir is ~0.55x int8's
            if ctx >= 393216 and kv == "int8":
                ok2, _, _ = check_config(pack, hw, ctx, "nvfp4", res, drafter)
                if ok2:
                    return "nvfp4"
            return kv
    return "nvfp4"


def max_feasible_context(pack: Qwen4Pack, hw: Hardware, drafter: str | None, ceiling: int) -> tuple[int, str, int]:
    """Largest context (multiple of 1024) and KV/resident pair that fit, searched downward."""
    ceiling = min(ceiling, pack.max_context)
    best: tuple[int, str, int] = (0, "nvfp4", 0)
    for kv in ("int8", "nvfp4", "k8v4"):
        for res in (32768, 0, 65536):
            if res > 0 and res < 20480:
                continue
            lo, hi = 0, ceiling // 1024
            while lo < hi:  # binary search the largest feasible multiple of 1024
                mid = (lo + hi + 1) // 2
                ok, _, _ = check_config(pack, hw, mid * 1024, kv, res, drafter)
                if ok:
                    lo = mid
                else:
                    hi = mid - 1
            ctx = lo * 1024
            if ctx > best[0]:
                best = (ctx, kv, res)
    return best


def recommend(pack: Qwen4Pack, hw: Hardware, ctx: int, drafter: str | None = None) -> dict:
    """Validate the requested context and build the base config (never a broken one)."""
    drafter = drafter if drafter is not None else pack.drafter
    shared = dict(kv_resident=(32768 if ctx > 32768 else 0))
    out: dict = {"requested_context": ctx, "ok": False}
    if ctx <= 0:
        out["reasons"] = [f"max-context {ctx} is not positive"]
    else:
        for kv in ("int8", "nvfp4", "k8v4"):
            res = shared["kv_resident"]
            ok, reasons, metrics = check_config(pack, hw, ctx, kv, res, drafter)
            if ok:
                kv_s = kv
                if ctx >= 393216 and kv == "int8":
                    ok2, _, m2 = check_config(pack, hw, ctx, "nvfp4", res, drafter)
                    if ok2:
                        kv_s, metrics = "nvfp4", m2
                cfg = make_config(pack, hw, ctx, kv_s, res, drafter)
                out.update({"ok": True, "kv": kv_s, "kv_resident": res, "metrics": metrics, "config": cfg,
                            "reasons": []})
                break
        else:
            out["reasons"] = reasons
    if not out["ok"]:
        mctx, mkv, mres = max_feasible_context(pack, hw, drafter, ctx)
        out["max_feasible_context"] = mctx
        out["suggested_kv"] = mkv
        out["suggested_kv_resident"] = mres
        if mctx > 0:
            okb, _, mb = check_config(pack, hw, mctx, mkv, mres, drafter)
            out["suggested_config"] = make_config(pack, hw, mctx, mkv, mres, drafter) if okb else None
    return out


def make_config(pack: Qwen4Pack, hw: Hardware, ctx: int, kv: str, kv_resident: int, drafter: str | None,
                spec: int | None = None, suffix_draft: int = 3, prefill: int | None = None,
                pool_workers: int | None = None, resident_budget_gib: float | None = None,
                ram_reserve_mib: int = DEFAULT_RAM_RESERVE_MIB,
                vram_reserve_mib: int = DEFAULT_VRAM_RESERVE_MIB) -> dict:
    """The version-2 `basalt_config.json` for a Qwen4 pack and this machine."""
    if spec is None:
        spec = 8 if drafter == "dflash2" else 0
    if prefill is None:
        prefill = 4096 if hw.vram_total_gib <= 8.0 else 8192
    if pool_workers is None:
        pool_workers = max(4, hw.cpu_logical // 2 - 1)
    if resident_budget_gib is None:
        # leave the RAM expert tier to the engine: auto sizing reads the free RAM and the KV reservoir
        budget = None
    else:
        budget = resident_budget_gib
    model = {
        "model": str(Path(pack.path).resolve()),
        "alias": "qwen4",
        "kv": kv,
        "max-context": int(ctx),
        "prefill": int(prefill),
        "ple-io": "direct",
        "vram-reserve-mib": int(vram_reserve_mib),
        "vision": "dynamic" if pack.has_vision else False,
        "temperature": 1.0, "top-p": 0.95, "top-k": 20, "min-p": 0.0,
        "fit-max-tokens": True,
        "grammar": True,
    }
    if kv_resident > 0:
        model["kv-resident"] = int(kv_resident)
    if drafter:
        model["drafter"] = drafter
        if spec > 0:
            model["spec"] = int(spec)
    engine = {"resident-experts": True, "ram-reserve-mib": int(ram_reserve_mib),
              "checkpoint-pool-mib": 512, "release-vram-commit": True, "pool-workers": int(pool_workers),
              "suffix-draft": int(suffix_draft)}
    if budget is not None:
        engine["resident-budget-gib"] = float(budget)
    return {"version": 2, "models": [model], "engine": engine,
            "server": {"host": "127.0.0.1", "port": PORT}}


def build_grid(pack: Qwen4Pack, hw: Hardware, base: dict, max_configs: int = 12) -> list[dict]:
    """Bounded one-axis variants around the recommended config (no dead ends, no full Cartesian product)."""
    ctx = base["models"][0]["max-context"]
    kv = base["models"][0]["kv"]
    res = base["models"][0].get("kv-resident", 0)
    drafter = base["models"][0].get("drafter")
    spec = base["models"][0].get("spec", 0)
    suffix = base["engine"].get("suffix-draft", 3)
    prefill = base["models"][0]["prefill"]
    pool = base["engine"]["pool-workers"]
    variants: list[tuple[str, dict]] = [("base", base)]

    def add(label: str, **kw):
        ok, _, _ = check_config(pack, hw, ctx, kw.get("kv", kv), kw.get("kv_resident", res), drafter)
        if not ok:
            return
        variants.append((label, make_config(
            pack, hw, ctx, kw.get("kv", kv), kw.get("kv_resident", res), drafter,
            spec=kw.get("spec", spec), suffix_draft=kw.get("suffix_draft", suffix),
            prefill=kw.get("prefill", prefill), pool_workers=kw.get("pool_workers", pool),
            resident_budget_gib=kw.get("resident_budget_gib"),
            ram_reserve_mib=kw.get("ram_reserve_mib", base["engine"]["ram-reserve-mib"]),
            vram_reserve_mib=base["models"][0]["vram-reserve-mib"])))

    # KV formats that fit at this context
    for alt in ("int8", "nvfp4", "k8v4"):
        if alt != kv:
            add(f"kv={alt}", kv=alt)
    if drafter:
        for alt_spec in (4, 6, 8):
            if alt_spec != spec:
                add(f"spec={alt_spec}", spec=alt_spec)
        if suffix != 0:
            add("suffix-draft=0", suffix_draft=0)
    if drafter == "dflash2" and spec != 0:
        add("spec=0", spec=0)
    add(f"prefill={prefill // 2 if prefill > 2048 else prefill * 2}",
        prefill=prefill // 2 if prefill > 2048 else prefill * 2)
    if res > 0 and ctx > 65536:
        add(f"kv-resident={min(ctx, 65536) if res == 32768 else 32768}", kv_resident=min(ctx, 65536) if res == 32768 else 32768)
    add(f"pool-workers={max(4, pool - 2)}", pool_workers=max(4, pool - 2))
    add(f"pool-workers={min(16, pool + 4)}", pool_workers=min(16, pool + 4))
    add("ram-reserve-mib=512", ram_reserve_mib=512)
    # resident budget: explicit share of available RAM vs auto (unset)
    share = round(max(2.0, min(12.0, hw.ram_avail_gib * 0.45)), 1)
    add(f"resident-budget-gib={share}", resident_budget_gib=share)

    seen, out = set(), []
    for label, cfg in variants:
        key = json.dumps(cfg, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        out.append({"label": label, "config": cfg})
        if 0 < max_configs and len(out) >= max_configs:
            break
    return out


# ---------------------------------------------------------------- pack audit output
def pack_audit(pack: Qwen4Pack) -> dict:
    return {
        "path": pack.path, "name": pack.name, "architecture": pack.architecture,
        "layers": pack.block_count, "qsa_layers": pack.n_qsa, "kv_heads": pack.n_kv, "head_dim": pack.head_dim,
        "indexer_dim": pack.idx_dim, "max_context": pack.max_context,
        "drafter": pack.drafter, "vision": pack.has_vision, "hc": pack.hc,
        "expert_blob_bytes": pack.expert_blob_bytes, "expert_formats": pack.expert_formats,
        "total_gib": round(pack.total_bytes / GIB, 2),
        "sections_gib": {k: round(v / GIB, 3) for k, v in sorted(pack.sections.items())
                         if v >= 1 * MIB and not k.startswith("tokenizer/")},
        "upgrades": pack.upgrades,
    }


def hardware_dict(hw: Hardware) -> dict:
    return {"os": hw.os, "wddm": hw.wddm, "cpu_logical": hw.cpu_logical,
            "ram_total_gib": round(hw.ram_total_gib, 2), "ram_avail_gib": round(hw.ram_avail_gib, 2),
            "gpu": hw.gpu_name, "gpu_arch": hw.gpu_arch, "vram_total_gib": round(hw.vram_total_gib, 2)}


# ---------------------------------------------------------------- live sweep
def _http_json(url: str, body: dict | None = None, timeout: float = 600.0) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    rq = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}) if data else url
    with urllib.request.urlopen(rq, timeout=timeout) as r:
        return json.load(r)


def _vram_used_mib() -> int | None:
    try:
        import subprocess
        o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10).stdout.strip()
        return int(o.splitlines()[0]) if o.strip() else None
    except Exception:
        return None


def _avail_gib() -> float | None:
    try:
        if platform.system() == "Windows":
            import ctypes

            class MEM(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MEM()
            m.dwLength = ctypes.sizeof(m)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.ullAvailPhys / GIB
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024 / GIB
    except Exception:
        pass
    return None


def _engine_write_bytes() -> int | None:
    if platform.system() != "Windows":
        return None
    try:
        import subprocess
        ps = ("$p=Get-Process -Name basalt* -ErrorAction SilentlyContinue | Sort-Object WorkingSet64 -Descending "
              "| Select-Object -First 1; if($p){(Get-CimInstance Win32_Process -Filter ('ProcessId='+$p.Id)).WriteTransferCount}")
        o = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=30).stdout.strip()
        return int(o) if o.isdigit() else None
    except Exception:
        return None


def _stop_server(proc, timeout: float = 40.0) -> None:
    try:
        rq = urllib.request.Request(f"http://127.0.0.1:{PORT}/shutdown", data=b"{}",
                                    headers={"Content-Type": "application/json"}, method="POST")
        urllib.request.urlopen(rq, timeout=10).read()
    except Exception:
        pass
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            break
        time.sleep(0.5)
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()


def probe_prompt(target_tokens: int = PROBE_PROMPT_TOKENS) -> str:
    sentence = "The engine streams cold mixture-of-experts weights from NVMe while resident experts stay pinned in RAM. "
    return "Summarize the following note in two sentences. " + sentence * max(1, round(target_tokens * 4.2 / len(sentence)))


def score_row(r: dict) -> float:
    return (r.get("tg_tok_s") or 0.0) + 0.2 * (r.get("pp_tok_s") or 0.0)


def pick_recommended(good: list[dict], base: dict) -> tuple[dict, str]:
    """Best clean row by tg + 0.2*pp; below 512K int8 stays recommended unless nvfp4 wins by > NVFP4_NOISE_MARGIN."""
    best = max(good, key=score_row)
    if int(base["models"][0]["max-context"]) < 524288 and best["config"]["models"][0]["kv"] == "nvfp4":
        int8 = next((r for r in good if r["config"]["models"][0]["kv"] == "int8"), None)
        if int8 is not None and score_row(best) <= score_row(int8) * NVFP4_NOISE_MARGIN:
            return int8, "int8 kept: nvfp4's probe advantage is within the short-probe noise margin"
    return best, ""


def probe_config(pack: Qwen4Pack, basalt_exe: str, python_exe: str, cfg: dict, log_dir: Path,
                 prompt_tokens_target: int = PROBE_PROMPT_TOKENS, max_decode: int = PROBE_DECODE_TOKENS) -> dict:
    """Start one server, run a prefill and a reused-prefix decode probe, measure, and stop it gracefully."""
    import subprocess
    vram0 = _vram_used_mib()
    if vram0 is None or vram0 > 64:
        return {"ok": False, "error": f"VRAM not idle before start ({vram0} MiB used)"}
    avail0 = _avail_gib()
    if avail0 is not None and avail0 < 12.0:
        return {"ok": False, "error": f"only {avail0:.1f} GiB free RAM (< 12 GiB)"}
    log_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = log_dir / "probe_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    log_path = log_dir / "probe_server.log"
    log = open(log_path, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen([basalt_exe, "serve", "--config", str(cfg_path), "--python", python_exe],
                            stdout=log, stderr=subprocess.STDOUT)
    peak = {"vram_mib": 0, "ram_used_gib": 0.0}
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            v = _vram_used_mib()
            a = _avail_gib()
            if v is not None:
                peak["vram_mib"] = max(peak["vram_mib"], v)
            if a is not None and avail0 is not None:
                peak["ram_used_gib"] = max(peak["ram_used_gib"], avail0 - a)
            stop.wait(0.5)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    res: dict = {"ok": False}
    pack_stat0 = (Path(pack.path).stat().st_size, int(Path(pack.path).stat().st_mtime))
    try:
        t0 = time.time()
        loaded = False
        while time.time() - t0 < 1200:
            if proc.poll() is not None:
                res["error"] = f"server exited with {proc.returncode}"
                break
            try:
                m = _http_json(f"http://127.0.0.1:{PORT}/v1/models", timeout=5)
                if any(str((e.get("status") or {}).get("value", e.get("value"))) == "loaded"
                       for e in (m.get("data") or [])):
                    loaded = True
                    break
            except Exception:
                pass
            time.sleep(1.0)
        if not loaded:
            res.setdefault("error", "load timeout")
            return res
        res["load_s"] = round(time.time() - t0, 1)
        writes0 = _engine_write_bytes()
        text = probe_prompt(prompt_tokens_target)
        res["probe"] = {"prompt_target_tokens": prompt_tokens_target, "decode_tokens": max_decode}
        # A: prefill (one completion token)
        ta = time.time()
        da = _http_json(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                        {"model": "qwen4", "messages": [{"role": "user", "content": text}], "max_tokens": 1,
                         "temperature": 0})
        wall_a = time.time() - ta
        pt = int((da.get("usage") or {}).get("prompt_tokens") or 0)
        # B: reused-prefix decode
        tb = time.time()
        db = _http_json(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                        {"model": "qwen4", "messages": [{"role": "user", "content": text}],
                         "max_tokens": max_decode, "temperature": 0, "ignore_eos": True})
        wall_b = time.time() - tb
        ct = int((db.get("usage") or {}).get("completion_tokens") or 0)
        cached = int(((db.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        res["pp_tok_s"] = round(pt / wall_a, 1) if pt > 0 and wall_a > 0 else None
        res["tg_tok_s"] = round(ct / wall_b, 1) if ct > 0 and wall_b > 0 else None
        res["prompt_tokens"] = pt
        res["cached_tokens"] = cached
        res["completion_tokens"] = ct
        res["probe_wall_s"] = round(wall_a + wall_b, 2)
        writes1 = _engine_write_bytes()
        res["ready_write_bytes"] = (writes1 - writes0) if (writes0 is not None and writes1 is not None) else None
        res["answer"] = (((da.get("choices") or [{}])[0].get("message") or {}).get("content") or "")[:24]
        res["ok"] = True
    except Exception as exc:
        res["error"] = str(exc)[:200]
    finally:
        stop.set()
        th.join(timeout=2)
        _stop_server(proc)
        log.close()
        time.sleep(2.0)
        pack_stat1 = (Path(pack.path).stat().st_size, int(Path(pack.path).stat().st_mtime))
        vram1 = _vram_used_mib()
        res.update({"ok": bool(res.get("ok")) and "error" not in res, "peak_vram_mib": peak["vram_mib"],
                    "peak_ram_used_gib": round(peak["ram_used_gib"], 2),
                    "post_vram_mib": vram1, "pack_unchanged": pack_stat0 == pack_stat1})
    return res


def run_sweep(pack: Qwen4Pack, hw: Hardware, base: dict, basalt_exe: str, python_exe: str,
              max_configs: int = 12, workdir: str | None = None) -> dict:
    """Probe the bounded grid one server at a time; return the rows and the recommended row."""
    if workdir:
        log_dir = Path(workdir)
        log_dir.mkdir(parents=True, exist_ok=True)
    else:
        log_dir = Path(tempfile.mkdtemp(prefix="qwen4_opt_"))
    grid = build_grid(pack, hw, base, max_configs)
    rows = []
    for i, g in enumerate(grid):
        print(f"[{i + 1}/{len(grid)}] {g['label']} ...", file=sys.stderr, flush=True)
        r = probe_config(pack, basalt_exe, python_exe, g["config"], log_dir)
        row = {"label": g["label"], "config": g["config"], **{k: v for k, v in r.items() if k != "config"}}
        rows.append(row)
        print(f"    load {r.get('load_s', '?')} s  pp {r.get('pp_tok_s', '?')}  tg {r.get('tg_tok_s', '?')}  "
              f"peak VRAM {r.get('peak_vram_mib', '?')} MiB  post VRAM {r.get('post_vram_mib', '?')} MiB"
              + (f"  error: {r['error']}" if r.get("error") else ""), file=sys.stderr, flush=True)
    good = [r for r in rows if _clean_row(r)]
    if not good:
        return {"ok": False, "rows": rows, "error": "no config completed cleanly; nothing written"}
    best, note = pick_recommended(good, base)
    result = {"ok": True, "rows": rows, "recommended": best["label"], "note": note,
              "probe": {"prompt_tokens_target": PROBE_PROMPT_TOKENS, "decode_tokens": PROBE_DECODE_TOKENS,
                        "note": "short probe: gaps under ~8% are noise; confirm a close pick with a longer run"},
              "disclaimer": (f"Hardware-specific: measured on {hw.gpu_name} ({hw.gpu_arch}, {hw.vram_total_gib:.1f} GiB VRAM), "
                             f"{hw.cpu_logical} logical CPUs, {hw.ram_total_gib:.1f} GiB RAM, {hw.os}; optimal --spec, --kv and "
                             "memory budgets vary with GPU, VRAM, CPU, RAM and workload: re-tune on other hardware.")}
    return result


# ---------------------------------------------------------------- CLI
def _clean_row(r: dict) -> bool:
    return bool(r.get("ok")) and r.get("tg_tok_s") is not None and r.get("post_vram_mib") == 0


def choose_row(rows: list[dict], recommended: str, pick: int | None = None, auto: bool = False, ask=None):
    """Pick the row to save (1-based in the printed table): --pick, --auto or an interactive prompt; (row, idx, error)."""
    default = next((i + 1 for i, r in enumerate(rows) if r["label"] == recommended), 1)
    if pick is not None:
        if not 1 <= pick <= len(rows):
            return None, None, f"--pick {pick}: expected a row 1-{len(rows)}"
        if not _clean_row(rows[pick - 1]):
            return None, None, f"--pick {pick}: {rows[pick - 1]['label']} did not complete cleanly"
        return rows[pick - 1], pick, ""
    if auto or ask is None:
        return rows[default - 1], default, ""
    while True:
        try:
            ans = (ask(f"Pick config [1-{len(rows)}, {default}]: ") or "").strip()
        except (EOFError, KeyboardInterrupt):
            ans = ""
        if not ans:
            return rows[default - 1], default, ""
        if ans.isdigit() and 1 <= int(ans) <= len(rows):
            idx = int(ans)
            if _clean_row(rows[idx - 1]):
                return rows[idx - 1], idx, ""
            print(f"  row {idx} did not complete cleanly; choose another", file=sys.stderr)
            continue
        print(f"  enter a number 1-{len(rows)}, or press Enter for the default ({default})", file=sys.stderr)


def _print_sweep_table(res: dict) -> None:
    rows = res["rows"]
    rec = res.get("recommended")
    print(f"sweep: {len(rows)} configs (probe: about {PROBE_PROMPT_TOKENS} prompt tokens + {PROBE_DECODE_TOKENS}-token "
          "reused-prefix decode; short probes are noisy, confirm small gaps with a longer run)")
    print(f"  {'#':>2}  {'config':30}  {'load s':>7}  {'pp tok/s':>8}  {'tg tok/s':>8}  {'peak VRAM':>9}  {'post VRAM':>9}  status")

    def num(v, fmt="{:.1f}"):
        return fmt.format(v) if isinstance(v, (int, float)) else "?"
    for i, r in enumerate(rows, 1):
        mark = "*" if r["label"] == rec else " "
        status = "recommended" if r["label"] == rec else ("ok" if _clean_row(r) else (r.get("error") or "failed")[:26])
        print(f"  {i:>2}{mark} {r['label'][:30]:30}  {num(r.get('load_s')):>7}  {num(r.get('pp_tok_s')):>8}  "
              f"{num(r.get('tg_tok_s')):>8}  {num(r.get('peak_vram_mib'), '{:.0f}'):>7} MiB  "
              f"{num(r.get('post_vram_mib'), '{:.0f}'):>7} MiB  {status}")


def tradeoff_summary(base: dict, rows: list[dict]) -> list[str]:
    """Plain-English notes on the tested KV formats, spec/drafter and the probe, shown after the sweep table."""
    tested = list(dict.fromkeys(r["config"]["models"][0]["kv"] for r in rows))
    out = ["plain-English trade-offs:"]
    out += [f"  - kv={kv}: {KV_TRADEOFFS.get(kv, '')}" for kv in tested]
    m = base["models"][0]
    if m.get("drafter"):
        out.append(f"  - spec/drafter: spec windows use the pack's {m['drafter']} drafter; a larger spec drafts more tokens "
                   "per window and helps decode when acceptance is high, while spec 0 disables speculation for the lowest memory.")
    else:
        out.append("  - spec/drafter: no drafter in this pack, so spec was not swept (attach DFlash 2 to enable it).")
    out.append(f"  - probe: about {PROBE_PROMPT_TOKENS} prompt tokens + {PROBE_DECODE_TOKENS}-token decode per config; gaps "
               "under ~8% are noise, so nvfp4 is only recommended over int8 below 512K when it wins clearly.")
    out.append(f"  - {DUAL_GPU_NOTE}; the plan and probe above are one card only.")
    return out


def _print_plan(pack: Qwen4Pack, hw: Hardware, plan: dict, grid: list[dict]) -> None:
    print(f"pack: {pack.name} ({pack.path})")
    print(f"  Qwen4 geometry: {pack.block_count} layers, {pack.n_qsa} QSA, {pack.n_kv} KV heads x {pack.head_dim}, "
          f"max context {pack.max_context}, {pack.total_bytes / GIB:.2f} GiB, drafter={pack.drafter}, "
          f"vision={pack.has_vision}, hc={pack.hc}, expert blob {pack.expert_blob_bytes} B")
    print(f"hardware: {hw.gpu_name} ({hw.gpu_arch}, {hw.vram_total_gib:.1f} GiB VRAM), {hw.cpu_logical} logical CPUs, "
          f"{hw.ram_avail_gib:.1f}/{hw.ram_total_gib:.1f} GiB RAM available, {hw.os}{' (WDDM)' if hw.wddm else ''}")
    for u in pack.upgrades:
        print(f"  audit: {u}")
    if not pack.upgrades:
        print("  audit: no pack upgrade advice (drafter, vision and hc8 present)")
    print(f"requested context: {plan['requested_context']}")
    if plan["ok"]:
        m = plan["metrics"]
        print(f"  FEASIBLE with kv={plan['kv']} kv-resident={plan['kv_resident']}: "
              f"VRAM estimate {m['need_vram_gib']} / {m['avail_vram_gib']} GiB, "
              f"KV host reservoir {m['kv_host_gib']} GiB, RAM estimate {m['need_ram_gib']} / {m['avail_ram_gib']} GiB")
    else:
        for r in plan.get("reasons", []):
            print(f"  REFUSED: {r}")
        print(f"  max feasible context: {plan.get('max_feasible_context')} cells "
              f"(suggested kv={plan.get('suggested_kv')}, kv-resident={plan.get('suggested_kv_resident')})")
    if grid:
        print(f"planned grid: {len(grid)} configs (bounded, one-axis variants around the base)")
        for g in grid:
            m0 = g["config"]["models"][0]
            print(f"  - {g['label']}: kv={m0['kv']} max-context={m0['max-context']} "
                  f"kv-resident={m0.get('kv-resident', 0)} spec={m0.get('spec', 0)} "
                  f"prefill={m0['prefill']} pool={g['config']['engine']['pool-workers']}")
    print(f"hint: {DUAL_GPU_NOTE} (a peer build such as -DPEER_AMPERE=ON covers a second Ampere card); plan/probe one GPU.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pack", help="path to the Qwen4 .basalt pack")
    ap.add_argument("--context", type=int, help="target max-context in tokens (e.g. 262144, 524288)")
    ap.add_argument("--basalt", default=None, help="basalt executable (default: bin/basalt.exe in the tree, else on PATH)")
    ap.add_argument("--python", default=None, help="python for `basalt serve` (default: the tree's .venv, else this interpreter)")
    ap.add_argument("--plan-only", "--dry-run", dest="plan_only", action="store_true",
                    help="validate, audit and print the grid; do not start a server")
    ap.add_argument("--sweep", action="store_true", help="run the bounded config sweep, print the table and save a config")
    ap.add_argument("--out", default=None, help="write the chosen/planned basalt_config.json here")
    ap.add_argument("--max-configs", type=int, default=12, help="upper bound on swept configs (default 12)")
    ap.add_argument("--pick", type=int, default=None, help="save sweep table row N (1-based); skips the prompt")
    ap.add_argument("--auto", action="store_true", help="save the recommended row without prompting (non-interactive/CI)")
    ap.add_argument("--json", action="store_true", help="print one JSON object instead of text (implies --auto unless --pick)")
    ap.add_argument("--hw-json", default=None, help="use hardware readings from a JSON file instead of probing (tests, plan-only)")
    args = ap.parse_args(argv)

    pack_path, context = args.pack, args.context
    if (not pack_path or context is None) and sys.stdin.isatty():
        pack_path = pack_path or input("Qwen4 .basalt pack path: ").strip()
        if context is None:
            raw = input("target max-context (tokens): ").strip()
            context = int(raw) if raw.isdigit() else 0
    if not pack_path or context is None:
        ap.error("--pack and --context are required (or run interactively)")

    root = Path(__file__).resolve().parents[1]
    basalt_exe = args.basalt
    if not basalt_exe:
        cand = root / ("bin/basalt.exe" if platform.system() == "Windows" else "bin/basalt")
        basalt_exe = str(cand) if cand.is_file() else "basalt"
    python_exe = args.python
    if not python_exe:
        vpy = root / (".venv/Scripts/python.exe" if platform.system() == "Windows" else ".venv/bin/python")
        python_exe = str(vpy) if vpy.is_file() else sys.executable
    args.python = python_exe
    try:
        pack = read_pack(pack_path)
    except PackError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    try:
        if args.hw_json:
            h = json.loads(Path(args.hw_json).read_text(encoding="utf-8"))
            hw = Hardware(os=str(h.get("os", platform.system())), wddm=bool(h.get("wddm", os.name == "nt")),
                          cpu_logical=int(h.get("cpu_logical", os.cpu_count() or 8)),
                          ram_total_gib=float(h.get("ram_total_gib", 24.0)),
                          ram_avail_gib=float(h.get("ram_avail_gib", 18.0)),
                          gpu_name=str(h.get("gpu", "GPU")), gpu_arch=str(h.get("gpu_arch", "")),
                          vram_total_gib=float(h.get("vram_total_gib", 6.0)))
        else:
            hw = detect_hardware(basalt_exe)
    except Exception as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    plan = recommend(pack, hw, context)
    grid = build_grid(pack, hw, plan["config"], args.max_configs) if plan["ok"] and plan.get("config") else []
    report = {"pack": pack_audit(pack), "hardware": hardware_dict(hw), "plan": plan,
              "grid": [{"label": g["label"], "config": g["config"]} for g in grid],
              "dual_gpu_note": DUAL_GPU_NOTE,
              "tradeoffs": tradeoff_summary(plan["config"], grid) if (plan["ok"] and grid) else [],
              "disclaimer": ("Feasibility and the grid use measured reference constants for Qwen4-35B-A3B and are "
                             "hardware-specific; optimal flags vary with GPU, VRAM, CPU, RAM and workload.")}
    if not plan["ok"]:
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            _print_plan(pack, hw, plan, [])
        return 3
    if args.plan_only or not args.sweep:
        if args.out:
            Path(args.out).write_text(json.dumps(plan["config"], indent=1) + "\n", encoding="utf-8")
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            _print_plan(pack, hw, plan, grid)
            print(f"run: {basalt_exe} serve --config basalt_config.json --python {args.python}")
        return 0
    out_path = args.out or "basalt_config.json"
    res = run_sweep(pack, hw, plan["config"], basalt_exe, args.python, args.max_configs)
    report["sweep"] = res
    if not res.get("ok"):
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(f"sweep: {res.get('error')}")
        return 4
    trade = tradeoff_summary(plan["config"], res["rows"])
    interactive = sys.stdin.isatty() and not args.json and not args.auto and args.pick is None
    if not args.json:
        _print_sweep_table(res)
        for line in trade:
            print(line)
        if res.get("note"):
            print(f"recommended default: {res['note']}")
        if not interactive and args.pick is None and not args.auto:
            print("no interactive terminal: saving the recommended default (use --pick N or --auto in scripts)")
    row, idx, err = choose_row(res["rows"], res["recommended"], pick=args.pick,
                               auto=args.auto or args.json or not interactive,
                               ask=(input if interactive else None))
    if row is None:
        res.update({"ok": False, "error": err})
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(f"error: {err}", file=sys.stderr)
        return 2
    Path(out_path).write_text(json.dumps(row["config"], indent=1) + "\n", encoding="utf-8")
    res.update({"selected": row["label"], "selected_index": idx, "written": str(Path(out_path).resolve()),
                "tradeoffs": trade})
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"selected {idx} ({row['label']}) -> wrote {res['written']}")
        print(f"run: {basalt_exe} serve --config {res['written']} --python {args.python}")
        print(res["disclaimer"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
