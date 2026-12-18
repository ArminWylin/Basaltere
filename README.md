<p align="center">
  <img src="assets/basalt-mark.svg" alt="Basaltere" width="96">
</p>

<h1 align="center">Basaltere</h1>

<h3 align="center">NVIDIA Ampere (<code>sm_86</code>) inference engine &mdash; fork of <a href="https://github.com/jesdga95/basalt">Basalt</a> / <a href="https://github.com/KurrynDev13/Basalt-Ada">Basalt-Ada</a> (0.8.0 line), with optimizations for low-VRAM and constrained-RAM setups</h3>

<p align="center">
  Runs 35B-class mixture-of-experts and dense models on <strong>NVIDIA Ampere (<code>sm_86</code>: RTX 3060 / 3070 / 3080 / 3090 and A-series)</strong> with three-tier VRAM &rarr; RAM &rarr; NVMe execution, an elastic KV cache, speculative drafting and dynamic GPU vision &mdash; served through the OpenAI-compatible (<code>/v1/chat/completions</code>, <code>/v1/responses</code>) and Anthropic (<code>/v1/messages</code>) APIs and a built-in web UI. Built to scale cleanly from high-VRAM desktop workstations down to low-VRAM, constrained-RAM machines.
</p>

---

## Overview

**Basaltere** adapts [Basalt](https://github.com/jesdga95/basalt) (Blackwell `sm_120`) and [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) (Ada `sm_89`) to **NVIDIA Ampere (`sm_86`)**. A model's attention and recurrent trunk, dense layers, KV cache, drafter and hottest routed experts stay in **VRAM**; colder experts sit pinned in **system RAM** (`AVX2` / `AVX-512`); any overflow spills cleanly to **NVMe** (`Direct I/O` / `mmap`). The engine is the same tree as upstream — one build, one architecture (`-DCMAKE_CUDA_ARCHITECTURES=86`). This release sits on Basalt-Ada's `0.8.0` line, rebased onto `main` `985cb8031` (adaptive-swap fencing and recovery in the expert tiers).

---

## What Basaltere Adds Over Basalt-Ada

- **Native standalone `sm_86` build:** one `-DCMAKE_CUDA_ARCHITECTURES=86` build with 100 % `sm_86` cubins, a software E4M3 fallback where Ampere has no FP8 tensor core, INT8 tensor cores (`m16n8k32.s8`) + `dp4a` paths for the rest, and safe `< sm_90` gating (unsupported paths compile out and refuse clearly, never silently produce wrong output).
- **Zero-write stock `0.7` `NVFP4` pack loading:** packs that store hyper-connection matrices in `hc_fp8` only are decoded to `hc8` in RAM while the pack is read — no repack, no cache tree, **0 B written to disk**.
- **Fused INT8 prefill and complete MoE coverage:** the fused INT8 v2 prompt kernels cover the `IQ3_XXS` packs' down rows too (**+30 %** prefill; the stream-all threshold follows the chunk a small card can lend), and all 40 expert layers run on the device-planned MoE tail.
- **Low-VRAM / constrained-RAM and Windows stability:** `vision: dynamic` warm-up sized cleanly for smaller GPUs, Job Object kill-on-close, `hard_exit` (no wedged CUDA teardown), a sustained RAM floor guard, and a `cmd.exe` ANSI console fix.
- **Strict Qwen tool-calling grammar:** `grammar: true` handles bare-type unions, literal `</parameter>` inside values and empty `<parameter>` values, so schema-constrained tool calls pass reliably.

---

## Requirements

- **GPU:** NVIDIA Ampere `sm_86` — RTX 3060 / 3070 / 3080 / 3090 and `sm_86` A-series cards
- **Driver:** NVIDIA **R580 or newer** (CUDA 13 driver); the engine opens `nvcuda.dll` at run time
- **CUDA 13 runtime:** cuBLAS `cublas64_13.dll` and `cublasLt64_13.dll` beside the executable or on `PATH` (the CUDA runtime itself is linked statically)
- **Windows:** x64, with the **Visual C++ 2015–2022 x64 Redistributable** (`MSVCP140.dll`, `VCRUNTIME140*.dll`)
- **Python:** 3.12+ for the server, with `uv` (source checkout) or a venv from `requirements.txt` (release archive)
- **Source build:** CUDA 13.x, CMake 3.24+, Ninja, MSVC 2022 (Windows) or GCC 13+ (Linux)
- **Memory & storage:** enough system RAM for the pinned expert tier (the engine keeps a `ram-reserve-mib` floor free for the OS; the rest spills to NVMe), plus a fast PCIe NVMe SSD for cold experts

---

## Quick Start

### Release archive (Windows x64)

Extract `basaltere-v2.1-win64-sm86.zip`, then from its folder:

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt

# point "model" in basalt_config.json at your .basalt pack, then:
bin\basalt.exe doctor --config basalt_config.json
bin\basalt.exe serve --config basalt_config.json
```

The web UI and request monitor are at `http://127.0.0.1:8080`, the API under `/v1`. `uv` works too (`uv venv` and `uv pip install -r requirements.txt`).

### Build from source

Windows x64, from an **x64 Native Tools Command Prompt** (or after `vcvars64.bat`):

```powershell
git clone https://github.com/ArminWylin/Basaltere && cd Basaltere

cmake -S . -B build-sm86 -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_CUDA_ARCHITECTURES=86 `
  -DBASALT_MODELS=qwen4exp `
  -DBUILD_TESTING=ON
cmake --build build-sm86 -j
uv sync

.\bin\basalt.exe doctor --config basalt_config.json
.\bin\basalt.exe serve --config basalt_config.json
```

- `-DCMAKE_CUDA_ARCHITECTURES=86` selects `sm_86` (the configure accepts `86`, `89`, `120`, `121`).
- Leave out `-DBASALT_MODELS` (or pass `all`) and `DeepSeek-V4.1-Flash` (`deepseek41`) is left out of a below-`sm_90` build automatically — its attention index needs thread-block clusters; the other eight architectures build. `-DBASALT_MODELS=qwen4exp` builds only Qwen4.
- Linux x64 uses the same commands (`-G Ninja`, GCC 13+); see [Linux x64 verification](docs/ampere-sm86.md#linux-x64-verification) for the test setup (`-DIQ_FIXTURE_PYTHON`) and `ntfs3` `O_DIRECT` notes.
- With the Visual Studio generator, MSBuild does not track `.cuh` dependencies for `.cu` sources: after a header edit touch the affected `.cu` files or build with `--clean-first` (Ninja tracks them).

Executables land in `bin/`: `basalt.exe` (engine: `serve`, one-shot generation, `doctor`, `--list-flags`), `basalt-vision.exe` (image-encoder sidecar), `basalt-bench.exe` (benchmark driver) and `basalt-device.exe` (host-to-device timer). Internal names (`basalt::`, `include/basalt/`, `BASALT_*`) are kept so the tree stays mergeable with upstream.

### Configuration (`basalt_config.json`)

```json
{
  "version": 2,
  "models": [{
    "model": "models/Qwen4-35B-A3B-UD-IQ3_XXS-opt-v4.basalt",
    "alias": "qwen4",
    "kv": "int8",
    "kv-resident": 32768,
    "drafter": "dflash2",
    "spec": 8,
    "prefill": 8192,
    "max-context": 262144,
    "ple-io": "direct",
    "vram-reserve-mib": 256,
    "vision": "dynamic",
    "fit-max-tokens": true,
    "grammar": true
  }],
  "engine": {
    "resident-experts": true,
    "resident-budget-gib": 9.0,
    "ram-reserve-mib": 768,
    "checkpoint-pool-mib": 512,
    "eos-ids": 248046,
    "adapt-swaps": 12,
    "pool-workers": 9
  },
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

Sizing notes:

- **6–8 GB VRAM cards** (e.g. RTX 3060 Laptop): keep `kv: int8` and `kv-resident: 32768`. On a 24 GB host, `resident-budget-gib: 9.0` + `ram-reserve-mib: 768` holds the engine's RAM floor near 3 GiB and places the 9 GiB expert tier in full (on a 16 GB host lower the budget to ~6–7). `0.8.0` sizes its floor as `ram-reserve-mib + 2 GiB` plus a file-cache keep while experts stay on SSD, so a 512–768 MiB reserve is the sweet spot; a too-large reserve leaves the tier short and spills more experts to the SSD. Read the `placed ram …` line at start — the budget is clamped to what the machine can spare.
- **12–24 GB VRAM cards:** leave `resident-budget-gib` unset (auto-sized to what fits) or cap it at 12–20, raise `ram-reserve-mib` to 1024–2048, and raise `kv-resident` (e.g. 65536+) or `max-context` (524288 / 786432) as VRAM allows. More VRAM means more experts in VRAM and fewer on the SSD.
- **Long context on small cards:** for 512K-class contexts use **`kv: nvfp4`** — the KV cell is about half of `int8`'s (≈528 vs 1,056 B/cell per streaming layer), so the host KV reservoir stays ~2.6 GiB instead of ~5.2 GiB and the RAM expert tier stays placed: **2.95× faster prefill** at 523K depth (**1,360.5 vs 461.7 tok/s**), **+22 % decode** on a 36K probe, needle ✓, PPL slice A 7.2046, **0 B written**; keep `kv-resident: 32768`, `max-context: 524288`. For ~700K-class contexts use `kv: k8v4`, `kv-resident: 24576`, `prefill: 4096`, `max-context: 786432` (~720K-cell ceiling). `max-context: 1048576` loads and caps at the VRAM elastic-KV ceiling, refusing longer prompts rather than truncating.
- `spec: 8` with `--suffix-draft 3` (the defaults) is the decode window ceiling (DFlash 2/MTP windows up to 8 rows, suffix lookup up to 7 drafts): **+10.4 %** on long answers (**92.3 tok/s**), **+17.7 %** on quoted-code repetition (**115.2–115.5 tok/s**), reused-prefix decode ~96 tok/s (10-pair median) against v2.0's `spec: 4`; 36K/64K prefill unchanged (~2,803–2,980 tok/s); fresh 128-token decodes −1.5 to −3.4 %. `grammar: true`, `eos-ids: 248046`, `checkpoint-pool-mib: 512`, `adapt-swaps: 12` and `pool-workers: 9` are the values validated for the Qwen4 packs.
- **Linux 6 GB setups:** keep `vram-reserve-mib: 128` in the daily config; with `256` the expert cache can fall just short of the 4096-token prompt chunk after the first request and prefill loses the fused path (see [Linux x64 verification](docs/ampere-sm86.md#linux-x64-verification)).

### Test it

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"What is 2+2?"}],"max_tokens":32}'
```

```powershell
Invoke-RestMethod http://127.0.0.1:8080/v1/chat/completions -Method Post -ContentType application/json `
  -Body '{"model":"qwen4","messages":[{"role":"user","content":"What is 2+2?"}],"max_tokens":32}' |
  Select-Object -ExpandProperty choices | Select-Object -ExpandProperty message
```

---

## Support Matrix & Benchmarks

Verified end-to-end on **Windows 11 x64** and **Linux x64** (CachyOS, kernel 7.3, GCC 16.2, CUDA 13.4; packs on `ntfs3` with `--ple-io direct`) with an **RTX 3060 Laptop 6 GB + i7-12700H + 24 GB RAM** using **Qwen4-35B-A3B** (`IQ3_XXS` and stock `0.7` `NVFP4` packs, up to `524K` and `~700K` context): `2+2 → 4`, `vision: dynamic` (red image → `red`, follow-up → `OK` with cached image turn), grammar-constrained tool calls, and **0 B written** to all three test packs. **Inkling 2 Mini** (`inkling2`, 26.4B MoE) also ran in a sandbox on the same 6 GB card from a converted Unsloth UD-Q3_K_XL GGUF (mixed NVFP4 / `.scale`-sidecar layers; the converter in `tools/` handles them): load 19–22 s, **36–40 tok/s** decode, 12.2 GiB of experts in pageable RAM. The other six `0.8.0` architectures compile cleanly and are untested on live weights here (`deepseek41` is skipped below `sm_90`); multi-GPU is untested.

On Linux the verified daily configuration keeps `vram-reserve-mib: 128`: 36K/64K prefill **2,351–2,462 tok/s**, short decode **66.8 tok/s**, 0 B pack writes. Build, `O_DIRECT`, suite and tuning details: [docs/ampere-sm86.md](docs/ampere-sm86.md#linux-x64-verification).

Reference machine for the numbers: Windows 11 x64 · RTX 3060 Laptop **6 GB** (`sm_86`) · i7-12700H · 24 GB DDR5 · NVMe · CUDA 13.4 · `Qwen4-35B-A3B IQ3_XXS` (daily config above).

| Metric | Basaltere v2.1 | v1.0 (`0.5.7` build) |
| --- | --- | --- |
| Load (IQ3 daily) | **19–21 s** | 28.2 s |
| Prefill (36K / 64K prompt) | **2,803–2,834 / 2,842–2,980 tok/s** | 2,263 / 2,290 tok/s |
| Decode (36K prefix reused / long answer) | **~96 / 92.3 tok/s** | 70.5 / 76.4 tok/s |
| Context (single 6 GB card) | **524K ✓ (`nvfp4`, 1,360.5 tok/s prefill on a 523K prompt), ~700K ✓ (`k8v4`)**; KV ceiling ~720K cells — 1M does not fit | — |
| Disk writes to model packs | **0 B** | 0 B |

Config-file A/B (v2.0 vs v2.1 JSONs): long-answer decode 83.6 → **92.3 tok/s (+10.4 %)**, quoted code 97.7 → **115.4 (+17.7 %)**, 36K prefill unchanged. PPL slice A: **7.1861** IQ3 (fused), 7.2582 NVFP4 repack, 7.3405 stock `0.7`; 6-domain mean 3.0753. 85 hard tasks: 78/85 greedy, 78/85 seed 11 (IQ3; v2.0 80/85, 75/85). 42 grammar tasks: 41/42 greedy (one borderline task), 42/42 sampled both seeds. Full tables — PPL per pack, task breakdowns, kernel notes, the 524K/768K ceiling arithmetic and hardware sweeps — are in **[docs/ampere-sm86.md](docs/ampere-sm86.md)**.

---

## Documentation

- **This fork (deep dive):** [Ampere `sm_86` on 0.8.0](docs/ampere-sm86.md)
- **Run it:** [running](docs/running.md), [configuration](docs/configuration/index.md), [examples](docs/configuration/examples.md), [models & router](docs/configuration/models.md), [sampling](docs/configuration/sampling.md), [GPUs](docs/configuration/gpus.md), [adaptive tier](docs/configuration/adaptive.md)
- **Models & pack format:** [models](docs/models/index.md), [the `.basalt` file](docs/model-file.md), [precision & quality](docs/precision/index.md)
- **Build it:** [building](docs/building.md), [platforms](docs/platforms.md), [architecture](docs/architecture/), [contributing](CONTRIBUTING.md)
- **Release:** [RELEASE_NOTES.md](RELEASE_NOTES.md), [CREDITS.md](CREDITS.md)

---

## Credits

Basaltere is a fork and owes nearly all of its code to the projects below. [CREDITS.md](CREDITS.md) lists every one with its licence; the full texts are in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).

- **[Basalt](https://github.com/jesdga95/basalt)** by jesdga95 and contributors — the engine, its design and most of every file (MIT, [LICENSE](LICENSE)).
- **[Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada)** by KurrynDev13 — the `0.8.0` line (main through `985cb8031`) this fork builds directly on: Ada port, hybrid MoE, DFlash 2, QSA, elastic KV, `qsa_select` and the expert-tier adaptive-swap fencing.
- **[Strata](https://github.com/Niko1221/Strata)**, **[Infernix](https://github.com/Wallawalla47/Infernix)**, **[ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)**, **[NInfer](https://github.com/Neroued/ninfer)** — quant formats, CPU dot products and MMQ.
- **[PolyStrata](https://github.com/simplexai-labs/PolyStrata)** — WDDM free-VRAM fold and `--release-vram-commit`.
- **[Basalt-Ampere](https://github.com/dunkman/basalt-ampere)** and **[Basalt-RTX40](https://github.com/FahadAlAlawi/Basalt-RTX40)** — prior art for running this engine below Blackwell.
- **Models & quantizations:** Qwen, Unsloth, bartowski, NVIDIA, inclusionAI, DeepSeek, Tencent, Baidu, Google.

The web UI's upstream support links point at Basalt's and Basalt-Ada's authors, not at this fork.

## License

**MIT** — see [LICENSE](LICENSE). Every upstream and third-party notice is preserved in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
