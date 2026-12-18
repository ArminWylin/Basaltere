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
- **Fused INT8 prefill and complete MoE coverage:** the fused INT8 v2 prompt kernels cover the `IQ3_XXS` packs' down rows too (the stream-all threshold follows the chunk a small card can lend), and all 40 expert layers run on the device-planned MoE tail.
- **Low-VRAM / constrained-RAM and Windows stability:** `vision: dynamic` warm-up sized cleanly for smaller GPUs, a job object that kills the engine child with its parent, clean abrupt process exit (no wedged CUDA teardown), a sustained RAM floor guard, and a `cmd.exe` ANSI console fix.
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

A minimal starter configuration — fill in your pack path:

```json
{
  "version": 2,
  "models": [{
    "model": "models/model.basalt",
    "alias": "model",
    "kv": "int8",
    "max-context": 262144,
    "vision": "dynamic",
    "grammar": true
  }],
  "engine": {
    "resident-experts": true
  },
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

Optional tuning fields (engine defaults are used when omitted):

- **Memory & low-VRAM cards:** `kv` picks the KV cache format (`int8` halves VRAM vs `fp16`; `nvfp4` is about half of `int8`'s memory and shares windows resident or streamed); `kv-resident` keeps N KV cells per streaming layer in VRAM while the rest streams from pinned RAM; `vram-reserve-mib` leaves VRAM headroom above the model; `resident-budget-gib` caps RAM-resident experts (unset = auto-sized to what the machine can spare); `ram-reserve-mib` sets RAM kept free for the OS (the engine's expert-tier floor grows with it); `prefill` caps the prompt chunk size. For 512K+ contexts on constrained-RAM systems, `kv: nvfp4` halves the host KV memory and avoids SSD expert spill; for ~700K contexts, `kv: k8v4` with a smaller `prefill` fits the elastic-KV ceiling. `max-context` caps the context window; prompts over the VRAM elastic-KV ceiling are refused rather than truncated.
- **Speculative decode & serving:** `spec` sets the verify window ceiling (DFlash 2 / MTP windows up to N rows; suffix lookup adds up to two more) and `--suffix-draft 3` is the default suffix-lookup match length. `grammar: true` holds tool calls and JSON answers to their schema; `eos-ids` overrides a pack's end-of-turn token ids; `checkpoint-pool-mib` and `adapt-swaps` tune checkpoint and expert-tier behaviour. See [configuration](docs/configuration/index.md) and [docs/ampere-sm86.md](docs/ampere-sm86.md) for details.
- **Bigger cards (12–24 GB VRAM):** leave `resident-budget-gib` unset (or raise it) so more experts stay in VRAM, and raise `max-context` / `kv-resident` as VRAM allows.

### Test it

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"model","messages":[{"role":"user","content":"What is 2+2?"}],"max_tokens":32}'
```

```powershell
Invoke-RestMethod http://127.0.0.1:8080/v1/chat/completions -Method Post -ContentType application/json `
  -Body '{"model":"model","messages":[{"role":"user","content":"What is 2+2?"}],"max_tokens":32}' |
  Select-Object -ExpandProperty choices | Select-Object -ExpandProperty message
```

---

## Support Matrix & Reference Benchmark

Verified end-to-end on **Windows 11 x64** and **Linux x64** (CachyOS, kernel 7.3, GCC 16.2, CUDA 13.4; packs on `ntfs3` with `--ple-io direct`) with an **RTX 3060 Laptop 6 GB + i7-12700H + 24 GB RAM** using **Qwen4-35B-A3B** (`IQ3_XXS` and stock `0.7` `NVFP4` packs, up to `524K` and `~700K` context): `2+2 → 4`, `vision: dynamic` (red image → `red`, follow-up → `OK` with cached image turn), grammar-constrained tool calls, and **0 B written** to all three packs. **Inkling 2 Mini** (`inkling2`, 26.4B MoE) also runs on `sm_86` from a converted Unsloth UD-Q3_K_XL GGUF (mixed NVFP4 / `.scale`-sidecar layers; the converter in `tools/` handles them). The other six `0.8.0` architectures compile cleanly and are untested on live weights here (`deepseek41` is skipped below `sm_90`); multi-GPU is untested.

**Reference Benchmark — single-machine results.** Throughput and optimal flags (`--spec`, `--kv`, memory budgets) vary with GPU, VRAM, CPU and system RAM; only expect these numbers to replicate on the reference setup. Full hardware sweeps, PPL/task results and context ceilings are in **[docs/ampere-sm86.md](docs/ampere-sm86.md)**.

Reference setup: Windows 11 x64 · RTX 3060 Laptop **6 GB** (`sm_86`) · i7-12700H · 24 GB DDR5 · NVMe · CUDA 13.4 · `Qwen4-35B-A3B IQ3_XXS`.

| Metric | Basaltere v2.1 | v1.0 (`0.5.7` build) |
| --- | --- | --- |
| Load | **19–21 s** | 28.2 s |
| Prefill (36K / 64K prompt) | **2,803–2,834 / 2,842–2,980 tok/s** | 2,263 / 2,290 tok/s |
| Decode (36K prefix reused / long answer) | **~96 / 92.3 tok/s** | 70.5 / 76.4 tok/s |
| Context (single 6 GB card) | **524K ✓ (`nvfp4`), ~700K ✓ (`k8v4`)**; KV ceiling ~720K cells — 1M does not fit | — |
| Disk writes to model packs | **0 B** | 0 B |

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
