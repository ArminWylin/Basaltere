<p align="center">
  <img src="assets/basalt-mark.svg" alt="Basaltere" width="96">
</p>

<h1 align="center">Basaltere</h1>

<h3 align="center">NVIDIA Ampere (<code>sm_86</code>) inference engine &mdash; fork of <a href="https://github.com/jesdga95/basalt">Basalt</a> / <a href="https://github.com/KurrynDev13/Basalt-Ada">Basalt-Ada</a> (0.10.0 line), with optimizations for low-VRAM and constrained-RAM setups</h3>

<p align="center">
  Runs 35B-class mixture-of-experts and dense models on <strong>NVIDIA Ampere (<code>sm_86</code>: RTX 3060 / 3070 / 3080 / 3090 and A-series)</strong> with three-tier VRAM &rarr; RAM &rarr; NVMe execution, an elastic KV cache, speculative drafting and dynamic GPU vision &mdash; served through the OpenAI-compatible (<code>/v1/chat/completions</code>, <code>/v1/responses</code>) and Anthropic (<code>/v1/messages</code>) APIs and a built-in web UI. Built to scale cleanly from high-VRAM desktop workstations down to low-VRAM, constrained-RAM machines.
</p>

---

## Overview

**Basaltere** adapts [Basalt](https://github.com/jesdga95/basalt) (Blackwell `sm_120`) and [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) (Ada `sm_89`) to **NVIDIA Ampere (`sm_86`)**. A model's attention and recurrent trunk, dense layers, KV cache, drafter and hottest routed experts stay in **VRAM**; colder experts sit pinned in **system RAM** (`AVX2` / `AVX-512`); any overflow spills cleanly to **NVMe** (`Direct I/O` / `mmap`). The engine is the same tree as upstream — one build, one architecture (`-DCMAKE_CUDA_ARCHITECTURES=86`). This release is built on Basalt-Ada's `0.10.0` line (`main` `349ca9f79`, `v0.10.0-ada.2`: Muse Glimmer 1.5 text/vision/DFlash 2, Mistral 5 Nano with mixed-expert and selective prompt-read fixes, opt-in ZHA attention for Inkling 2 and Muse Glimmer, Qwen4 DFlash 2 CUDA graphs and image-loan slot refill, router/MoE geometry fixes, Inkling 2 pageable expert fallback, Windows commit-charge and locked-page planning and the 0.10 model registry).

---

## What Basaltere Adds Over Basalt-Ada

- **Elastic-KV prompt-chunk recovery:** when elastic KV growth trims the expert cache, the next prompt read reclaims spare KV cells, regrows the cache tail and restores the full prompt chunk instead of remaining stuck at half size until a restart. Active request and reused-prefix cells are never trimmed.
- **Native standalone `sm_86` build:** one `-DCMAKE_CUDA_ARCHITECTURES=86` build with 100 % `sm_86` cubins, software E4M3 fallbacks where Ampere has no FP8 tensor core, INT8 tensor cores (`m16n8k32.s8`) + `dp4a` paths for the rest, and safe `< sm_90` gating (unsupported paths compile out and refuse clearly, never silently produce wrong output). All `0.10.0` models except `deepseek41` (which needs `sm_90+` thread-block clusters) compile on `sm_86`, including Muse Glimmer 1.5; the Qwen4, Inkling 2, Gemma 4, Mistral 5 and Muse Glimmer kernel/parity suites are covered on this build.
- **Muse Glimmer 1.5 and 0.10 model coverage:** the 0.10 registry adds Muse Glimmer 1.5 (text, images, video and DFlash 2) and its converter/metadata path; the model compiles and runs its below-`sm_90` prompt/kernel fallback on `sm_86` with no `sm_90+` TMA/mbarrier PTX in the binary. `DeepSeek-V4.1-Flash` remains left out below `sm_90`. The 0.10 windows commit-charge and locked-page planning is carried alongside Basaltere's explicit low-reserve and Inkling 2 WDDM policies.
- **Zero-write stock `0.7` `NVFP4` pack loading:** packs that store hyper-connection matrices in E4M3 only are decoded to the engine's 8-bit copies in RAM while the pack is read — no repack, no cache tree, **0 B written to disk**.
- **Complete fused INT8 prefill and MoE coverage:** the fused INT8 v2 prompt kernels cover the `IQ3_XXS` packs' `IQ3_S` / `IQ4_XS` / i-quant down rows too (the stream-all threshold follows the chunk a small card can lend); the device-planned MoE tail includes `IQ4_XS` down projections, and the `IQ3_XXS+IQ4_XS` / `IQ4_XS+Q4_K` mixed gate/up pairs are supported.
- **Low-VRAM / constrained-RAM and Windows stability:** `vision: dynamic` warm-up sized cleanly for smaller GPUs with its host staging released until the first image; F16 projector tensors served as BF16/F32 copies; a job object that kills the engine child with its parent; clean abrupt process exit; a `cmd.exe` ANSI console fix; explicit `--vram-reserve-mib` respected down to 256 MiB on paged drivers while keeping 700 MiB as the unset default; Inkling 2 free-memory planning avoids double-counting the WDDM runtime reserve; graceful `POST /shutdown` (loopback-only without an API key) and recurring prompt-cache checkpoints.
- **Strict Qwen tool-calling grammar and parser fixes:** `grammar: true` handles bare-type unions, literal closing tags and short empty `<parameter>` values, with fixes for token-ref masks, Qwen4 reasoning calls, Gemma 4 split Unicode escapes, GLM parser finish/decoding and non-dict tool parameters.

---

## Requirements

- **GPU:** NVIDIA Ampere `sm_86` — RTX 3060 / 3070 / 3080 / 3090 and `sm_86` A-series cards
- **Driver:** NVIDIA **R580 or newer** (CUDA 13 driver); the engine opens `nvcuda.dll` at run time
- **CUDA 13 runtime:** cuBLAS `cublas64_13.dll` and `cublasLt64_13.dll` beside the executable or on `PATH` (the CUDA runtime itself is linked statically)
- **Windows:** x64; the release executables link the MSVC runtime statically, so no Visual C++ redistributable is required at run time
- **Python:** 3.12+ for the server, with `uv` (source checkout) or a venv from `requirements.txt` (release archive)
- **Source build:** CUDA 13.x, CMake 3.24+, Ninja, MSVC 2022 (Windows) or GCC 13+ (Linux)
- **Memory & storage:** enough system RAM for the pinned expert tier (the engine keeps a `ram-reserve-mib` floor free for the OS; the rest spills to NVMe), plus a fast PCIe NVMe SSD for cold experts

---

## Quick Start

### Release archive (Windows x64)

Extract the release archive (`basaltere-<version>-win64-sm86.zip`), then from its folder:

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt

# point "model" in basalt_config.json at your .basalt pack, then:
bin\basalt.exe doctor --config basalt_config.json
bin\basalt.exe serve --config basalt_config.json
```

The web UI and request monitor are at `http://127.0.0.1:8080`, the API under `/v1`. `uv` works too (`uv venv` and `uv pip install -r requirements.txt`).

### Build from source (Windows x64)

Windows 11 x64 uses the prebuilt release ZIP above, or builds from source from an **x64 Native Tools Command Prompt** (or after `vcvars64.bat`):

```powershell
git clone https://github.com/ArminWylin/Basaltere && cd Basaltere

cmake -S . -B build-sm86 -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_CUDA_ARCHITECTURES=86 `
  -DBUILD_TESTING=ON
cmake --build build-sm86 -j
uv sync

.\bin\basalt.exe doctor --config basalt_config.json
.\bin\basalt.exe serve --config basalt_config.json
```

### Build from source (Linux x64)

Linux x64 has no prebuilt archive; build the same tree with GCC 13+, CMake 3.24+, Ninja and CUDA 13.x:

```bash
git clone https://github.com/ArminWylin/Basaltere && cd Basaltere
cmake -S . -B build-sm86 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DBUILD_TESTING=ON
cmake --build build-sm86 -j
uv sync
./bin/basalt doctor --config basalt_config.json
./bin/basalt serve --config basalt_config.json
```

- Packs on an NTFS volume must be read through the kernel **`ntfs3`** driver — never FUSE `ntfs-3g`: `ntfs3` supports aligned `O_DIRECT` reads so `ple-io: direct` runs unbuffered and no file is written beside the pack. The engine log goes to `~/.cache/basalt/<id>/`.
- Linux x64 is ready for verification on the `0.10.0` line (build, CPU tests and the `qwen4_optimize.py --plan-only` matrix are portable); it is not yet live-tested on this line. The last live Linux pass was on the `0.8.0` line — see [Linux x64 verification](docs/ampere-sm86.md#linux-x64-verification) for the setup (`-DIQ_FIXTURE_PYTHON`), the `vram-reserve-mib: 128` note and the test matrix to repeat.

- `-DCMAKE_CUDA_ARCHITECTURES=86` selects `sm_86` (the configure accepts `86`, `89`, `120`, `121`).
- Leave out `-DBASALT_MODELS` (or pass `all`) to build the `0.10.0` model set; `DeepSeek-V4.1-Flash` (`deepseek41`) is left out of a below-`sm_90` build automatically because its attention index needs thread-block clusters, and the other ten models build. `-DBASALT_MODELS=qwen4exp` builds only Qwen4; semicolon lists select any subset.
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
    "max-context": 8192,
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

- **Memory & low-VRAM cards:** `kv` picks the KV cache format (`int8` halves VRAM vs `fp16`; `nvfp4` is about half of `int8`'s memory and shares windows resident or streamed); `kv-resident` keeps N KV cells per streaming layer in VRAM while the rest streams from pinned RAM; `vram-reserve-mib` leaves VRAM headroom above the model; `resident-budget-gib` caps RAM-resident experts (unset = auto-sized to what the machine can spare); `ram-reserve-mib` sets RAM kept free for the OS (the engine's expert-tier floor grows with it); `prefill` caps the prompt chunk size. For large contexts on constrained-RAM systems, `kv: nvfp4` halves the host KV memory and avoids SSD expert spill, while `kv: k8v4` with a smaller `prefill` reaches the highest context ceiling. `max-context` caps the context window; prompts over the VRAM elastic-KV ceiling are refused rather than truncated.
- **Speculative decode & serving:** `spec` sets the verify window ceiling (DFlash 2 / MTP windows up to N rows; suffix lookup adds up to two more) and `--suffix-draft 3` is the default suffix-lookup match length. `grammar: true` holds tool calls and JSON answers to their schema; `eos-ids` overrides a pack's end-of-turn token ids; `checkpoint-pool-mib` and `adapt-swaps` tune checkpoint and expert-tier behaviour. See [configuration](docs/configuration/index.md) and [docs/ampere-sm86.md](docs/ampere-sm86.md) for details.
- **Bigger cards (12–24 GB VRAM):** leave `resident-budget-gib` unset (or raise it) so more experts stay in VRAM, and raise `max-context` / `kv-resident` as VRAM allows.
- **Machine-specific sizing helper:** `python tools/qwen4_optimize.py --pack MODEL.basalt --context N --plan-only` checks whether a Qwen4 context fits this machine's VRAM and RAM from the pack geometry (refusing infeasible contexts with the largest context that fits and a KV suggestion), audits the pack read-only for drafter/vision/`hc8`, and prints the config; add `--sweep` to probe a bounded config grid one server at a time, print a comparison table with plain-English KV/spec trade-offs, then pick a row (`--pick N`, `--auto`, or an interactive prompt) to write `basalt_config.json`. See [the Qwen4 configuration helper](docs/qwen4-optimize.md).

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

**Functionality verified on v4.2 (Windows 11 x64, RTX 3060 Laptop 6 GB):** Qwen4-35B-A3B loads with `kv: int8` (262K) and `kv: nvfp4` (524K), answers `2+2 → 4`, passes a grammar-constrained tool call and `vision: dynamic` (red image → `Red`, follow-up → `OK`), and writes **0 B** to its pack; Inkling 2 Mini (converted Unsloth UD-Q3_K_XL GGUF with mixed NVFP4 / `.scale`-sidecar layers) loads at 196K context, answers and calls tools with **0 B** written. CPU/parity suites pass across the built `0.10.0` models (Mistral 5 Nano, Gemma 4, Inkling 2, Qwen3.8/Qwen4 families, Hy4-flash, ERNIE-5.5-Flash, GLM-5.3-Flash, Muse Glimmer 1.5); `DeepSeek-V4.1-Flash` is left out below `sm_90`. On Qwen4 262K, the hard task suite passes 80/85 greedy, the 42-task suite passes 42/42 greedy with grammar, and the 6-domain 64K PPL mean is 3.08. The other models compile and their parity suites pass, but no live weights for them were loaded on this card; multi-GPU is untested. Linux x64 was last verified live on the `0.8.0` line; the `0.10.0` line is ready for Linux verification (`cmake`/`ninja` steps and `ntfs3` note in [Build from source](#build-from-source-linux-x64)).

**Reference Benchmark — single-machine results.** These measurements are from the **v4.1** build (`0.10.0` line) at a full-power **1905 MHz GPU / 60 W CPU ceiling** on the reference laptop; optimal flags (`--spec`, `--kv`, memory budgets) vary with GPU, VRAM, CPU and system RAM. Only expect these numbers to replicate on the reference setup. Decode moves with draft-window state and prompt content; long-answer and reused-prefix values are paired medians. Full hardware details, PPL/task results and context ceilings are in **[docs/ampere-sm86.md](docs/ampere-sm86.md)**.

Reference setup: Windows 11 x64 · RTX 3060 Laptop **6 GB** (`sm_86`) · i7-12700H · 24 GB DDR5 · NVMe · CUDA 13.4 · `Qwen4-35B-A3B IQ3_XXS` · 1905 MHz GPU / 60 W CPU ceiling.

| Metric | Basaltere v4.1 (`0.10.0` line) | v2.1 (`0.8.0` line) |
| --- | --- | --- |
| Load | **18.6–19.1 s** | 19–21 s |
| Prefill (36K / 64K prompt) | **2,525 / 2,894 tok/s** | 2,803–2,834 / 2,842–2,980 tok/s |
| Decode (36K prefix reused / long answer) | **~88 / ~86 tok/s** | ~96 / 92.3 tok/s |
| Context (single 6 GB card) | **524K ✓ (`nvfp4`), ~700K ✓ (`k8v4`)**; KV ceiling ~720K cells — 1M does not fit | same |
| Disk writes to model packs | **0 B** | 0 B |

---

## Documentation

- **This fork (deep dive):** [Ampere `sm_86` on 0.10.0](docs/ampere-sm86.md)
- **Run it:** [running](docs/running.md), [configuration](docs/configuration/index.md), [examples](docs/configuration/examples.md), [models & router](docs/configuration/models.md), [sampling](docs/configuration/sampling.md), [GPUs](docs/configuration/gpus.md), [adaptive tier](docs/configuration/adaptive.md), [Qwen4 configuration helper](docs/qwen4-optimize.md)
- **Models & pack format:** [models](docs/models/index.md), [the `.basalt` file](docs/model-file.md), [precision & quality](docs/precision/index.md)
- **Build it:** [building](docs/building.md), [platforms](docs/platforms.md), [architecture](docs/architecture/), [contributing](CONTRIBUTING.md)
- **Release:** [RELEASE_NOTES.md](RELEASE_NOTES.md), [CREDITS.md](CREDITS.md)

---

## Credits

- **Upstream:** [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo (`jesdga95`) and [contributors](https://github.com/jesdga95/basalt/graphs/contributors).
- **Basalt-Ada contributors:** [KurrynDev13](https://github.com/KurrynDev13), [BenjaminBilbro](https://github.com/BenjaminBilbro), [briancappello](https://github.com/briancappello), [dunkman](https://github.com/dunkman), [akodoreign](https://github.com/akodoreign), [damien1141](https://github.com/damien1141), [chenwenqing550-source](https://github.com/chenwenqing550-source), [yusrmuttaqien](https://github.com/yusrmuttaqien), [raph559](https://github.com/raph559), and [BrilZliaN](https://github.com/BrilZliaN).
- **Code:** [Strata](https://github.com/Niko1221/Strata) (MIT), where Basalt started; [Infernix](https://github.com/Wallawalla47/Infernix)
  (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and [NInfer](https://github.com/Neroued/ninfer) (Neroued and contributors, Apache-2.0), whose FP8, int8 and expert
  kernels are adapted. Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** [Qwen](https://huggingface.co/Qwen), [DeepSeek](https://huggingface.co/deepseek-ai), [Tencent](https://huggingface.co/tencent) (Hy4-flash), Thinking Machines Lab (Inkling 2 Mini), [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash), [Google](https://huggingface.co/google) (Gemma 4), [Mistral AI](https://huggingface.co/mistralai) (Mistral 5 Nano) and [Meta](https://huggingface.co/meta-models) (Muse Glimmer 1.5), under the licences on their cards;
  [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints;
  [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 27B (Apache-2.0); [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter.
- **LPTune:** [LatentPort/latentport](https://github.com/LatentPort/latentport) (Apache-2.0),
  adapters [LPTune-Qwen4-35b-Efficient](https://huggingface.co/latentport/LPTune-Qwen4-35b-Efficient)
  and [LPTune-Qwen3.8-27b-Efficient](https://huggingface.co/latentport/LPTune-Qwen3.8-27b-Efficient).

- **[Basalt](https://github.com/jesdga95/basalt)** by jesdga95 and contributors — the engine, its design and most of every file (MIT, [LICENSE](LICENSE)).
- **[Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada)** by KurrynDev13 — the `0.10.0` line (`v0.10.0-ada.2` `349ca9f79`) this fork builds directly on: Ada port, hybrid MoE, DFlash 2 CUDA graphs, QSA, elastic KV, `qsa_select`, Muse Glimmer 1.5, ZHA attention, router/MoE geometry fixes and the expert-tier adaptive-swap fencing.
- **[Strata](https://github.com/Niko1221/Strata)**, **[Infernix](https://github.com/Wallawalla47/Infernix)**, **[ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)**, **[NInfer](https://github.com/Neroued/ninfer)** — quant formats, CPU dot products and MMQ.
- **[PolyStrata](https://github.com/simplexai-labs/PolyStrata)** — WDDM free-VRAM fold and `--release-vram-commit`.
- **[Basalt-Ampere](https://github.com/dunkman/basalt-ampere)** and **[Basalt-RTX40](https://github.com/FahadAlAlawi/Basalt-RTX40)** — prior art for running this engine below Blackwell.
- **Models & quantizations:** Qwen, Unsloth, bartowski, NVIDIA, inclusionAI, DeepSeek, Tencent, Baidu, Google.

The web UI's upstream support links point at Basalt's and Basalt-Ada's authors, not at this fork.

## License

**MIT** — see [LICENSE](LICENSE). Every upstream and third-party notice is preserved in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
