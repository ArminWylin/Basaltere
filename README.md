<p align="center">
  <img src="assets/basalt-mark.svg" alt="Basaltere" width="96">
</p>

<h1 align="center">Basaltere</h1>

<h3 align="center">NVIDIA Ampere (<code>sm_86</code> and <code>sm_80</code> peer) inference engine &mdash; fork of <a href="https://github.com/jesdga95/basalt">Basalt</a> / <a href="https://github.com/KurrynDev13/Basalt-Ada">Basalt-Ada</a> (0.12.0 line, <code>v0.12.0-ada.3</code>), with optimizations for low-VRAM and constrained-RAM setups</h3>

<p align="center">
  Runs 35B-class mixture-of-experts and dense models on <strong>NVIDIA Ampere (<code>sm_86</code>: RTX 3060 / 3070 / 3080 / 3090 and A-series; optional peer builds add <code>sm_80</code> multi-GPU peer kernels)</strong> with three-tier VRAM &rarr; RAM &rarr; NVMe execution, an elastic KV cache, speculative drafting and dynamic GPU vision &mdash; served through the OpenAI-compatible (<code>/v1/chat/completions</code>, <code>/v1/responses</code>) and Anthropic (<code>/v1/messages</code>) APIs and a built-in web UI. Built to scale cleanly from high-VRAM workstations down to low-VRAM, constrained-RAM machines.
</p>

---

## Overview

**Basaltere** adapts [Basalt](https://github.com/jesdga95/basalt) (Blackwell `sm_120`) and [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) (Ada `sm_89`) to **NVIDIA Ampere (`sm_86`, with an opt-in `sm_80` peer build)**. A model's attention and recurrent trunk, dense layers, KV cache, drafter and hottest routed experts stay in **VRAM**; colder experts sit in **system RAM** (`AVX2` / `AVX-512`, page-locked up to the driver's budget); any overflow spills cleanly to **NVMe** (`Direct I/O` / `mmap`). The engine is the same tree as upstream — one build, one primary architecture (`-DCMAKE_CUDA_ARCHITECTURES=86`). This release is built on Basalt-Ada's `0.12.0` line (`v0.12.0-ada.3`, main `f0a841c90`): discrete-GPU prefill slicing, `--no-ui` and `/v1/responses` prompt progress, the register-held GDN commit, EXL3 byte permutes, the Mistral 5 GDP scans, the STQ prompt tile slots and the two-stage Q6_K head scores, together with the Ampere-specific kernels, low-VRAM behaviour and expert-tier fixes listed below.

---

## What Basaltere Adds Over Basalt-Ada

- **v6.1 base rebase (`v0.12.0-ada.3`)**: prefill keeps its chunk on cards that publish no L2 size (`hc_l2_slice` returns the largest slice, and a BF16 chunk stays whole when even a 256-token slice exceeds L2), `--no-ui` disables the web console and its routes while the client APIs stay on, and `/v1/responses` reports prompt progress as `response.in_progress` events. The NVFP4 cache-row decode is cheaper (E2M1 byte permutes and an in-lane Hadamard, bitwise identical), the signed NVFP4 single-token CPU rows no longer stage decoded blocks under MSVC, and the DMTP path needs less activation storage and keeps no duplicate copy of the BF16 drafter weights.
- **v6.0 Ampere kernels and pinning**: the two-stage Q6_K scoring head covers 2,048-wide rows and scores DFlash 2 drafts, the fused INT8 v2 prompt kernels handle the i-quant down rows (IQ2/IQ3/IQ4_XS), resident NVFP4 experts plan their blocks in chunks with INT8 activations, and below `sm_90` the MXFP8 and FP4 paths decode E4M3 in software instead of emulating FP8 tensor cores. A resident RAM complement that is larger than the adapter's host mapping budget now registers up to the driver's page-lock budget slice by slice and keeps only the remainder pageable.
- **v6.0 low-VRAM and serving behaviour**: automatic expert-cache and KV room queries read the paged card's physical free VRAM, a per-request VRAM commit sweep keeps memory flat across requests, a prompt read clamps its loan chunk to the slots the live cache can lend, and an explicit `--vram-reserve-mib` is honoured down to `0 MiB` (with a warning below `256 MiB` on a paged driver). `POST /shutdown` stops the server gracefully on loopback (or with an API key), the Windows console gets VT colour sequences, and the web UI and OpenAPI document carry Basaltere branding.
- **64-row peer window**: the peer expert window and its glue cap are raised, with the EXL3 staging in dynamic shared memory so the wider window fits a 6 GB card beside its peers.
- **v5.4 opt-in KV and QSA controls on the 0.12 base**: `--kv-disk DIR` accepts rotated 4-bit KV (`nvfp4`) alongside `int8` (one 4096-byte sector page per packed block, inline scales, no per-layer RAM scale tables), `--kv-xpool on` keeps the first N streaming cells only in VRAM and the rest only in pinned RAM, `--qsa-top-k N` overrides the QSA selection budget, `--expert-residency device|host|disk` overrides the expert tier, and `--qsa-tail-mode off|mean|var|gaussian` adds an experimental virtual tail token for the QSA cells the selection skips. All default off or auto and leave the baseline path unchanged; guards and incompatibilities are in [docs/ampere-sm86.md](docs/ampere-sm86.md) and [configuration](docs/configuration/index.md).
- **Profiles, sizing and Windows hardening**: the automatic Qwen4 expert cache is sized from the paged card's physical free VRAM, a prompt read keeps the full chunk when elastic KV grows and trims, `--fused-prefill auto|on|off` chooses the larger of the fused INT8 and MMQ prompt paths that fits the live cache, and a prompt loan region is bounded by the cache slots that are actually free. The engine keeps a `ram-reserve-mib` floor, releases eligible large GPU backing allocations between requests on Windows with `--release-vram-commit`, and fixes a `cmd.exe` ANSI console problem.
- **Adaptive fused INT8 prefill**: `--fused-prefill auto|on|off` (default `auto`) picks the fused INT8 or MMQ prompt plan whose staging lets the card keep the larger prompt chunk; measurements are in [docs/ampere-sm86.md](docs/ampere-sm86.md).
- **Zero-write NVFP4 pack loading**: packs that store hyper-connection matrices in E4M3 are decoded to the engine's 8-bit copies in RAM while the pack is read, with no repack and **0 B written to disk**.
- **Ampere model coverage**: Qwen4-35B-A3B, Qwen3.8/Qwen3.6 families, Mistral 5 Nano, Muse Glimmer 1.5, Hy4-flash and Hy4.1-flash, Inkling 2 Mini, Gemma 4, ERNIE-5.5-Flash and GLM-5.3-Flash compile and run their below-`sm_90` paths on `sm_86`. `DeepSeek-V4.1-Flash` needs `sm_90+` thread-block clusters and is left out of a below-`sm_90` build automatically. `Qwen3.6-35B-A3B` (`qwen35moe`) is opt-in: build with `-DBASALT_MODELS=...;qwen35moe`.
- **Unified adapters from the 0.12 base**: LoRA adapters and control vectors run beside the base model, each under a name of its own, through `--adapter FILE[,scale=S][,layers=A-B][,mode=add|project][,decode-only=1|0]` or the config's `adapter` key. The legacy `--control-vector`, `--control-vector-scaled`, `--control-vector-layer-range`, `--cvec-mode` and `--cvec-dir` flags are **removed** by the 0.12 line.

---

## Requirements

- **GPU:** NVIDIA Ampere `sm_86` — RTX 3060 / 3070 / 3080 / 3090 and `sm_86` A-series cards (optional `-DPEER_AMPERE=ON` builds add `sm_80` peer kernels)
- **Driver:** NVIDIA **R580 or newer** (CUDA 13 driver); the engine opens `nvcuda.dll` at run time
- **CUDA 13 runtime:** cuBLAS `cublas64_13.dll` and `cublasLt64_13.dll` beside the executable or on `PATH` (the CUDA runtime itself is linked statically)
- **Windows:** x64; the release executables link the MSVC runtime statically, so no Visual C++ redistributable is required at run time
- **Python:** 3.12+ for the server, with `uv` (source checkout) or a venv from `requirements.txt` (release archive)
- **Source build:** CUDA 13.x, CMake 3.24+, Ninja, MSVC 2022 (Windows) or GCC 13+ (Linux)
- **Memory & storage:** enough system RAM for the resident expert tier (the engine keeps a `ram-reserve-mib` floor free for the OS; the rest spills to NVMe), plus a fast PCIe NVMe SSD for cold experts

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
- Linux x64 is ready for verification on the `0.12.0` line (build, CPU tests and the `qwen4_optimize.py --plan-only` matrix are portable); it is not live-tested on this line. The last live Linux pass was on the `0.8.0` line — see [Linux x64 verification](docs/ampere-sm86.md#linux-x64-verification) for the setup (`-DIQ_FIXTURE_PYTHON`), the low-`vram-reserve-mib` note and the test matrix to repeat.

- `-DCMAKE_CUDA_ARCHITECTURES=86` selects `sm_86` (the configure accepts `80`, `86`, `89`, `120`, `121`). Add `-DPEER_AMPERE=ON` for a `sm_86` + `sm_80` multi-GPU peer build (that build writes `bin/` like `build-sm86`; rebuild `build-sm86` before benchmarking or releasing).
- Leave out `-DBASALT_MODELS` (or pass `all`) to build the default model set; `DeepSeek-V4.1-Flash` (`deepseek41`) is left out of a below-`sm_90` build automatically because its attention index needs thread-block clusters, and `Qwen3.6-35B-A3B` (`qwen35moe`) is opt-in — add it with `-DBASALT_MODELS=all;qwen35moe`. `-DBASALT_MODELS=qwen4exp` builds only Qwen4; semicolon lists select any subset.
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

- **Memory & low-VRAM cards:** `kv` picks the KV cache format (`fp16`, `int8` half-size, `nvfp4` rotated 4-bit, and `k8v4` hybrid). `kv-resident` keeps N KV cells per streaming layer in VRAM while the rest streams from pinned RAM, `vram-reserve-mib` leaves VRAM headroom above the model (down to `0` is honoured on Qwen4-35B-A3B, with a warning below `256 MiB` on a paged driver), `resident-budget-gib` caps RAM-resident experts, `ram-reserve-mib` keeps RAM free for the OS, `prefill` caps the prompt chunk size, and `fused-prefill` selects `auto`, `on` or `off` for the fused INT8 prompt kernels. For long single-conversation contexts with INT8 or rotated 4-bit KV and an explicit `kv-resident`, `--kv-disk DIR` streams committed KV blocks from disk instead of holding them in RAM. `max-context` caps the context window, and prompts over the VRAM elastic-KV ceiling are refused rather than truncated. Opt-in experimental controls (all off or auto by default): `kv-xpool` (prefix-resident host KV under `kv-resident`), `qsa-top-k` (QSA selection budget in cells), `expert-residency` (`device`, `host` or `disk` expert tier override) and `qsa-tail-mode` (`off`, `mean`, `var` or `gaussian` tail correction for unselected QSA cells) — see [configuration](docs/configuration/index.md) for their validation and guards.
- **Speculative decode & serving:** `spec` sets the verify window ceiling (DFlash 2 / MTP windows up to N rows; suffix lookup adds up to two more) and `--suffix-draft 3` is the default suffix-lookup match length. `grammar: true` holds tool calls and JSON answers to their schema; `eos-ids` overrides a pack's end-of-turn token ids; `checkpoint-pool-mib` and `adapt-swaps` tune checkpoint and expert-tier behaviour. See [configuration](docs/configuration/index.md) and [docs/ampere-sm86.md](docs/ampere-sm86.md) for details.
- **Adapters:** `--adapter FILE[,name=NAME][,scale=S][,layers=A-B][,mode=add|project][,decode-only=1|0]` (or the config's `adapter` key) loads LoRA adapters and control vectors beside the base model, each under a name of its own — see [adapters](docs/configuration/adapters.md).
- **Multi-GPU:** `--gpu` selects the cards and `--gpu-mode peer|split|tensor|pool` picks what they do together (`tensor` for Qwen4-35B-A3B and Mistral 5 Nano on two cards); `--gpu-share` sets relative shares. Peer builds need the `sm_80` peer kernels (`-DPEER_AMPERE=ON`).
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

**Verified on v6.1 (Windows 11 x64, single Ampere GPU):** Qwen4-35B-A3B loads and serves at 262K context with INT8 KV and at 524K with rotated 4-bit KV, answers basic requests, passes a grammar-constrained tool call and dynamic vision, and writes **0 B** to its pack across pre-quantized and block-quant NVFP4 layouts; the opt-in `--kv-disk` (`nvfp4` and `fp16`), `--kv-xpool`, `--qsa-top-k`, `--expert-residency`, `--qsa-tail-mode` and zero-VRAM-reserve paths pass their own parity tests, CPU tests and live runs on the release binary. Inkling 2 Mini loads at 196K context, answers and calls tools with **0 B** written. CPU and kernel parity suites pass across the built `0.12` models (Mistral 5 Nano, Gemma 4, Inkling 2, Qwen3.8/Qwen4 families, Hy4-flash/Hy4.1-flash, ERNIE-5.5-Flash, GLM-5.3-Flash, Muse Glimmer 1.5), while `DeepSeek-V4.1-Flash` is left out below `sm_90`. Other models compile and pass their parity suites but were not loaded with live weights on this card; multi-GPU speed is untested. Linux x64 was last verified live on the `0.8.0` line; the `0.12.0` line is ready for Linux verification (`cmake`/`ninja` steps and `ntfs3` note in [Build from source](#build-from-source-linux-x64)).

**Reference Benchmark — single-machine results.** These measurements are from the **v6.1** build (`0.12.0-ada.3` line) on one reference system; optimal flags (`--spec`, `--kv`, memory budgets) vary with GPU, VRAM, CPU and system RAM. Only expect these numbers to replicate on the reference setup. Full hardware details, quality and PPL tables and context ceilings are in **[docs/ampere-sm86.md](docs/ampere-sm86.md)**.

Reference setup: Windows 11 x64 · NVIDIA RTX 3060 Laptop GPU 6 GB (`sm_86`) · Intel i7-12700H · 24 GB DDR5 · NVMe · CUDA 13.4 · Qwen4-35B-A3B (IQ3_XXS) · INT8 KV.

| Metric | Basaltere v6.1 (single-machine) |
| --- | --- |
| Load | **12.1 s** |
| 64K prompt prefill | **2,695 tok/s** |
| Long-answer decode (4,096 tokens) | **67.2 tok/s** |
| VRAM use (max observed) | **~5.4 GiB** |
| Prompt read chunk | **4,096 tokens** |
| Verified contexts | **262K (INT8 KV), 524K (rotated 4-bit KV)**; Inkling 2 196K (rotated 4-bit KV) |
| Disk writes to model packs | **0 B** |

v6.1 matches v6.0 within run variance on the reference pack (prefill within one percent, decode a few percent higher) and
is a few percent faster on the NVFP4 pack, with the same 0 B written to disk at load and the same prompt chunk; the
quality checks and the fresh PPL readings are unchanged or slightly better. All benchmark, quality, and context-ceiling
numbers are single-machine reference results; see [docs/ampere-sm86.md](docs/ampere-sm86.md).

---

## Documentation

- **This fork (deep dive):** [Ampere `sm_86` on 0.12.0](docs/ampere-sm86.md)
- **Run it:** [running](docs/running.md), [configuration](docs/configuration/index.md), [examples](docs/configuration/examples.md), [models & router](docs/configuration/models.md), [sampling](docs/configuration/sampling.md), [adapters](docs/configuration/adapters.md), [GPUs](docs/configuration/gpus.md), [adaptive tier](docs/configuration/adaptive.md), [Qwen4 configuration helper](docs/qwen4-optimize.md)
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
- **Models:** [Qwen](https://huggingface.co/Qwen), [DeepSeek](https://huggingface.co/deepseek-ai), [Tencent](https://huggingface.co/tencent) (Hy4-flash and Hy4.1-flash), Thinking Machines Lab (Inkling 2 Mini), [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash), [Google](https://huggingface.co/google) (Gemma 4), [Mistral AI](https://huggingface.co/mistralai) (Mistral 5 Nano) and [Meta](https://huggingface.co/meta-models) (Muse Glimmer 1.5), under the licences on their cards;
  [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints;
  [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 27B (Apache-2.0); [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter.
- **LPTune:** [LatentPort/latentport](https://github.com/LatentPort/latentport) (Apache-2.0),
  adapters [LPTune-Qwen4-35b-Efficient](https://huggingface.co/latentport/LPTune-Qwen4-35b-Efficient)
  and [LPTune-Qwen3.8-27b-Efficient](https://huggingface.co/latentport/LPTune-Qwen3.8-27b-Efficient).

- **[Basalt](https://github.com/jesdga95/basalt)** by jesdga95 and contributors — the engine, its design and most of every file (MIT, [LICENSE](LICENSE)).
- **[Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada)** by KurrynDev13 — the `0.12.0` line (`v0.12.0-ada.3` `f0a841c90`) this fork builds directly on: Ada port, hybrid MoE, adapters and control vectors, DFlash 2 and DFly2.1 drafting, QSA, elastic KV, resident RAM tiers, GPU tensor mode, Muse Glimmer, Hy4.1-flash, ZHA attention, `--no-ui`, `/v1/responses` prompt progress, discrete-GPU prefill slicing and the router/MoE geometry fixes.
- **[Basalt-Ampere](https://github.com/dunkman/basalt-ampere)** by dunkman — the Ampere (`sm_86`/`sm_80`) work this release takes named fixes from (the FP16-accumulate product gate, resident NVFP4 chunked prefill, split-pipeline prompt backing, lone surrogates, Mistral MTP FP8 rows, two-stage Q6_K scoring, the L2 slicing skip and the NVFP4 cache-row decode); each pick is credited in [CREDITS.md](CREDITS.md).
- **[Strata](https://github.com/Niko1221/Strata)**, **[Infernix](https://github.com/Wallawalla47/Infernix)**, **[ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)**, **[NInfer](https://github.com/Neroued/ninfer)** — quant formats, CPU dot products and MMQ.
- **[PolyStrata](https://github.com/simplexai-labs/PolyStrata)** — WDDM free-VRAM fold and `--release-vram-commit`.
- **[Basalt-RTX40](https://github.com/FahadAlAlawi/Basalt-RTX40)** — prior art for running this engine below Blackwell.
- **Models & quantizations:** Qwen, Unsloth, bartowski, NVIDIA, inclusionAI, DeepSeek, Tencent, Baidu, Google.

The web UI's upstream support links point at Basalt's and Basalt-Ada's authors, not at this fork.

## License

**MIT** — see [LICENSE](LICENSE). Every upstream and third-party notice is preserved in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
