<p align="center">
  <img src="assets/basalt-mark.svg" alt="Basaltere" width="96">
</p>

<h1 align="center">Basaltere</h1>

<h3 align="center">NVIDIA Ampere (<code>sm_86</code> and <code>sm_80</code> peer) inference engine &mdash; fork of <a href="https://github.com/jesdga95/basalt">Basalt</a> / <a href="https://github.com/KurrynDev13/Basalt-Ada">Basalt-Ada</a> (0.11.0 line), with optimizations for low-VRAM and constrained-RAM setups</h3>

<p align="center">
  Runs 35B-class mixture-of-experts and dense models on <strong>NVIDIA Ampere (<code>sm_86</code>: RTX 3060 / 3070 / 3080 / 3090 and A-series; optional peer builds add <code>sm_80</code> multi-GPU peer kernels)</strong> with three-tier VRAM &rarr; RAM &rarr; NVMe execution, an elastic KV cache, speculative drafting and dynamic GPU vision &mdash; served through the OpenAI-compatible (<code>/v1/chat/completions</code>, <code>/v1/responses</code>) and Anthropic (<code>/v1/messages</code>) APIs and a built-in web UI. Built to scale cleanly from high-VRAM workstations down to low-VRAM, constrained-RAM machines.
</p>

---

## Overview

**Basaltere** adapts [Basalt](https://github.com/jesdga95/basalt) (Blackwell `sm_120`) and [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) (Ada `sm_89`) to **NVIDIA Ampere (`sm_86`, with an opt-in `sm_80` peer build)**. A model's attention and recurrent trunk, dense layers, KV cache, drafter and hottest routed experts stay in **VRAM**; colder experts sit pinned in **system RAM** (`AVX2` / `AVX-512`); any overflow spills cleanly to **NVMe** (`Direct I/O` / `mmap`). The engine is the same tree as upstream — one build, one primary architecture (`-DCMAKE_CUDA_ARCHITECTURES=86`). This release is built on Basalt-Ada's `0.11.0` line (`v0.11.0-ada.3`, main `9cee10da1`): disk-backed INT8 KV streaming (`--kv-disk`), two-card tensor mode (`--gpu-mode tensor` for Qwen4 and Mistral 5), wider `--spec` verify windows, LoRA adapter merging (`--lora`), chat-template files, `--prompt-tight-staging` / `--route-tail-skip` / `--prompt-replay`, Mistral 5 Nano Q8_0 vision, Muse Glimmer MXFP8 and prompt INT8 paths on compute capability 8.x, 256-row NVFP4 down tiles, E2M1 byte-permute conversion, Windows working-set trimming and multi-slot `--kv-resident`, the web console editor and the `0.11` model registry.

---

## What Basaltere Adds Over Basalt-Ada

- **v5.2 engine fixes and kernel alignment**: looped-window expert rings and batch states count steps rather than model layers; shared blocks in window GEMM and QSA prompt union start on a 32-byte `cp.async` boundary; the 7/8-row hyper-connection read stays in registers; LoRA adapter files that are not regular files are refused with a clear error on every standard library; verifier score/logit buffers are shared and cell scores are sized by block; the stall watchdog can exit while a protocol writer holds stdout; startup skips retries for incompatible native projection matrices; timed-out cache clears drain before a retry; and batch identity reports the correct RAM expert count.
- **Rebased onto Basalt-Ada `v0.11.0-ada.3` (`9cee10da1`) late-December fixes and features**: Windows working-set trimming (behind the platform layer) with the trim-before-stop grace window; `--kv-disk` IOCP/read-deadline fixes; multi-slot `--kv-resident`; 256-row NVFP4 down tiles below `sm_90`; E2M1 byte-permute conversion; INT8 prompt products for Muse Glimmer on compute capability 8.x; GDN split recurrence at 32 rows across widths; `--lora`, `--chat-template-file`, `--prompt-tight-staging`, `--route-tail-skip`, `--prompt-replay`; Mistral 5 Nano Q8_0 vision tower; and `--legacy-pack` conversion fixes.
- **Hybrid-CPU P-core worker pinning**: `--pool-affinity p-cores` restricts CPU expert workers to a hybrid processor's performance cores, and low-power efficiency cores are classified separately from standard efficiency cores; `auto` (default) stays unpinned.
- **Profile-aware GPU plan and low-VRAM controls**: the automatic Qwen4 expert cache is sized from the ranked profile's padded expert blobs (packing small experts into the room of a large one), CPU spill stays visible when peers hold duplicate experts, an explicit cache count is never trimmed up by the plan, and `--min-free-vram-wait` controls how long a load waits for `--min-free-vram-mib` to be satisfied. Explicit `--vram-reserve-mib` values are honored down to zero on Qwen4 models (the unset default is unchanged) with a warning on paged/WDDM drivers, and the load-time free-VRAM headroom check warns when free memory falls below the safe floor.
- **Ampere and verifier correctness**: wide prompt products below `sm_90` keep FP32 accumulation (preserving the v5.0 tool-calling quality behavior); narrow verifier plans stay within their staging buffer; layer splits hand over their pending write between stages; Mistral 5 tensor mode refuses unsupported `< sm_120` builds and non-MXFP4 packs before allocation.
- **Native standalone `sm_86` build (`-DCMAKE_CUDA_ARCHITECTURES=86`) and optional `sm_80` peer build (`-DPEER_AMPERE=ON`)**: one `sm_86` build with 100 % `sm_86` cubins, software E4M3 conversion paths where Ampere has no FP8 tensor core, INT8 tensor cores (`m16n8k32.s8`) + `dp4a` for the rest, and safe `< sm_90` gating (unsupported paths compile out and refuse clearly, never silently produce wrong output). `PEER_AMPERE=ON` additionally compiles the `sm_80` peer kernels for multi-GPU peer mode.
- **Adaptive fused INT8 prefill and low-VRAM cliff recovery**: the fused INT8 prompt kernels cover the `IQ3_XXS` packs' `IQ3_S` / `IQ4_XS` / i-quant down rows and the mixed gate/up pairs. `--fused-prefill auto|on|off` (default `auto`) chooses the larger of the fused path's and the MMQ path's affordable chunk against the live expert cache, so a card whose cache just shrank keeps a near-full prompt chunk instead of collapsing to a tiny one; a reserve floor keeps the prompt's own buffers from starving decode slots. At `vram-reserve-mib: 1024` the 64K prompt prefill stays near **1,490 tok/s** (v4.2 collapsed to ~1,048 tok/s at that reserve).
- **Elastic-KV prompt-chunk recovery and robust prompt loans**: when elastic KV growth trims the expert cache, the next prompt read reclaims spare KV cells, regrows the cache tail and restores the full prompt chunk; active request and reused-prefix cells are never trimmed. The elastic index + RoPE arena stays streamed under `--kv-resident` (the VRAM floor holds), and a prompt read clamps its loan chunk to the cache slots actually available at read time, so long prompts never request buffers the live cache cannot lend.
- **`0.11` model registry on Ampere**: Qwen4-35B-A3B, Qwen3.8/Qwen3.6 families, Mistral 5 Nano, Muse Glimmer 1.5 (text, images, video and DFlash 2, incl. MXFP8 and `Q2_0` support), Inkling 2 Mini, Gemma 4, Hy4-flash, ERNIE-5.5-Flash and GLM-5.3-Flash compile and run their below-`sm_90` paths on `sm_86`. `DeepSeek-V4.1-Flash` needs `sm_90+` thread-block clusters and is left out of a below-`sm_90` build automatically.
- **Zero-write stock `0.7` `NVFP4` pack loading:** packs that store hyper-connection matrices in E4M3 only are decoded to the engine's 8-bit copies in RAM while the pack is read — no repack, no cache tree, **0 B written to disk**. On `sm_86` the stock `0.7` NVFP4 layout (pre-quantized int8 dense/head copies) also runs faster than a repacked variant that stores those tensors as GGUF block quants; both use identical NVFP4 expert blobs.
- **Low-VRAM / constrained-RAM and Windows stability:** `vision: dynamic` warm-up sized cleanly for smaller GPUs with its host staging released until the first image; F16 projector tensors served as BF16/F32 copies; a job object that kills the engine child with its parent; clean abrupt process exit; a `cmd.exe` ANSI console fix; explicit `--vram-reserve-mib` respected down to 256 MiB on paged drivers while keeping the unset default; Inkling 2 free-memory planning avoids double-counting the WDDM runtime reserve; graceful `POST /shutdown` (loopback-only without an API key) and recurring prompt-cache checkpoints; a compact `--profile` GPU stage breakdown on single-request decode and DFlash 2.
- **Strict Qwen tool-calling grammar and correctness fixes:** `grammar: true` holds tool calls and JSON answers to their schema (bare-type unions, literal closing tags, short empty `<parameter>` values, token-ref masks, Qwen4 reasoning calls, Gemma 4 split Unicode escapes, GLM parser finish/decoding, non-dict tool parameters). Mistral 5 finds its shipped `72 x 512` expert profile again (the next-token layer is counted apart from the blocks), its sampled top-k selection waits before clearing the candidate count (fixes a rare race / wrong picks on long prompts), and the Qwen4 batched GDN split recurrence clamps to its segment width so 17–32-row batch windows no longer exit.

---

## Requirements

- **GPU:** NVIDIA Ampere `sm_86` — RTX 3060 / 3070 / 3080 / 3090 and `sm_86` A-series cards (optional `-DPEER_AMPERE=ON` builds add `sm_80` peer kernels)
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
- Linux x64 is ready for verification on the `0.11.0` line (build, CPU tests and the `qwen4_optimize.py --plan-only` matrix are portable); it is not yet live-tested on this line. The last live Linux pass was on the `0.8.0` line — see [Linux x64 verification](docs/ampere-sm86.md#linux-x64-verification) for the setup (`-DIQ_FIXTURE_PYTHON`), the `vram-reserve-mib: 128` note and the test matrix to repeat.

- `-DCMAKE_CUDA_ARCHITECTURES=86` selects `sm_86` (the configure accepts `86`, `89`, `120`, `121`). Add `-DPEER_AMPERE=ON` for a `sm_86` + `sm_80` multi-GPU peer build (that build writes `bin/` like `build-sm86`; rebuild `build-sm86` before benchmarking or releasing).
- Leave out `-DBASALT_MODELS` (or pass `all`) to build the `0.11` model set; `DeepSeek-V4.1-Flash` (`deepseek41`) is left out of a below-`sm_90` build automatically because its attention index needs thread-block clusters, and the other models build. `-DBASALT_MODELS=qwen4exp` builds only Qwen4; semicolon lists select any subset.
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

- **Memory & low-VRAM cards:** `kv` picks the KV cache format (`int8` halves VRAM vs `fp16`; `nvfp4` is about half of `int8`'s memory and shares windows resident or streamed); `kv-resident` keeps N KV cells per streaming layer in VRAM while the rest streams from pinned RAM; `vram-reserve-mib` leaves VRAM headroom above the model; `resident-budget-gib` caps RAM-resident experts (unset = auto-sized to what the machine can spare); `ram-reserve-mib` sets RAM kept free for the OS (the engine's expert-tier floor grows with it); `prefill` caps the prompt chunk size; `fused-prefill` selects `auto` (default), `on` or `off` for the fused INT8 prompt kernels. For large contexts on constrained-RAM systems, `kv: nvfp4` halves the host KV memory and avoids SSD expert spill, while `kv: k8v4` with a smaller `prefill` reaches the highest context ceiling. `max-context` caps the context window; prompts over the VRAM elastic-KV ceiling are refused rather than truncated. For very long single-conversation contexts with `kv: int8` and an explicit `kv-resident`, `--kv-disk DIR` streams committed INT8 KV blocks from disk instead of holding them in RAM.
- **Speculative decode & serving:** `spec` sets the verify window ceiling (DFlash 2 / MTP windows up to N rows; suffix lookup adds up to two more) and `--suffix-draft 3` is the default suffix-lookup match length. `grammar: true` holds tool calls and JSON answers to their schema; `eos-ids` overrides a pack's end-of-turn token ids; `checkpoint-pool-mib` and `adapt-swaps` tune checkpoint and expert-tier behaviour. See [configuration](docs/configuration/index.md) and [docs/ampere-sm86.md](docs/ampere-sm86.md) for details.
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

**Functionality verified on v5.1 (Windows 11 x64, single Ampere GPU):** Qwen4-35B-A3B loads with `kv: int8` (262K) and `kv: nvfp4` (524K), answers `2+2 → 4`, passes a grammar-constrained tool call and `vision: dynamic`, and writes **0 B** to its pack on IQ3 and both NVFP4 layouts (stock 0.7 and repacked); Inkling 2 Mini (converted Unsloth UD-Q3_K_XL GGUF with mixed NVFP4 / `.scale`-sidecar layers) loads at 196K context, answers and calls tools with **0 B** written. CPU/parity suites pass across the built `0.11` models (Mistral 5 Nano, Gemma 4, Inkling 2, Qwen3.8/Qwen4 families, Hy4-flash, ERNIE-5.5-Flash, GLM-5.3-Flash, Muse Glimmer 1.5); `DeepSeek-V4.1-Flash` is left out below `sm_90`. On Qwen4 262K, the hard task suite passes 80/85 greedy, the 42-task suite passes 42/42 greedy with grammar, the 9-check quality suite passes 9/9 on IQ3 and both NVFP4 layouts, and the 6-domain PPL mean is 3.07. The other models compile and their parity suites pass, but no live weights for them were loaded on this card; multi-GPU speed is untested. Linux x64 was last verified live on the `0.8.0` line; the `0.11.0` line is ready for Linux verification (`cmake`/`ninja` steps and `ntfs3` note in [Build from source](#build-from-source-linux-x64)).

**Reference Benchmark — single-machine results.** These measurements are from the **v5.1** build (`0.11.0` line) on one reference system; optimal flags (`--spec`, `--kv`, memory budgets) vary with GPU, VRAM, CPU and system RAM. Only expect these numbers to replicate on the reference setup. Decode moves with draft-window state and prompt content; values are paired medians. Full hardware details, PPL/task results, NVFP4 pack comparison, cliff behaviour and context ceilings are in **[docs/ampere-sm86.md](docs/ampere-sm86.md)**.

Reference setup: Windows 11 x64 · NVIDIA RTX 3060 Laptop GPU 6 GB (`sm_86`) · Intel i7-12700H · 24 GB DDR5 · NVMe · CUDA 13.4 · Qwen4-35B-A3B (IQ3_XXS) · `kv: int8`.

| Metric | Basaltere v5.1 (single-machine) |
| --- | --- |
| Load | **19.1 s** |
| 64K prompt prefill | **2,689 tok/s** |
| Long-answer decode (4,096 tokens) | **67.5 tok/s** |
| Peak VRAM (`vram-reserve-mib: 256`) | **5,536 MiB** |
| Prompt chunk / expert path | **4,096 tokens / fused INT8** |
| Verified contexts | **262K (`int8`), 524K (`nvfp4`)**; Inkling 2 196K (`nvfp4`) |
| Disk writes to model packs | **0 B** |

A 5-pair alternating ABAB run against v5.0 measured 64K prefill **+0.05 %** and long-answer decode **−0.30 %** (within run variance), with identical peak VRAM and 0 B written. On the stock `0.7` NVFP4 pack the v5.0 build measured 64K prefill **+6.3 %** over the earlier 0.10-line build; v5.1 is ABAB parity-neutral with v5.0 on IQ3 and both NVFP4 layouts, while the stock `0.7` NVFP4 layout measured **+6.3 %** prefill / **+7.0 %** decode over a repacked variant on the same engine.

---

## Documentation

- **This fork (deep dive):** [Ampere `sm_86` on 0.11.0](docs/ampere-sm86.md)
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
- **[Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada)** by KurrynDev13 — the `0.11.0` line (`v0.11.0-ada.3` `9cee10da1`) this fork builds directly on: Ada port, hybrid MoE, DFlash 2 CUDA graphs, QSA, KV disk streaming, GPU tensor mode, `qsa_select`, Muse Glimmer, ZHA attention, router/MoE geometry fixes, LoRA, chat-template files, staged prompt routes and the expert-tier adaptive-swap fencing.
- **[Strata](https://github.com/Niko1221/Strata)**, **[Infernix](https://github.com/Wallawalla47/Infernix)**, **[ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)**, **[NInfer](https://github.com/Neroued/ninfer)** — quant formats, CPU dot products and MMQ.
- **[PolyStrata](https://github.com/simplexai-labs/PolyStrata)** — WDDM free-VRAM fold and `--release-vram-commit`.
- **[Basalt-Ampere](https://github.com/dunkman/basalt-ampere)** and **[Basalt-RTX40](https://github.com/FahadAlAlawi/Basalt-RTX40)** — prior art for running this engine below Blackwell.
- **Models & quantizations:** Qwen, Unsloth, bartowski, NVIDIA, inclusionAI, DeepSeek, Tencent, Baidu, Google.

The web UI's upstream support links point at Basalt's and Basalt-Ada's authors, not at this fork.

## License

**MIT** — see [LICENSE](LICENSE). Every upstream and third-party notice is preserved in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
