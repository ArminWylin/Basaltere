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

**Basaltere** adapts [Basalt](https://github.com/jesdga95/basalt) (Blackwell `sm_120`) and [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) (Ada `sm_89`) to **NVIDIA Ampere (`sm_86`, with an opt-in `sm_80` peer build)**. A model's attention and recurrent trunk, dense layers, KV cache, drafter and hottest routed experts stay in **VRAM**; colder experts sit pinned in **system RAM** (`AVX2` / `AVX-512`); any overflow spills cleanly to **NVMe** (`Direct I/O` / `mmap`). The engine is the same tree as upstream — one build, one primary architecture (`-DCMAKE_CUDA_ARCHITECTURES=86`). This release is built on Basalt-Ada's `0.11.0` line (`v0.11.0-ada.4`, main `771dd3bb1`): disk-backed INT8 KV streaming (`--kv-disk`), two-card tensor mode (`--gpu-mode tensor` for Qwen4 and Mistral 5), wider `--spec` verify windows, LoRA adapter merging (`--lora`), chat-template files, `--prompt-tight-staging` / `--route-tail-skip` / `--prompt-replay`, Mistral 5 Nano Q8_0 vision, Muse Glimmer MXFP8 and prompt INT8 paths on compute capability 8.x, 256-row NVFP4 down tiles, E2M1 byte-permute conversion, Windows working-set trimming and multi-slot `--kv-resident`, the web console editor and the `0.11` model registry.

---

## What Basaltere Adds Over Basalt-Ada

- **v5.4 opt-in KV and QSA controls**: disk-backed KV streaming (`--kv-disk DIR`) now accepts rotated 4-bit KV (`nvfp4`) alongside `int8`, with one 4096-byte sector page per packed block, inline scales (no per-layer RAM scale tables) and about half the host-to-device copy per block; the fused decode append honours the disk tier's host ring. `--kv-xpool on` keeps the first N cells of each streaming QSA layer only in VRAM and the rest only in pinned RAM, so the pinned host copy holds `pages - slots` blocks instead of the whole cache and no residency map is allocated. `--qsa-top-k N` overrides the QSA selection budget, `--expert-residency device|host|disk` overrides the expert tier, and `--qsa-tail-mode off|mean|var|gaussian` adds an experimental virtual tail token for the QSA cells the selection skips. All of these default off or auto and leave the baseline path unchanged; guards and incompatibilities are listed in [docs/ampere-sm86.md](docs/ampere-sm86.md) and [configuration](docs/configuration/index.md). Upstream and community fixes cover boolean rejection on value-taking config flags, expert-pool gate release on setup failure, lone-surrogate prompt handling, disk-restore RAM protection, peer doorbell and upload retries, and Mistral 5 window scheduling.
- **v5.3 Ampere prefill and read-ahead**: NVFP4 and Adabess expert prefill below `sm_90` runs on per-row symmetric INT8 `m16n8k32` tensor cores with exact INT32 accumulation (the flat FP8 batch stays sm_89-only), prompt attention over INT8 KV pools computes integer query-key products on compute capability 8.x, 2048-row projections past T=8 take the MMA path, NVFP4 gate/up tiles run deeper pipelines, wide NVFP4 decode kernels stage with tensor copies, and with every expert card-resident a decode window reads the next half's weights into L2 while the dependent half runs (bitwise identical). The stream-every-expert threshold and adaptive swap count follow the measured host-to-device link bandwidth. Cross-card staged copies reject invalid device ordinals before allocating.
- **v5.2 fixes**: looped-window expert rings and batch states count window steps, shared blocks in window GEMM and QSA prompt union align to a 32-byte `cp.async` boundary, the 7/8-row hyper-connection read stays in registers, non-regular LoRA files are refused portably, verifier buffers are shared and cell scores are sized by block, the stall watchdog can exit while stdout is held, incompatible native projections skip startup retries, timed-out cache clears drain before retry, and batch identity reports the correct RAM expert count.
- **Basalt-Ada `v0.11.0-ada.4` base**: adds per-row INT8 `m16n8k32` NVFP4 expert prefill, integer QK prompt attention over INT8 pools, deeper NVFP4 gate/up tiles, tensor-copy staging for wide NVFP4 decode kernels, link-speed-aware expert streaming thresholds, shared VRAM slots for uniform-size expert layers, checkpoint/slot-selection fixes and JSON-Schema pattern warnings. Earlier base work includes Windows working-set trimming with the trim-before-stop grace window, disk-backed KV streaming I/O and deadline fixes, multi-slot KV residency, 256-row NVFP4 down tiles below `sm_90`, E2M1 byte-permute conversion, INT8 prompt products for Muse Glimmer on compute capability 8.x, GDN split recurrence at 32 rows across widths, `--lora`, `--chat-template-file`, `--prompt-tight-staging`, `--route-tail-skip`, `--prompt-replay`, a Mistral 5 Nano Q8_0 vision tower, and `--legacy-pack` conversion fixes.
- **Hybrid-CPU P-core worker pinning**: `--pool-affinity p-cores` restricts CPU expert workers to a hybrid processor's performance cores, and low-power efficiency cores are classified separately from standard efficiency cores; `auto` (default) stays unpinned.
- **Profile-aware GPU plan and low-VRAM controls**: the automatic Qwen4 expert cache is sized from the ranked profile's padded expert blobs (packing small experts into the room of a large one), CPU spill stays visible when peers hold duplicate experts, an explicit cache count is never trimmed up by the plan, and `--min-free-vram-wait` controls how long a load waits for `--min-free-vram-mib` to be satisfied. Explicit `--vram-reserve-mib` values are honored down to zero on Qwen4 models (the unset default is unchanged) with a warning on paged/WDDM drivers, and the load-time free-VRAM headroom check warns when free memory falls below the safe floor.
- **Ampere and verifier correctness**: wide prompt products below `sm_90` keep FP32 accumulation (preserving the v5.0 tool-calling quality behavior); narrow verifier plans stay within their staging buffer; layer splits hand over their pending write between stages; Mistral 5 tensor mode refuses unsupported `< sm_120` builds and non-MXFP4 packs before allocation.
- **Native standalone `sm_86` build (`-DCMAKE_CUDA_ARCHITECTURES=86`) and optional `sm_80` peer build (`-DPEER_AMPERE=ON`)**: one `sm_86` build with 100 % `sm_86` cubins, software E4M3 conversion paths where Ampere has no FP8 tensor core, INT8 tensor cores (`m16n8k32.s8`) + `dp4a` for the rest, and safe `< sm_90` gating (unsupported paths compile out and refuse clearly, never silently produce wrong output). `PEER_AMPERE=ON` additionally compiles the `sm_80` peer kernels for multi-GPU peer mode.
- **Adaptive fused INT8 prefill and low-VRAM reserve handling**: `--fused-prefill auto|on|off` (default `auto`) chooses the larger of the fused INT8 and MMQ prompt paths that fits the live expert cache, and a prompt reserve floor keeps prompt buffers from starving decode slots. Measurements and reserve behavior are in [docs/ampere-sm86.md](docs/ampere-sm86.md).
- **Elastic-KV prompt-chunk recovery and robust prompt loans**: when elastic KV growth trims the expert cache, the next prompt read reclaims spare KV cells, regrows the cache tail and restores the full prompt chunk; active request and reused-prefix cells are never trimmed. The elastic index + RoPE arena stays streamed under `--kv-resident` (the VRAM floor holds), and a prompt read clamps its loan chunk to the cache slots actually available at read time, so long prompts never request buffers the live cache cannot lend.
- **`0.11` model registry on Ampere**: Qwen4-35B-A3B, Qwen3.8/Qwen3.6 families, Mistral 5 Nano, Muse Glimmer 1.5 (text, images, video and DFlash 2, incl. MXFP8 and `Q2_0` support), Inkling 2 Mini, Gemma 4, Hy4-flash, ERNIE-5.5-Flash and GLM-5.3-Flash compile and run their below-`sm_90` paths on `sm_86`. `DeepSeek-V4.1-Flash` needs `sm_90+` thread-block clusters and is left out of a below-`sm_90` build automatically.
- **Zero-write NVFP4 pack loading**: packs that store hyper-connection matrices in E4M3 only are decoded to the engine's 8-bit copies in RAM while the pack is read, with no repack and **0 B written to disk**. Pre-quantized NVFP4 dense and head layouts also run faster on `sm_86` than block-quant variants with identical expert blobs.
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

- **Memory & low-VRAM cards:** `kv` picks the KV cache format (`fp16`, `int8` half-size, `nvfp4` rotated 4-bit, and `k8v4` hybrid). `kv-resident` keeps N KV cells per streaming layer in VRAM while the rest streams from pinned RAM, `vram-reserve-mib` leaves VRAM headroom above the model, `resident-budget-gib` caps RAM-resident experts, `ram-reserve-mib` keeps RAM free for the OS, `prefill` caps the prompt chunk size, and `fused-prefill` selects `auto`, `on` or `off` for the fused INT8 prompt kernels. For long single-conversation contexts with INT8 or rotated 4-bit KV and an explicit `kv-resident`, `--kv-disk DIR` streams committed KV blocks from disk instead of holding them in RAM. `max-context` caps the context window, and prompts over the VRAM elastic-KV ceiling are refused rather than truncated. Opt-in experimental controls (all off or auto by default): `kv-xpool` (prefix-resident host KV under `kv-resident`), `qsa-top-k` (QSA selection budget in cells), `expert-residency` (`device`, `host` or `disk` expert tier override) and `qsa-tail-mode` (`off`, `mean`, `var` or `gaussian` tail correction for unselected QSA cells) — see [configuration](docs/configuration/index.md) for their validation and guards.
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

**Verified on v5.4 (Windows 11 x64, single Ampere GPU):** Qwen4-35B-A3B loads and serves at 262K context with INT8 KV and at 524K with rotated 4-bit KV, answers basic requests, passes a grammar-constrained tool call and dynamic vision, and writes **0 B** to its pack across pre-quantized and block-quant NVFP4 layouts; the opt-in `--kv-disk` (`nvfp4`), `--kv-xpool`, `--qsa-top-k`, `--expert-residency` and `--qsa-tail-mode` paths pass their own parity tests, CPU tests and live smokes on the release binary. Inkling 2 Mini (converted Unsloth UD-Q3_K_XL GGUF with mixed NVFP4 and sidecar layers) loads at 196K context, answers, and calls tools with **0 B** written. CPU and kernel parity suites pass across the built `0.11` models (Mistral 5 Nano, Gemma 4, Inkling 2, Qwen3.8/Qwen4 families, Hy4-flash, ERNIE-5.5-Flash, GLM-5.3-Flash, Muse Glimmer 1.5), while `DeepSeek-V4.1-Flash` is left out below `sm_90`. Other models compile and pass their parity suites but were not loaded with live weights on this card; multi-GPU speed is untested. Linux x64 was last verified live on the `0.8.0` line; the `0.11.0` line is ready for Linux verification (`cmake`/`ninja` steps and `ntfs3` note in [Build from source](#build-from-source-linux-x64)).

**Reference Benchmark — single-machine results.** These measurements are from the **v5.4** build (`0.11.0` line) on one reference system; optimal flags (`--spec`, `--kv`, memory budgets) vary with GPU, VRAM, CPU and system RAM. Only expect these numbers to replicate on the reference setup. Full hardware details, quality and PPL tables, NVFP4 layout comparison, reserve behavior, and context ceilings are in **[docs/ampere-sm86.md](docs/ampere-sm86.md)**.

Reference setup: Windows 11 x64 · NVIDIA RTX 3060 Laptop GPU 6 GB (`sm_86`) · Intel i7-12700H · 24 GB DDR5 · NVMe · CUDA 13.4 · Qwen4-35B-A3B (IQ3_XXS) · INT8 KV.

| Metric | Basaltere v5.4 (single-machine) |
| --- | --- |
| Load | **17.1 s** |
| 64K prompt prefill | **2,735 tok/s** |
| Long-answer decode (4,096 tokens) | **65.6 tok/s** |
| VRAM use (max observed) | **~5.4 GiB** |
| Prompt read chunk | **16,384 tokens** |
| Verified contexts | **262K (INT8 KV), 524K (rotated 4-bit KV)**; Inkling 2 196K (rotated 4-bit KV) |
| Disk writes to model packs | **0 B** |

v5.4 is performance-neutral within run variance of v5.3 on both Qwen4 packs (prefill, decode and peak memory alike) and quality gates are unchanged. All benchmark, quality, and context-ceiling numbers are single-machine reference results; see [docs/ampere-sm86.md](docs/ampere-sm86.md).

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
