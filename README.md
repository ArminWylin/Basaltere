<p align="center">
  <img src="assets/basalt-mark.svg" alt="Basaltere" width="96">
</p>

<h1 align="center">Basaltere</h1>

<h3 align="center">NVIDIA Ampere (<code>sm_86</code>) inference engine for 35B-class mixture-of-experts models on a 6 GB GPU</h3>

<p align="center">
  A fork of <a href="https://github.com/jesdga95/basalt">Basalt</a> through <a href="https://github.com/KurrynDev13/Basalt-Ada">Basalt-Ada</a>: three-tier (VRAM &rarr; system RAM &rarr; NVMe) expert storage, an elastic KV cache, speculative drafting, and dynamic GPU vision &mdash; built and measured on an RTX 3060 Laptop with 6 GB of VRAM and 24 GB of RAM, on Windows and on Linux x64.
</p>

---

## What Basaltere is

Basalt runs one model on one NVIDIA GPU and spills what does not fit into system RAM and then onto the SSD. It targets
Blackwell; **Basaltere makes the same engine build and run on `sm_86`** — RTX 3060 / 3070 / 3080 / 3090 and the `sm_86`
A-series cards — and then puts the work in that a 6 GB / 24 GB machine actually needs.

A model's attention and recurrent trunk, dense layers, KV cache, drafter and hottest routed experts stay in **VRAM**;
colder experts sit pinned in **system RAM** and run on `AVX2` / `AVX-512`; the overflow spills to **NVMe** with `Direct
I/O`. The built-in server speaks both the **OpenAI** (`/v1/chat/completions`, `/v1/responses`) and **Anthropic**
(`/v1/messages`) APIs, and serves its own web UI and request monitor.

### What this fork adds

- **`sm_86` support, one build.** `-DCMAKE_CUDA_ARCHITECTURES=86` sets `BASALT_CUDA_CC`, and every architecture gate,
  kernel choice and message reads it. `cuobjdump --list-elf` on the release binary reports `100% sm_86` for both
  executables. Kernels that cannot exist below `sm_90` are gated off, not silently miscompiled.
- **A `0.6`/`0.7` pack runs as it is.** `dense_i8`, `head_i8` and `hc_fp8` sections are materialized **in memory at open**
  (`RowScaleSource` for row-scale int8, an `hc8` table decoded from `hc_fp8`). No repack, no staging copy, nothing written
  beside the model — a second load reads a validated cache and still writes nothing. Measured: **the pack is untouched**
  (size and mtime unchanged) and the only writes in a session are the engine's own log, 55 KiB for two requests.
- **Windows 6 GB / 24 GB hardening.** `WorkingSetLedger` keeps the working-set minimum on the bytes actually held; the RAM
  guard's signal is the **growth of the engine's own paged-out bytes over a 10 s window** plus commit headroom, so it fires
  before the pagefile thrashes; the stall watchdog ends the process with `hard_exit(70)` instead of `abort()`; and the
  engine and vision sidecar join a **Job Object with kill-on-close**, so no zombie survives a crashed or killed server.
- **Vision stays cheap.** `vision: dynamic` runs the image encoder inside the engine, borrowing expert-cache slots and
  giving them back refilled, and releases its pinned host weight copy until the first image. `basalt-vision.exe` is the
  sidecar alternative when even that is too much.
- **Agent-client hardening.** A reply ending in tool-call markup that is not a call is held and rewritten; a call written
  inside the thinking is rescued; a reply repeating one identical call ends; a cut-off call marks the response incomplete;
  `$ref` may dangle; literal closing tags are allowed in values; a union of bare types with a string branch takes raw text;
  non-strict tools keep `additionalProperties` open. Reasoning summary events beside `reasoning_text`, and native `high`
  `reasoning_effort` preserved on Qwen4 templates.
- **One deferred commit, settled everywhere.** A batch window's commit runs beside the drafts; every point that then reads
  or moves the session — the end of a request, a control command, an image encode, a restore, a teardown — settles it
  first, so a `VRAM`/`KV` command cannot race a commit that is still in flight.

[`docs/ampere-sm86.md`](docs/ampere-sm86.md) is the longer version: what was ported, what the `v1 → v22` optimization
rounds changed, and why `0.5.7`.

---

## Honest support and compatibility

### Tested hardware

| | Verified here | Expected to work |
| --- | --- | --- |
| GPU | **RTX 3060 Laptop, 6 GB** (driver 616.56, CUDA 13.4) | any `sm_86` card: 3060 12 GB, 3070, 3080, 3090, `sm_86` A-series |
| CPU | **i7-12700H** (6 P + 8 E, AVX2 — no AVX-512) | any x86-64 with AVX2; AVX-512 kernels used when present |
| RAM | **24 GB DDR5** | 16 GB runs with a smaller `resident-budget-gib`; 32–64 GB keeps the whole pack off the SSD |
| OS | **Windows 11 x64** and **Linux x64** (kernel 7.3, GCC 16, CUDA 13.4) | Windows 10 1903+ x64; Linux x64 with GCC 13+ and CUDA 13 |
| Storage | NVMe SSD | any; only cold experts are read from it |

Everything above the verified column is *the same code against a different number*: the tiers size themselves from what
the card and the RAM report. Nothing here hardcodes 6 GB or 24 GB — the example configs do, because that is the machine
they were measured on.

### Model status

`0.5.7` ships nine architectures. On a `sm_86` build, this is where each one stands:

| Model | Arch id | `sm_86` build | Run end-to-end |
| --- | --- | --- | --- |
| **Qwen4-35B-A3B** | `qwen4exp` | yes | **Yes — `IQ3_XXS` (repacked and shrunk) and stock `0.7` `NVFP4`, 262K context, vision, PPL 7.1763** |
| Qwen3.8-Flash-Next | `qwen4exp` | yes | no live weights here |
| Qwen3.6-35B-A3B-MTP | `qwen35moe` | yes | no live weights here |
| Qwen3.8-27B | `qwen35` | yes | no live weights here |
| Ling-3.2-Air (124B-A5.1B) | `bailingmoe3` | yes | no live weights here |
| Inkling 2 Mini | `inkling2` | yes | no live weights here |
| Hy4-flash | `hy4flash` | yes (L2 bulk prefetch gated off below `sm_90`) | no live weights here |
| ERNIE-5.5-Flash | `ernie55` | yes | no live weights here |
| Gemma 4 | `gemma4` | yes | no live weights here |
| DeepSeek-V4.1-Flash | `deepseek41` | **no** — its attention index uses thread-block clusters (`sm_90+`); a `sm_86` configure leaves it out and says so | — |

The other rows are *compile-checked*: they build, and their unit and parity tests run. They are **not** claimed to work on
live weights — nobody has run them on this card. If you do, a report either way is welcome.

`DeepSeek-V4.1-Flash`, `ERNIE-5.5-Flash`, `Qwen3.8-27B` and `Gemma 4` also want more VRAM than 6 GB for their reference
configurations; see each model's guide under [`docs/models/`](docs/models/index.md).

---

## Verified benchmarks

RTX 3060 Laptop **6 GB** · i7-12700H · **24 GB** DDR5 · Windows 11 · CUDA 13.4 · `Qwen4-35B-A3B IQ3_XXS` (15.6 GiB pack)
· `--kv int8`, `--kv-resident 32768`, `--max-context 262144`, DFlash 2 `--spec 4`, `--vision dynamic`, `--resident-experts`
with `resident-budget-gib 8.5` / `pin-budget-gib 17`.

| Metric | Measured |
| --- | --- |
| Prefill (37K prompt) | **2,227 – 2,277 tok/s** (16.6 s for 37,060 tokens, re-measured live for this release) |
| Decode (128–384 tokens, `--spec 4`) | **70.0 – 71.8 tok/s** at 80–83% draft acceptance, ~3.2 tokens per window. Decode tracks acceptance: on a prompt drafted at 52–72% it lands at **59 – 61 tok/s** |
| Expert cache hit | 63.6 – 65.2% (67.5% warm) |
| Routed experts over PCIe | 6.3 – 7.3% |
| Experts read from SSD | 1.3 – 3.5% of routed |
| **Bytes the engine wrote to disk** | **55 KiB of its own log over a two-request session; the `.basalt` pack is not touched** (size and mtime unchanged, no repack, no staging copy) |
| Perplexity (8K slice, wiki-style corpus) | **7.17629729842113** (identical across repeat runs of the same build) |
| Teardown | **0 MiB VRAM**, no process left behind — verified by `TerminateProcess` on the server, which the engine does not survive |
| Test suites | see [the test matrix](#test-matrix) below |

These are the numbers from the recorded runs, plus a live re-measurement for this release. They are *not* a claim about a
3060 12 GB, a 3080 or a 3090 — those cards have the VRAM this one
does not, and no one has run them.

Starting point for the same class of model on 6 GB: expect **~2.2K pp / ~70 tg** for a `IQ3_XXS`-class 35B-A3B. A bigger
pack (`NVFP4`, `Q4_K_XL`) trades decode for quality by pushing more experts to the SSD path.

### Linux x64 verification

Same machine, same pack, Linux 7.3 with GCC 16.2 and CUDA 13.4, the packs on `ntfs3` and `--ple-io direct`:

| Metric | Measured |
| --- | --- |
| Load | **4.2 s** engine (13.2 GiB placed: 4.2 GiB VRAM, 9.0 GiB RAM, 0.8 GiB KV) |
| Prefill (37K prompt) | **2,092 tok/s** (17.7 s for 37,081 tokens) |
| Decode (128 tokens, `--spec 4`) | **67.5 tok/s** at 76% draft acceptance; short warm prompts **63–65 tok/s** at 71–73% |
| Perplexity (8K slice A) | **7.171260166978** — 0.07% below the Windows figure, not bit-identical |
| `O_DIRECT` on `ntfs3` | **works**: aligned reads, 9.13 GB read unbuffered at load, no fallback |
| Pack writes | **0 B** for `IQ3_XXS` and the stock `0.7` `NVFP4`: size and mtime unchanged, no conversion cache |
| Tools and vision | SSE tool calls pass (`anyOf` union, literal `</parameter>` in an argument); `--vision dynamic` restages once and the follow-up answers |
| Teardown | **0 processes, 13 MiB VRAM** (the desktop baseline) |

### Test matrix

Two recorded runs, one per OS, on the machine above. The Windows configure registers 291 CTest entries (129 `cpu`,
163 `gpu`); the Linux configure, with `BUILD_TESTING=ON` and `-DBASALT_MODELS=all`, registers 136 `cpu` and 163 `gpu`.
The short version: **everything the engine does with this model passes**, and the failures are in paths a `sm_86` build
gates off plus a handful of pre-existing cases (listed below, not papered over).

| Suite | Result | The exceptions |
| --- | --- | --- |
| CTest `cpu` label | **127 / 129 pass**, 1 skipped | `convert_tests`: one Hy4-flash converter case (`test_convert_hy4flash.test_sections_and_meta`) — it fails identically in the source branch |
| CTest `gpu` label | **144 / 163 pass** | 19 failures in kernels this build switches off or does not have: FP4/FP8/MXFP8 (`fp4_dense_tma_test`, `prefill_fp4_test`, `moe_mxfp8_test`, `fp8_gemm_test`, `bf16_chunk_test`, `prefill_mmq_mxfp4_test`), the Inkling-2 and Gemma-4 NVFP4 parities, and older parity programs whose expectations were written for `sm_120` |
| `serve/tests` | **1543 / 1600 pass**, 47 skipped, 10 failed | Windows path separators in `test_totals_paths`, budget-wrap and control-route security cases; the same 10 fail in the source branch on Windows |
| The tests this port added or fixed (`row_scale_test`, `hc8_parity`, `expert_layout_test`, `qwen4exp_kv_batch_test`, `gpu_select_test`) | **pass** | — |

Linux x64, same suites:

| Suite | Result | The exceptions |
| --- | --- | --- |
| CTest `cpu` label | **135 / 136 pass**, 1 skipped | `inkling2_tokenizer_test` skips when its pack is absent |
| CTest `gpu` label | **131 / 163 pass**, 15 skipped, 17 failed | FP4/FP8/MXFP8 gates (`fp4_dense_tma_test`, `prefill_fp4_test`, `moe_mxfp8_test`, `fp8_gemm_test`, `bf16_chunk_test`), the four Inkling-2 parities, `gemma4_kernels_parity`, GQA's frozen `sm_120` hashes, `gdn_chunk_parity` (6 GB `cudaMalloc` OOM at T=4099), `mixed_gu_parity`, `hy4flash_dfly_parity`, `adapter_builtin_test` (host registry), and `dec_moe_parity_kq` |
| `serve/tests` | **1589 / 1600 pass**, 7 skipped, 4 failed | the four budget-wrap cases, pre-existing (the Windows run lists the same family) |
| The tests this port added or fixed (`row_scale_test`, `hc8_parity`, `expert_layout_test`, `qwen4exp_kv_batch_test`, `gpu_select_test`) | **pass** | — |

On Linux, `dec_moe_parity_kq` fails intermittently in its own late-landing injection: the combined rows are bitwise
equal (`out_diff=0`, `seen=6`) and only 16–48 tag words remain, so the test's host copy races its tag bookkeeping; it is
documented rather than patched. `prefill_mmq_mxfp4_test`, listed among the Windows exceptions, passes on Linux.

The model's own paths are covered by `row_scale_test` (the `0.6`/`0.7` row-scale conversion), `hc8_parity`,
`qsa_*`/`gdn_*`/`dec_moe_parity`, `tier_rank_test`, `expert_layout_test` and the live runs above. Reproduce any of it with
`ctest --test-dir build-sm86 -L cpu` (or `-L gpu`) and
`python -m unittest discover -s serve/tests -t .`.

---

## Quick start

### Option A — prebuilt release (Windows x64, `sm_86`)

Download `basaltere-v1.0-win64-sm86.zip` from the releases page and unpack it. It holds `bin/`, `serve/`, `tools/`,
`data/`, `docs/`, `requirements.txt` and the licences — **no** CUDA libraries and no Python environment.

1. An NVIDIA driver of the **R580 branch or newer**.
2. The **CUDA 13 runtime** (`cudart`, `cuBLAS`) and the **Microsoft Visual C++ 2015-2022 x64 Redistributable**
   (`MSVCP140.dll`, `VCRUNTIME140.dll`, `VCRUNTIME140_1.dll` — `winget install Microsoft.VCRedist.2015+.x64`) available on
   `PATH`. The binaries link against both; no compiler is involved.
3. Python 3.10+ with the server's dependencies in a venv at the top of the unpacked folder:

   ```powershell
   cd basaltere-v1.0-win64-sm86
   py -3 -m venv .venv
   .venv\Scripts\pip install -r requirements.txt
   ```

4. A pack, and a config that names it — see [the tier examples](docs/configuration/examples.md):

   ```powershell
   .\bin\basalt.exe serve --config basalt_config.json
   ```

   The server prints `ready http://127.0.0.1:8080/v1` before the model loads; the web UI is that URL, the request monitor
   is under **Requests**, and `/v1` is the OpenAI/Anthropic API.

`bin\basalt.exe --help` lists every flag. `bin\basalt-bench.exe` starts the `basalt.exe` beside it and reads `data/bench`.

### Option B — build from source

Needs **CUDA 13.x**, **CMake 3.24+**, and either **MSVC 2022** (Windows) or **GCC 13+** (Linux). `-DBASALT_MODELS` is
required and always has been.

Windows, from an **x64 Native Tools Command Prompt** (or after `vcvars64.bat`):

```powershell
git clone https://github.com/<you>/basaltere && cd basaltere

cmake -S . -B build-sm86 -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_CUDA_ARCHITECTURES=86 `
  -DBASALT_MODELS=qwen4exp `
  -DBUILD_TESTING=ON

cmake --build build-sm86 -j
ctest --test-dir build-sm86 -L cpu -j 8 --output-on-failure
pip install -r requirements.txt
```

The Visual Studio generator works too (`-G "Visual Studio 17 2022"`, then `cmake --build build-sm86 --config Release`) and
is what the release binaries were built with. Replace `86` with `89`, `120` or `121` for Ada or Blackwell — the configure
accepts those four and nothing else.

> **`.`cu` files and a changed header.** MSBuild's CUDA integration does not track header dependencies for `.cu` sources,
> so after you edit a `.cuh` a Visual Studio build can keep a stale object. Touch the affected `.cu` files, or build with
> `--clean-first`. Ninja tracks them properly.

Linux:

```sh
sudo apt install build-essential cmake ninja-build
cmake -S . -B build-sm86 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DBASALT_MODELS=all -DBUILD_TESTING=ON
cmake --build build-sm86 -j
ctest --test-dir build-sm86 -L cpu -j 8 --output-on-failure
```

Linux x64 is verified end to end on `sm_86` (kernel 7.3, GCC 16, CUDA 13.4), including packs on `ntfs3` read with
`O_DIRECT`; [platforms](docs/platforms.md) records the run and its exceptions. `-DBASALT_MODELS=qwen4exp` builds just the
daily model when the full test build does not fit the disk.

Executables land in `bin/`, whatever the generator:

| Binary | What it is |
| --- | --- |
| `basalt` / `basalt.exe` | the engine: `serve`, `generate`, `bench`, `probe` |
| `basalt-vision` | the image-encoder sidecar (`--vision-external`), for when the encoder should not share the engine's VRAM |
| `basalt-bench` | the benchmark driver (reads `data/bench`) |
| `basalt-probe` | rate and shape probing |

The binary is **`basalt.exe` / `basalt`** — the internal names (`basalt::`, `include/basalt/`, `BASALT_*`) are kept so the
upstream tree stays mergeable. `basalt serve` is the entry point, and `basalt serve --config FILE` is the one you want.

---

## Config quick reference

`basalt_config.json` is the same for all four tiers; what changes is how much of the machine each knob spends. Four of
them decide where the expert tiers fall:

| Key | Spends | 6 GB / 24 GB | 8–12 GB / 32 GB | 24 GB / 64 GB |
| --- | --- | --- | --- | --- |
| `resident-budget-gib` | system RAM | `8.5` | `14` | `24` |
| `pin-budget-gib` | page-locked RAM | `17` | `24` | `48` |
| `ram-reserve-mib` | RAM left free | `1536` | `2048` | `4096` |
| `checkpoint-pool-mib` | page-locked RAM | `256` | `1024` | `4096` |
| `adapt-swaps` | PCIe traffic | `12` | default (`96`) | `0` (tier frozen) |

The full copy-pasteable files for each tier — with `kv`, `kv-resident`, `eos-ids`, `vision` and the rest — are in
[`docs/configuration/examples.md`](docs/configuration/examples.md). The shortest one that works on 6 GB:

```json
{
  "version": 2,
  "models": [{
    "model": "models/Qwen4-35B-A3B-UD-IQ3_XXS-opt.basalt",
    "alias": "qwen4",
    "kv": "int8",
    "kv-resident": 32768,
    "drafter": "dflash2",
    "spec": 4,
    "max-context": 262144,
    "vram-reserve-mib": 256,
    "vision": "dynamic"
  }],
  "engine": {
    "resident-experts": true,
    "resident-budget-gib": 8.5,
    "pin-budget-gib": 17,
    "ram-reserve-mib": 1536,
    "checkpoint-pool-mib": 256,
    "eos-ids": 248046
  },
  "server": { "port": 8080 }
}
```

`.gitignore` covers `basalt_config*.json`, `*.bat`, `models/`, `profiles/`, `build*/`, `dist/`, `*.exe`, `*.bak`,
`*.log` — a config belongs to the machine, not to the repository.

---

## Documentation

- **This fork:** [Ampere `sm_86` and the Windows memory work](docs/ampere-sm86.md), [configuration examples](docs/configuration/examples.md)
- **Run it:** [running](docs/running.md), [configuration](docs/configuration/index.md), [models & router](docs/configuration/models.md), [sampling](docs/configuration/sampling.md), [GPUs](docs/configuration/gpus.md), [adaptive tier](docs/configuration/adaptive.md)
- **Models & pack format:** [models](docs/models/index.md), [the `.basalt` file](docs/model-file.md), [precision & quality](docs/precision/index.md)
- **Build it:** [building](docs/building.md), [platforms](docs/platforms.md), [adding a model](docs/architecture/adding-a-model.md), [contributing](CONTRIBUTING.md)

---

## Credits

Basaltere is a fork and owes nearly all of its code to the projects below. `LICENSE` and `THIRD_PARTY_LICENSES` ship with
it; [CREDITS.md](CREDITS.md) lists every one with its licence.

- **[Basalt](https://github.com/jesdga95/basalt)** by jesdga95 and contributors — the engine. Basaltere's `0.5.7` base, its
  design and most of every file.
- **[Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada)** by KurrynDev13 — the Ada port and the hybrid MoE, DFlash 2,
  QSA and elastic-KV work this fork builds directly on.
- **[Strata](https://github.com/Niko1221/Strata)** (MIT), **[Infernix](https://github.com/Wallawalla47/Infernix)**
  (Apache-2.0), **[ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT), **[NInfer](https://github.com/Neroued/ninfer)** —
  quant formats, CPU dot products and MMQ, see [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **[PolyStrata](https://github.com/simplexai-labs/PolyStrata)** — the WDDM NVML free-VRAM fold and
  `--release-vram-commit` came from there.
- **[Basalt-Ampere](https://github.com/dunkman/basalt-ampere)** and **[Basalt-RTX40](https://github.com/FahadAlAlawi/Basalt-RTX40)** —
  prior art for running this engine below Blackwell.
- **Models & quantizations:** [Qwen](https://huggingface.co/Qwen), [Unsloth](https://huggingface.co/unsloth),
  [bartowski](https://huggingface.co/bartowski), [NVIDIA](https://huggingface.co/nvidia),
  [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2),
  [inclusionAI](https://huggingface.co/inclusionAI), [DeepSeek](https://huggingface.co/deepseek-ai),
  [Tencent](https://huggingface.co/tencent), [Baidu](https://huggingface.co/baidu), [Google](https://huggingface.co/google),
  Thinking Machines Lab, [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4),
  [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2).

The upstream donation links in the web UI point at Basalt's author, not at this fork.

## License

**MIT** — see [LICENSE](LICENSE). Every upstream and third-party notice is preserved in
[THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
