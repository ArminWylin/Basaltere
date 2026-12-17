<p align="center">
  <img src="assets/basalt-mark.svg" alt="Basaltere" width="96">
</p>

<h1 align="center">Basaltere</h1>

<h3 align="center">NVIDIA Ampere (<code>sm_86</code>) inference engine for 35B-class mixture-of-experts models on a 6 GB GPU</h3>

<p align="center">
  A fork of <a href="https://github.com/jesdga95/basalt">Basalt</a> through <a href="https://github.com/KurrynDev13/Basalt-Ada">Basalt-Ada</a>, on their
  <code>0.8.0</code> line (base <code>v0.8.0-ada.1</code>, <code>d55dc5a0b</code>): three-tier (VRAM &rarr; system RAM &rarr; NVMe) expert storage, an elastic KV cache, speculative drafting with DFlash&nbsp;2,
  and dynamic GPU vision &mdash; built and measured on an RTX 3060 Laptop with 6 GB of VRAM and 24 GB of RAM, on Windows.
</p>

---

## What Basaltere is

Basalt runs one model on one NVIDIA GPU and spills what does not fit into system RAM and then onto the SSD. It targets
Blackwell (`sm_120`) and Ada (`sm_89`); **Basaltere makes the same `0.8.0` engine build and run on `sm_86`** — RTX 3060 /
3070 / 3080 / 3090 and the `sm_86` A-series cards — and then puts in the work a 6 GB / 24 GB machine actually needs.

A model's attention and recurrent trunk, dense layers, KV cache, drafter and hottest routed experts stay in **VRAM**;
colder experts sit pinned in **system RAM** and run on `AVX2` / `AVX-512`; the overflow spills to **NVMe** with `Direct
I/O`. The built-in server speaks both the **OpenAI** (`/v1/chat/completions`, `/v1/responses`) and **Anthropic**
(`/v1/messages`) APIs, and serves its own web UI and request monitor.

### What this fork adds

- **`sm_86` support, one build.** `-DCMAKE_CUDA_ARCHITECTURES=86` sets `BASALT_CUDA_CC`, and every architecture gate,
  kernel choice and message reads it. `cuobjdump --list-elf` on the release binary reports `100% sm_86` for both
  executables. What Ampere does not have is given to it or compiled out, never silently miscompiled:
  - E4M3 → f16/bf16 conversions are integer tables below `sm_89` (the codes are exact in f16/bf16); checked for all 256
    codes against float arithmetic.
  - The FP8 tensor core (`sm_89+`) is compiled out and its launchers **refuse** the call, so no path can write an empty
    accumulator.
  - The `Q8_0` MMA tile kernel and the int8 (`m16n8k32.s8`) paths run on Ampere's tensor cores; the bit-plane int8 head
    (`dp4a`) passes its parity suite bit-exact.
- **A stock `0.7` pack runs as it is, nothing written.** A `0.7` pack keeps its hyper-connection matrices in `hc_fp8`
  only (E4M3 rows, one BF16 scale a row). Ampere has no FP8 tensor core, so the engine decodes those rows **while the
  pack is read** into the `hc8` copies it already reads everywhere else — per-32 int8 codes with an f16 scale — and the
  injection matrices from the pack's own BF16 rows. `dense_i8` and the bit-plane `head_i8` are read natively. No repack,
  no staging copy, no cache tree: **the pack is untouched** (size and mtime unchanged) and the only writes in a session
  are the engine's own log.
- **Windows 6 GB / 24 GB hardening.** Abrupt exits go through `hard_exit` (`TerminateProcess`) instead of `abort()`,
  which can wedge CUDA/WDDM teardown into an unkillable process. The engine joins a **Job Object with kill-on-close**,
  verified with `IsProcessInJob`. The RAM guard is the OS's own reading against a floor measured over a 10 s window
  (`kRamSustainedMs`) — never a standing paged-out total — and it gives a mapped expert view back before the floor.
- **Vision stays cheap on a 6 GB card.** `vision: dynamic` runs the encoder inside the engine, borrowing expert-cache
  slots and giving them back refilled. The load-time warm-up sizes its temporary region for its own image (not the
  shape's 16,384-token canvas limit, which does not fit 6 GB), and releases its pinned host copy afterwards: a text-only
  session holds none of it, the RAM expert tier takes it, and the first image stages the weights again from the pack.
- **Fused int8 prompt kernels on the IQ3 pack (+30 % prefill).** The fused int8 v2 expert kernel
  (`mma.sync.m16n8k32.s8`) now covers the IQ3 pack's down formats (`IQ3_S`, `IQ4_XS` and the other i-quant
  256-value blocks) as well as its gate/up formats, and on a card whose expert-cache slots cap the prompt chunk
  below the link's stream-all threshold (4096 against 8192 here) the stream-all threshold follows the chunk, so the
  fused kernels actually run on 6 GB. 36K prompt: 2,158 → **2,815–2,828 tok/s** (`prefill_fused_iq_test`: v2 1.2–1.8×
  MMQ per layer, v2 vs MMQ rel RMS ~1.6e-4; 6-domain PPL 3.0753, slice A 7.1861).
- **`grammar: true` works on Qwen tool calls.** `0.8.0` holds every tool call and JSON answer to its schema by default;
  the base already carries the bare-type-union fixes (#2301 and `_text_kinds`), #2540 and the token-cap tool-call drop.
  On the `<parameter=P>VALUE</parameter>` markup the free-text rule now lets a literal `</parameter>` inside a value
  through unless the next tag follows, and an empty value can take the short close (`<parameter=P>\n</parameter>`), so
  the 42 machine-graded tool tasks pass with grammar on (42/42 greedy, 42/42 seed 11, 41/42 seed 29 — one sampled miss
  on `re-02`; 42/42/42 on the `0.7.3-ada.6` build of this branch), and `tool_choice: none` reuses the prompt cache.
- **All 40 expert layers on the device-planned MoE tail.** The IQ3 pack's `IQ3_S` gate/up × `IQ4_XS` down layers
  (32–39) had no `DM_D_FMTS`/`DM_PAIRS` entry; adding them (parity bitwise equal) removes the unfused tail.
- **Bring-your-own-name in the web UI.** The title, wordmark, version line, monitor view, share cards, Salty's prompt,
  the OpenAPI / Swagger / ReDoc page titles and the mark's label say Basaltere; internal names (`basalt::`,
  `include/basalt/`, `BASALT_*`) are unchanged so the tree stays mergeable with upstream.

---

## Honest support and compatibility

### Tested hardware

| | Verified here | Expected to work |
| --- | --- | --- |
| GPU | **RTX 3060 Laptop, 6 GB** (`sm_86`, driver 616.56, CUDA 13.4) | any `sm_86` card: 3060 12 GB, 3070, 3080, 3090, `sm_86` A-series |
| CPU | **i7-12700H** (6 P + 8 E, AVX2 — no AVX-512) | any x86-64 with AVX2; AVX-512 kernels used when present |
| RAM | **24 GB DDR5** | 16 GB runs with a smaller `resident-budget-gib`; 32–64 GB keeps more of the pack off the SSD |
| OS | **Windows 11 x64** | Windows 10 1903+ x64; Linux x64 with GCC 13+ and CUDA 13 (the `sm_86` port is host-side plus device code with no platform branch, but Linux is **not exercised live on the `0.8.0` base**) |
| Storage | NVMe SSD | any; only cold experts are read from it |

Everything above the verified column is *the same code against a different number*: the tiers size themselves from what
the card and the RAM report. The example configs name 6 GB and 24 GB because that is the machine they were measured on.

Not verified here (honest matrix): **Linux on the `0.8.0` base** (the `0.7.3-ada.6` build was compiled and tested on
Windows only), **multi-GPU / peer GPUs** (`gpu-mode peer`, `sm_86`/`sm_80` expert tiers), **non-Qwen4 models** (they
compile and their CPU/parity tests run; nobody has loaded live weights for them on this card), and **video** (needs
FFmpeg shared libraries, not shipped).

### Model status

`0.8.0` ships nine architectures. On a `sm_86` build:

| Model | Arch id | `sm_86` build | Run end-to-end |
| --- | --- | --- | --- |
| **Qwen4-35B-A3B** | `qwen4exp` | yes | **Yes — `IQ3_XXS` (shrunk) and stock `0.7` `NVFP4` packs, 262K context, `vision: dynamic`, PPL slice A 7.1861 (fused), 6-domain 3.0753** |
| Qwen3.8-Flash-Next | `qwen4exp` | yes | no live weights here |
| Qwen3.6-35B-A3B-MTP | `qwen35moe` | yes | no live weights here |
| Qwen3.8-27B | `qwen35` | yes | no live weights here |
| Inkling 2 Mini | `inkling2` | yes | no live weights here |
| Hy4-flash | `hy4flash` | yes (L2 bulk prefetch gated off below `sm_90`) | no live weights here |
| ERNIE-5.5-Flash | `ernie55` | yes | no live weights here |
| Gemma 4 | `gemma4` | yes | no live weights here |
| GLM-5.3-Flash | `glm5next` | yes | no live weights here |
| DeepSeek-V4.1-Flash | `deepseek41` | **not built** — its attention index uses thread-block clusters (`sm_90+`); `cmake/models.cmake` leaves it out of a below-`sm_90` build with a status note | — |

The other rows are *compile-checked*: they build, and their unit/parity tests run. They are **not** claimed to work on
live weights — nobody has run them on this card.

---

## Verified benchmarks

RTX 3060 Laptop **6 GB** · i7-12700H · **24 GB** DDR5 · Windows 11 · CUDA 13.4 · `Qwen4-35B-A3B IQ3_XXS` (15.6 GiB pack)
· `--kv int8`, `--kv-resident 32768`, `--max-context 262144`, DFlash 2 `--spec 4`, `--vision dynamic`, `--resident-experts`
with `resident-budget-gib 9.0` and `ram-reserve-mib 768`, `--pool-workers 9`, display awake.

| Metric | this build (`v2-0.8.0-sm86`, `v0.8.0-ada.1` base) | `v1.0` (`0.5.7` build, same machine) |
| --- | --- | --- |
| Load (IQ3 daily) | **19.1 – 21.2 s** | 28.2 s |
| Prefill (36K prompt) | **2,815 – 2,828 tok/s** | 2,263 tok/s |
| Decode (128 tokens, `--spec 4`) | **66.1 – 66.5 tok/s** | 63.0 tok/s |
| Decode, 36K prefix reused (T2) | **88.9 tok/s** | 70.5 tok/s |
| Decode, 4096-token answer | **83.0 – 84.2 tok/s** | 76.4 tok/s |
| Prefill, 64K prompt (back-to-back, daily config) | **2,842 – 2,980 tok/s** ✓ (fresh server 2,978 – 2,980) | 2,290 tok/s ✓ |
| Prefill, 64K / 96K / 204K passkeys (`0.7.3-ada.6` build of this branch) | 2,464 / 2,412 / 2,360 tok/s ✓ | 2,290 / 2,240 / 2,116 tok/s ✓ |
| Perplexity (8K slice A, IQ3, fused kernels) | **7.1861** (MMQ path 7.1698) | 7.1763 |
| Perplexity (8K slice A, NVFP4 repack) | **7.2582** | 7.2840 |
| Perplexity (8K slice A, stock `0.7` NVFP4) | **7.3405** | 7.3176 |
| Perplexity, 6-domain mean (IQ3, `kv int8`) | **3.0753** (gate ≤ 3.08) | — |
| 42 machine-graded tasks (`grammar: true`) | **42/42 greedy, 42/42 seed 11, 41/42 seed 29** (one sampled miss on `re-02`) | 42/42 (grammar off in `v1.0`) |
| 85 hard tasks (`bench/v3_tasks_hard.py`) | **80/85 greedy, 75/85 seed 11** (IQ3); **80/85, 77/85** (stock `0.7`); hard RE, executed coding, tool/schema stress, math, 64K–96K multi-hop | — |
| Bytes the engine wrote to disk | **21 KiB of its own log; 0 B to any pack** | 0 B |
| Teardown | **0 MiB VRAM**, no process left behind | — |

The measured noise band on this box is ±2–3 % prefill and ±5–8 % decode; the GPU settles at 70–74 °C after 2–3
back-to-back 64K runs (−3–4 % on the tail). 36K prefill is ~24 % faster than `v1.0` (fused int8 v2 kernels: 2,158 without
them on this build), 64K prefill ~2,975 on a fresh server, decode 8–26 % faster, load ~32 % faster. The PPL column moves
with expert placement (the GPU rounds expert products differently from the CPU), which is the size of the two-sided
differences above.

### Long context on 6 GB + 24 GB

| Preset | `kv` | `kv-resident` | `prefill` | `max-context` | Measured |
| --- | --- | --- | --- | --- | --- |
| Daily (`basalt_config-v080-iq3-daily-262k.json`) | `int8` | 32768 | 8192 | 262144 | 36K T1 2,815–2,828 tok/s; 64K back-to-back 2,842–2,980 tok/s ✓; 204K passkey ✓ |
| Deep 524K (`basalt_config-v080-iq3-524k.json`) | `int8` | 32768 | 8192 | 524288 | **503,249-token prompt ✓ `AMBER-5521`**, 799 tok/s prefill (630 s), 43.3 tok/s decode, load 20.7 s; follow-up reuses 491,520 tokens (11,750 fresh in 18.5 s) |
| Ultra 768K (`basalt_config-v080-iq3-768k.json`) | `k8v4` | 24576 | 4096 | 786432 | **703,873-token prompt ✓ `VIOLET-3317`**, 250 tok/s prefill (2810 s), 43.3 tok/s decode, load 14.6 s; elastic KV ceiling **720,896 cells** |

The elastic KV cache grows in VRAM-backed pages and its ceiling is set by the free VRAM above the reserve plus the
expert cache's tail: about **524K cells with `int8` KV, ~721K with `k8v4`, ~671K with `nvfp4`** on this 6 GB card. That
is the hard wall for **1M (1,048,576)**: the model's dense trunk takes ~4.2 GiB and the card cannot back 1M cells, so a
1M config loads (21.2 s in the probe) and serves below the ceiling, and a prompt above the ~720K-cell ceiling is refused
with a clear error (requests are never truncated). The Deep 524K and Ultra 768K rows were measured on the `0.7.3-ada.6`
build of this branch; `v0.8.0-ada.1` keeps the same elastic-KV arithmetic (the daily 64K run and the 1M probe were
re-run on `0.8.0-ada.1`). Long context trades the expert RAM tier for the KV cache (8.8 GiB at 262K → 6.4 GiB at 524K
→ 5.7 GiB at 768K), so prefill slows (the expert overflow is read from the SSD); nothing is written to disk at any
context.

### Model status of the three packs on this box

| Pack | Loads | PPL (slice A) | Notes |
| --- | --- | --- | --- |
| `Qwen4-35B-A3B-UD-IQ3_XXS-opt-v4.basalt` (`0.5.7`) | yes | 7.1861 fused (7.1698 MMQ) | daily driver; all 40 layers on the device-planned MoE tail (`IQ3_S gu × IQ4_XS down` included), fused int8 v2 prompt kernels |
| `Qwen4-35B-A3B-NVFP4-sm86-v3.basalt` (`0.5.7`) | yes | 7.2582 | uses the device-planned tail |
| `Qwen4-35B-A3B-NVFP4.basalt` (stock `0.7`) | yes | 7.3405 | `hc_fp8` decoded to `hc8` in RAM, `dense_i8` + bit-plane `head_i8` native, **0 B written** |

---

## Quick start

### Build

Needs **CUDA 13.x**, **CMake 3.24+**, and either **MSVC 2022** (Windows) or **GCC 13+** (Linux).

Windows, from an **x64 Native Tools Command Prompt** (or after `vcvars64.bat`):

```powershell
git clone https://github.com/ArminWylin/Basaltere && cd Basaltere

cmake -S . -B build-sm86 -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_CUDA_ARCHITECTURES=86 `
  -DBASALT_MODELS=qwen4exp `
  -DBUILD_TESTING=ON

cmake --build build-sm86 -j
ctest --test-dir build-sm86 -L cpu -j 8 --output-on-failure
```

The Visual Studio generator works too (`-G "Visual Studio 17 2022"`, then `cmake --build build-sm86 --config Release`).
Replace `86` with `89`, `120` or `121` for Ada or Blackwell — the configure accepts those four and nothing else. Leave
out `-DBASALT_MODELS` (or pass `all`) and `cmake/models.cmake` leaves `deepseek41` out of a below-`sm_90` build with a
status note (its attention index needs thread-block clusters); the rest of the model list builds.

> **`.cu` files and a changed header.** MSBuild's CUDA integration does not track header dependencies for `.cu` sources,
> so after you edit a `.cuh` a Visual Studio build can keep a stale object. Touch the affected `.cu` files, or build with
> `--clean-first`. Ninja tracks them properly.

Linux:

```sh
cmake -S . -B build-sm86 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON
cmake --build build-sm86 -j
ctest --test-dir build-sm86 -L cpu -j 8 --output-on-failure
```

Executables land in `bin/`, whatever the generator:

| Binary | What it is |
| --- | --- |
| `basalt` / `basalt.exe` | the engine: `serve`, one-shot generation, `doctor`, `--list-flags` |
| `basalt-vision` | the image-encoder sidecar (`--vision-external`) |
| `basalt-bench` | the benchmark driver (reads `data/bench`) |
| `basalt-device` | host-to-device timer the bench uses (`basalt-probe` was removed in `0.8.0`) |

The binary is still **`basalt.exe` / `basalt`** — internal names (`basalt::`, `include/basalt/`, `BASALT_*`) are kept so
the tree stays mergeable with upstream. `basalt serve --config FILE` is the entry point.

### Run

1. A Python environment at the top of the tree (`uv sync`, or `python -m venv .venv` and `pip install -r requirements.txt`).
2. A pack and a config that names it (a 0.5.7 or a 0.7 pack both work):

```json
{
  "version": 2,
  "models": [{
    "model": "models/Qwen4-35B-A3B-UD-IQ3_XXS-opt-v4.basalt",
    "alias": "qwen4",
    "kv": "int8",
    "kv-resident": 32768,
    "drafter": "dflash2",
    "spec": 4,
    "prefill": 8192,
    "max-context": 262144,
    "ple-io": "direct",
    "vram-reserve-mib": 256,
    "vision": "dynamic",
    "temperature": 1.0,
    "top-p": 0.95,
    "top-k": 20,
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
    "conversation-cache-mib": 0,
    "conversation-cache-disk-mib": 0,
    "release-vram-commit": true,
    "pool-workers": 9
  },
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

```powershell
.\bin\basalt.exe serve --config basalt_config.json
```

The server prints `ready http://127.0.0.1:8080/v1` before the model loads; the web UI is that URL, the request monitor
is under **Requests**, and `/v1` is the OpenAI/Anthropic API.

**Runtime libraries (exact PE imports).** `basalt.exe` links the CUDA runtime statically and imports only
`KERNEL32.dll`, `ADVAPI32.dll`, `dxgi.dll`, the MSVC runtime (`MSVCP140.dll`, `MSVCP140_ATOMIC_WAIT.dll`,
`VCRUNTIME140.dll`, `VCRUNTIME140_1.dll`) and the Universal CRT (`api-ms-win-crt-*`). `basalt-vision.exe`,
`basalt-device.exe` and `basalt-bench.exe` import the same set without `dxgi.dll`. At run time the engine loads
`nvcuda.dll` (the **NVIDIA display driver**, CUDA 13 capable) and cuBLAS (`cublas64_13.dll` and `cublasLt64_13.dll`,
from the **CUDA 13 runtime**, beside the executable or on `PATH`) — `basalt doctor` names whatever is missing. Install
the **Visual C++ 2015–2022 x64 Redistributable** and a CUDA 13 runtime; video input optionally uses FFmpeg's
`avformat-*.dll` if present.

Notes that cost time on a 6 GB card:

- **`eos-ids: 248046`** — these packs end a turn on `<|im_end|>`; `0.7.3`'s default list also has `<|endoftext|>`
  (248044), which cuts long thinking short.
- **`resident-budget-gib`** is clamped at load to what the machine can spare; read the `placed ram …` line.
- **`.gitignore`** covers `basalt_config*.json`, `*.bat`, `models/`, `profiles/`, `build*/`, `dist/`, `*.exe`,
  `*.dll`, `*.basalt`, `*.gguf`, `*.bak`, `*.log` — a config belongs to the machine, not to the repository.
- **`grammar: true`** is the server default and is kept on; the tool-head tests pass 42/42 with it. `checkpoint-pool-mib:
  512` keeps the 32768-token periodic checkpoint alive for follow-up requests (`256` holds only three checkpoints and
  the root pin evicts it).
- **`ram-reserve-mib: 768` + `resident-budget-gib: 9.0`**: `0.8.0` sizes the RAM tier against `ram_reserve + 2 GiB`
  plus a file-cache keep while experts stay on SSD; a 1536 MiB reserve makes that floor 4.4–5.6 GiB depending on free
  RAM at load and leaves the 8.5 GiB budget partly unplaced (2,383 experts / 3.1 GiB on SSD, 64K prefill
  2,525–2,834 tok/s). 768 / 9.0 holds the floor at 3.1 GiB and places the full 9 GiB (1,640 experts / 2.1 GiB on SSD),
  64K prefill 2,842–2,980 tok/s back-to-back.
- **`cmd.exe` colours**: `basalt.exe` turns on `ENABLE_VIRTUAL_TERMINAL_PROCESSING` for stdout/stderr at startup (the
  Python server inherits it); `serve/util/console.py` falls back to plain text when a console refuses VT.
- **`--suffix-draft` stays on** (default 3): on a code-repetition prompt it gave **102.0 tok/s** vs 70.2 with it off
  (158/158 drafts accepted), and 76.3 vs 67.1 tok/s on the reused 36K prefix — that measurement is from the
  `0.7.3-ada.6` build of this branch; the 88.9 tok/s T2 above already includes it.
- Long-context presets (`basalt_config-v080-iq3-524k.json`, `-768k.json`) live beside the daily config in the lab
  vault; `docs/ampere-sm86.md` explains the KV ceiling and why 1M does not fit 6 GB of VRAM.

---

## Documentation

- **This fork:** [Ampere `sm_86` on 0.8.0](docs/ampere-sm86.md)
- **Run it:** [running](docs/running.md), [configuration](docs/configuration/index.md), [examples](docs/configuration/examples.md), [models & router](docs/configuration/models.md), [sampling](docs/configuration/sampling.md), [GPUs](docs/configuration/gpus.md), [adaptive tier](docs/configuration/adaptive.md)
- **Models & pack format:** [models](docs/models/index.md), [the `.basalt` file](docs/model-file.md), [precision & quality](docs/precision/index.md)
- **Build it:** [building](docs/building.md), [platforms](docs/platforms.md), [architecture](docs/architecture/), [contributing](CONTRIBUTING.md)

---

## Credits

Basaltere is a fork and owes nearly all of its code to the projects below. `LICENSE` and `THIRD_PARTY_LICENSES` ship with
it; [CREDITS.md](CREDITS.md) lists every one with its licence.

- **[Basalt](https://github.com/jesdga95/basalt)** by jesdga95 and contributors — the engine. Basaltere's `0.8.0` base,
  its design and most of every file.
- **[Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada)** by KurrynDev13 — the `v0.8.0-ada.1` line this fork builds
  directly on: its Ada port, the hybrid MoE, DFlash 2, QSA, elastic-KV and `qsa_select` work.
- **[Strata](https://github.com/Niko1221/Strata)** (MIT), **[Infernix](https://github.com/Wallawalla47/Infernix)**
  (Apache-2.0), **[ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT), **[NInfer](https://github.com/Neroued/ninfer)** —
  quant formats, CPU dot products and MMQ, see [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **[PolyStrata](https://github.com/simplexai-labs/PolyStrata)** — the WDDM NVML free-VRAM fold and `--release-vram-commit`
  came from there.
- **[Basalt-Ampere](https://github.com/dunkman/basalt-ampere)** and **[Basalt-RTX40](https://github.com/FahadAlAlawi/Basalt-RTX40)** —
  prior art for running this engine below Blackwell.
- **Models & quantizations:** [Qwen](https://huggingface.co/Qwen), [Unsloth](https://huggingface.co/unsloth),
  [bartowski](https://huggingface.co/bartowski), [NVIDIA](https://huggingface.co/nvidia),
  [inclusionAI](https://huggingface.co/inclusionAI), [DeepSeek](https://huggingface.co/deepseek-ai),
  [Tencent](https://huggingface.co/tencent), [Baidu](https://huggingface.co/baidu), [Google](https://huggingface.co/google).

The upstream donation links in the web UI point at Basalt's and Basalt-Ada's authors, not at this fork.

## License

**MIT** — see [LICENSE](LICENSE). Every upstream and third-party notice is preserved in
[THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
