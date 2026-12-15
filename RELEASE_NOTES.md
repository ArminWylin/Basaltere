# Basaltere v1.0 — Windows x64, `sm_86`

The first release. A fork of [Basalt](https://github.com/jesdga95/basalt) `0.5.7` through
[Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada), ported to NVIDIA Ampere `sm_86` and tuned to run a 35B-A3B
mixture-of-experts model on a **6 GB laptop GPU with 24 GB of RAM**.

## What is in the archive

```
basaltere-v1.0-win64-sm86.zip
  bin/basalt.exe            the engine (serve, generate, bench, probe)
  bin/basalt-vision.exe     the image-encoder sidecar
  bin/basalt-bench.exe      the benchmark driver
  bin/basalt-probe.exe      rate and shape probing
  serve/                    the Python server: OpenAI + Anthropic APIs, web UI, request monitor
  tools/                    the converter and the pack tools the server imports
  data/                     reference expert profiles and benchmark fixtures
  docs/                     this documentation
  README.md  LICENSE  THIRD_PARTY_LICENSES  CREDITS.md  RELEASE_NOTES.md
  requirements.txt
```

No CUDA libraries, no Python environment, no model weights. Install the CUDA 13 runtime (`cudart`, cuBLAS) on `PATH`, make a
`.venv` from `requirements.txt`, point a `basalt_config.json` at a pack, then `bin\basalt.exe serve --config basalt_config.json`.

## What the binaries need (checked against their import table)

| Dependency | Why | Where |
| --- | --- | --- |
| NVIDIA driver, R580 branch or newer | `nvcuda.dll` | driver |
| **CUDA 13 runtime libraries** | `cublas64_13.dll`, `cublasLt64_13.dll`, `nvcudart_hybrid64.dll` | a `PATH` directory (the CUDA 13 toolkit's `bin`, or the redistributable runtime) |
| **Microsoft Visual C++ 2015-2022 x64 Redistributable** | `MSVCP140.dll`, `VCRUNTIME140.dll`, `VCRUNTIME140_1.dll` | system, or `winget install Microsoft.VCRedist.2015+.x64` |
| Python 3.10+ | the server (`serve/`) | a `.venv` beside `bin/` unless `--python` says otherwise |

Building from source needs none of the redistributable separately — MSVC supplies it — but the shipped binaries do. A missing
dependency shows as a load error naming the DLL, not as a crash.

## Verified on

RTX 3060 Laptop **6 GB** · i7-12700H · **24 GB** DDR5 · Windows 11 x64 · CUDA 13.4 · driver 616.56 ·
`Qwen4-35B-A3B` `IQ3_XXS` (15.6 GiB) · `--kv int8 --kv-resident 32768 --max-context 262144 --spec 4 --vision dynamic`.

| | |
| --- | --- |
| Prefill (37K prompt) | **2,227 tok/s** live (16.6 s for 37,060 tokens); 2,227 – 2,277 across runs |
| Decode | **70.0 – 71.8 tok/s** at 80–83% draft acceptance; **59 – 61 tok/s** on a prompt drafted at 52–72% |
| Expert cache hit | 63.6 – 65.2% (67.5% warm) · PCIe 6.3 – 7.3% · SSD 1.3 – 3.5% |
| Bytes written to disk | **55 KiB of the engine's own log** over two requests; the `.basalt` pack is untouched |
| Perplexity (8K slice) | **7.17629729842113**, repeatable |
| Test suites | CPU **127/129**, GPU **144/163**, `serve/tests` **1543/1600** (47 skipped) — see [the test matrix](README.md#test-matrix) for every exception |
| Teardown | **0 MiB VRAM**, no process left behind, after a `TerminateProcess` kill of the server |

Both binaries report `100% sm_86` under `cuobjdump --list-elf`.

## What this port adds over `0.5.7`

- **Ampere `sm_86` support** for the whole engine, chosen at configure time (`-DCMAKE_CUDA_ARCHITECTURES=86`), with
  `sm_90`-only kernels gated off instead of miscompiled: the FP4 expert stage, `cp.async.bulk.prefetch` read-ahead, and
  thread-block clusters (which is why a `sm_86` build leaves `deepseek41` out).
- **A stock `0.6`/`0.7` `NVFP4.basalt` runs unmodified.** `dense_i8`, `head_i8` and `hc_fp8` are materialized in memory at
  open (`RowScaleSource`, an `hc8` table decoded from `hc_fp8`); nothing is repacked and nothing is written beside the
  model. A validated cache makes the second load write nothing either.
- **Windows 6 GB / 24 GB hardening**: `WorkingSetLedger`, a 10 s paged-fill commit-pressure guard, `hard_exit(70)` instead
  of `abort()`, a kill-on-close Job Object for the engine and the vision sidecar, zombie-safe engine restart, and
  `--release-vram-commit` for WDDM.
- **Vision stays lazy**: `vision: dynamic` releases the encoder's pinned host copy until the first image.
- **A deferred batch commit is settled before anything moves**: every request end, control command, image encode, restore
  and teardown settles a commit that was launched beside the drafts, so a `VRAM`/`KV` command cannot race it.
- **Agent-client hardening**: tool-call markup that is not a call is rewritten, calls inside the thinking are rescued,
  cut-off calls mark the response incomplete, grammar/JSON-schema edge cases fixed, reasoning summary events emitted, and
  `high` `reasoning_effort` preserved on Qwen4 templates.

Full detail: [`docs/ampere-sm86.md`](docs/ampere-sm86.md).

## Honest limits

- **One model family is verified end to end**: `Qwen4-35B-A3B` (`qwen4exp`). The other eight architectures build for
  `sm_86` and their unit and parity tests run, but nobody has run them on live weights on this card; one Hy4-flash
  converter test fails, identically in the source branch. `deepseek41` cannot build below `sm_90` at all.
- **Windows only.** Linux is compile-checked, not run.
- **6 GB is the tested card.** The tiers size themselves from what the card and the RAM report, so a 3060 12 GB or a
  3080 should do better with the same config — but that is an expectation, not a measurement.
- **Multi-GPU `--gpu-mode split` / `peer` is untested here.** The deferred-commit fix above is what a split run needs to be
  safe; it was written for that case and it is settled on every path, but it has not been exercised on two cards.
- Quality is measured as perplexity on a slice of this model, not as a benchmark suite.

## Upgrading

This is the first release; there is nothing to upgrade from. If you have `basalt_config-*.json` files from `Basalt-Ampere`,
they are v2 already — repoint the `model` path, drop the absolute `expert-profile` path, and see
[the tier examples](docs/configuration/examples.md) for the values that were measured on 6 GB.
