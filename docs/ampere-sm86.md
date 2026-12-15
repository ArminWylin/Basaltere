# Ampere (`sm_86`) and the Windows memory work

Basaltere is a fork of [Basalt](https://github.com/jesdga95/basalt) through
[Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada). Upstream builds for one compute capability and its own targets are
Blackwell (`sm_120`), with Ada (`sm_89`) as a peer card. This fork makes the same source build and run on **Ampere
`sm_86`** — RTX 3060 / 3070 / 3080 / 3090 and the `sm_86` A-series cards — and then does the unglamorous work that makes a
35B-A3B mixture-of-experts model usable on a **6 GB laptop GPU with 24 GB of RAM**.

Everything below is measured on the machine in [the README](../README.md#verified-benchmarks): RTX 3060 Laptop 6 GB,
i7-12700H, 24 GB DDR5, Windows 11, CUDA 13.4. The Linux x64 run on the same hardware is recorded in
[platforms](platforms.md#linux-x64-verification).

## 1. One build, one compute capability

`cmake/target_arch.cmake` reads `CMAKE_CUDA_ARCHITECTURES` and sets `BASALT_CUDA_CC`, and `include/basalt/core/cuda_cc.hpp`
turns that into `cuda_cc_is_ours()`. Every "is this card ours" check, every architecture-gated kernel and every message
reads those, so no file spells a number:

```sh
cmake -S . -B build-sm86 -DCMAKE_CUDA_ARCHITECTURES=86 -DBASALT_MODELS=all
```

`86`, `89`, `120` and `121` are accepted; anything else stops the configure. `cuobjdump --list-elf` on the release binary
reports `100% sm_86` for both `basalt.exe` and `basalt-vision.exe`.

Two families of upstream kernels cannot exist below `sm_90`, and this fork is explicit about it rather than patching
around them:

| Kernel | Below `sm_90` |
| --- | --- |
| FP4 / block-scaled tensor-core expert stage (`NVFP4`) | gated off at compile time; the quantized experts run through the integer kernels |
| `cp.async.bulk.prefetch.L2.global` read-ahead | guarded; the `__ldcg` probe is the read-ahead instead (Hy4-flash), or a `__ldcg` ring (Inkling 2) |
| Thread-block clusters (`DeepSeek`'s attention index) | not available; `deepseek41` is left out of a `sm_86` configure with a `STATUS` line naming why |

The `sm_86` FP4 investigation is recorded in the gate comment in
[`src/kernels/cuda/nvfp4_grouped_mma.cuh`](../src/kernels/cuda/nvfp4_grouped_mma.cuh): the instruction set is there, the
layout work is not worth it on a 6 GB card whose experts are already `IQ3_XXS`/`NVFP4` and run through MMQ.

## 2. Loading a 0.7 pack without repacking it

A `0.7` (Blackwell-line) pack carries four things a `0.5.7` engine never wrote: `dense_i8` and `head_i8` (int8 codes with
one FP32 scale a row) and `hc_fp8` (E4M3 with one BF16 scale a row), and no `hc8` table. Repacking such a model costs an
hour and ~19 GiB of scratch disk. [`src/core/pack_compat07.cpp`](../src/core/pack_compat07.cpp) instead materializes the
missing forms **in memory at open**:

- `RowScaleSource` presents a row-scale int8 row as `Q8_0` blocks whose scale is the row's own scale rounded to f16, so
  the codes are copied unchanged and the values move by one rounding, not by a requantization.
- `hc8` decodes each `hc_fp8` matrix (E4M3 code × BF16 row scale) and requantizes it per 32 values exactly as
  `tools/convert/hc8.py` does from BF16.

Nothing is written to the model file — not the pack, not a staging copy. A conversion that takes more than one read is
kept in a **validated cache** keyed by the pack's identity, so a second load writes nothing either. The README's "nothing
written beside the pack" is this property measured: after a two-request session the pack's size and mtime are unchanged,
and the engine's only writes are its own log — 55 KiB.

## 3. Windows memory: the part that makes 6 GB work

WDDM is not the Linux memory model, and a 6 GB card next to 24 GB of RAM is exactly the shape that turns into a
zombie process or a 40-second stall:

| Mechanism | Where | What it does |
| --- | --- | --- |
| `WorkingSetLedger` | `include/basalt/platform/working_set.hpp` | The process's working-set minimum follows the bytes it actually holds, so the OS stops trimming pages the engine is about to touch. |
| Paged-fill commit guard | `src/platform/memory.cpp` | The signal is **growth of the process's own paged-out bytes over a 10 s window** plus the system's commit headroom, not a standing paged-out total. Crossing it raises `RAM low` before the pagefile starts thrashing. |
| `hard_exit(70)` | `src/platform/process.cpp`, `include/basalt/core/progress.hpp` | `kStallExit = 70`: the stall watchdog ends the process with `TerminateProcess` instead of `abort()`, so no dump writer and no half-dead child. |
| Job Object, kill-on-close | `serve/engine/lifeline.py` | The engine and the vision sidecar join a Windows job with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`. However the server dies — `TerminateProcess`, a crash, a closed console, a load in flight — the children go with it. Linux gets `PR_SET_PDEATHSIG` from an anchor thread instead. A failed assignment warns once instead of being silent. |
| Zombie-safe close/restart | `serve/engine/`, `src/program/serve/` | Serialized engine stdin writes and close, so a quit round trip cannot interleave with a restart. |
| `--release-vram-commit` | `src/program/serve/` | Gives VRAM commit back to WDDM between requests, for a card that drives the desktop. |
| `--pin-budget-gib` | `src/models/qwen4exp/flags.cpp` | Overrides the DXGI non-local pin allowance the driver reports (8.5–11 GiB on a 6 GB laptop) with a value you know is safe, for the resident RAM tier. |
| `--file-cache-floor-mib`, `--post-plan-host-mib` | `src/core/`, `--help` | The file cache's floor and the host margin the loader keeps after planning are knobs, so a 24 GB machine can spend them on experts. |

## 4. What the port optimizations were for

The `v1 → v22` branch (84 commits over the `0.5.7` base) is one long fight for prefill rate and decode rate on a card
whose expert cache holds a fraction of the model:

- **expert reads land directly in their RAM-tier slot** — one copy instead of read → buffer → tier.
- **background expert loan return** for TTFT: the prompt path borrows expert-cache slots for its own buffers and gives
  them back while the next prompt is read, not before the first token.
- **merged once-routed scan + `nth_element` swap ranker** for the adaptive tier's rounds: the swap set is found in one
  pass, ranked without a full sort.
- **QSA G=8/G=12 decode and segment attention**, plus **partitioned multi-CTA QSA top-k** for prefill at every depth and
  a partitioned decode top-k above 135K context below `cc 9.0`.
- **`hc_fused_a3b` 2048-wide fused hyper-connection read** with `cp.async` overlap, enabled on `sm_89`/`sm_86`.
- **fused GDN mixer split by key head**, zero-spill segmented split GDN, shared solo graphs.
- **DFlash 2** drafting: exact Leviathan rejection sampling, fused elementwise tails, a direct bf16 attention output, and
  a measured park spin for the CPU expert pool (`BASALT_POOL_SPIN_US`; a zero spin costs 5% of decode because parking
  between layers is slower than spinning through them).
- **DFlash 2 / MTP drafting on a 0.7 pack**: the `mtp/*` section runs from `hc_fp8`-derived `hc8` matrices and `Q2_0`
  experts as they are.
- **decode instrumentation** (`--decode-timing`) that splits the CPU tier's floor into SSD-read wait, CPU dot products and
  dispatch, which is how the remaining stalls were found rather than guessed at.

## 5. Serving fixes that a 6 GB / 24 GB machine forces

These are not model work, but they are what makes the thing survive a week of use:

- An **async batch commit** is launched beside the drafts and settled at every point that then reads or moves the session
  — the end of a request, a control command, an image encode, a restore. Before this, a `VRAM`/`KV` command or a teardown
  could race a commit that was still running.
- **Tool-call robustness**: a reply ending in tool-call markup that is not a call is held and rewritten; a call written
  inside the thinking is rescued; a reply repeating one identical call ends; a cut-off call marks the response
  incomplete; a required any-tool call is opened the way Qwen4 templates expect.
- **Grammar and JSON schema**: a union of bare types with a string branch takes raw text; literal closing tags are allowed
  in values; finite string choices stay in the tool history; `$ref` may dangle; non-strict tools keep
  `additionalProperties` open.
- **Responses/Anthropic**: reasoning summary events beside `reasoning_text`, native `high` `reasoning_effort` preserved on
  Qwen4 templates, response deltas buffered and call strings escaped once.
- **Vision stays lazy**: `--vision dynamic` keeps the encoder inside the engine but releases its pinned host weight copy
  until the first image, so a text-only session never pays for it.

## 6. Why the `0.5.7` line

The `0.7.x` line's kernels assume the Blackwell FP4 path. Rebuilding it on `sm_86` would mean disabling the thing that
line is for. `0.5.7` already has the elastic expert tier, the elastic KV cache, DFlash 2 and the hybrid MoE paths, and
its `hc8`/`dense` layout is what a 6 GB card actually fits — so the port started there, took the `0.7` pack **reader**
instead of the `0.7` engine, and merged the upstream fixes that matter on Ampere as they landed. `BASALT_VERSION` still
reports `0.5.7`, and the server's compatibility matrix says so.
