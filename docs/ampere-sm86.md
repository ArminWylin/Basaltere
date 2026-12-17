# Basaltere on Ampere (`sm_86`), from Basalt-Ada 0.8.0-ada.1

Basalt-Ada `v0.8.0-ada.1` (`d55dc5a0b`, the `0.8.0` line of `jesdga95/basalt` with the Ada port rebased onto it) targets
Ada (`sm_89`) and Blackwell (`sm_120` / `sm_121`). Basaltere makes the same tree build and run on `sm_86` — the
RTX 3060 / 3070 / 3080 / 3090 and the `sm_86` A-series — measured on an RTX 3060 Laptop with 6 GB of VRAM and 24 GB of
RAM, on Windows 11 with CUDA 13.4.

The `v0.8.0` rebase already carries what the previous pass ported by hand (the bare-type-union grammar fix #2301 and
its `_text_kinds` twin, the grammar_spec shallow copy #2540, the token-cap tool-call drop, the fused int8 v2 prefill
for 2048×512 and Q4_K/Q8_0/IQ4_XS, one-file packs at version 2) plus the Ada work (`qsa_select` on the indexer,
`sm_86`/`sm_80` peer expert tiers, runtime acceptance of `sm_80+`). The `sm_86` delta below is re-applied on top of it
and adds three things this pass:

- **Fused int8 v2 prompt kernels for the IQ3 pack.** `IQ3_XXS-opt-v4`'s down rows (`IQ3_S` for layers 0–23, `IQ4_XS`
  for 32–39, plus the i-quant 256-value blocks) join `v2_d_covered` in the fused int8 v2 kernel (`mma.sync.m16n8k32.s8`),
  with the codebook loaded for down rows, the per-16 scales (`P16`) and the super-block `d` applied on the down path.
  The fused kernels need the stream-all ring (`T >= stream_all_min()`); on a 13 GB/s laptop the link probe sets that
  to 8192 while the expert-cache slots cap the prompt chunk at 4096, so `init_prompt` now lowers the threshold to the
  chunk the card actually reads. Measured: 36K prompt prefill **2,158 → 2,815–2,828 tok/s (+30 %)**; microbench v2
  1.2–1.8× MMQ per layer; v2 vs MMQ rel RMS ~1.6e-4; 6-domain PPL 3.0753 (was 3.0780), slice A 7.1861.
- **`cmake/models.cmake` leaves `deepseek41` out of a below-`sm_90` build** with a status note, so a plain
  `cmake -DCMAKE_CUDA_ARCHITECTURES=86` build configures and builds without `-DBASALT_MODELS=qwen4exp`.
- `prefill/moe_mxfp8.cu`: the `< 89` branch stubs `quantize_rows` and `swiglu_clamped_quantize` (v0.8.0's
  `moe_mmq.cu` calls them without an arch guard; a non-Ada build failed to link).

This document says what changed and why. It is the long form of the README's "What this fork adds".

## One build, one architecture

`cmake/target_arch.cmake` accepts `86` beside `89`, `120`, `121` (`-DCMAKE_CUDA_ARCHITECTURES=86`), sets
`BASALT_CUDA_CC=86`, and `BASALT_CUDA_ARCH_A` to `86-real`. Every architecture gate in the tree reads `BASALT_CUDA_CC`
(host) or `__CUDA_ARCH__` (device), and every `>= 90` path — TMA, thread-block clusters, mbarrier rings, programmatic
dependent launch — is already compiled out for `sm_89`, so those needed nothing. What Ampere lacked was **FP8 E4M3**,
which Ada has and Ampere does not.

### What was given to Ampere, and what was compiled out

| Where | What | How |
| --- | --- | --- |
| `include/basalt/kernels/narrow_bf16.cuh` | `cvt.rn.f16x2.e4m3x2` → bf16x2 | a pure-integer E4M3 → bf16 table below `sm_89` (`e4m3_byte_bf16_sw`, the exact table `fp4_cvt.cuh` already carried) |
| `src/kernels/cuda/expert_tile.cuh` | the NVFP4 sub-block scale byte | the same integer decode for `ue4m3_f16x2` (magnitude kept, `0x7E00` as 0, as the `and`/`max.f16x2` do) |
| `src/prefill/moe_fp4_ada.cuh`, `src/prefill/fp4_dense_ada.cuh` | their `ue4m3_f16x2` copies | the same |
| `src/kernels/cuda/fp8_gemm.cu` | E4M3 tensor-core `mma` (Ada kernel) | **compiled out** below `sm_89`; the launcher logs `the FP8 tensor core needs sm_89 or higher` and aborts — a named refusal, never a silently empty accumulator |
| `src/models/qwen4exp/prefill/kernels_body_hc.inc` | `gr_up_mix_q_kernel<true>`'s E4M3 `mma` | the same (the kernel is only reachable from the `hc_fp8` path, which this arch never takes) |
| `src/prefill/fp8_gemm.cu` | the Ada fallback of the prefill FP8 library | compiled for `sm_89+`; its launcher refuses below |
| `src/models/qwen4exp/kernels/dense_sk_q8.cu` | the `Q8_0` MMA tile kernel | `mma.sync.m16n8k32.s8` + `cp.async` are `sm_80+`; the kernel was gated at `sm_89` with `__trap()`, so a wide `Q8_0` window died with `unspecified launch failure`. Gated at `sm_80` now; the whole `Q8_0` `dense_tc` parity suite passes (`117 PASS`, 0 differ) |
| `cmake/check_kernel_stack.cmake` | an archive with no kernel for this arch (`prefill_mxfp8` is all E4M3 mma) | reported and skipped; the run still fails if no input held a kernel |

INT8 tensor cores (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`) exist on `sm_86`, so `i8_gemm`, `dense_tc` and the
`i8p` head are untouched. The `< 90` int8 prefill path (`i8_gemm_ada.cuh`, `cp.async` + `mma.s8`, including its
bit-plane decode) passes its epilogue test and the `i8p_head` parity suite bit-exact on this card.

## A stock `0.7` pack runs as it is, and nothing is written

A `0.7` pack differs from a `0.5.7` one in three sections:

| Section | `0.5.7` pack | `0.7` pack | On `sm_86` |
| --- | --- | --- | --- |
| hyper-connection matrices | `hc8` (per-32 int8 codes + f16 scale) | **`hc_fp8`** only (E4M3 codes + one BF16 scale a row), read by `fp8_a8_gemm_f32` | **decoded while the pack is read** into the `hc8` form (`src/core/pack86.cpp`) |
| dense projections | native GGUF blocks | **`dense_i8`** (int8 codes + fp32 row scales) | read natively (`i8_gemm`, `dense_tc`/`dense_sk` `kNativeI8Row`, `i8_gemv`) |
| output head | native Q6_K / Q8_0 | **`head_i8`** (int8 bit planes, `i8p.cuh`) | read natively (`i8p_pack`, `i8p_head`, `i8p_vhead` on `dp4a`) |

`hc_fp8_read` on a no-FP8 build decodes each `rows × cols` matrix (`E4M3 code × BF16 row scale` → f32 → the hc8
quantiser: `s = f16(amax/127)` per 32 values, `q = round(v/s)`), keeps the table in RAM, and leaves the `hc_fp8` table
empty so every caller takes the int8 route it takes for a pack that ships `hc8`. 168 matrices, 357 MiB of copies, about
0.2 s at open, one matrix of f32 at a time. The **80 injection matrices stay BF16 in the dense arena** and are absent
from `hc_fp8`: their copies are quantized from the pack's own BF16 rows (`dense.index` kind 4, and `mtp/dense.index` for
the draft layer) and adopted by `prepare_hc8` with `hc8_table_adopt`, keyed by the arena's BF16 pointer — the same
mechanism a pack with an `hc8` section uses.

`hc8_place_from_fp8` places those 162 down/up copies and gives each its `WeightTable` row (`add_hc8`,
`kind = Bf16InF32`), and `Gemm::bf16_w` widens an owned copy through `hc8_view`. It returns immediately unless *this*
process decoded the table from `hc_fp8` (`hc8_synthesized()`), so a pack that carries its own copies takes the path it
always did.

**Zero writes.** Nothing is staged, no cache tree exists, no byte of the pack changes. Measured on the stock `0.7` pack:
the engine child's `WriteTransferCount` at ready is **20,921 B** (its own log), and the three packs keep their size and
mtime across every run.

### The one fp4 dense gate that stayed

`src/prefill/fp4_dense.cu`'s Ada FP16 fallback (`m16n8k16`, `sm_80+`) was enabled for `sm_86` and measured on the NVFP4
repack: PPL `7.277620072276075` with the gate at 89 and with it at 86, to the last digit. The packs here never take the
path, so the gate stays where upstream put it.

## Grammar on: 42 / 42 tool tasks with `grammar: true`

`0.8.0`'s server holds every tool call and JSON answer to its schema by default (`grammar: on`); the base already has
the bare-type-union fix (#2301 and `_text_kinds`), #2540 and the token-cap tool-call drop. On Qwen's
`<parameter=P>\nVALUE\n</parameter>` markup two things still broke under it, in `ada/main` and in upstream v0.8.0 alike:

- a raw string parameter could not hold a literal `</parameter>` (the free-text rule excluded the tag outright), so
  the model at temperature 1.0 wrote `</parameter >` instead of the text the user asked for;
- the close needs a leading newline on top of the header's own, so an empty value had to be written with a blank line
  and the model often wrote `</parameter>` *as* the value (4/40 samples on `body: ''`).

`ToolForm::free_text_end` (Qwen: the literal tag `</parameter>`) makes the free-text DFA exclude the tag only when the
next non-whitespace byte is `<` (the next `<parameter=` or `</function>`, which the parser reads as the close); a tag
at the start of the value is still rejected. `ToolForm::param_close_empty` (`</parameter>\n`) is the empty-value
short close the parser already reads as empty. With those: 42/42 greedy, 42/42 seed 11, 42/42 seed 29 on the
`0.7.3-ada.6` build of this branch (IQ3 and stock `0.7`), and on the `v0.8.0-ada.1` base 42/42 greedy, 42/42 seed 11,
41/42 seed 29 (one sampled miss on `re-02`). `tool_choice: required` calls, `tool_choice: none` does not and reuses
the prefix cache (`cache_n 31`).

## All 40 layers on the device-planned MoE tail

The IQ3 pack's layers 32–39 are `IQ3_S` gate/up with `IQ4_XS` down. `DM_D_FMTS` and `DM_PAIRS` had no 23 / `(21, 23)`
although `Split<23>` / `kSplit<23>` existed; adding them (and the pair to `dec_moe_parity --a3b-gsq`, bitwise equal)
turns the "device-planned MoE tail is off" start warning off for every layer.

## Long context: 524K and 768K on 6 GB + 24 GB

| Preset | `kv` | `kv-resident` | `prefill` | `max-context` | Measured |
| --- | --- | --- | --- | --- | --- |
| Daily 262K | `int8` | 32768 | 8192 | 262144 | 36K T1 2,815–2,828 tok/s, 64K back-to-back 2,842–2,980 tok/s, 204K passkey ✓, PPL 7.1861 (fused) |
| Deep 524K | `int8` | 32768 | 8192 | 524288 | 503,249-token prompt: needle ✓, 799 tok/s prefill (630 s), 43 tok/s decode; follow-up reuses 491,520 tokens (18.5 s for the 11,750 fresh) |
| Ultra 768K | `k8v4` | 24576 | 4096 | 786432 | 703,873-token prompt: needle ✓ `VIOLET-3317`, 250 tok/s prefill (2810 s), 43 tok/s decode; elastic KV ceiling **720,896** cells |

The elastic KV grows in VRAM-backed pages; its ceiling is what the free VRAM above the reserve plus the expert cache's
tail pays for. On this 6 GB card that is about **524K cells with `int8` KV, ~721K with `k8v4`, ~671K with `nvfp4`**
(and ~360K with `k8v5`). A 1M (`1,048,576`) context therefore does **not** fit: the dense trunk holds ~4.2 GiB and the
card cannot back a million cells. A config with `max-context: 1048576` still loads (21.2 s in the `0.8.0-ada.1` probe,
which answered a 20K-token prompt with `TEST-0001` at 1,893 tok/s prefill and 52.9 tok/s decode) and caps the 1M cell
count at its ceiling; a prompt above it is refused with `request exceeds the context window: … (elastic KV: N cells of
KV …)`, never truncated. The RAM expert tier shrinks to make room for the KV stream (8.8 GiB at 262K, 6.4 GiB at 524K,
5.7 GiB at 768K), so long-context prefill slows (the expert overflow is read from the SSD per layer). Nothing is
written to disk at any context. The 524K/768K rows were measured on the `0.7.3-ada.6` build of this branch; the
`v0.8.0-ada.1` base keeps the same elastic-KV arithmetic (the daily 64K run and the 1M probe were re-run on it).

## `vision: dynamic` on 6 GB

The load-time warm-up allocates a temporary region, runs one full-size encoder pass (to load the product library's
kernels) and detaches. `0.7.3` sized that region from `vision_geometry().max_tokens` — 16,384 merged tokens for this
shape, the processor's canvas limit, about 6 GiB — and `cudaMalloc` failed before the expert tiers were even sized.

The warm-up now sizes the region for the tokens **its own image** makes (a 2048×2048 gray picture: 4,096) and halves the
warm-up image until the card accepts the allocation. After the warm-up the pinned host image (864 MiB) is released
(`release_staging`): a text-only session holds none of it and the RAM expert tier takes it (7.3 → 8.7 GiB here), and the
first image stages the weights again from the model file's mapped section. Live on the IQ3 daily: 19.2 s load, the image
turn names the colour (`Red`), a text follow-up carrying the image turn in its history answers `OK` with `cache_n 294`.

## Windows and the 6 GB card

- **`hard_exit`** (`TerminateProcess`) for every abrupt exit — the RAM guard, the stall watchdog, a GPU left running —
  instead of `abort()` / `_Exit()`, which can wedge CUDA/WDDM teardown into an unkillable process.
- **Job Object with kill-on-close**: `serve/engine/lifeline.py` puts the engine in the job and checks it with
  `IsProcessInJob`, logging one warning if any step fails; `reap()` terminates, then kills after a grace period.
- **RAM guard**: `src/platform/memory_available.cpp` judges available RAM against a floor. On Linux the `some`/`full`
  stall shares decide `Critical`; on Windows (no pressure file) the reading must stay below the floor for 10 s
  (`kRamSustainedMs`) — a sustained reading, never a standing paged-out total. Below the hard floor (`ram_hard_floor`:
  1 GiB, halved for reserves under 2 GiB) a request stops at once. Before the floor the guard gives a mapped expert view
  back in 256 MiB chunks.
- **`VirtualLock`** reports where it stopped and why (working-set minimum, then `VirtualLock`, with the quota note).
- **No `BASALT_CPU_GOVERNOR` / `BASALT_POOL_SPIN_US`**: those were `0.5.7` experiments of the earlier fork, not part of
  `0.8.0`. The pool is sized by `--pool-workers` / `--pool-affinity` (13 workers were picked automatically here; the
  configs pin 9).

## Numeric gates on this machine

All three packs, IQ3_XXS-opt-v4 (`0.5.7`), NVFP4-sm86-v3 (`0.5.7`) and the stock `0.7` NVFP4, loaded read-only.
Perplexity on the 8K slice A (`bench/v073_ppl.py` in the lab, `--kv int8 --kv-resident 32768 --prefill 8192 --spec 4
--resident-experts`; the PPL runs used `resident-budget-gib 8.5`, the daily config now places 9.0 with
`ram-reserve-mib 768`):

| Pack | `v1.0` (`0.5.7`) | `0.7.3-ada.6` build | `v2.0` (`v0.8.0-ada.1`) |
| --- | --- | --- |
| IQ3_XXS-opt-v4 | 7.17629729842113 | **7.164205071110862** | **7.1861** fused / 7.1698 MMQ (6-domain mean 3.0753) |
| NVFP4-sm86-v3 | 7.283962556783909 | **7.277620072276075** | **7.2582** |
| stock `0.7` NVFP4 | 7.31761098100538 | **7.355542922688627** | **7.3405** |

The PPL column moves with expert placement (the GPU rounds expert products differently from the CPU); the differences
above are the size of that effect, and the `0.7` pack was verified to answer `4`, `Paris` and a fluent reply. The
`v0.8.0-ada.1` column uses the fused int8 v2 prompt kernels for IQ3 (fp32 accumulation differs from MMQ by ~1.6e-4 rel
RMS per layer); `v20_io.py` reports 0.000 GiB written beside all three packs (the engine's own log only).

## What this port does not do

- `DeepSeek-V4.1-Flash` (`deepseek41`) is not built for `sm_86`: its attention index uses thread-block clusters
  (`sm_90+`). `cmake/models.cmake` leaves it out of a below-`sm_90` build automatically.
- `0.8.0`'s LM head of a `0.5.7` pack, `k8v4`/`k8v5` KV modes and the `npfp4` KV are upstream features that run on
  `sm_86` where their kernels allow; the daily config stays on `kv int8` with `--kv-resident 32768`. `--kv k8v5` was
  benchmarked once on the IQ3 pack (36K T1 2,295.7 tok/s vs 2,815–2,828 for `int8` + fused, T2 84.4, 4096 decode 80.0)
  and not adopted (slower prefill).
- Linux is not exercised live on the `0.8.0` base: the arch port is host-side plus device code with no platform
  branch (`platform::enable_console_vt` is a no-op there), but every measurement above is from Windows.
- Multi-GPU / peer GPUs (`gpu-mode peer`, the `sm_86`/`sm_80` expert tiers) are not tested here (one 6 GB card).
- The other eight architectures compile and their CPU/parity tests run, but no live weights for them were loaded on
  this card; video input needs FFmpeg shared libraries that are not shipped.

## Console and the daily memory floor (v0.8.0 notes)

- **ANSI in `cmd.exe`.** The server colours its `[server]` lines when stdout is a tty, and `cmd.exe` reports a tty
  without `ENABLE_VIRTUAL_TERMINAL_PROCESSING`, printing ESC as `←`. `basalt.exe` turns VT processing on for
  `STD_OUTPUT_HANDLE` and `STD_ERROR_HANDLE` at startup (`platform::enable_console_vt`, best effort; the Python server
  `basalt serve` starts inherits it), and `serve/util/console.py` checks the Windows console mode and falls back to
  plain text when the console refuses.
- **RAM floor and `resident-budget-gib`.** 0.8.0 sizes the expert RAM tier against `ram_reserve + 2 GiB`
  (`kPostPlanHostBytes`) plus `file_cache_keep` (0.6–1.9 GiB while experts stay on SSD, floor 4 GiB) plus pin
  tracking. With the old `ram-reserve-mib 1536` that floor reads 4.4–5.6 GiB depending on free RAM at load, the
  placed tier drops to 8.3 GiB and ~2,383 experts (3.1 GiB) spill to the SSD → 64K prefill 2,525–2,834 tok/s vs
  2,900+ when the tier is placed in full. The daily config now uses `ram-reserve-mib 768` + `resident-budget-gib 9.0`:
  floor 3.1 GiB, file-cache keep 0, placed 9.0 GiB, 2.1 GiB on SSD, 64K prefill 2,840–2,980 tok/s back-to-back
  (fused int8 v2 fires on every run: `prompt experts on the v2 native kernels`).
