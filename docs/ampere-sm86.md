# Basaltere on Ampere (`sm_86`), from Basalt-Ada 0.10.0 (`v0.10.0-ada.2`, main `349ca9f79`)

> **Reference-setup disclaimer.** Every sweep, benchmark, context ceiling, PPL/task result and optimal setting in this
> document (`--spec`, `--kv`, `kv-resident`, memory budgets, chunk sizes) was measured on **one reference laptop:
> RTX 3060 Laptop 6 GB (`sm_86`) / Intel i7-12700H / 24 GB RAM / Windows 11** (Linux x64 verified on the same hardware
> on the earlier `0.8.0` line; the `0.10.0` line is ready for Linux verification).
> Throughput and optimal flags depend on GPU model and SM count, VRAM, CPU, system RAM, NVMe speed, driver and power
> limits. Only expect these numbers and settings to replicate on that exact setup — re-tune on other Ampere GPUs or RAM
> sizes.

**v4.1 base:** this release is built on Basalt-Ada **`v0.10.0-ada.2` / `main` `349ca9f79`**, which brings
Basalt `0.10.0` and the Ada line: Muse Glimmer 1.5 (text, images, video, DFlash 2) and its converter metadata path,
Mistral 5 Nano with mixed-expert and selective prompt-read fixes, opt-in ZHA attention for Inkling 2 and Muse Glimmer,
Qwen4 DFlash 2 drafter CUDA graphs and image-loan slot refill, router/expert-plan geometry fixes, Inkling 2 pageable
expert fallback and lower pin pressure, Windows available-RAM commit-charge accounting and `VirtualLock` working-set
headroom, plus the v4.0 `sm_86` delta preserved on the new base. v4.1 adds elastic-KV prompt-chunk recovery: a prompt
read reclaims spare elastic KV cells, regrows the expert-cache tail and restores the full prompt chunk after a
temporary KV-growth cache trim, without trimming active request or reused-prefix cells. The 10-model registry compiles
for `sm_86` with `deepseek41` left out below `sm_90`; Muse Glimmer 1.5 compiles with the below-`sm_90`
prompt/attention fallback and no `sm_90+` TMA/mbarrier PTX in the binary. The v4.1 full-power benchmark section below is
fresh for this release; all earlier quantitative tables are explicitly historical.

**v3.0 base update:** v3.0 was built on Basalt-Ada **`v0.9.0-ada.1` / `main` `d3fd97d13`**, which brings
Basalt `0.9.0` (Mistral 5 Nano, Gemma 4, GLM-5.3-Flash, ERNIE-5.5-Flash, Qwen3.8/Qwen4 updates, Qwen4 batched MTP drafts
and QSA pair selection, Inkling 2 wide-chunk recovery, Windows memory planning, one-file `.basalt` v2 format) plus Ada
fixes. The `sm_86` delta sits on that base; duplicates already upstream (for example the literal closing tag in
Qwen free text and the `Q8_0` dense-kernel arch guard's upstream notes) are dropped and the remaining fixes adapted.
Every `.cu` kernel compiled for `sm_86` is 100% `sm_86`; the build compiles all `0.9.0` models except `deepseek41`
(left out below `sm_90` with a configure note). Mistral 5 compiles and its kernel/SDSA parity suites pass on `sm_86`
(software E4M3 paths; hardware FP8/MXFP8 paths refuse cleanly below `sm_89`). Gemma 4 kernels pass their parity suite
with the MXFP8-only checks skipped below `sm_89` (the engine refuses that prompt product cleanly). Inkling 2's
wide-chunk recovery test passes. The v3.0 quantitative tables were not refreshed beyond the published v2.1 baseline; the historical v2.1 tables remain labeled as such.

**Base update (v2.1 restage):** the branch moved from `v0.8.0-ada.1` to Basalt-Ada `main` **`985cb8031`**
(7 commits: adaptive-swap fencing + cancelled-promotion/failed-refill recovery in the serve tiers
`287c53abd` `3696aee40` `985cb8031`; continued-reply prefill in `serve/service_prompt.py` `6354b2407`; Qwen4 edited-reply
tests `68cf49d15`; doctor config hint + idle-sleep note `16e8a1ac8`; benchmark issue template `f616d72ec`). Those
commits are host-side C++/Python only — no CUDA kernel, PTX/`sm_89` intrinsic or platform header changed — and none
duplicates the `sm_86` fixes. Conflict: `README.md` only (the upstream doctor-hint lines landed in the old README;
the Basaltere product README already documents `basalt doctor --config`), resolved to the Basaltere README. Gates were
re-run on the new base (see §Gates on the `985cb8031` base below).

The `v0.8.0` base already carries what the previous pass ported by hand (the bare-type-union grammar fix #2301 and
its `_text_kinds` twin, the grammar_spec shallow copy #2540, the token-cap tool-call drop, the fused int8 v2 prefill
for 2048×512 and Q4_K/Q8_0/IQ4_XS, one-file packs at version 2) plus the Ada work (`qsa_select` on the indexer,
`sm_86`/`sm_80` peer expert tiers, runtime acceptance of `sm_80+`). The `sm_86` delta below is re-applied on top of it
and adds three things this pass:

- **Fused int8 v2 prompt kernels for the IQ3 pack.** `IQ3_XXS`'s down rows (`IQ3_S` for layers 0–23, `IQ4_XS`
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

This document says what changed and why. It is the long form of the README's "What Basaltere Adds Over Basalt-Ada",
with the full benchmark tables, task results, PPL measurements and hardware notes.

## v4.1 full-power reference benchmarks (1905 MHz GPU / 60 W CPU ceiling)

Measured on the reference setup at a full-power **1905 MHz GPU / 60 W CPU ceiling** with the display on the
integrated GPU: Windows 11 x64, RTX 3060 Laptop 6 GB (`sm_86`), i7-12700H, 24 GB DDR5, NVMe, CUDA 13.4, Qwen4-35B-A3B
`IQ3_XXS`. One server at a time on port 8080; each run pre-checked at least 12 GiB free system RAM and 0 MiB used VRAM;
all model packs read-only with 0 B written.

### Quick version bisect (fresh server per version, same pack/config)

| Version | Load s | 64K prompt pp | 36K prompt pp | 36K reused-prefix short decode tok/s | Long-answer reused-prefix decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| v2.1 (`0.8.0` line) | 21.2 | 2,905.3 | 2,536.1 | 97.5 | 89.4 |
| v3.0 (`0.9.0` line) | 19.1 | 2,904.4 | 2,527.7 | 91.3 | 88.9 |
| v4.0 (`0.10.0` line) | 19.1 | 2,858.1 | 2,506.8 | 97.5 | 82.7 |
| **v4.1 (`0.10.0` line, Ada.2)** | **19.1** | **2,899.0** | **2,520.3** | **88.0** | **87.8** |

- **Paired v2.1 ↔ v4.1 medians (5 alternating runs):** 64K prefill 2,879.2 → **2,894.0 tok/s (+0.23%)**; 36K prefill
  2,526.0 → **2,525.2 tok/s (−0.34%)**; reused-prefix short decode 95.5 → **87.7 tok/s** (draft acceptance 85.2% →
  75.0%, window-state bimodal); long-answer decode 87.6 → **86.1 tok/s** (−1.71%). In a separate 5-pair v4.0 ↔ v4.1 run,
  v4.1's reused-prefix short decode was 94.5 vs 86.1 tok/s and 36K prefill +0.55%, while long-answer decode was 81.7 vs
  85.2 tok/s; the short-decode modes flip with draft-window/timing state in every version, not with one binary.
- **Per-window internals:** v4.1's long-answer shared verify is faster (43.9 vs 48.2 ms/window; 38.3 vs 41.7 ms verify;
  fewer swaps), but it keeps fewer tokens/window and can take a different greedy near-tie wording, so end-to-end
  long-answer throughput is tied/slightly lower in that paired pass. Two additional reused-prefix prose/code prompts
  gave identical acceptance/draft counts between v2.1 and v4.1 with throughput within ±3.6%.
- **Memory/startup:** all four versions load **9.06 GiB resident experts / 6.00 GiB pinned / remainder pageable**,
  1606 expert-cache slots, 1648 file-backed experts, startup prompt chunk **4096** and read cap 4096 on this pack/config;
  the v4.1 reclaim path was not needed in these short schedules and is covered by the 3× back-to-back 64K soak below.
- **Elastic-KV reclaim soak (v4.1):** three back-to-back 64K-prompt + 4K-decode runs on one server restore the
  prompt chunk after each KV-growth trim (`chunk 4096` on all three reads; expert cache recovers to 1508 slots), with
  median **2,287.8 pp / 122.5 tg** on the earlier 64K real-document prompt and 0.000 GiB load writes.

### v4.1 quality and sanity gates

| Gate | Result |
| --- | --- |
| Qwen4 262K hard task suite (85 tasks, greedy, grammar) | **79/85** |
| Qwen4 262K task suite (42 tasks, greedy, grammar) | **41/42** |
| 6-domain 64K PPL (IQ3, int8 KV; C++ / Python / SASS / prose / math / long) | **mean 3.0714** (3.4026 / 2.5184 / 1.4910 / 6.7346 / 1.0990 / 3.1829) |
| CPU CTest (`-L cpu`) | **197 tests: 196 passed + 1 skipped** |
| Qwen4 262K vision dynamic / grammar tool / 2-turn prefix reuse | `Red` → `OK`; `get_weather {Paris, c}`; `cache_n=7500` |
| Zero-write check (engine ready-write) | Qwen4 262K 22,345 B ×2; Qwen4 524K 22,347 B; Inkling 2 196K 13,587 B → **0.000 GiB** |
| Quick smokes | Qwen4 524K (`nvfp4`, ctx 524288) and Inkling 2 196K (`nvfp4`, ctx 196608) load, chat, tools, graceful stop |
| Context ceilings on 6 GB | Qwen4 524K ✓ (`nvfp4`), Inkling 2 196K ✓ (`nvfp4`); 1M does not fit on one 6 GB card |

The v4.1 binary is `basalt.exe` 191,124,480 B, 178/178 `sm_86` cubins (vision 2/2, device 1/1, bench host-only), static
CUDA + MSVC CRT, zero builder/local path strings.

## v4.2 notes

These are the v4.2 changes; see RELEASE_NOTES.md for the product-mode summary:

- **Ampere/Ada peer tile kernels (`-DPEER_AMPERE=ON` / `-DPEER_ADA=ON`, default off):** exact branchless non-FTZ
  `E2M1 -> f16x2`, `UE4M3 -> f16x2` and FP8 (`E4M3 -> f16x2` via `__nv_cvt_fp8x2_to_halfraw2`) conversions replace the
  sm_86 table fallbacks; the peer tier's `cp.async + mma.sync.aligned.m16n8k16` tile launches move to
  `moe_tile_peer.cu` and compile for the enabled peer architectures; a tile-capable peer pairs with CUDA0's 16-bit
  tiles (`tile_type()`), skips `CpuWarm` when the peer window uses f16 rows, and keeps NVFP4 `stream_all` at its
  default threshold beside `< sm_100` peers. The compact `DmTileShared` doubles persistent peer occupancy on `sm_86`
  (2 blocks/SM), the peer decode window grows from 32 to 64 rows (`kDmCap` 256 -> 512, `kDmGlueCap` 256 for non-tile
  glue), and single-peer tile mode accumulates exact FP32 `sum(w * y)` on the peer before its tagged row write (~2.8x
  less PCIe write traffic). Default `-DPEER_*=OFF` builds are unchanged.
  - **Verification:** compile/parity-verified on one `sm_86` card (`peer_tile_parity` and `dec_moe_peer_tile_parity`
    bitwise/parity against the main-card and grouped paths, `dec_moe_parity_a3b`, `dec_moe_parity_nvfp4`,
    `native_expert_parity_nvfp4`, `native_expert_parity_gateless`, compute-sanitizer memcheck 0 errors; peer build
    contains 179 `sm_86` + 52 peer-arch `sm_80` cubins by design). **Dual-GPU speedup is untested locally** (no second
    card).
- **NVFP4 prefill on `sm_86`/`sm_89`:** the FP16-activation fallback (`moe_fp4_ada.cuh`, `fp4_dense_ada.cuh`) uses the
  exact branchless `mul.rn.f16x2` UE4M3 scale conversion instead of the integer table. Bit-identical results
  (`prefill_fp4_test` FNV hashes unchanged, `fp4_dense_tma_test` bitwise checks pass).
- **`prefill_fp4_test` on `sm_86`/`sm_89`:** the test now recognises the FP16-activation fallback
  (`prefill_fp4_fallback_ref.hpp`) and checks its contract (token rows/scales bitwise, fp16 gate/up/H/output
  references, row-position independence, `run_group` split caps bitwise, zero token, edge finiteness,
  `quantize_tokens_f16` equality); the sm_100+ A4 checks are unchanged. Passes on `sm_86` (CTest ~20 s), memcheck
  0 errors.
- **`tools/qwen4_optimize.py`:** hardware-aware Qwen4 config helper — validates a Qwen4 pack, refuses infeasible
  contexts with the largest feasible context and KV suggestion, audits the pack read-only (drafter, vision,
  `hc8` vs legacy `hc_fp8`, expert layout), and runs a bounded one-axis sweep against one server at a time, writing
  the winning `basalt_config.json`; `--plan-only` / `--dry-run` / `--json` supported.
- **Linux x64:** build-from-source steps and `ntfs3` (never FUSE `ntfs-3g`) `O_DIRECT` note are in the README; the
  `0.10.0` line is ready for Linux verification and is not yet live-tested on Linux.
- **Experimental `sm_86` expert-kernel ports (Adabess audit, `v4.2-ada-exp` `a633cf38d`):** all 17 Adabess commits on
  `349ca9f79` were evaluated on GA106 (sm_86, 3 MB L2) and the sm_86-safe subset was ported behind opt-in gates — no
  default hot path changes and no default-build behavior change:
  - `BASALT_ADA_NVINT4_ROT` — rotated NVINT4 tile decode + FWHT helpers (`nvint4_rot.cuh`, `static __global__` kernels
    shared by `moe_tile.cu` and `moe_tile_peer.cu`); pure sm_86 FP16/FWHT.
  - `BASALT_ADA_W4A8` — W4A8 k=64 `IMMA.16832.S8.S8` prefill and the rotated LM31 W4A8 B=16 path (default off; the
    upstream default-on `ada_use_w4a8()` would otherwise flip W4A8 on for every `cols==2048` FP4 prefill on sm_86,
    which is untested there).
  - `BASALT_ADA_IMMA_U4_G64` / `BASALT_ADA_IMMA_TWO_GU` — native `IMMA.16864.S4.U4` g=64 MoE prefill (2-term down)
    and decode with fused H2048/H512 FWHT.
  - GGML types **48** (LM31_ROT) / **49** (IMMA_U4_G64) auto-detect — only affects packs produced by the new
    `tools/adabess/` splicers (Hessian-CD BF16→type-48/49, retag helper, LM31 model card); no effect on IQ3/NVFP4
    packs. `tools/adabess/` is optional and has no runtime effect.
  - The Ada `fp8_a8` prefill GEMM body is gated to `sm_89+` (compiles to an empty stub on sm_86; Ampere has no FP8
    tensor cores), matching the named-refusal behavior of the rest of the FP8 paths.
  - The sub-`sm_90` INT8 prefill GEMM fallback (`i8_gemm_ada.cuh`) is upgraded to a 128x128x64 3-stage
    bank-conflict-free `IMMA.16832.S8.S8` kernel with 2D L2-friendly rasterization (`BASALT_I8_RASTER`) and a 64-row
    small-token-tile variant. Bitwise parity (`qwen4exp_dense_i8_test`, `i8_gemm_epilogue_test`, `i8p_head_parity`)
    and `compute-sanitizer` memcheck pass. It serves INT8 (`dense_i8`) packs only — the Qwen4 NVFP4/IQ3 path is
    untouched — so it was ported as a tested drop-in rather than held for an ABAB that cannot reach Qwen4. These
    experimental paths are throughput-untested on sm_86.
- **v4.2 verification (reference laptop):** v3 hard-task suite **80/85** greedy, 42-task suite **42/42** greedy with
  grammar, 6-domain 64K PPL mean **3.0765** (IQ3, int8 KV), CPU CTest **197 tests: 196 passed + 1 skipped**, both
  262K/524K smokes load/chat/tool/graceful-stop with **0.000 GiB** ready-write, and the 9-check `v4_quality` suite
  (math, code, capital, `tool_weather`, literal `</parameter`, empty optional param, `parallel_tool_calls:false`)
  passes 9/9. The NVFP4 v4.1-vs-v4.2 alternating ABAB (3 pairs) shows the IQ3/NVFP4 throughput paths unchanged
  (T1 prefill +1.1%, decode −1.5%, draft acceptance equal — within run variance).

## v3.0 notes: Windows memory planning and Inkling 2 on 6 GB WDDM

On Windows, memory planning now accounts for both WDDM's per-process runtime budget and NVML's physical card free
memory. Inkling 2's card planner avoids double-counting the WDDM runtime reserve for buffers it already budgets, so a
196,608-token context loads and serves tools on a 6 GB Windows laptop with 0 B written to the pack.

On paged drivers, an explicit `--vram-reserve-mib` is respected down to the platform's 256 MiB floor, while 700 MiB
remains the default when the reserve is unset; expert-cache and elastic-KV sizing use the card's physical free memory
when an explicit reserve is given. Linux behavior is unchanged. `POST /shutdown` (empty JSON object; loopback-only when
no API key is configured) takes the same graceful path as Ctrl+C: router stop, engine QUIT/join and server stop.

These are correctness and stability guarantees; the quantitative tables in this document remain the published v2.1
baseline until a v3.0 benchmark refresh is run.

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
41/42 seed 29 (one sampled miss). `tool_choice: required` calls, `tool_choice: none` does not and reuses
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
`v0.8.0-ada.1` base keeps the same elastic-KV arithmetic (the 64K reference run and the 1M probe were re-run on it).

## `vision: dynamic` on 6 GB

The load-time warm-up allocates a temporary region, runs one full-size encoder pass (to load the product library's
kernels) and detaches. `0.7.3` sized that region from `vision_geometry().max_tokens` — 16,384 merged tokens for this
shape, the processor's canvas limit, about 6 GiB — and `cudaMalloc` failed before the expert tiers were even sized.

The warm-up now sizes the region for the tokens **its own image** makes (a 2048×2048 gray picture: 4,096) and halves the
warm-up image until the card accepts the allocation. After the warm-up the pinned host image (864 MiB) is released
(`release_staging`): a text-only session holds none of it and the RAM expert tier takes it (7.3 → 8.7 GiB here), and the
first image stages the weights again from the model file's mapped section. Live on the IQ3 reference setup: 19.2 s load, the image
turn names the colour (`Red`), a text follow-up carrying the image turn in its history answers `OK` with `cache_n 294`.

## Windows and the 6 GB card

- **Hard process exit** (`TerminateProcess`) for every abrupt exit — the RAM guard, the stall watchdog, a GPU left running —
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

All three packs were exercised read-only: IQ3_XXS (`0.5.7`, primary reference pack; all 40 layers on the device-planned
MoE tail, fused int8 v2 prompt kernels), NVFP4 repack (`0.5.7`, uses the device-planned tail), and the stock `0.7`
NVFP4 (`hc_fp8` decoded to `hc8` in RAM, `dense_i8` + bit-plane `head_i8` native, **0 B written**).
Perplexity on the 8K slice A (`--kv int8 --kv-resident 32768 --prefill 8192 --spec 4
--resident-experts`; the PPL runs used `resident-budget-gib` 8.5, the reference setup places 9.0 with a 768 MiB
`ram-reserve-mib`):

| Pack | `v1.0` (`0.5.7`) | `0.7.3-ada.6` build | `v2.0` (`v0.8.0-ada.1`) |
| --- | --- | --- |
| IQ3_XXS | 7.17629729842113 | **7.164205071110862** | **7.1861** fused / 7.1698 MMQ (6-domain mean 3.0753) |
| NVFP4 repack | 7.283962556783909 | **7.277620072276075** | **7.2582** |
| stock `0.7` NVFP4 | 7.31761098100538 | **7.355542922688627** | **7.3405** |

The PPL column moves with expert placement (the GPU rounds expert products differently from the CPU); the differences
above are the size of that effect, and the `0.7` pack was verified to answer `4`, `Paris` and a fluent reply. The
`v0.8.0-ada.1` column uses the fused int8 v2 prompt kernels for IQ3 (fp32 accumulation differs from MMQ by ~1.6e-4 rel
RMS per layer); the I/O check reports 0.000 GiB written beside all three packs (the engine's own log only).

## Supported models

`0.8.0` ships nine built-in architectures. On a `sm_86` build:

| Model | Arch id | `sm_86` build | Run end-to-end |
| --- | --- | --- | --- |
| **Qwen4-35B-A3B** | `qwen4exp` | yes | **Yes — `IQ3_XXS` (shrunk) and stock `0.7` `NVFP4` packs, 262K context, `vision: dynamic`, PPL slice A 7.1861 (fused), 6-domain 3.0753** |
| Qwen3.8-Flash-Next | `qwen4exp` | yes | no live weights here |
| Qwen3.6-35B-A3B-MTP | `qwen35moe` | yes | no live weights here |
| Qwen3.8-27B | `qwen35` | yes | no live weights here |
| **Inkling 2 Mini** | `inkling2` | yes | **Yes — sandbox: Unsloth UD-Q3_K_XL GGUF converted (NVFP4/mixed), load 19–22 s, 36–40 tok/s decode, 12.2 GiB RAM experts; [details](#inkling-2-mini-on-sm_86-sandbox-test-v21)** |
| Hy4-flash | `hy4flash` | yes (L2 bulk prefetch gated off below `sm_90`) | no live weights here |
| ERNIE-5.5-Flash | `ernie55` | yes | no live weights here |
| Gemma 4 | `gemma4` | yes | no live weights here |
| GLM-5.3-Flash | `glm5next` | yes | no live weights here |
| DeepSeek-V4.1-Flash | `deepseek41` | **not built** — its attention index uses thread-block clusters (`sm_90+`); `cmake/models.cmake` leaves it out of a below-`sm_90` build with a status note | — |

The rows other than Qwen4-35B-A3B and Inkling 2 Mini are *compile-checked*: they build and their unit/parity tests run,
but nobody has loaded live weights for them on this card.

## Reference benchmarks (v2.0 vs v1.0)

Reference machine: RTX 3060 Laptop **6 GB** (`sm_86`), i7-12700H, **24 GB DDR5**, Windows 11 x64, CUDA 13.4, NVMe.
Pack: `Qwen4-35B-A3B-UD-IQ3_XXS` (15.6 GiB), `kv: int8`, `kv-resident: 32768`, `max-context: 262144`,
DFlash 2 `spec: 4`, `vision: dynamic`, resident experts with `resident-budget-gib` 9.0 and a 768 MiB `ram-reserve-mib`,
`pool-workers: 9`, display awake.

| Metric | `v2.0` (`v0.8.0-ada.1` base) | `v1.0` (`0.5.7` build, same machine) |
| --- | --- | --- |
| Load (IQ3) | **19.1 – 21.2 s** | 28.2 s |
| Prefill (36K prompt) | **2,815 – 2,828 tok/s** | 2,263 tok/s |
| Decode (128 tokens, `--spec 4`) | **66.1 – 66.5 tok/s** | 63.0 tok/s |
| Decode, 36K prefix reused (T2) | **88.9 tok/s** | 70.5 tok/s |
| Decode, 4096-token answer | **83.0 – 84.2 tok/s** | 76.4 tok/s |
| Prefill, 64K prompt (back-to-back, reference config) | **2,842 – 2,980 tok/s** ✓ (fresh server 2,978 – 2,980) | 2,290 tok/s ✓ |
| Prefill, 64K / 96K / 204K passkeys (`0.7.3-ada.6` build of this branch) | 2,464 / 2,412 / 2,360 tok/s ✓ | 2,290 / 2,240 / 2,116 tok/s ✓ |
| Perplexity (8K slice A, IQ3, fused kernels) | **7.1861** (MMQ path 7.1698) | 7.1763 |
| Perplexity (8K slice A, NVFP4 repack) | **7.2582** | 7.2840 |
| Perplexity (8K slice A, stock `0.7` NVFP4) | **7.3405** | 7.3176 |
| Perplexity, 6-domain mean (IQ3, `kv int8`) | **3.0753** (gate ≤ 3.08) | — |
| 42 machine-graded tasks (`grammar: true`) | **42/42 greedy, 42/42 seed 11, 41/42 seed 29** (one sampled miss; 42/42/42 on the `0.7.3-ada.6` build) | 42/42 (grammar off in `v1.0`) |
| 85 hard tasks | **80/85 greedy, 75/85 seed 11** (IQ3); **80/85, 77/85** (stock `0.7`) | — |
| Bytes the engine wrote to disk | **21 KiB of its own log; 0 B to any pack** | 0 B |
| Teardown | **0 MiB VRAM**, no process left behind | — |

Noise band on this box: ±2–3 % prefill, ±5–8 % decode; the GPU settles at 70–74 °C after 2–3 back-to-back 64K runs
(−3–4 % on the tail). 36K prefill is ~24 % faster than `v1.0` (fused int8 v2 kernels: 2,158 tok/s without them on this
build), 64K prefill ~2,975 on a fresh server, decode 8–26 % faster, load ~32 % faster. The PPL column moves with expert
placement (the GPU rounds expert products differently from the CPU).

### v2.1 decode tuning: `spec: 8`

`v2.0` pinned `spec: 4` (DFlash 2 / MTP windows up to 4, suffix lookup up to 6). `spec: 8` — the default upstream
picks when a DFlash 2 drafter is loaded — widens the verify graph to at most 8 rows (61.5 MiB of device buffers vs
52.6 MiB) and lets the suffix drafter fill 7 tokens per window. Paired alternating A/B on the reference configuration
(`IQ3_XXS`, 5 pairs, placement identical at 9.3 GiB; `spec 8` uses 61.5 MiB of device buffers vs 52.6 MiB):

| Metric (IQ3, 5 alternating pairs) | `spec: 4` (v2.0) | `spec: 8` (v2.1) | delta |
| --- | --- | --- | --- |
| 36K T1 prefill | 2,833 tok/s (2,824 – 2,843) | 2,834 tok/s (2,829 – 2,844) | 0 % |
| T1 decode (fresh 128-token answer) | 67.0 tok/s (66.3 – 78.1) | 65.7 tok/s (63.6 – 66.4) | −1.5 % |
| T2 decode (36K prefix reused, 128 tok) | 89.8 – 90.5 tok/s | **96.7 tok/s** (95.7 – 97.0) | **+7–8 %** |
| Long-answer decode (332 vs 379 tokens) | 83.2 tok/s (83.0 – 86.7) | **91.2 tok/s** (89.7 – 91.6) | **+9.6 %** |
| Code-repetition prompt, 400 tok (2 pairs) | 96.7 – 97.4 tok/s | **113.4 – 114.0 tok/s** | **+17 %** |

`spec: 6` gives the same 8-token maximum window as `spec: 8` (the verifier caps there) and the same numbers on T1 and
the long answer (92.4–92.6 tok/s); `spec: 8` measured faster on T2 (96.7 vs 92.2) and matches the upstream default, so
the reference configuration uses `spec: 8`. The long-answer request ends at a different length between window shapes (332 vs 379
tokens): the greedy trajectory diverges where batched rows round differently, as the prefill note above says; both are
correct greedy continuations of their own window shapes. `--suffix-draft 3` stays on: on the code-repetition prompt it
gives 96.7 tok/s vs 77.2–79.6 with it off at `spec: 4`.

### Configuration A/B: `spec: 4` vs `spec: 8`

The same binary against a `spec: 4` configuration vs the `spec: 8` default configuration (no CLI overrides), five
alternating pairs:

| Metric (5 pairs) | `spec: 4` (v2.0 config) | `spec: 8` (v2.1 config) | delta |
| --- | --- | --- | --- |
| Load | 19.1–21.7 s | 19.1 s | 0 |
| 36K T1 prefill | 2,802.9 median (2,670 – 2,818) | 2,802.6 (2,799 – 2,815) | 0 % |
| Fresh 128-token decode (T1) | 71.2 median (64.1 – 76.6) | 68.8 (68.7 – 71.3) | −3.4 % |
| 36K-reused 128-token (T2) | 92.4 median (86.2 – 96.3) | 86.6 median (86.0 – 97.6, bimodal) | −6.3 % this sample |
| Long answer (332–379 tok) | 83.6 median (79.8 – 87.6) | **92.3** (91.5 – 92.4) | **+10.4 %** |
| Quoted-code prompt, 400 tok (2 pairs) | 97.5 – 98.0 | **115.2 – 115.5** | **+17.7 %** |

The long-answer run is the clean signal: every paired run wins by +8.5–15.8 %. T2 is a ~1.4 s decode and swings ±10 % run to run
(identical `47/64` draft statistics produced both 86.0 and 97.6 tok/s); combined with the earlier five CLI pairs the
ten-pair T2 median is 90.2 → **96.5 (+7 %)**. Short fresh 128-token decodes pay 1.5–3.4 % for the wider verify;
long and structured answers gain 10–18 %. `spec: 4` remains a one-line fallback if a use case is only short replies.

### Hard task suite (85 hard tasks)

85 strict machine-graded tasks, run with `grammar: true`, greedy and seed 11 (T=1.0, top_p 0.95, top_k 20):
20 hard RE/systems (ABI, struct layout, IEEE bits, CRC32, popcount, magic division, CUDA ballot/shuffle, ABA/UAF/strict
aliasing), 20 executed coding tasks (toposort, LRU, KMP, Dijkstra, DSU, expression + JSON + CSV parsers, spiral, LCS,
RPN, compositions, anagram grouping — checked by a child-process assert grader), 20 tool/schema stress (3–4 simultaneous
calls, escaped quotes, literal `</parameter>` and `<function=` inside payloads, empty body, nested anyOf object/string,
enum, strict arrays, `tool_choice: required`/`none`, code-fence non-call), 15 math/logic (modular, combinatorics, IEEE
floats, hex multiply, coin/box logic) and 10 multi-hop long-context tasks (64K and 96K documents with 16 numbered
patches applied in order).

| pack | phase | RE | code | tool | math | long | TOTAL |
|---|---|---|---|---|---|---|---|
| IQ3_XXS | greedy | 19/20 | 18/20 | 19/20 | 14/15 | 10/10 | **80/85** |
| IQ3_XXS | seed 11 | 18/20 | 17/20 | 17/20 | 13/15 | 10/10 | **75/85** |
| stock 0.7 NVFP4 | greedy | 17/20 | 19/20 | 19/20 | 15/15 | 10/10 | **80/85** |
| stock 0.7 NVFP4 | seed 11 | 19/20 | 19/20 | 16/20 | 14/15 | 9/10 | **77/85** |

The failures are genuine model errors (wrong ballot mask, off-by-one hex result, a missing `nonlocal` in `eval_expr`, a
`json_lite` bug, asking a clarifying question instead of calling `edit` on an under-specified prompt, a union enum
picking the integer branch, one composition assert at temperature). Multi-hop long context 10/10 and 9/10.

### Decode notes

- `--suffix-draft` stays on (default 3): on a code-repetition prompt it gave **102.0 tok/s** vs 70.2 with it off
  (158/158 drafts accepted), and 76.3 vs 67.1 tok/s on the reused 36K prefix (measured on the `0.7.3-ada.6` build of
  this branch; the 88.9 tok/s T2 above already includes it).
- `--kv k8v5` was benchmarked once on the IQ3 pack: 36K T1 2,295.7 tok/s, T2 84.4, 4096 decode 80.0, ceiling 262,144 —
  not adopted (slower prefill than `int8` + fused).
- The reference configuration keeps `eos-ids: 248046` (these packs end a turn on `<|im_end|>`; the default list also has
  `<|endoftext|>` 248044, which cuts long thinking short), `checkpoint-pool-mib: 512` (the 32768-token periodic
  checkpoint survives; 256 holds only three checkpoints and the root pin evicts it), and `adapt-swaps: 12`.

### Runtime libraries (exact PE imports)

`basalt.exe` links the CUDA runtime **statically** and imports only `KERNEL32.dll`, `ADVAPI32.dll`, `dxgi.dll`, the
MSVC runtime (`MSVCP140.dll`, `MSVCP140_ATOMIC_WAIT.dll`, `VCRUNTIME140.dll`, `VCRUNTIME140_1.dll`) and the Universal
CRT (`api-ms-win-crt-*.dll`). `basalt-vision.exe`, `basalt-device.exe` and `basalt-bench.exe` import the same set without
`dxgi.dll`. At run time the engine loads `nvcuda.dll` (**NVIDIA display driver**, CUDA 13 capable) and cuBLAS
(`cublas64_13.dll`, `cublasLt64_13.dll` from the **CUDA 13 runtime**, beside the executable or on `PATH`); `basalt doctor`
names whatever is missing. Install the **Visual C++ 2015–2022 x64 Redistributable** and a CUDA 13 runtime; video input
optionally uses FFmpeg's `avformat-*.dll` if present (not shipped).

### Build notes

```powershell
cmake -S . -B build-sm86 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DBUILD_TESTING=ON
cmake --build build-sm86 -j
```

- Leave out `-DBASALT_MODELS` (or pass `all`) and `deepseek41` is left out of a below-`sm_90` build with a status note;
  `-DBASALT_MODELS=qwen4exp` builds only Qwen4.
- With the Visual Studio generator (MSBuild does not track `.cuh` dependencies for `.cu` sources), touch the affected
  `.cu` files after a header edit or build with `--clean-first`; Ninja tracks them.
- Binaries land in `bin/`: `basalt` / `basalt.exe` (serve, generate, bench, doctor), `basalt-vision` (image-encoder
  sidecar), `basalt-bench` (benchmark driver), `basalt-device` (host-to-device timer); `basalt-probe` was removed in
  `0.8.0`.
- Linux x64 builds with the same commands (`-G Ninja`, GCC 13+; verified with GCC 16.2, kernel 7.3, CUDA 13.4) and is
  verified live on the same packs: see [Linux x64 verification](#linux-x64-verification) for the suite results,
  `ntfs3` `O_DIRECT` note and the Linux `vram-reserve-mib: 128` setting.

## Linux x64 verification

> **Status on the `0.10.0` line:** not yet live-tested on Linux — ready for verification. Build from source with the
> exact command in the [README](../README.md#build-from-source-linux-x64) (`cmake -S . -B build-sm86 -G Ninja
> -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DBUILD_TESTING=ON`, then `cmake --build build-sm86 -j`);
> read NTFS packs through the kernel **`ntfs3`** driver (never FUSE `ntfs-3g`). The measurements below are the
> earlier **`0.8.0`-line** Linux live verification on the same hardware, kept as the reference to repeat on `0.10.0`
> and later.

The same hardware and packs on **CachyOS Linux** (kernel 7.3.3, GCC 16.2.1, CUDA 13.4.92, driver 595.44.15, CMake
4.4.5, Ninja 1.13.2), with the packs on a Windows NTFS volume mounted through the kernel **`ntfs3`** driver:

| Check | Result |
| --- | --- |
| Configure / build | `-DCMAKE_CUDA_ARCHITECTURES=86 -DBUILD_TESTING=ON` (no `-DBASALT_MODELS`); `deepseek41` left out with a status note, 8 models, 1,485 build steps, 0 warnings |
| Cubins | `cuobjdump --list-elf`: `basalt` 165/165 `sm_86`, `basalt-vision` 2/2, `basalt-device` 1/1 |
| CTest `cpu` | 191/192 passed, 1 skipped (`inkling2_tokenizer_test`) |
| Targeted `sm_86` GPU parity | 16/16 passed, plus `dec_moe_peer_tile_parity` |
| `serve/tests` | 2383 passed, 20 skipped, 5362 subtests passed; `test_web_shell.cjs` passed; POSIX lifeline (`SIGKILL`, `setpgid`/`PR_SET_PDEATHSIG`) passes |
| `O_DIRECT` on `ntfs3` | aligned 4 KiB reads work; engine logs `9.66 GB read in the start's pass (unbuffered)` |
| IQ3 live (`vram-reserve-mib: 128`) | load 6.2 s; 36K prefill 2,461.8 tok/s; 64K prefill 2,459.4 tok/s; decode 66.8 tok/s; `2+2 → 4`; tools (`anyOf`, literal `</parameter>`, `required`/`none`); `vision: dynamic` `red → OK` |
| Stock `0.7` NVFP4 live | load 6.4 s; `2+2 → 4`; `hc8` decoded from `hc_fp8` in RAM (`nothing written`); 0 B pack writes |
| Pack / teardown | size and mtime unchanged on all packs and the profile, no directory changes; only `~/.cache/basalt/<id>/engine.log` written; 13 MiB VRAM at rest after SIGINT |

Linux build and test notes:

- Configure picks `.venv/bin/python` for the converter tests through the documented override
  `-DIQ_FIXTURE_PYTHON="$PWD/.venv/bin/python"`: the configure-time probe checks only `numpy` and can pick a system
  Python that has `numpy` but not `regex` when `.venv` is created after configure.
- `pdl_order` is registered only at `sm_90+` (below that `pdl_wait()` compiles to nothing, so there is no `ACQBULK`
  SASS to audit); the vision tests need the tracked `assets/basalt-lockup-light.png` fixture.
- `ntfs3` supports `O_DIRECT` on aligned reads, so `--ple-io direct` runs without the buffered fallback. The packs are
  read only: the engine writes 0 B to them and creates no conversion cache; its log goes to `~/.cache/basalt/<id>/`.

### `vram-reserve-mib: 128` on a 6 GB Linux card

With a 256 MiB `vram-reserve-mib` this box measured 1,709–1,849 tok/s on 36K/64K prompts and
55.5–63.8 tok/s decode. The engine log shows why:

- Startup picks `prompt chunk 8192 -> 4096 tokens` and `init_prompt()` lowers the link's `stream_all_min` from 8192 to
  4096, because the fused INT8 prompt kernels need the stream-all ring.
- The first request's elastic-KV growth (49,144 cells, +48 MiB) shrinks the expert cache `1,551 -> 1,486–1,489` slots.
  A 4096-token chunk needs 1.75 GiB (about 1,391 slots) plus the 128-slot keep (`~1,519` slots), so the cache misses by
  about 30 slots (~40 MiB) and `relend()` silently halves the live chunk to 2048 — below the 4096 threshold. Chunks then
  run the 2048-token MMQ + CPU-pool path instead of the fused stream-all path.
- Forcing `prefill: 2048` instead (which lowers the threshold to 2048 and keeps the fused path) is slower still, 1,596
  tok/s, because the stream-all path moves all 11.2 GiB of non-VRAM experts over the 13 GB/s link per chunk.
- With **`vram-reserve-mib: 128`** (the Linux floor) the cache is 1,650 slots at start and 1,583 after KV growth, so
  4096 fits and chunks stay on the fused path: **2,351–2,462 tok/s** on 36K/64K and **66.8 tok/s** decode.

The remaining 13–17% prefill gap to the Windows table is the GPU power limit: on Linux the fused prefill run sits at
~99 W and 1.45–1.7 GHz, while the Windows numbers carry a memory OC and Dynamic Boost. Short decode matches (66.8 vs
66.1–66.5 tok/s). PCIe is Gen 4 x8 with a 13.0 GB/s host-to-device probe on both systems.

## Deep context on 6 GB: `--kv nvfp4` at 524K (v2.1)

The streaming KV host reservoir is allocated for the whole `max-context` at load: the 10 QSA layers × `max-context`
cells × cell bytes. At 524,288 cells that is **~5.2 GiB for `int8`** (1,056 B/cell), ~4.0 GiB for `k8v4` (816 B) and
**~2.6 GiB for `nvfp4`** (~528 B; E2M1 + an E4M3 scale per 16 values, Hadamard-rotated K). That reservoir enters the RAM
floor (`ram_reserve + 2 GiB + file_cache_keep`): with `int8` the engine measures 11.8 GiB free at planning, the floor
jumps to 5.3 GiB with a 2.3 GiB file-cache keep, and only **6.7 GiB** of experts are placed in RAM (3,620 experts /
4.7 GiB on SSD). With `nvfp4` it measures 14.2 GiB free, the floor stays 3.1 GiB (0 file cache) and the full **9.3 GiB**
tier is placed (1,544 experts / 2.0 GiB on SSD).

During a 522,973-token prompt the elastic KV grows and shrinks the VRAM expert cache; the prompt chunk follows what the
cache above its 1.25 GiB keep can lend. `int8` falls to **chunk 512** (MMQ path, no fused kernels); `nvfp4` holds
**chunk 2048** (fused stream-all path):

| 522,973-token prompt, needle at 80 % depth | `int8` 524K | `nvfp4` 524K |
| --- | --- | --- |
| Load | 21.1 s | 21.2 s |
| RAM tier placed / SSD experts | 6.7 GiB / 3,620 (4.7 GiB) | **9.3 GiB / 1,544 (2.0 GiB)** |
| Prefill chunk at depth | 512 | **2048** |
| Prefill | 461.7 tok/s (1,134 s) | **1,360.5 tok/s (386 s, 2.95×)** |
| Decode | 43.9 tok/s | **46.8 tok/s** |
| Needle code returned | ✓ | ✓ |
| Follow-up (507,904 reused + 15,090 fresh) | 374.6 tok/s ✓ | **1,088.5 tok/s** ✓ |
| PPL slice A (8K, 16K ctx) | 7.1861 | 7.2046 (+0.26 %) |

`k8v4` at 524K loads with 9.3 GiB placed (1,558 SSD, floor 4.0 GiB) and measures 1,919 tok/s on the 36K probe
(`int8` 1,218 in the same placement-limited state, `nvfp4` 2,543).

Configuration A/B at 524K — the `int8` configuration (`spec: 4`, `resident-budget-gib` 8.0, 1024 MiB `ram-reserve-mib`)
vs the `nvfp4` configuration (`spec: 8`, `resident-budget-gib` 9.0, 768 MiB `ram-reserve-mib`), two alternating 36K probes:

| 36K probe (2 pairs) | `int8` 524K config | `nvfp4` 524K config |
| --- | --- | --- |
| RAM floor (file cache) of free | 5.7–6.0 GiB (2.5–2.8) of 11.5–11.9 | **3.1 GiB (0.0) of 14.3–14.4** |
| RAM tier placed / loaded | 5.7–6.4 GiB → 9.9–10.5 GiB | **9.2–9.3 GiB → 13.5 GiB** |
| SSD experts | 3,869–4,378 (5.0–5.7 GiB) | **1,544 (2.0 GiB)** |
| 36K T1 prefill | 1,181.9 / 1,227.7 tok/s | **2,538.0 / 2,533.0 tok/s (2.1×)** |
| Long-answer decode | 73.9 / 75.9 tok/s | **92.2 / 91.9 tok/s (+22 %)** |

The larger host KV reservoir (`int8` 5.16 GiB vs `nvfp4` 2.58 GiB at 524,288 cells) is the deterministic cause: an
`int8` 36K probe at budget 9.0 / reserve 768 still saw 11.8 GiB free / floor 5.3 GiB, so the KV format — not the
budget tweak — is the lever. The **524K configuration now uses `kv: nvfp4`, `kv-resident: 32768`, `prefill: 8192`,
`max-context: 524288`, `spec: 8`, `resident-budget-gib` 9.0 and a 768 MiB `ram-reserve-mib`**. `kv-resident` 32768 vs
16384 and `prefill` 4096 vs 8192 were within noise on the 36K probe (2,533–2,555 tok/s). The 768K configuration stays
on `k8v4` (host reservoir 4.0 GiB at 524K but 6.0 GiB at 786,432; `nvfp4`'s elastic ceiling is 655–671K cells, below
768K; `k8v4` reaches 720,896 cells) and moved to `spec: 8` and a 768 MiB `ram-reserve-mib`. The 1M configuration moved
to `spec: 8` and remains unreachable (ceiling ~721K cells).

Placement note: the `ram floor` line prints `avail` after the KV reservoir is allocated. A repeated load or a busier
host can see ~2 GiB less free and jump the file-cache keep; the numbers above were taken on clean loads (19.6 GiB OS
avail before start), and the configuration change is what makes the good placement deterministic for `nvfp4` at 524K.

## Inkling 2 Mini on `sm_86` (sandbox test, v2.1)

A public **Inkling 2 Mini** GGUF (`Inkling-2-Mini-UD-Q3_K_XL.gguf`, Unsloth dynamic quant, 12.7 GiB; 26.4B total /
3.4B active looped MoE, 24 layers × 128 experts, 48 layer visits per token) with its F16 mmproj was converted and run
in a sandbox on `sm_86`. The `inkling2` architecture compiles on `sm_86` (the kernels' only `>= 90` gates are TMA
helpers; the tile expert kernels in `expert_tile.cuh` are gated at `sm_80+` and decode NVFP4/MXFP8 in software on
Ampere through `mma.m16n8k16`).

The GGUF's expert tensors mix formats: **NVFP4 (type 40) for all down projections of layers 0–19** (12 layers also have
NVFP4 gate/up), i-quants for the rest (`IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `Q3_K`), and `IQ3_S`/`IQ3_XXS` gate-up with
`IQ4_NL` down in layers 20–23. Every expert tensor in layers 0–19 carries a `blk.N.ffn_*_exps.scale` F32 `[128]`
sidecar — the per-expert FP32 matrix scale (`weight_scale_2` convention: block value = `e2m1 × e4m3(d) × sidecar`,
matching Basalt's NVFP4 tail `{s_gate, s_up, s_down, 0}`; a sidecar on a non-NVFP4 tensor scales its dequantized values —
without it, the i-quant gate/up rows dequantize ~10⁴× too large).

`tools/convert/inkling2_gguf.py` was extended: a layer holding any NVFP4 tensor or a `.scale` sidecar becomes
all-NVFP4 (NVFP4 matrices copied as stored with their sidecar scale; other matrices dequantized, scaled and rounded to
NVFP4 with `fp4q_global`/`fp4q_rows`); a layer with neither stays stored as before. `.scale` tensors are folded into
the tail instead of the `gguf` section. A synthetic unit test (`test_ud_nvfp4_scale_gguf`) covers the layout, the
sidecar folding, the per-expert tail scales and a stored layer. Conversion (3 min 04 s, 9 workers, 15.50 GiB pack):

```bash
python tools/convert/convert.py \
  --gguf  models/inkling/Inkling-2-Mini-UD-Q3_K_XL.gguf \
  --mmproj models/inkling/mmproj-F16.gguf \
  --out   models/Inkling-2-Mini-UD-Q3_K_XL.basalt --workers 9
```

Run on the same RTX 3060 Laptop 6 GB (`-DBASALT_MODELS=inkling2` build; config: `max-context 8192`,
`max-running 1`, 768 MiB `ram-reserve-mib`, default `kv fp16`):

| Check | Result |
| --- | --- |
| Load | **19–22 s**; placed 2.3 GiB VRAM + 12.2 GiB experts in RAM (pageable — `VirtualLock` of 11.6 GiB refused, 4 KB pages), 14.5 GiB loaded |
| `What is 2+2?` | **`4`** (28-token prompt at 22.0 tok/s, 23 tokens at 36.6 tok/s) |
| `Say hello in five words.` | **`Hello there, friend! Nice to meet you.`** (39.2 tok/s) |
| Two-line sea poem | **`The sea breathes in silver, restless and vast, / A restless song that carries the shore to sleep.`** (40.2 tok/s) |
| Expert cache | hit rate 54–64 % after the first tokens; elastic spill 90→537 experts copied back from RAM to the card; PCIe 0.0 % |
| Teardown | 0 MiB VRAM after graceful stop; 0 B written to the pack |

This is a sandbox qualification (one prompt set, default context, pageable RAM experts), not a benchmark table. The
model's decode runs at ~36–40 tok/s with 12.2 GiB of experts on the CPU pool; it is not part of the `qwen4exp`
release binary — build with `-DBASALT_MODELS=inkling2` (or the default all-models configure) to run it. Vision was not
exercised for Inkling (the mmproj section is copied into the pack by the converter).

## Kernel & resource audit on GA106 (v2.1)

`cuobjdump --dump-resource-usage` on the release `basalt.exe` (3,758 kernels) gives the occupancy picture on GA106
(30 SMs, 100 KiB SMEM/SM, 64 K registers/SM) for the hot kernels. No kernel change was committed: none of the
candidates had a safe measurable win inside the noise band, and the measured gains of this pass came from the verify
window configuration and the KV format.

| Kernel | Regs | SMEM / stack | Blocks per SM (GA106) | Note |
| --- | --- | --- | --- | --- |
| `dm_vram_kernel` (device-planned MoE, VRAM share, 256 thr) | 71–113 | 32,224 B static | 2–3 (SMEM cap 3; regs 3 at ≤85, 2 above) | the Qwen4 packs use this path |
| `mmvq_iq3s_mma_kernel<1>` (HH MoE share fallback) | 83 | 43,328 B static | 2 (SMEM cap 2) | not the default decode path; 3 would need ≤33 KiB SMEM |
| `decode_mma_kernel<256, …>` (GQA/QSA attention decode) | 162–206 | 44,800 B + 0–120 B stack | 1 (regs: 256 × 165 = 42 K, two blocks > 64 K) | 2 blocks need ≤128 regs |
| `hc_fused_kernel<T, false, …>` (hyper-connection read) | 202–255 | 512 B static + dynamic | 1 (`__launch_bounds__(256, 1)`) | T=6–8 instances spill 128–448 B to local memory |
| `v2_kernel<WT, GU>` (fused int8 v2 prefill) | 254–255 | dynamic `V2<WT,GU>::SMEM` | 1–2 via `cudaOccupancyMaxActiveBlocksPerMultiprocessor` | stream/PCIe-bound on 6 GB; microbench 1.2–1.8 × MMQ |

Audit findings per item:

- **Fused int8 v2 coverage is complete for the IQ3 pack.** `v2_gu_covered` = IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_XS, Q4_K,
  Q8_0 and `v2_d_covered` = Q2_0, IQ4_NL, Q4_K, Q8_0, IQ4_XS, IQ2_XXS/XS/S, IQ3_XXS/S — every gate/up and down format
  of `IQ3_XXS` (and the NVFP4 repack's Q4_K down) is covered; all 40 layers run the fused path (engine log:
  `prompt experts on the v2 native kernels`). No format remains to add in these packs. The stream-all threshold follows
  the chunk (`init_prompt` lowers it to the 4096-token chunk the 6 GB expert cache lends); an 8192-token chunk would need
  ~3.5 GiB of cache slots against the 1.25 GiB reserve and does not fit on a 6 GB card, and `prefill: 2048` is slower
  (1,596 tok/s on the Linux measurement). **4096 chunk is optimal on this card** (2,833–2,844 tok/s at 36K).
- **L2 cache policy.** `expert_tile.cuh` already builds `createpolicy.fractional.L2::evict_first` for its streaming
  weight loads and TMA path (the TMA path is sm_90+ only); `native_mmvq` and the q6k/q80 heads use `__ldcs`/`__ldcg`;
  QSA select's pooled index reads are `__ldg` over a small per-layer block working set (≤ ~1 MiB at 262K blocks across
  10 QSA layers, well inside the 3 MB L2). No hint change was measurably justified.
- **CUDA graphs and stream sync.** Every decode window size T=1..N is captured once (`verify: captured the N-token
  window`) and the decode runs as one `cudaGraphLaunch` per window (graph launch 0.02 ms, host verify work
  0.04–0.10 ms per window against 38–48 ms GPU time); the draft and commit run on side streams with a `commit_done_`
  event polled non-blockingly (`cudaEventQuery`); the only per-window host sync is the `cudaStreamSynchronize` after
  the launch to read the sampled row (execution.cpp), which is required. `--decode-timing` shows host overhead < 0.1 ms
  per window; no redundant round-trips or ungraphed per-layer launches were found.
- **Decode policy / suffix drafter.** The suffix drafter (trigram + 8-gram tables, cursor read-on, min match 3) is
  already adaptive and grammar-aware; at `spec: 4` it gives 96.7–97.4 tok/s vs 77.2–79.6 off on the quoted-code prompt
  (161/165 drafts accepted). Raising the window ceiling (`spec: 8`, 8-row verifier) improves it to **113.4–114.0 tok/s**
  and lifts general decode +7–10 % (`v2.1 decode tuning` above). The verifier's compile-time max window is
  `kVerifySegMaxT = 8`; going beyond it would require new verify kernels/buffers with no demonstrated need.

## What this port does not do

- `DeepSeek-V4.1-Flash` (`deepseek41`) is not built for `sm_86`: its attention index uses thread-block clusters
  (`sm_90+`). `cmake/models.cmake` leaves it out of a below-`sm_90` build automatically.
- `0.8.0`'s LM head of a `0.5.7` pack, `k8v4`/`k8v5` KV modes and the `nvfp4` KV are upstream features that run on
  `sm_86` where their kernels allow; the reference configuration stays on `kv int8` with `--kv-resident 32768`. `--kv k8v5` was
  benchmarked once on the IQ3 pack (36K T1 2,295.7 tok/s vs 2,815–2,828 for `int8` + fused, T2 84.4, 4096 decode 80.0)
  and not adopted (slower prefill).
- Linux is exercised live on the `0.8.0` base (see [Linux x64 verification](#linux-x64-verification)); the benchmark
  tables above are from Windows. Linux short decode matches Windows (66.8 vs 66.1–66.5 tok/s); Linux prefill is 13–17%
  lower, consistent with the GPU's ~99 W / 1.45–1.7 GHz power limit there against memory OC and Dynamic Boost on
  Windows.
- Multi-GPU / peer GPUs (`gpu-mode peer`, the `sm_86`/`sm_80` expert tiers) are not tested here (one 6 GB card).
- The other six architectures besides Qwen4-35B-A3B and Inkling 2 Mini compile and their CPU/parity tests run, but no
  live weights for them were loaded on this card; video input needs FFmpeg shared libraries that are not shipped.

## Console and RAM-floor notes (v0.8.0)

- **ANSI in `cmd.exe`.** The server colours its `[server]` lines when stdout is a tty, and `cmd.exe` reports a tty
  without `ENABLE_VIRTUAL_TERMINAL_PROCESSING`, printing ESC as `←`. `basalt.exe` turns VT processing on for
  `STD_OUTPUT_HANDLE` and `STD_ERROR_HANDLE` at startup (`platform::enable_console_vt`, best effort; the Python server
  `basalt serve` starts inherits it), and `serve/util/console.py` checks the Windows console mode and falls back to
  plain text when the console refuses.
- **RAM floor and `resident-budget-gib`.** 0.8.0 sizes the expert RAM tier against `ram_reserve + 2 GiB`
  (`kPostPlanHostBytes`) plus `file_cache_keep` (0.6–1.9 GiB while experts stay on SSD, floor 4 GiB) plus pin
  tracking. With an old `ram-reserve-mib` of 1536 MiB that floor reads 4.4–5.6 GiB depending on free RAM at load, the
  placed tier drops to 8.3 GiB and ~2,383 experts (3.1 GiB) spill to the SSD → 64K prefill 2,525–2,834 tok/s vs
  2,900+ when the tier is placed in full. The measured v2.1 setup used a lower RAM reserve and a 9.0 GiB resident
  budget: floor 3.1 GiB, file-cache keep 0, placed 9.0 GiB, 2.1 GiB on SSD, 64K prefill 2,840–2,980 tok/s back-to-back
  (fused int8 v2 fires on every run: `prompt experts on the v2 native kernels`). These are single-machine tuning
  observations, not defaults; re-tune for your card and RAM.

## Gates on the `985cb8031` base (v2.1 restage)

- Base sync: 34 commits (`d55dc5a0b..b475faa33`) on Basalt-Ada `main` `985cb8031`, all author/committer
  `ArminWylin <ArminWylin@users.noreply.github.com>`; only `README.md` conflicted (resolved to the Basaltere product
  README, identical to the previous one). No `sm_89`-only PTX/intrinsics or Windows/Linux header regressions in the
  7 new commits (host-side tiers / serve / doctor / tests only).
- Build: Ninja Release, `-DCMAKE_CUDA_ARCHITECTURES=86 -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON`; `basalt.exe`
  **127/127 `sm_86`**, `basalt-vision.exe` 2/2, `basalt-device.exe` 1/1, `basalt-bench.exe` host-only (no device code);
  0 personal-path strings in all four executables.
- Suites: CTest `cpu` **149/149** (including the new `adaptive_swap_test`); the key GPU parities
  (`qsa_prompt_union_parity`, `dense_ops_parity`, `moe_ffn_parity`, `peer_tile_parity`, `hc8_parity`, `i8p_head_parity`,
  `kv_q4_parity`, `prefill_fused_iq_test`, `dec_moe_parity_{nvfp4,a3b,a3b_mxfp8,kq,a3b_kq}`, `dec_moe_peer_tile_parity`)
  all pass (`dec_moe_parity_a3b_kq` failed once inside the sequence and passed alone in 10.1 s, the same transient seen
  previously observed). `serve/tests`: **2349 passed, 55 skipped, 13 failed** — the previously observed failure set (verified on the
  previously observed tree: Windows temp-file/signal/path tests, `test_lifecycle` WinError text, `test_salty_api` doc-search
  ranking) after refreshing the LF `serve/web` files; `node` `.cjs` 6/6; `test_inkling2_gguf.py` 6/6. No CUDA source
  changed: `compute-sanitizer --tool memcheck` (0 errors) and `--tool racecheck` (0 hazards) re-run on
  `dec_moe_parity --a3b-gsq`.
- **Configuration A/B (`spec: 4` vs `spec: 8`, same binary):** long-answer 83.6 → **92.3 tok/s (+10.4 %)**, quoted-code
  97.7 → **115.4 (+17.7 %)**, 36K prefill 0 %, T2 ten-pair median 90.2 → 96.5 (+7 %), fresh 128-token −3.4 %;
  524K 36K prefill **2.1×** (2,533–2,538 vs 1,182–1,228), long-answer **+22 %** (tables above).
- Live (IQ3 reference config, `spec: 8`): two sweeps 36K T1 pp **2,776–2,793**, T2 **94.1–94.9**, long-answer **89.8–92.4**
  (n=379) — within the ±2–3 % / ±5–8 % band of the previously observed 2,810–2,849 / 96.2–99.7 / 89.1–91.6; I/O check
  **0.000 GiB** on all three packs, packs unchanged; `vision: dynamic` `Red → OK` (`cache_n 294`); SSE tool edges pass
  (`anyOf`, literal `</parameter>`, `tool_choice: none` with `cache_n 39`, code fence not a call); 42 grammar tasks
  (grammar on) **41/42 greedy (one borderline task), 42/42 seed 11, 42/42 seed 29**; 85 hard tasks **78/85 greedy, 78/85 seed 11** (+2 on seed 11 vs
  previously observed 76/85); PPL slice A **7.1861**; 6-domain mean **3.0753** (identical to previously observed).
