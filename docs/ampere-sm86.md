# Basaltere on Ampere (`sm_86`, optional `sm_80` peer build), from Basalt-Ada 0.12.0 (`v0.12.0-ada.3`, `f0a841c90`)

> **Hardware-specific disclaimer.** Every benchmark, task/PPL result, context ceiling and suggested setting in this
> document was measured on **one reference system**: Windows 11 x64, NVIDIA RTX 3060 Laptop GPU (6 GB VRAM, `sm_86`),
> Intel i7-12700H, 24 GB DDR5 RAM, NVMe SSD, CUDA 13.4. Throughput, VRAM/RAM behaviour, context ceilings and optimal
> flags (`--spec`, `--kv`, `kv-resident`, memory budgets, prompt chunk sizes) depend on GPU model and SM count, VRAM,
> CPU, system RAM, NVMe speed, driver and workload. Only expect these numbers to replicate on the same or an equivalent
> setup — re-tune on other Ampere GPUs or memory sizes. Linux x64 is build-ready and CPU-test-portable on this line but
> was not live-tested here; the last live Linux pass was on the `0.8.0` line.

## v6.1 reference benchmark (single-machine results)

Basaltere v6.1 is a linear history on `Basalt-Ada` `v0.12.0-ada.3` (`f0a841c90`): the v6.0 picks replayed one at a
time and four new ones added — a cheaper NVFP4 cache-row decode (E2M1 byte permutes and an in-lane Hadamard, bitwise
identical), the MSVC fix for signed NVFP4 single-token CPU rows, the BF16 prefill chunk kept whole when a minimum slice
already exceeds L2, and the DMTP activation-storage reduction. Every number below was measured on the reference system
at the top of this page with the shipping `v6.1` binaries; the v6.0 column is the published `v6.0` binary measured in
the same alternating session.

### Throughput and memory, Qwen4-35B-A3B

Two packs, INT8 KV, `kv-resident 32768`, `spec 8`, DFlash 2, `vram-reserve-mib 256`, `resident-budget-gib 9.0`, a 64K
prompt and a 4,096-token answer; medians of two alternating pairs against v6.0 on the same machine:

| Metric | IQ3_XXS pack, v6.1 | IQ3_XXS pack, v6.0 | NVFP4 pack, v6.1 | NVFP4 pack, v6.0 |
| --- | --- | --- | --- | --- |
| Load | **12.1 s** | 11.1 s | **13.1 s** | 11.1 s |
| 64K prompt prefill | **2,695 tok/s** | 2,712 tok/s | **2,181 tok/s** | 2,130 tok/s |
| Long-answer decode (4,096 tokens) | **67.2 tok/s** | 65.2 tok/s | **60.1 tok/s** | 58.3 tok/s |
| Draft acceptance | 54.6 % | 54.5 % | 52.9 % | 51.1 % |
| VRAM use (max observed) | 5,524 MiB | 5,526 MiB | 5,516 MiB | 5,518 MiB |
| Prompt read chunk | 4,096 tokens | 4,096 tokens | 4,096 tokens | 4,096 tokens |
| Bytes written to disk at load | **0.000 GiB** | 0.000 GiB | **0.000 GiB** | 0.000 GiB |

Prefill and decode are inside run variance on the IQ3_XXS pack (prefill 0.6 % lower, decode 3.1 % higher) and faster on
the NVFP4 pack (prefill 2.4 % higher, decode 3.0 % higher); neither pack needed more than two pairs to settle. Start-up
stays in the eleven-to-thirteen-second range, where the difference is how warm the OS page cache is rather than engine
work. Both packs load and serve with 0 B written to disk.

### Resident RAM complement and pinning

The partial host-VMM pinning of v6.0 is carried on the new base and behaves the same:

| Log line | v6.1, IQ3_XXS pack | v6.1, NVFP4 pack |
| --- | --- | --- |
| Host VMM mapping (budget 6.35 GiB, span 9.06 GiB) | capped, remainder pageable | within budget |
| Registration of the landed copy | **6.00 GiB in 6 ranges** (6,146 MiB) | 5.72 GiB through host VMM |
| Resident complement | 8.92 GiB, 6.00 GiB pinned | 5.72 GiB, pinned |

A pack whose complement is clamped by free RAM while the machine is busy keeps the same registration behaviour; the
slice count follows the budget that is left.

### Quality and gates

| Gate | Result |
| --- | --- |
| Prompt quality checks (Qwen4, IQ3_XXS and NVFP4 packs) | **9/9** and **9/9**, literal closing tag and empty optional parameter included |
| 15-task domain sentinel (reasoning, code, tool, math, long) with greedy decoding | **11/15** — the same four as v6.0 |
| 2-domain 64K PPL, fresh | prose **6.73990** (v6.0 6.75578), long context **3.18569** (v6.0 3.19012) |
| `compute-sanitizer --tool memcheck` | **0 errors** on the NVFP4 KV, NVFP4 cache-row, QSA decode, QSA tail, XPool, disk-KV, hc8 and E4M3 conversion parity tests |
| No-write check (load only) | **0.000 GiB** written, packs unchanged in size and mtime |
| Context ceilings | 262K (INT8 KV), 524K (rotated 4-bit KV), Inkling 2 Mini 196K (rotated 4-bit KV) |
| Disk-KV recall with `--kv nvfp4 --kv-disk` | exact codewords recalled on a 34.9K-token prompt and again in a second turn; a 1,048,576-cell context loads; **28.3 MiB** RAM ring and scales |
| Disk-KV with `--kv fp16 --kv-disk` | loads and answers; 90.2 MiB RAM ring and scales |
| Live request smokes | Qwen4-35B-A3B at 262K (INT8 KV) and 524K (rotated 4-bit KV) and Inkling 2 Mini at 196K: every load answers, calls the grammar-constrained tool and leaves 0 MiB VRAM after shutdown |
| `--no-ui` | API routes answer (`/v1/models` 200) while the web console and its routes are off (`/` 404) |

The sentinel's four failures are unchanged from v6.0: one math task, two code tasks and one tool-parameter task. One of
the code tasks is the LRU-class greedy tie described under v6.0 below; the other three are the same 4-bit-pack limits
as before. Recording the same four rather than hiding them is the point of the sentinel.

### Hardware-capability audits on the new base

- **Discrete-GPU prefill slicing.** `hc_l2_slice` returns the largest slice on a discrete GPU whose L2 the layer does not
  report, and keeps the whole BF16 chunk when even a 256-token slice exceeds L2, so the prefill chunk stays at 4,096
  tokens with a 256 MiB reserve and drops to 1,024 — not 512 — with a 1,024 MiB reserve.
- **L2 read-ahead.** One implementation in the tree (`l2_read.cu`, the `L2Ranges` helpers and the sorted range-list
  test), enabled below `sm_90` when the experts are card-resident; the earlier duplicate port is gone.
- **Below-`sm_90` conversions.** Software E4M3 conversion, the in-RAM 8-bit hyper-connection copies and the MXFP8/FP4
  fallback products still cover everything the Ampere builds need; MXFP4 resident sectors without a pre-`sm_89` fallback
  keep their explicit refusal.
- **Two-stage `Q6_K` head.** Upstream's two-stage head, the 2,048-wide row path and DFlash 2 scoring all apply on
  `sm_86`, and the head's 2-bit copy is still taken only from VRAM the start leaves over.

### Options on the `0.12.0-ada.3` base

- `--no-ui` (new in `v0.12.0-ada.3`): disables the web console and its `/api/*` and `/status` routes and serves only the
  client APIs (`/v1/*`, Anthropic, Kobold, `/metrics`, `/health`); refused beside `web-port`, `web-host` or `open`.
- `/v1/responses` prompt progress, the register-held GDN commit, EXL3 byte permutes, the Mistral 5 GDP scans, the STQ
  prompt tile slots and the two-stage `Q6_K` head scores arrive with the `v0.12.0-ada.3` base.
- `--kv-disk DIR` with `--kv nvfp4` (or `int8`/`fp16`), `--kv-xpool on|off`, `--qsa-top-k N`,
  `--qsa-tail-mode off|mean|var|gaussian`, `--expert-residency device|host|disk`, `--fused-prefill auto|on|off`,
  `--vram-reserve-mib 0` with a warning below `256 MiB` on a paged driver, and graceful `POST /shutdown` are carried
  from v6.0 unchanged and remain opt-in or off by default.

## v6.0 reference benchmark (single-machine results)

Basaltere v6.0 is a linear history on `Basalt-Ada` `v0.12.0-ada.2` (`b418586e5`): named fixes cherry-picked from
`dunkman/Basalt-Ampere` and `jesdga95/basalt`, plus the Basaltere features of v5.2–v5.4 replayed on the new base. Every
number below was measured on the reference system at the top of this page with the shipping `v6.0` binaries.

### Throughput and memory, Qwen4-35B-A3B

Two packs, INT8 KV, `kv-resident 32768`, `spec 8`, DFlash 2, `vram-reserve-mib 256`, `resident-budget-gib 9.0`, a 64K
prompt and a 4,096-token answer; medians of alternating runs against v5.4 on the same machine:

| Metric | IQ3_XXS pack, v6.0 | IQ3_XXS pack, v5.4 | NVFP4 pack, v6.0 | NVFP4 pack, v5.4 |
| --- | --- | --- | --- | --- |
| Load | **12.1 s** | 17.1 s | **13.1 s** | 19.1 s |
| 64K prompt prefill | **2,667 tok/s** | 2,699 tok/s | **2,171 tok/s** | 2,209 tok/s |
| Long-answer decode (4,096 tokens) | **66.3 tok/s** | 65.0 tok/s | **62.3 tok/s** | 57.5 tok/s |
| Draft acceptance | 53–55 % | 61–62 % | 52 % | 60–61 % |
| VRAM use (max observed) | 5,526 MiB | 5,534 MiB | 5,518 MiB | 5,582 MiB |
| Prompt read chunk | 4,096 tokens | 4,096 tokens | 4,096 tokens | 4,096 tokens |
| Bytes written to disk at load | **0.000 GiB** | 0.000 GiB | **0.000 GiB** | 0.000 GiB |

Start-up is about a quarter faster than v5.4, prefill matches within about one to two percent and decode is equal or faster;
the lower draft acceptance is a lower verify-window width, which the shorter per-token time more than covers on this card.
The prompt read chunk is set by the expert cache the card can hold, not by a flag.

### Resident RAM complement and pinning

The resident complement now pins up to the adapter's page-lock budget instead of falling back to pageable memory when the
request exceeds the host mapping budget:

| Log line | v6.0 | v5.4 |
| --- | --- | --- |
| Host VMM mapping (budget 6.35 GiB, span 9.06 GiB) | capped, remainder pageable | capped, remainder pageable |
| Registration of the landed copy | **6.00 GiB in 6 ranges** (6,146 MiB) | 6.00 GiB in 6 ranges (6,148 MiB) |
| Resident complement | 9.06 GiB, 6.00 GiB pinned, 3.06 GiB pageable | 9.06 GiB, 6.00 GiB pinned, remainder pageable |

Before this fix the whole complement stayed pageable (0.00 GiB pinned) and prefill ran about 5.7 % slower than v5.4 on the
same configuration; with partial pinning the gap is inside run variance. A CPU unit test covers the slice arithmetic
(`host_vmm_limit_test`), and the registration ownership test covers a span whose host mapping was refused.

### Quality and gates

| Gate | Result |
| --- | --- |
| Prompt quality checks (Qwen4, IQ3_XXS and NVFP4 packs) | **9/9** and **9/9**, literal closing tag and empty optional parameter included |
| 15-task domain sentinel (reasoning, code, tool, math, long) with greedy decoding | **11/15**, see the note below |
| 2-domain 64K PPL, fresh | prose **6.75578** (v5.4 6.74237), long context **3.19012** (v5.4 3.18285) |
| `compute-sanitizer --tool memcheck` | **0 errors** on the NVFP4 KV, QSA decode, QSA tail, XPool and disk-KV parity tests |
| No-write check (load only) | **0.000 GiB** written, packs unchanged in size and mtime |
| Context ceilings | 262K (INT8 KV), 524K (rotated 4-bit KV), Inkling 2 Mini 196K (rotated 4-bit KV) |
| Disk-KV recall with `--kv nvfp4 --kv-disk` | exact codewords recalled on a 8.1K-token prompt |

The sentinel's three failures shared with v5.4 are a math task and a code-expression task (a 4-bit pack's arithmetic
limits) and one tool-parameter task. The fourth is an LRU cache class: asked on its own with the same binary
the same prompt produces a correct class, while in the middle of the 15-task sequence the greedy reply drops the value
update in `put`. It is a sequence-dependent greedy tie on a 4-bit pack, not a reproducible defect, and it is recorded here
rather than hidden.

### Opt-in flags carried on the 0.12 base

All default off or auto and leave the baseline path unchanged:

- `--kv-disk DIR` with `--kv nvfp4` (or `int8`/`fp16`): one 4096-byte sector page per packed block, inline E4M3 scales, no
  per-layer RAM scale tables. The NVFP4 disk format no longer runs the INT8 prefetch pipeline.
- `--kv-xpool on|off`: with `--kv-resident N`, the first N cells of each QSA layer live only in VRAM and the rest only in
  pinned RAM (pinned KV 2.58 GiB → 2.26 GiB on the reference configuration).
- `--qsa-top-k N`: QSA selection budget in cells, up to 2048.
- `--qsa-tail-mode off|mean|var|gaussian`: one virtual tail token for the QSA cells the selection skips; refused above
  `--spec 0`, with `--prompt-cache`, `--kv-disk` or `--kv-xpool`.
- `--expert-residency device|host|disk`: explicit expert-tier override.
- `--fused-prefill auto|on|off`: fused INT8 prompt kernels for the i-quant down rows; `auto` takes them when their staging
  keeps the prompt chunk the MMQ staging holds.
- `--vram-reserve-mib 0` is honoured on Qwen4-35B-A3B, with a warning below `256 MiB` on a paged driver.

Removed by the `0.12.0` base: `--control-vector`, `--control-vector-scaled`, `--control-vector-layer-range`, `--cvec-mode`
and `--cvec-dir`. Use `--adapter FILE[,scale=S][,layers=A-B][,mode=add|project][,decode-only=1|0]` or the config's
`adapter` key. `Qwen3.6-35B-A3B` is no longer in the default build: add `-DBASALT_MODELS=all;qwen35moe`.

## v5.4 update

Basaltere v5.4 is an opt-in host-KV, disk-KV and QSA update on the same `0.11.0-ada.4` base; all new flags default
off or auto and leave the baseline path unchanged.

- **`--kv-disk` for rotated 4-bit KV (`nvfp4`).** Disk-backed KV streaming accepts `nvfp4` as well as `int8`.
  One disk page is one 4096-byte `DirectFile` sector per packed block: `[K 1152][V 1152][zero pad 1792]`, with the
  per-16-value E4M3 scales inline in the codes, so there are no per-layer RAM scale tables and a block copies
  2,304 bytes instead of 4,224 to the host ring and VRAM. Context on disk is the same for both formats (one sector
  per block); `fp16`, `k8v4` and `k8v5` remain refused, and `--kv-xpool` cannot be combined with it. The fused
  decode append honours the disk tier's host ring so long prompts keep exact logits, and prefix reuse keeps the
  pooled QSA index keys intact.
- **`--kv-xpool on|off` (experimental, default `off`).** With `--kv-resident N`, blocks `[0, slots)` live only in
  VRAM at identity slots and blocks `[slots, pages)` only in the pinned host arrays: the pinned K/V copy shrinks
  from all pages to `pages - slots` blocks and no residency map is allocated. Readers fall back to the host tail
  past the resident prefix, prompt staging copies the prefix device-to-device, and outputs are bitwise equal to the
  fully resident reference pool for `int8`, `nvfp4` and `fp16`. Refused with `--kv-disk`, `--kv` other than
  `int8|nvfp4|fp16`, `--kv-resident 0`, layer-split/peer/tensor multi-GPU, conversation or prompt cache snapshots
  (under `--serve`, set `prompt-cache` to `0`) and the residual dump path.
- **`--qsa-top-k N` (experimental, default `0`).** Overrides the QSA selection budget in cells; the model's own
  budget is 2,048 and values above 2,048 are refused. The selection width and every buffer follow the value.
- **`--expert-residency device|host|disk` (experimental, default auto).** Explicit override of where the experts
  the VRAM cache does not hold live: `device` keeps expert compute on the GPU and streams misses from the pack (no
  CPU pool), `host` keeps the page-locked RAM copy, `disk` uses a file mapping the CPU pool reads. Refused beside
  the explicit placement flags (`--mmap-experts`, `--resident-experts`, `--resident-cpu-experts`,
  `--resident-budget-gib`, `--no-pool`).
- **`--qsa-tail-mode off|mean|var|gaussian` (experimental, default `off`).** One virtual tail token joins the
  softmax for the QSA cells the selection skips: a running mean (`mean`, `O(d)`), a diagonal-variance correction
  (`var`, `O(d)`) or the full Gaussian cut correction of the tail-token formulation (`gaussian`, `O(d^2)`).
  Supported with `--kv int8|nvfp4|fp16`; refused with `--spec` above 0, `--prompt-cache` above 0, `--kv-disk`,
  `--kv-xpool`, `k8v4`/`k8v5` and multi-GPU modes. `off` allocates nothing and leaves the baseline path bitwise
  unchanged; the no-skip case (`n_kv <= width`) is also a bitwise no-op.
- **Upstream and community fixes**: value-taking engine flags reject JSON booleans in config files; a failed
  expert-pool setup releases the batch gate; lone UTF-16 surrogates in prompt text are replaced one-for-one with
  U+FFFD on the text and ids paths, in `/apply-template` and in the raw completion echo; a disk restore being
  staged is protected from RAM shedding started beside it; idle RAM parking keeps the queued snapshot route in
  image mode; failed peer residency and address uploads retry; the Inkling 2 doorbell thread stays on the peer
  device; a Mistral 5 window's output projection starts at the gate norm's wait; failed PLE copy-ahead is
  propagated and the file-tier warning is skipped in tensor mode.

### Opt-in measurements on the reference system

`--kv-xpool` off vs on, same binary, 5 alternating pairs, 64K prompt + 4,096-token decode:

| Config | Pinned K/V RAM off → on | Prefill off → on (tok/s) | Decode off → on (tok/s) | Peak VRAM |
| --- | ---: | ---: | ---: | ---: |
| Qwen4 IQ3_XXS, `kv-resident` 32,768 | 2.58 → 2.26 GiB (−0.32 GiB) | 2,765.7 → 2,825.8 (**+2.2 %**) | 67.8 → 68.7 (**+1.3 %**) | 5,536 MiB both |
| Qwen4 NVFP4 pack, `kv-resident` 32,768 | 2.58 → 2.26 GiB (−0.32 GiB) | 2,304.4 → 2,327.3 (**+1.0 %**) | 65.6 → 68.7 (**+4.5 %**) | 5,582 MiB both |
| Qwen4 IQ3_XXS, `kv-resident` 65,536 | 2.58 → 1.93 GiB (−0.65 GiB) | 1,634.1 → 1,684.0 (**+3.0 %**) | 67.5 → 68.6 (**+1.6 %**) | 5,536 MiB both |

`--kv-disk` with `kv: nvfp4`, 3 alternating pairs per arm, 262K context, 64K prompt + 4,096-token decode (medians):

| Pack / arm | Prefill (tok/s) | Decode (tok/s) | Working set (MiB) | Written to pack |
| --- | ---: | ---: | ---: | ---: |
| Qwen4 IQ3_XXS, `nvfp4` streamed in RAM | 2,598.4 | 66.7 | 14,544.1 | 0 B |
| Qwen4 IQ3_XXS, `nvfp4` `--kv-disk` | 2,504.7 (**−3.6 %**) | 69.4 (**+4.0 %**) | 13,193.5 (**−1,350.6**) | 0 B to pack |
| Qwen4 NVFP4 pack, `nvfp4` streamed in RAM | 2,199.1 | 72.1 | 14,646.2 | 0 B |
| Qwen4 NVFP4 pack, `nvfp4` `--kv-disk` | 2,162.4 (**−1.7 %**) | 76.3 (**+5.8 %**) | 13,227.7 (**−1,418.5**) | 0 B to pack |

The `nvfp4` disk tier needs 28.3 MiB of KV RAM (11.26 MiB ring + 16.09 MiB staging) against `int8`'s 118.2 MiB
(20.63 MiB ring + 16.60 MiB staging + 81.00 MiB pageable scale tables); at 1M context the `int8` tables would
grow to ~335 MiB while `nvfp4` stays flat. The 4-format disk page is 2.31 GiB logical for 10 layers at 65,536
blocks in both formats. Contexts of 524,288, 786,432 and 1,048,576 tokens load for both packs at `kv-resident`
20,480 and 32,768 (load-time VRAM peak 5,477–5,583 MiB); the 1M leg still decodes at ~70 tok/s with 1.7–2.0 GiB
of free system RAM. A 34,914-token prompt recalls its early and tail codewords in both orders under the disk tier,
and a follow-up turn reuses 34,913 of 34,962 prompt tokens from the prefix cache. Quality: 9/9 on both packs with
`kv: nvfp4` and `--kv-disk`.

`--qsa-tail-mode` (Qwen4 IQ3_XXS, `kv: int8`, 64K prompt + 4,096-token decode, 2 alternating pairs):

| Arm | Prefill (tok/s) | Decode (tok/s) | 6-domain PPL mean |
| --- | ---: | ---: | ---: |
| `off`, selection budget 2,048 | 2,732.8 | 65.45 | 3.0751 |
| `off`, selection budget 512 | 2,899.2 (**+6.1 %**) | 64.25 (−1.8 %) | 3.0752 |
| `gaussian`, selection budget 512 | 2,321.8 (**−19.9 %** vs `off` 512) | 63.85 (−0.6 %) | 3.0758 |

`mean` and `var` match `off` to within 1e-4 PPL on every domain; `gaussian` moves PPL by at most 0.07 % in either
direction. The tail correction is verified to 5e-7 against a double-precision oracle for `mean`, `var` and
`gaussian` across `fp16`, `int8` and `nvfp4` KV, and `compute-sanitizer --tool memcheck` reports 0 errors. On this
class of model the selection budget keeps recall intact at 512 cells (3/3 codeword hits on a 36K-token prompt) and
the tail token has little quality left to recover, so `--qsa-tail-mode` stays experimental and off by default.

## v5.4 reference benchmark (single-machine results)

Measured on the reference system above, Qwen4-35B-A3B, `kv: int8`, `spec: 8`, `vram-reserve-mib: 256`, 5 alternating
ABAB pairs against v5.3 (`--decode-timing`), 64K prompt + 4,096-token decode, 0 B written to the pack:

| Comparison | 64K prefill (tok/s) | 4,096-token decode (tok/s) | Peak VRAM |
| --- | ---: | ---: | ---: |
| IQ3_XXS vs v5.3 | 2,735.3 vs 2,737.9 (**−0.09 %**) | 65.6 vs 67.3 (**−2.53 %**) | 5,534 vs 5,534 MiB |
| Stock `0.7` NVFP4 vs v5.3 | 2,278.5 vs 2,296.2 (**−0.77 %**) | 64.6 vs 63.6 (**+1.57 %**) | 5,582 vs 5,582 MiB |
| IQ3_XXS, reserve 1,024 MiB (3 pairs) | 1,281.4 vs 1,296.3 (**−1.15 %**) | 59.8 vs 59.5 (**+0.50 %**) | 4,768 vs 4,768 MiB |

All deltas are within run variance on this setup, and the reserve-1,024 prompt path keeps its large chunk (no
cliff).

Quality gates on the same v5.4 binary: 9-check quality suite 18/18 (IQ3 9/9, stock `0.7` NVFP4 9/9), 42-task suite
42/42 greedy, 85-task hard suite 81/85 greedy, fresh 6-domain 64K PPL mean 3.0727, zero-write load I/O 0.000 GiB on
both packs, and Qwen4 262K/524K, stock `0.7` NVFP4 262K and Inkling 2 196K smokes pass (math + tool calls, 0 MiB
VRAM after graceful shutdown). CPU CTest `-L cpu`: 234 tests (230 passed, 4 skipped); touched Python suites 115
passed, 2 skipped. Build purity: `basalt.exe` **199/199 `sm_86`** cubins, vision 2/2, device 1/1, bench host-only;
0 builder/local path strings; `build-sm86-peer` (`sm_86` + `sm_80`) compiles cleanly.

## v5.3 update

Basaltere v5.3 rebases the Ampere fork onto **Basalt-Ada `v0.11.0-ada.4`** (`main` `771dd3bb1`) and runs the new
Ada.4 kernel stack on Ampere where the hardware allows it:

- **NVFP4 MoE prefill on INT8 tensor cores below `sm_90`.** Each expert's NVFP4 matrix is dequantized once per call
  into symmetric INT8 rows with one FP32 scale per row, activations are symmetric INT8 rows, and the grouped GEMM
  accumulates pure INT32 over K (per-row scales apply at exit). This replaces the FP16-MMA prefill fallback on
  `sm_86`/`sm_80`; the flat FP8 batch (native E4M3 MMA) is sm_89-only and is compiled out below that.
- **Integer QK prompt attention over `--kv int8`.** On compute capability 8.x the prompt union kernel sums INT8
  query-key products as integers, with the softmax probabilities kept in FP32.
- **`dense_sk` MMA past T=8** for 2048-row projections, deeper **NVFP4 gate/up tile** pipelines, and `cp.async`
  staging in the wide NVFP4 decode kernels.
- **L2 read-ahead below `sm_90`** (ported): with every expert card-resident, a decode window reads the next half's
  weights into L2 while the dependent half runs. Output is bitwise identical. The mode only engages when all experts
  are resident on the card, so it is inactive on the streaming reference configuration below.
- **Link-aware expert streaming**: the stream-every-expert threshold and the adaptive swap count scale with the
  measured host-to-device link bandwidth (with a separate step for links under 10 GB/s).
- **Core fixes**: cross-card staged copies reject invalid device ordinals before allocating and report CUDA error
  text, and a lone slot-0 trim retains the startup elastic floor.

## v5.3 reference benchmark (single-machine results)

Measured on the reference system above, Qwen4-35B-A3B, `kv: int8`, `spec: 8`, `vram-reserve-mib: 256`, 5 alternating
ABAB pairs against v5.2 (`--decode-timing`), 64K prompt + 4,096-token decode, 0 B written to the pack:

| Comparison | 64K prefill (tok/s) | 4,096-token decode (tok/s) | Peak VRAM |
| --- | ---: | ---: | ---: |
| IQ3_XXS vs v5.2 | 2,693.8 vs 2,649.2 (**+1.68 %**) | 67.1 vs 65.5 (**+2.44 %**) | 5,534 vs 5,534 MiB |
| Stock `0.7` NVFP4 vs v5.2 | 2,184.9 vs 2,176.1 (**+0.40 %**) | 60.2 vs 59.1 (**+1.86 %**) | 5,582 vs 5,550 MiB |
| IQ3_XXS, reserve 1,024 MiB (3 pairs) | 1,221.5 vs 1,212.6 (**+0.73 %**) | 56.6 vs 56.5 (**+0.18 %**) | 4,768 vs 4,768 MiB |

The INT8 prefill is faster in math than the FP16 fallback, but the prompt path on this configuration is bound by
expert reads over the host link and SSD, so the end-to-end prefill gain is small; the reserve-1,024 prompt path
keeps its large chunk (no cliff).

Quality gates on the same v5.3 binary: quality checks 18/18 (IQ3 9/9, stock 0.7 NVFP4 9/9), the prompt task suite
42/42 greedy, the hard task suite 81/85 greedy, fresh 6-domain 64K PPL mean 3.0727, 0.000 GiB written on IQ3 and
stock 0.7 NVFP4,
and qwen4 262K/524K, stock 0.7 NVFP4 262K and Inkling 2 196K smokes pass (math + tool calls, 0 MiB VRAM after
graceful shutdown).

## v5.2 update

Basaltere v5.2 is an incremental engine update on the same `0.11.0-ada.3` base: looped-window expert rings and batch
states count steps, shared blocks in window GEMM and QSA prompt union start on a 32-byte boundary, the 7/8-row
hyper-connection read stays in registers, non-regular LoRA adapter files are refused portably, verifier
score/logit buffers are shared and cell scores are block-sized, the stall watchdog can exit while a protocol writer
holds stdout, startup skips retries for incompatible native projection matrices, timed-out cache clears drain before
a retry, and batch identity reports the correct RAM expert count.

## v5.2 reference benchmark (single-machine results)

Measured on the reference system above, Qwen4-35B-A3B, `kv: int8`, `spec: 8`, `vram-reserve-mib: 256`, 5 alternating
ABAB pairs against v5.1 (`--decode-timing`), 64K prompt + 4,096-token decode, 0 B written to the pack:

| Comparison | 64K prefill (tok/s) | 4,096-token decode (tok/s) | Peak VRAM |
| --- | ---: | ---: | ---: |
| IQ3_XXS vs v5.1 | 2,703.4 vs 2,686.2 (**+0.64 %**) | 67.1 vs 67.6 (**−0.74 %**) | 5,534 vs 5,536 MiB |
| Stock `0.7` NVFP4 vs v5.1 | 2,252.5 vs 2,257.5 (**−0.22 %**) | 61.1 vs 60.2 (**+1.50 %**) | 5,550 vs 5,550 MiB |
| IQ3_XXS, reserve 1,024 MiB (3 pairs) | 1,274.9 vs 1,268.0 (**+0.54 %**) | 59.5 vs 58.2 (**+2.23 %**) | 4,768 vs 4,768 MiB |

All deltas are within run variance on this setup; the reserve-1,024 prompt path keeps its large chunk (no cliff).

Quality gates on the same v5.2 binary: quality checks 18/18 (IQ3 9/9, stock 0.7 NVFP4 9/9), the prompt task suite
42/42 greedy, the hard task suite 79/85 greedy, fresh 6-domain 64K PPL mean 3.0727, 0.000 GiB written on IQ3 and
stock 0.7 NVFP4, and qwen4 262K/524K, stock 0.7 NVFP4 262K and Inkling 2 196K smokes pass (math + tool calls, 0 MiB VRAM
after graceful shutdown).

## v5.1 base update

Basaltere v5.1 rebases the Ampere fork onto **Basalt-Ada `v0.11.0-ada.3`** (`main` `9cee10da1`), keeping the full
v5.0 Ampere enablement and inheriting the late-December Ada.3 work: Windows working-set trimming with the
trim-before-stop grace window, `--kv-disk` IOCP/read-deadline fixes, multi-slot `--kv-resident`, 256-row NVFP4 down
tiles below `sm_90`, E2M1 byte-permute conversion, INT8 prompt products for Muse Glimmer on compute capability 8.x,
GDN split recurrence at 32 rows across widths, `--lora`, `--chat-template-file`, `--prompt-tight-staging`,
`--route-tail-skip`, `--prompt-replay`, Mistral 5 Nano Q8_0 vision and `--legacy-pack` conversion fixes.

## Ampere v5.1 work

- **Quality-preserving prompt accumulation below `sm_90`.** Wide FP16 prompt products keep FP32 accumulation on
  Ampere (the upstream FP16 partial-sum change was reverted after it flipped a tool-calling quality check from a
  call to a refusal on IQ3).
- **Hybrid-CPU P-core worker pinning.** `--pool-affinity p-cores` restricts CPU expert workers to a hybrid CPU's
  performance cores; low-power efficiency cores are classified separately; `auto` (default) stays unpinned. The
  existing hybrid pool measurement/early-exit schedule and yield/spin parking are retained.
- **Profile-aware GPU planning.** The automatic Qwen4 expert cache is sized from the ranked profile's padded expert
  blobs, CPU spill stays visible when peers hold duplicate experts, and an explicit cache count is never raised by
  the planner.
- **Low-VRAM controls and warnings.** `--min-free-vram-wait` sets how long a load waits for `--min-free-vram-mib` to
  be met; explicit `--vram-reserve-mib` values are honored down to zero MiB on Qwen4 models (the unset default is
  unchanged) with a warning below 256 MiB on paged/WDDM drivers; the load-time free-VRAM headroom check retains its
  below-floor warning. Default `auto` pool affinity and the default reserve behavior are unchanged.
- **Verifier, layer-split and tensor-mode guards.** Narrow verifier plans keep to their staging buffer capacity;
  layer splits hand over the pending write between stages; Mistral 5 tensor mode refuses unsupported `< sm_120`
  builds and non-MXFP4 packs before allocation.
- **NVFP4 pack comparison.** On `sm_86` the stock `0.7` NVFP4 layout carries pre-quantized int8 dense/head copies
  while a repacked variant stores those tensors as GGUF block quants; their NVFP4 expert sections are byte-identical.
  The stock layout loads with 0 B written and is faster on the same engine; IQ3 remains the fastest pack.

## v5.1 reference benchmark (single-machine results)

Measured on the reference system above, Qwen4-35B-A3B IQ3_XXS, `kv: int8`, `kv-resident: 32768`, `spec: 8`,
`vram-reserve-mib: 256`, one server at a time on port 8080, >= 12 GiB free RAM and 0 MiB used VRAM before each run.
Values are medians of **5 alternating paired runs** (`--decode-timing`); all runs loaded in the fused INT8 prompt
path at chunk 4096 with 0 B written to the pack.

| Metric | v5.1 (reference system) |
| --- | ---: |
| Load | 19.1 s |
| 64K prompt prefill | 2,689 tok/s |
| Long-answer decode (4,096 tokens) | 67.5 tok/s |
| Peak VRAM | 5,536 MiB |
| Expert cache / prompt chunk | 4,096-token chunk, fused INT8 |
| Written to model pack | 0 B |

5-pair alternating ABAB against v5.0: IQ3 64K prefill 2,689.4 vs 2,688.0 tok/s (**+0.05 %**), long-answer decode
67.5 vs 67.7 tok/s (**−0.30 %**), identical 5,536 MiB peak VRAM, 0 B written; repacked NVFP4 prefill **−0.21 %**,
decode **+0.87 %**; stock `0.7` NVFP4 prefill **−0.16 %**, decode **+2.44 %** (peak 5,550 vs 5,546 MiB). All deltas
are within run variance on this setup. At `vram-reserve-mib: 1024` (3-pair ABAB vs v5.0) the prompt kept a
1,024-token fused chunk: 1,263 vs 1,264 tok/s prefill (**−0.09 %**), 59.3 vs 57.6 tok/s decode (**+2.95 %**),
4,768 MiB peak VRAM, 0 B written — no cliff collapse.

### NVFP4 packs vs IQ3 (single-machine, 5 rotated rounds per pack, same engine/settings)

| Pack layout | 64K prefill (tok/s) | 4,096-token decode (tok/s) | Load | Peak VRAM | Written |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4 IQ3_XXS | **2,677** | **65.7** | 17.1 s | 5,536 MiB | 0 B |
| NVFP4 stock `0.7` | 2,249 (**+6.3 %** vs repack) | 59.4 (**+7.0 %** vs repack) | 19.1 s | 5,546 MiB | 0 B |
| Repacked NVFP4 | 2,113 | 57.8 | 17.1 s | 5,540 MiB | 0 B |

On the stock `0.7` NVFP4 pack the v5.0 build measured 64K prefill **+6.3 %** over the earlier 0.10-line build; v5.1
is ABAB parity-neutral with v5.0 (see above). The stock `0.7` layout's advantage over the repacked variant comes from
pre-quantized int8 dense/head copies and a smaller RAM/VRAM footprint (fewer SSD experts, more GPU cache slots); the
NVFP4 tile slowdown seen with spilled experts in other engines does not apply here because below `sm_90` NVFP4 experts
use the grouped kernels by default.

### v5.1 quality and gates (reference system)

| Gate | Result |
| --- | --- |
| Build purity | `basalt.exe` **195/195 `sm_86`** cubins, vision 2/2, device 1/1, bench host-only |
| 9-check quality suite | **27/27**: IQ3 9/9, stock `0.7` NVFP4 9/9, repacked NVFP4 9/9 |
| 42-task suite (greedy, grammar) | **42/42** |
| 85 hard tasks (greedy) | **80/85** |
| 6-domain PPL (fresh) | mean **3.0727** |
| Zero-write load I/O | **0.000 GiB** on IQ3 and both NVFP4 layouts |
| Smokes | qwen4 262K/524K, Inkling 2 196K, both NVFP4 layouts: `2+2=4`, tool calls pass on qwen4 262K/524K + Inkling 2, 0 MiB VRAM after shutdown |

## v5.0 base update

Basaltere v5.0 rebases the Ampere fork onto **Basalt-Ada `v0.11.0-ada.1`** (`main` `d432326f4`), the Ada fork's rebase
onto upstream Basalt `0.11.0`. It inherits the `0.11.0` engine and Ada line: disk-backed INT8 KV streaming
(`--kv-disk DIR`), two-card tensor mode (`--gpu-mode tensor` for Qwen4-35B-A3B and Mistral 5 Nano), wider `--spec`
verify windows, Mistral 5 Nano improvements, Muse Glimmer MXFP8 support, the web console editor and the `0.11` model
registry. The Ampere (`sm_86`) enablement and low-VRAM/low-RAM work below is re-applied and verified on that base.

## Ampere v5.0 work

- **Adaptive fused INT8 prefill and low-VRAM cliff fix.** The fused INT8 prompt path and the MMQ path are planned
  against the live expert cache; `--fused-prefill auto|on|off` (default `auto`) keeps the fused kernels when they do
  not shrink the affordable prompt chunk, and picks the larger MMQ chunk otherwise. A prompt reserve floor
  (`vram-reserve-mib`, or a minimum floor when unset) keeps the prompt's own buffers from starving decode slots. At a
  1,024 MiB VRAM reserve the 64K prompt keeps a 1024-token fused chunk and ~1,490 tok/s prefill; earlier builds
  collapsed to a 512-token MMQ chunk and ~1,048 tok/s at that reserve.
- **Elastic-KV prompt-chunk recovery and robust prompt loans.** When elastic KV growth trims the expert cache, the next
  prompt read reclaims spare KV cells, regrows the cache tail and restores the full prompt chunk without touching
  active request or reused-prefix cells. The elastic index + RoPE arena stays streamed under `--kv-resident` so the
  VRAM floor holds, and a prompt read clamps its loan chunk to the cache slots available at read time so long prompts
  never request buffers the live cache cannot lend (fixes 96K-token prompts after a transient KV grow).
- **Ampere kernel coverage and `< sm_90` gating.** Software E4M3 conversion paths replace absent FP8 tensor cores on
  `sm_86`; E4M3x2-to-bf16 conversion falls back in software below `sm_89`; stale INT8 masks are cleared below
  `sm_90`; MXFP8 tile kernels keep a safe compile-out path on `sm_86`; `doctor` reports the build's architecture
  clearly; Muse Glimmer `Q2_0` pack support is enabled; and the Qwen4 solo decode `--profile` prints the GPU stage
  breakdown for single-request decode and DFlash 2.
- **Correctness fixes.** Mistral 5 finds its shipped `72 x 512` expert profile again (the next-token layer is counted
  apart from the pack's 72 blocks); its sampled top-k selection waits before clearing the candidate count (fixes a rare
  race / wrong picks on long prompts); and the Qwen4 batched GDN split recurrence clamps to its segment width so
  batch decode windows of 17–32 rows run instead of exiting.
- **Optional peer build.** `-DPEER_AMPERE=ON` compiles the `sm_86` engine plus the designed `sm_80` peer kernels for
  multi-GPU peer mode; `-DCMAKE_CUDA_ARCHITECTURES=86` alone remains a pure `sm_86` build. Peer kernels are parity-
  and memcheck-verified on one card; dual-GPU speed is untested on physical multi-GPU hardware.

## v5.0 reference benchmark (single-machine results)

Measured on the reference system above with Qwen4-35B-A3B (`IQ3_XXS`), `kv: int8`, `kv-resident: 32768`, `spec: 8`,
`vram-reserve-mib: 256`, one server at a time on port 8080, ≥ 12 GiB free RAM and 0 MiB used VRAM before each run.
Values are medians of **5 alternating paired runs** (`--decode-timing`); all runs loaded in the fused INT8 prompt path
at chunk 4096 with 0 B written to the pack.

| Metric | v5.0 (reference system) |
| --- | ---: |
| Load | 19.1 s |
| 36K prompt prefill | 2,660 tok/s |
| 64K prompt prefill | 2,841 tok/s |
| 36K reused-prefix short decode | 69 tok/s |
| Long-answer decode (4,096 tokens) | 67 tok/s |
| Peak VRAM | 5,535 MiB |
| Expert cache / prompt chunk | 1,474 slots / 4,096 tokens |
| Written to model pack | 0 B |

A 5-pair alternating ABAB run against the previous local build on the same config measured 64K prefill 2,841 vs
2,888 tok/s (−1.6 %) and long-answer decode 67.1 vs 68.0 tok/s (−1.3 %) with identical 5,535 MiB peak VRAM and 0 B
written — within run variance on this setup.

### Low-VRAM reserve (cliff) behaviour

Same config with `vram-reserve-mib: 1024` (3 alternating paired runs, medians):

| Variant (`vram-reserve-mib: 1024`) | v5.0 |
| --- | ---: |
| 64K prompt prefill | 1,491 tok/s |
| Long-answer decode (4,096 tokens) | 59.3 tok/s |
| Peak VRAM | 4,767 MiB |
| Prompt path / chunk | fused INT8 / 1,024 tokens |
| Written to model pack | 0 B |

The adaptive dual-planning keeps the fused path active at a near-full chunk at this reserve; an earlier build without
it collapsed to ~1,048 tok/s at a 512-token chunk under the same reserve.

## Quality, tasks and gates (v5.0)

| Gate | Result |
| --- | --- |
| 42-task suite (Qwen4 262K, greedy, `grammar: true`) | **42 / 42** |
| 85-task hard suite (Qwen4 262K, greedy) | **79 / 85** |
| 6-domain 64K PPL (Qwen4 IQ3, `kv: int8`) | **mean 3.0783**: code C++ 3.409, code Python 2.522, SASS 1.494, prose 6.761, math 1.099, long-context 3.185 |
| 9-check quality suite (math, code, recall, tool/grammar) | **9 / 9** on Qwen4 IQ3 (`kv: int8`) and **9 / 9** on Qwen4 NVFP4 (`kv: int8`) — 18 / 18 total |
| Zero-write I/O gate (engine ready-write) | **0.000 GiB** on both Qwen4 IQ3 262K and Qwen4 NVFP4 262K (`22,194 B` / `22,115 B` own log writes) |
| Smokes (`2+2 → 4`, tool call, `0 MiB` VRAM after exit) | Qwen4 262K ✓, Qwen4 524K (`nvfp4`) ✓, Inkling 2 Mini 262K (`nvfp4`) ✓ |
| CPU CTest (`-L cpu`) | **222 tests: 220 passed, 2 skipped** (GPU-only tests skipped) |
| Kernel parity & compute-sanitizer memcheck | GPU parity suites pass on the changed kernel paths; `compute-sanitizer --tool memcheck` 0 errors on the updated sampled top-k path, the E4M3x2-to-bf16 fallback and the MXFP8 tile parity |
| Model packs | Sizes and mtimes unchanged across every gate; 0 B written to any pack |

## One build, one architecture

`-DCMAKE_CUDA_ARCHITECTURES=86` sets the primary architecture to `sm_86`; every CUDA binary in the release is 100 %
`sm_86` (`basalt.exe` 195/195 cubins, `basalt-vision.exe` 2/2, `basalt-device.exe` 1/1; `basalt-bench.exe` is
host-only). Every architecture gate reads the compile-time architecture: paths that need `sm_90+` (TMA, thread-block
clusters, mbarrier rings, programmatic dependent launch) or `sm_89` (FP8 tensor cores) compile out below their
architecture, with a named refusal rather than a silently empty result. INT8 tensor cores
(`mma.sync.aligned.m16n8k32.s8`) and `dp4a` cover the rest.

- **Optional peer build:** `-DPEER_AMPERE=ON` keeps the `sm_86` engine and adds the designed `sm_80` peer kernels
  (adds the designed `sm_80` peer cubins in `basalt.exe`). Both builds write `bin/`; rebuild `build-sm86` before
  benchmarking or releasing.
- **Models:** the `0.11` registry's built-in models (Qwen4-35B-A3B, Qwen3.8-Flash-Next / Qwen3.6 / Qwen3.5 families,
  Mistral 5 Nano, Muse Glimmer 1.5, Inkling 2 Mini, Gemma 4, Hy4-flash, ERNIE-5.5-Flash, GLM-5.3-Flash) compile and
  run their below-`sm_90` paths on `sm_86`. `DeepSeek-V4.1-Flash` needs `sm_90+` thread-block clusters and is left out
  of a below-`sm_90` build automatically.

## A stock `0.7` pack runs as it is, and nothing is written

A `0.7` pack can store its hyper-connection matrices as `hc_fp8` only (E4M3 codes + one BF16 scale per row). On an
Ampere build without FP8 tensor cores the engine decodes each such matrix into its 8-bit copy in RAM while the pack is
read (per-32 int8 codes + f16 scale), keeps the BF16 injection matrices in the dense arena and quantizes their copies
from the pack's own rows. No repack, no cache directory, no byte written beside the pack: the engine child's
`WriteTransferCount` at ready is its own log (≈ 22 KiB), and the pack's size and mtime stay unchanged across runs.

## Context ceilings and verified contexts (reference system)

| Setup | Verified / ceiling |
| --- | --- |
| Qwen4-35B-A3B, `kv: int8`, 262K context | ✓ loads, serves, 0 B written |
| Qwen4-35B-A3B, `kv: nvfp4`, 524K context | ✓ loads, serves, 0 B written |
| Inkling 2 Mini, `kv: nvfp4`, 196,608-token context | ✓ loads, serves tools, 0 B written |
| Qwen4-35B-A3B, `kv: k8v4`, larger contexts | earlier reference measurements on the same 6 GB card reached ~700K tokens with a smaller `prefill`; a 1M-token context does not fit on a 6 GB card |
| Contexts above the elastic-KV ceiling | refused with a clear error rather than truncated |

Context ceilings depend on `kv`, `kv-resident`, `vram-reserve-mib`, the expert cache and system RAM; measure on the
target card or use the configuration helper (`tools/qwen4_optimize.py --plan-only`) before committing to a context.

## Linux x64 verification

Linux x64 has no prebuilt archive; build the same tree with GCC 13+, CMake 3.24+, Ninja and CUDA 13.x as shown in the
README. Packs on an NTFS volume must be read through the kernel **`ntfs3`** driver (never FUSE `ntfs-3g`): `ntfs3`
supports aligned `O_DIRECT` reads so `ple-io: direct` stays unbuffered and nothing is written beside the pack. CPU tests
run with `ctest -L cpu`; kernel parity tests need a GPU and a fixture Python (`-DIQ_FIXTURE_PYTHON` at configure time).
On a 6 GB Linux card use a lower `vram-reserve-mib` (for example `128`) than the Windows default. The `0.11.0` line is
ready for this verification matrix but was not live-tested on Linux in this release; the last live Linux pass was on
the `0.8.0` line.

## Limitations

- **Dual-GPU speed is untested** on physical multi-GPU hardware (peer kernels are parity- and memcheck-verified on one
  card; the `sm_86` + `sm_80` peer build compiles cleanly).
- **Ada (`sm_89`) paths are compile-only** on this hardware; the release archive is `sm_86` only.
- **Linux live verification** on the `0.11.0` line is pending (see above).
- **`DeepSeek-V4.1-Flash`** is left out of a below-`sm_90` build by design.
- **NVFP4** is the memory-friendlier pack (about half the KV memory of `int8` at `nvfp4`) and is slower than IQ3 for
  prefill on this class of card; use IQ3 when it fits and NVFP4/k8v4 for the largest contexts.
- **Throughput and optimal flags** depend on the exact GPU, VRAM, CPU, RAM, NVMe and workload; the numbers above are
  single-machine reference results, not guarantees.
