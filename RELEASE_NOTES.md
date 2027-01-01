# Basaltere — Release Notes (Windows x64, `sm_86`, Basalt-Ada 0.12.0 line)

A fork of [Basalt](https://github.com/jesdga95/basalt) `0.12.0` through
[Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) (`v0.12.0-ada.3`, main `f0a841c90`), ported to
**NVIDIA Ampere (`sm_86`, optional `sm_80` peer build)** and optimized for low-VRAM and constrained-RAM setups.

## v6.1

### Base rebase (Basalt-Ada `v0.12.0-ada.3`)

* **Discrete-GPU prefill slicing generalised** — `hc_l2_slice` returns the largest slice on a GPU whose L2 the layer does not report, and keeps a BF16 chunk whole when even a 256-token slice exceeds L2, so prefill keeps its chunk on cards that publish no L2 size.
* **`--no-ui` server switch** — disables the web console and its `/api/*` and `/status` routes, serving only the client APIs (`/v1/*`, Anthropic, Kobold, `/metrics`, `/health`); refused beside `web-port`, `web-host` or `open`.
* **Prompt progress on `/v1/responses`** — `return_progress: true` now reports `prompt_progress` on `response.in_progress` events as well as on Chat Completions chunks.
* **Carried from `v0.12.0-ada.3`** — the register-held GDN commit, EXL3 byte permutes, the Mistral 5 GDP scans, the STQ prompt tile slots and the two-stage `Q6_K` head scores.

### Kernels & CPU

* **Signed NVFP4 single-token CPU rows** — the VNNI-INT8 single-token row kernel consumes each decoded NVFP4 row as it goes instead of staging both decoded blocks on the stack, which native MSVC did; results are bitwise unchanged.
* **Cheaper NVFP4 cache-row decode** — the cache rows decode with E2M1 byte permutes and an in-lane Hadamard, bitwise identical to the previous decoder, with a parity test beside it.
* **DMTP activation storage** — the DMTP path needs less activation storage and no longer keeps a duplicate BF16 copy of the drafter weights.

### Core & Server

* **Partial host-VMM pinning** — when a resident RAM complement is larger than the adapter's host mapping budget, the complement registers up to the driver's page-lock budget slice by slice and only the remainder stays pageable, instead of the whole complement falling back to pageable memory.
* **Low-VRAM and serving behaviour carried on the new base** — paged-card physical free-VRAM sizing for the expert cache and KV room, the prompt-loan clamp, an explicit `--vram-reserve-mib` honoured down to zero (with a warning below `256 MiB` on a paged driver), the 64-row peer window with its EXL3 staging in dynamic shared memory, the Inkling 2 spill plan, graceful `POST /shutdown`, Windows console VT setup and the Basaltere branding.
* **Serving and expert-tier fixes carried on the new base** — lone UTF-16 surrogates survive the log stream, a misspelled parameter tag no longer corrupts the parameter before it, a slot landed by a split-pipeline drain is backed before its next window, the prompt-read loan return counts as prompt time, a copy the driver refused is never published, an expert whose copy failed is never used, and a refused fetch or gap mark fails the tier.
* **Opt-in controls remain opt-in** — `--kv-disk DIR` with `--kv nvfp4` (or `int8`/`fp16`), `--kv-xpool on|off`, `--qsa-top-k N`, `--qsa-tail-mode off|mean|var|gaussian`, `--expert-residency device|host|disk` and `--fused-prefill auto|on|off` all stay off or auto by default.

### Runtime

* Windows x64; NVIDIA Ampere `sm_86` GPU (optional `-DPEER_AMPERE=ON` build adds `sm_80`); NVIDIA driver R580+ (CUDA 13); `cublas64_13.dll` and `cublasLt64_13.dll` beside the executable or on `PATH`; static CUDA runtime and static MSVC CRT (no Visual C++ redistributable required); Python 3.12+ for the server.
* Linux x64 builds from source (`ntfs3`, never FUSE `ntfs-3g`); live verification of this line on Linux is pending.

### Reference benchmark

* Prefill and decode match v6.0 within run variance on the IQ3_XXS pack (prefill 0.6 % lower, decode 3.1 % higher) and are faster on the NVFP4 pack (prefill 2.4 % higher, decode 3.0 % higher), with the same 0 B written to disk at load and the same prompt chunk. Hardware-specific benchmark and quality tables are in [docs/ampere-sm86.md](https://github.com/ArminWylin/Basaltere/blob/v6.1/docs/ampere-sm86.md). Optimal flags and throughput depend on GPU, VRAM, CPU, system RAM, and workload.

## Verified binaries (v6.1)

* `cuobjdump --list-elf`: `basalt.exe` **213/213 `sm_86`** (0 other), `basalt-vision.exe` 2/2 `sm_86`, `basalt-device.exe` 1/1 `sm_86`; `basalt-bench.exe` host-only.
* `strings -a` across all four executables: 0 builder/local path strings; no data written to model packs.
* Static CUDA runtime and static MSVC CRT (PE imports only `ADVAPI32.dll`, `KERNEL32.dll`, `USER32.dll`, `dwmapi.dll` and `dxgi.dll` for the engine).
* SHA-256:
  * `basalt.exe` (181,239,808 bytes) `67f365d0ac5ef82b99cbb7fe581a83365e6c3453d2040187632fa7df62b31a4a`
  * `basalt-vision.exe` (1,208,832 bytes) `3fe6ee7b55617879321c655a0b1eeb52d06bc68feb04c1f982f17d4a79fc4c2b`
  * `basalt-device.exe` (462,336 bytes) `6793f103b8e85a83eed4c59cca2267d6ce3d5a90f3c8f750ebc61a131d859e76`
  * `basalt-bench.exe` (949,248 bytes) `2a5c6b217b2bec89fb076203700c52758d556e2ce527a88c33935abfd61a2aad`

## Archive SHA-256 (v6.1)

* `basaltere-v6.1-win64-sm86.zip`: `5126880399de53b8bc739d8c4b0b43fee53c68ffcc6b2837ec8c8477f184f31d` (76,614,536 bytes)


## v6.0

### Kernels & Qwen4

* **Two-stage Q6_K scoring head at 2,048-wide rows** — the verify head's exact rescoring covers 2,048-value rows, so Qwen4-35B-A3B's Q6_K head takes the two-stage path, and DFlash 2 scores its drafts through the same head. The head's 2-bit copy is taken only from VRAM the start leaves over.
* **Fused INT8 v2 prompt kernels for the i-quant down rows** — IQ2, IQ3 and IQ4_XS down projections run a whole super-block at a time in the fused v2 kernels, so packs whose layers those kernels cover keep the fused prompt plan.
* **Resident NVFP4 chunked prefill** — the resident NVFP4 experts plan their blocks in chunks with INT8 activations and an FP16 group-middle product; the FP16-accumulate wide product runs on `sm_89` and later, leaving sub-`sm_89` builds to cuBLAS.
* **Below-`sm_90` conversions and fallbacks** — software E4M3 conversion for MXFP8 experts and FP4 dense products, an in-RAM 8-bit copy of hyper-connection rows stored as E4M3, and no L2 hyper-connection slicing when the weights or the minimum slice already exceed L2.
* **Ampere builds** — the build selects the `sm_86` targets (or `sm_80` for the opt-in peer build) directly, trims absolute builder paths from the binaries and skips empty kernel stacks; `deepseek41` is left out of a below-`sm_90` build with a build-time note.

### Core & Server

* **Partial host-VMM pinning** — when a resident RAM complement is larger than the adapter's host mapping budget, the complement registers up to the driver's page-lock budget slice by slice and only the remainder stays pageable, instead of the whole complement falling back to pageable memory.
* **Paged-card free-VRAM sizing and prompt loans** — the automatic expert-cache and KV room queries read the paged card's physical free VRAM, a per-request VRAM commit sweep is restored, a prompt read clamps its loan chunk to the slots the live cache can lend, and an explicit `--vram-reserve-mib` is honoured down to `0 MiB` (with a warning below `256 MiB` on a paged driver).
* **Inkling 2 spill planning** — the spill plan is sized against the paged card's physical free VRAM.
* **64-row peer window** — the peer expert window and its glue cap are raised, with the EXL3 staging moved into dynamic shared memory so the wider window still fits.
* **Graceful `POST /shutdown`** (loopback or API key only) alongside the normal stop path, Windows console VT sequences, Basaltere branding for the web UI and OpenAPI document, doctor wording for Ampere builds and a tensor-parallel guard for Mistral 5.
* **Serving fixes** — lone UTF-16 surrogates survive the log stream, a misspelled parameter tag no longer corrupts the parameter before it, a slot landed by a split-pipeline drain is backed before its next window, a parked conversation's state is sized before the destination KV grows, the prompt-read loan return is counted as prompt time, and disk-tier park refusals caused by pressure are classified as retryable.
* **Expert tier fixes** — a copy the driver refused is never published, an expert whose copy failed is never used, a failed fetch or gap mark fails the tier, and the second-card refusal path is exercised through `issue_peer()`.

### Runtime

* Windows x64; NVIDIA Ampere `sm_86` GPU (optional `-DPEER_AMPERE=ON` build adds `sm_80`); NVIDIA driver R580+ (CUDA 13); `cublas64_13.dll` and `cublasLt64_13.dll` beside the executable or on `PATH`; static CUDA runtime and static MSVC CRT (no Visual C++ redistributable required); Python 3.12+ for the server.
* Linux x64 builds from source (`ntfs3`, never FUSE `ntfs-3g`); live verification of this line on Linux is pending.

### Base and migration (Basalt-Ada `v0.12.0-ada.2`)

* **Unified `--adapter`** — LoRA adapters and control vectors run beside the base model, each under a name of its own, from PEFT folders, LoRA GGUF files and control-vector GGUF files. The legacy control-vector flags (`--control-vector`, `--control-vector-scaled`, `--control-vector-layer-range`, `--cvec-mode`, `--cvec-dir`) are removed: use `--adapter FILE[,scale=S][,layers=A-B][,mode=add|project][,decode-only=1|0]` or the config's `adapter` key.
* **Hy4.1-flash and DFly2.1 drafting** arrive with the `0.12.0` line, together with its model, serving and kernel fixes.
* **Qwen3.6-35B-A3B is no longer in the default build** — add `-DBASALT_MODELS=...;qwen35moe` to build it.
* **v5.4's opt-in KV and QSA controls are carried on the new base** — `--kv-disk nvfp4` (the NVFP4 disk format no longer runs the INT8 prefetch pipeline), `--kv-xpool`, `--qsa-top-k`, `--qsa-tail-mode`, `--expert-residency` and `--fused-prefill`, all off or auto by default.

### Reference benchmark

* Decode and prefill match v5.4 within a couple of percent on the reference system, with start-up about a quarter faster and slightly lower memory use; the new options are opt-in and off by default. Hardware-specific benchmark and quality tables are in [docs/ampere-sm86.md](https://github.com/ArminWylin/Basaltere/blob/v6.0/docs/ampere-sm86.md). Optimal flags and throughput depend on GPU, VRAM, CPU, system RAM, and workload.

## Verified binaries (v6.0)

* `cuobjdump --list-elf`: `basalt.exe` **213/213 `sm_86`** (0 other), `basalt-vision.exe` 2/2 `sm_86`, `basalt-device.exe` 1/1 `sm_86`; `basalt-bench.exe` host-only.
* `strings -a` across all four executables: 0 builder/local path strings; no data written to model packs.
* Static CUDA runtime and static MSVC CRT (PE imports only `ADVAPI32.dll`, `KERNEL32.dll`, `USER32.dll`, `dwmapi.dll` and `dxgi.dll` for the engine).
* SHA-256:
  * `basalt.exe` (184,316,416 bytes) `5faf8d1cd58a048dac505974443cf7efcde22407973de8f6a525f0cc4576f5f7`
  * `basalt-vision.exe` (1,208,832 bytes) `c79e8284ac09eb61e387523a48f2e25ed836490c82219a4d8d5a947e0d1a23a6`
  * `basalt-device.exe` (462,336 bytes) `e7cb29487038e84c049854542e781ea4972b1a5a3e715f1b7726874ad78be75a`
  * `basalt-bench.exe` (949,248 bytes) `abfa0916f61746ebc45316f07212160bac917d36b048558d2bea47920d248c56`

## Archive SHA-256 (v6.0)

* `basaltere-v6.0-win64-sm86.zip`: `83778a5b7ab4563577fd696af1b889f04976c68d66898f6c5f5a634d0df6cd8f` (75,381,637 bytes)

## v5.4

### Kernels & Qwen4

* **`--kv-disk` for rotated 4-bit KV (`nvfp4`)** — disk-backed KV streaming now accepts `nvfp4` as well as `int8`: one 4096-byte sector page per packed block with inline scales, no per-layer RAM scale tables, and about half the host-to-device bytes per block. The fused decode append also honours the disk tier's host ring so long prompts keep exact logits.
* **`--kv-xpool on|off` (experimental, off by default)** — with `--kv-resident N`, the first N cells of each QSA layer live only in VRAM and the remaining blocks only in pinned RAM, so the pinned host copy holds `pages - slots` blocks instead of the whole cache and no residency map is allocated. Refused with `--kv-disk`, `--kv` other than int8/nvfp4/fp16, `--kv-resident 0`, multi-GPU modes and conversation or prompt cache snapshots (under `--serve`, set `prompt-cache` to `0`). Default off keeps the previous streamed layout unchanged.
* **`--qsa-top-k N` (experimental, off by default)** — overrides the QSA selection budget in cells for a run (values above 2048 are refused); the selection width and every buffer follow it. A test hook for measuring quality and speed at a smaller selection budget.
* **`--expert-residency device|host|disk` (experimental, auto by default)** — explicit override of where the experts the VRAM cache does not hold live: `device` keeps expert compute on the GPU and streams misses from the pack (no CPU pool), `host` keeps the page-locked RAM copy, `disk` uses a file mapping the CPU pool reads. Refused beside the explicit placement flags.
* **`--qsa-tail-mode off|mean|var|gaussian` (experimental, off by default)** — one virtual tail token for the QSA cells the selection skips: a running mean (`mean`), a diagonal-variance correction (`var`) or a full Gaussian cut correction (`gaussian`). Supported with `--kv int8|nvfp4|fp16`; refused with `--spec` above 0, `--prompt-cache` above 0, `--kv-disk`, `--kv-xpool`, `k8v4`/`k8v5` and multi-GPU modes. Default `off` allocates nothing and leaves the baseline path bitwise unchanged.
* **Model and kernel fixes** — failed PLE expert copy-ahead is propagated instead of ignored, the file-tier warning is skipped in tensor mode, and the NVFP4 KV parity test error bound follows the rounded values.

### Core & Server

* **Config validation** — value-taking engine flags reject JSON booleans instead of stringifying them.
* **Expert pool gate** — a failed pool setup releases the batch gate instead of leaving a second driver waiting on it; EXL3 scratch grows without value-initialising every slot.
* **Disk restores** — a restore being staged is protected from RAM shedding started beside it.
* **Idle RAM parking** — image mode leaves the queued snapshot route available instead of beginning a streamed write.
* **Prompt text surrogates** — lone UTF-16 surrogates in prompt text are replaced one-for-one with U+FFFD on the text and ids paths, in `/apply-template`, and in the raw completion echo, so character spans stay aligned and responses stay valid JSON.
* **Model log echo** — a model log file is followed once and echoed from any ready engine.
* **Peer and model fixes** — failed peer residency and address uploads retry; the Inkling 2 doorbell thread stays on the peer device; a Mistral 5 window's output projection starts at the gate norm's wait.

### Runtime

* Windows x64; NVIDIA Ampere `sm_86` GPU (optional `-DPEER_AMPERE=ON` build adds `sm_80`); NVIDIA driver R580+ (CUDA 13); `cublas64_13.dll` and `cublasLt64_13.dll` beside the executable or on `PATH`; static CUDA runtime and static MSVC CRT (no Visual C++ redistributable required); Python 3.12+ for the server.
* Linux x64 builds from source (`ntfs3`, never FUSE `ntfs-3g`); the `0.11.0` line is pending live Linux verification.

### Reference benchmark

* Unchanged within run variance vs v5.3 on the reference system (prefill, decode and peak memory alike); the new `--kv-disk` `nvfp4`, `--kv-xpool`, `--qsa-top-k`, `--expert-residency` and `--qsa-tail-mode` options are opt-in and off by default. Hardware-specific benchmark and quality tables are in [docs/ampere-sm86.md](https://github.com/ArminWylin/Basaltere/blob/v5.4/docs/ampere-sm86.md). Optimal flags and throughput depend on GPU, VRAM, CPU, system RAM, and workload.

## Verified binaries (v5.4)

* `cuobjdump --list-elf`: `basalt.exe` **199/199 `sm_86`** (0 other), `basalt-vision.exe` 2/2 `sm_86`, `basalt-device.exe` 1/1 `sm_86`; `basalt-bench.exe` host-only.
* `strings -a` across all four executables: 0 builder/local path strings; no data written to model packs.
* Static CUDA runtime and static MSVC CRT (PE imports only `ADVAPI32.dll`, `KERNEL32.dll`, `dxgi.dll` for the engine).
* SHA-256:
  * `basalt.exe` (205,296,640 bytes) `b9b7ddea3476f25490a31f80222edbc1b8f884c27586bcd3fd4098956508c9fd`
  * `basalt-vision.exe` (1,185,280 bytes) `a437028f2812bb0b07891d3a6a042acf75c0d020e763b8ac3e1efd478a699cd3`
  * `basalt-device.exe` (458,240 bytes) `32187e41e1df5b6e22948f06f4b00ecd9b140ba103ab1d87d3d1a0e6eef7d42a`
  * `basalt-bench.exe` (939,520 bytes) `01fb664445cc8f23bf8dee5d3e703dbcaeb3fb1afa2f3c8edf7b11a674091937`

## Archive SHA-256 (v5.4)

- `basaltere-v5.4-win64-sm86.zip`: `7c22ea9d489f725ea0532364106f627583e6374dd143ac43821b853197d5893e` (92,249,141 bytes)

## v5.3

### Kernels & Qwen4

* **Ampere NVFP4 MoE prefill on INT8 tensor cores** — per-row symmetric INT8 `m16n8k32` grouped products with exact INT32 accumulation serve NVFP4 and Adabess expert prefill below `sm_90`, replacing the FP16-MMA fallback; the flat FP8 batch (native FP8 MMA) stays sm_89-only.
* **Integer QK prompt attention** — prompt attention over INT8 KV pools computes query-key products as integers on compute capability 8.x.
* **Wider-projection MMA** — 2048-row projections past T=8 take the MMA path.
* **Deeper NVFP4 expert tiles and decode staging** — NVFP4 gate/up tiles run more pipeline stages and the wide decode kernels stage with tensor copies on every architecture.
* **L2 read-ahead below `sm_90`** — with every expert card-resident, a decode window reads the next half's weights into L2 while the dependent half runs; output is bitwise identical.
* **Link-aware expert streaming** — the stream-every-expert threshold and the adaptive swap count follow the measured host-to-device link bandwidth, with a separate step for links under 10 GB/s.
* **Shared slots for uniform-size expert layers**, checkpoint and slot-selection fixes, and a one-time warning for unsupported JSON Schema patterns.

### Core & Server

* **Staged copy validation** — cross-card staged copies reject invalid device ordinals before allocating and report the CUDA error text of both endpoints.
* **Elastic floor on trim** — a lone slot-0 trim retains the startup elastic floor.

### Runtime

* Windows x64; NVIDIA Ampere `sm_86` GPU (optional `-DPEER_AMPERE=ON` build adds `sm_80`); NVIDIA driver R580+ (CUDA 13); `cublas64_13.dll` and `cublasLt64_13.dll` beside the executable or on `PATH`; static CUDA runtime and static MSVC CRT (no Visual C++ redistributable required); Python 3.12+ for the server.
* Linux x64 builds from source (`ntfs3`, never FUSE `ntfs-3g`); the `0.11.0` line is pending live Linux verification.

### Reference benchmark

* Small prefill gains vs v5.2 on the reference system, decode unchanged within run variance, quality gates unchanged. Hardware-specific benchmark and quality tables are in [docs/ampere-sm86.md](https://github.com/ArminWylin/Basaltere/blob/v5.3/docs/ampere-sm86.md). Optimal flags and throughput depend on GPU, VRAM, CPU, system RAM, and workload.

## Archive SHA-256 (v5.3)

- `basaltere-v5.3-win64-sm86.zip`: `473258f005c6388a169475d4fd890544132d42a12b5a409c100d566650c414cf` (91,872,032 bytes)

## Verified binaries (v5.3)

- `cuobjdump --list-elf`: `basalt.exe` **198/198 `sm_86`** (0 other), `basalt-vision.exe` 2/2 `sm_86`,
  `basalt-device.exe` 1/1 `sm_86`; `basalt-bench.exe` host-only.
- `strings -a` across all four executables: 0 builder/local path strings; no data written to model packs.
- Static CUDA runtime and static MSVC CRT (PE imports only `ADVAPI32.dll`, `KERNEL32.dll`, `dxgi.dll` for the engine).
- SHA-256:
  - `basalt.exe` (204,329,472 bytes) `b2fe5d9b63c351311072248fa1a12a50a29cc20b9f2374df18da29a87d3c448f`
  - `basalt-vision.exe` (1,185,280 bytes) `5b6aa4961c375b895b5e355db7e319c56e71d295e4b4a837557a88cd59b7c5ec`
  - `basalt-device.exe` (458,240 bytes) `2038a60c055547c18b74aed249c6f99ed28a65633f00c4be8126dc344f115c9c`
  - `basalt-bench.exe` (939,520 bytes) `94a474a6f4f48d4de728e8801afa63872da05245f745d3f481e3bd7ec84d8f44`

## v5.2

### Kernels & Qwen4

* **Looped-window state counting** — expert rings and batch states in looped Qwen4 windows count window steps rather than model layers.
* **Shared-memory alignment** — dynamic shared blocks in window GEMM and QSA prompt union start on a 32-byte `cp.async` boundary.
* **Hyper-connection register use** — the 7/8-row hyper-connection read stays in registers at the 2048-wide geometry instead of spilling to local memory.
* **LoRA file validation** — adapter files that are not regular files are refused with a clear error on every standard library.
* **Verifier and startup hardening** — score and logits buffers are shared, cell scores are sized by block, incompatible native projection matrices skip startup retries, and batch identity reports the correct RAM expert count.

### Core & Server

* **Stall watchdog** — can exit while a protocol writer still holds stdout.
* **Timed-out cache clears** — drain before the server sends a retry.

### Runtime

* Windows x64; NVIDIA Ampere `sm_86` GPU (optional `-DPEER_AMPERE=ON` build adds `sm_80`); NVIDIA driver R580+ (CUDA 13); `cublas64_13.dll` and `cublasLt64_13.dll` beside the executable or on `PATH`; static CUDA runtime and static MSVC CRT (no Visual C++ redistributable required); Python 3.12+ for the server.
* Linux x64 builds from source (`ntfs3`, never FUSE `ntfs-3g`); the `0.11.0` line is pending live Linux verification.

### Reference benchmark

* Performance is unchanged within run variance vs v5.1 in paired runs. Hardware-specific benchmark and quality tables are in [docs/ampere-sm86.md](https://github.com/ArminWylin/Basaltere/blob/v5.2/docs/ampere-sm86.md). Optimal flags and throughput depend on GPU, VRAM, CPU, system RAM, and workload.

## Verified binaries (v5.2)

- `cuobjdump --list-elf`: `basalt.exe` **195/195 `sm_86`** (0 other), `basalt-vision.exe` 2/2 `sm_86`,
  `basalt-device.exe` 1/1 `sm_86`; `basalt-bench.exe` host-only.
- `strings -a` across all four executables: 0 builder/local path strings; no data written to model packs.
- Static CUDA runtime and static MSVC CRT (PE imports only `ADVAPI32.dll`, `KERNEL32.dll`, `dxgi.dll` for the engine).
- SHA-256:
  - `basalt.exe` (204,088,832 bytes) `121c5da3315fe880dbea4332696700b9771ab7f9dd8ab4bc8ea8559b36749e44`
  - `basalt-vision.exe` (1,185,280 bytes) `edbab5e845ca63b8f69aec610267195ec439cd5933628a3fcfcd876ecac015f3`
  - `basalt-device.exe` (458,240 bytes) `fa9f5b955eae486c8afbc96aaa47b2017a6821637ee2c1d0754ededaa4597603`
  - `basalt-bench.exe` (939,520 bytes) `4ac294d848a88b27828ec7f1ea63f419b0421f0144369da940d7e3f4afc1b5a8`

## Archive SHA-256 (v5.2)

- `basaltere-v5.2-win64-sm86.zip`: `09ece1e1d4648262e4b71ccfe6eb2c73a2bae10782c4e7532d8e1875d8c1b170` (91,765,382 bytes)

## v5.1

### Kernels & Qwen4

* **Basalt-Ada `v0.11.0-ada.3` rebase** — inherits Windows working-set trimming with the trim-before-stop grace window, disk-backed KV streaming I/O and deadline fixes, multi-slot KV residency, 256-row NVFP4 down tiles below `sm_90`, E2M1 byte-permute conversion, INT8 prompt products for Muse Glimmer on compute capability 8.x, and GDN split recurrence at 32 rows across widths.
* **Engine features** — adds LoRA adapter merging (`--lora`), chat-template files (`--chat-template-file`), prompt staging and tail-skip controls (`--prompt-tight-staging`, `--route-tail-skip`, `--prompt-replay`), a Mistral 5 Nano Q8_0 vision tower, and legacy-pack conversion fixes.
* **Prompt accumulation quality** — wide FP16 prompt products keep FP32 accumulation below `sm_90`, preserving tool-calling behavior.
* **Profile-aware GPU planning** — the automatic Qwen4 expert cache is sized from ranked profile expert blobs, CPU spill stays visible with duplicate peers, explicit cache counts are never raised, and `--min-free-vram-wait` controls the wait for free VRAM.
* **Explicit VRAM reserve** — explicit `--vram-reserve-mib` values are honored down to zero MiB on Qwen4 models with a warning on paged drivers. The unset default is unchanged and the free-VRAM headroom warning is retained.
* **Verifier and tensor-mode guards** — narrow verifier plans stay within staging capacity, layer splits hand over pending writes, and Mistral 5 tensor mode refuses unsupported builds and non-MXFP4 packs before allocation.
* **NVFP4 layout behavior** — pre-quantized NVFP4 dense and head layouts load with 0 B written and run faster on `sm_86` than block-quant variants with identical expert blobs.

### Core & Server

* **Hybrid-CPU worker affinity** — `--pool-affinity p-cores` restricts CPU expert workers to performance cores, classifies low-power efficiency cores separately, and leaves `auto` unpinned.

### Runtime

* Windows x64; NVIDIA Ampere `sm_86` GPU (optional `-DPEER_AMPERE=ON` build adds `sm_80`); NVIDIA driver R580+ (CUDA 13); `cublas64_13.dll` and `cublasLt64_13.dll` beside the executable or on `PATH`; static CUDA runtime and static MSVC CRT (no Visual C++ redistributable required); Python 3.12+ for the server.
* Linux x64 builds from source (`ntfs3`, never FUSE `ntfs-3g`); the `0.11.0` line is pending live Linux verification.

### Reference benchmark

* Performance is unchanged within run variance vs v5.0 in paired runs. Hardware-specific benchmark and quality tables are in [docs/ampere-sm86.md](https://github.com/ArminWylin/Basaltere/blob/v5.1/docs/ampere-sm86.md). Optimal flags and throughput depend on GPU, VRAM, CPU, system RAM, and workload.

## Verified binaries (v5.1)

- `cuobjdump --list-elf`: `basalt.exe` **195/195 `sm_86`** (0 other), `basalt-vision.exe` 2/2 `sm_86`,
  `basalt-device.exe` 1/1 `sm_86`; `basalt-bench.exe` host-only.
- `strings -a` across all four executables: 0 builder/local path strings; no data written to model packs.
- Static CUDA runtime and static MSVC CRT (PE imports only `ADVAPI32.dll`, `KERNEL32.dll`, `dxgi.dll` for the engine).
- SHA-256:
  - `basalt.exe` (204,173,824 bytes) `0cdbe0a2711a0e59d106d5f6356e068bfd706a7d51b4f6a5e038854eaea4a81b`
  - `basalt-vision.exe` (1,185,280 bytes) `2dfdd126be84ccda7207020f275dfb66c694831d443bd3e166b5e7ac2eb15843`
  - `basalt-device.exe` (458,240 bytes) `ffc04590f523da615adefc1842dade9ec92495b0dec3d486bce5cc3b94150c38`
  - `basalt-bench.exe` (939,520 bytes) `2c2cb3066a6556b5377177735693454f534a6b788534a0a0629b7e2de152c942`

## Archive SHA-256 (v5.1)

- `basaltere-v5.1-win64-sm86.zip`: `b77b0314fd7939c6b5b15e6c23ebf96dbef36ee97bd81849f00090066962fdcc` (91,812,853 bytes)

## v5.0

### Kernels & Qwen4

* **Basalt-Ada `v0.11.0-ada.1` rebase** — inherits disk-backed INT8 KV streaming (`--kv-disk`), two-card tensor mode, wider verify windows, Mistral 5 Nano improvements, Muse Glimmer MXFP8 support, the web console editor, and the `0.11` model registry.
* **Adaptive fused INT8 prefill** — `--fused-prefill auto|on|off` plans the fused INT8 and MMQ prompt paths against the live expert cache, keeping the fused path when it does not shrink the prompt chunk and using the larger MMQ chunk otherwise.
* **Elastic-KV prompt-chunk recovery** — after elastic KV growth trims the expert cache, the next prompt read reclaims spare cells and restores the full prompt chunk without touching active or reused-prefix cells. Streamed residency keeps the elastic index and RoPE arena in their VRAM floor, and prompt reads clamp loan chunks to the cache slots actually available.
* **Ampere kernel and platform work** — adds software E4M3 conversion paths, a software E4M3x2-to-BF16 fallback below `sm_89`, stale INT8 mask clearing below `sm_90`, a compile-out path for MXFP8 tile kernels on `sm_86`, a clearer `doctor` architecture report, Muse Glimmer `Q2_0` pack support, and a solo decode `--profile` GPU stage breakdown.
* **Correctness fixes** — Mistral 5 resolves its shipped expert profile, its sampled top-k waits before clearing the candidate count, and the Qwen4 batched GDN split recurrence clamps to its segment width for 17–32-row batch windows.

### Core & Server

* **Engine controls** — `--kv-disk`, `--gpu-mode`, `--profile`, and the full flag table are exposed through `--list-flags`.
* **Optional `sm_80` peer build** — `-DPEER_AMPERE=ON` compiles the `sm_86` engine with the designed `sm_80` peer kernels while the default build remains 100% `sm_86`. Peer kernels are parity- and memcheck-verified on one card, with dual-GPU speed untested.

### Runtime

* Windows x64; NVIDIA Ampere `sm_86` GPU (optional `-DPEER_AMPERE=ON` build adds `sm_80`); NVIDIA driver R580+ (CUDA 13); `cublas64_13.dll` and `cublasLt64_13.dll` beside the executable or on `PATH`; static CUDA runtime and static MSVC CRT (no Visual C++ redistributable required); Python 3.12+ for the server.
* Linux x64 builds from source (`ntfs3`, never FUSE `ntfs-3g`); the `0.11.0` line is pending live Linux verification.

### Reference benchmark

* Hardware-specific benchmark and quality tables for this release are in [docs/ampere-sm86.md](https://github.com/ArminWylin/Basaltere/blob/v5.0/docs/ampere-sm86.md). Optimal flags and throughput depend on GPU, VRAM, CPU, system RAM, and workload.

## Verified binaries (v5.0)

* `cuobjdump --list-elf`: `basalt.exe` **194/194 `sm_86`** (0 other), `basalt-vision.exe` 2/2 `sm_86`, `basalt-device.exe` 1/1 `sm_86`; `basalt-bench.exe` host-only.
* `strings -a` across all four executables: 0 builder/local path strings; no data written to model packs.
* Static CUDA runtime and static MSVC CRT (PE imports only `ADVAPI32.dll`, `KERNEL32.dll`, `dxgi.dll` for the engine).
* SHA-256:
  * `basalt.exe` (203,371,008 bytes) `13c780ba5c657fd5695658716050391d4fc6c34449e03ae58b08aa6ff3d73f77`
  * `basalt-vision.exe` (1,185,280 bytes) `144f4fc4d78add82fa5464cc1c9e8cb4308fb7ef9b7e831d418bcf237ba85753`
  * `basalt-device.exe` (458,240 bytes) `c65f7df1cb9021c09231f38181153d6ec37e13815b3a958d788ac514b51dde9d`
  * `basalt-bench.exe` (939,520 bytes) `345cabf8bd45e41480aca70bc5cb409857fdb44bb188d8e286910bb78b706880`

## Archive SHA-256 (v5.0)

- `basaltere-v5.0-win64-sm86.zip`: `2857fec4f721aee7f71f7c8886a87fc0aa962071149098d204a2cccbf069ef8a` (91,519,464 bytes)

## v4.2

- **Peer tile kernels for Ampere/Ada builds (`-DPEER_AMPERE=ON` / `-DPEER_ADA=ON`, default off)** — exact branchless
  non-FTZ `E2M1`, `UE4M3` and FP8 to FP16 conversions, peer tile launches split into `moe_tile_peer.cu` and built for
  the enabled peer architectures, tile-capable peers paired with CUDA0's 16-bit tiles, `CpuWarm` skipped when the peer
  window uses f16 rows, and NVFP4 `stream_all` kept at its default threshold beside `< sm_100` peers. The compact
  `DmTileShared` doubles persistent peer occupancy on `sm_86` (2 blocks/SM), the peer decode window grows from 32 to
  64 rows (`kDmCap` 512, non-tile glue `kDmGlueCap` 256), and single-peer tile mode accumulates exact FP32 `sum(w*y)` on
  the peer before its tagged row write (~2.8x less PCIe write traffic). Default (`-DPEER_*=OFF`) builds are unchanged.
  Compile and parity verified on one `sm_86` card; dual-GPU speedup is untested.
- **NVFP4 prefill on `sm_86`/`sm_89`** — the FP16-activation fallback uses the exact branchless `mul.rn.f16x2` UE4M3
  scale conversion instead of the integer table; bit-identical outputs (parity hashes unchanged).
- **`prefill_fp4_test` below `sm_100`** — checks the FP16-activation fallback's own contract (token rows/scales
  bitwise, fp16 references, row-position independence, group-split bitwise equality, zero and edge tokens, f16 token
  quantization); passes on `sm_86`.
- **Experimental `sm_86` expert-kernel ports (opt-in; default builds unchanged)** — ported and parity-verified the
  Adabess INT8/INT4 MoE kernels behind opt-in environment gates (each default off): rotated NVINT4 tile decode with
  FWHT helpers, W4A8 and IMMA-U4-G64 expert prefill+decode and the LM31 W4A8 path, plus GGML pack types 48/49 that
  only affect packs converted with the new optional `tools/adabess/` splicers. The sub-`sm_90` INT8 prefill GEMM
  fallback is upgraded to a 128x128x64 three-stage bank-conflict-free IMMA kernel (bitwise parity and `memcheck`
  verified) that serves INT8 packs and leaves the Qwen4 NVFP4/IQ3 path unchanged; the Ada FP8-A8 prefill GEMM stays
  gated to `sm_89+`. These experimental paths are throughput-untested on `sm_86` and change no default hot path.
- **`tools/qwen4_optimize.py`** — validates a Qwen4 pack and context feasibility from the pack's geometry on the local
  GPU/RAM (refusing infeasible contexts with the largest feasible context and a KV suggestion), audits the pack
  read-only, and optionally runs a bounded config sweep against one server at a time, writing the winning
  `basalt_config.json`. Probe results and optimal flags are hardware-specific.
- **Linux x64** — build-from-source instructions and the `ntfs3` (never FUSE `ntfs-3g`) read note are documented; the
  `0.10.0` line is ready for Linux verification and is not yet live-tested on Linux.
- **Reference benchmark** — v4.2 does not change the benchmarked Qwen4 NVFP4/IQ3 throughput paths (the NVFP4 prefill
  conversion is bit-identical and the new expert kernels are opt-in), so the single-machine v4.1 reference table in the
  README and **[docs/ampere-sm86.md](docs/ampere-sm86.md)** remains current; optimal flags and throughput depend on
  GPU, VRAM, CPU, system RAM and workload. Binary hashes are listed below; the archive SHA-256 is published beside the
  release archive.

## Verified binaries (v4.2)

- `cuobjdump --list-elf`: `basalt.exe` **179/179 `sm_86`** (0 other), `basalt-vision.exe` 2/2 `sm_86`,
  `basalt-device.exe` 1/1 `sm_86`; `basalt-bench.exe` host-only.
- `strings -a` across all four executables: 0 builder/local path strings; no data written to model packs.
- Static CUDA runtime and static MSVC CRT (PE imports only `ADVAPI32.dll`, `KERNEL32.dll`, `dxgi.dll` for the engine).
- SHA-256:
  - `basalt.exe` `9fcc6bc60d222fdf2dafa4769888f0eda8902d95a1b09fdaa8d31e0663662074`
  - `basalt-vision.exe` `68e608433542f9133586bfb336ba3b71bc3bf7a2c34849ff1a9506c5e6986caf`
  - `basalt-bench.exe` `38e708d82504172d31838cd7e3879ac638e249e8bb00f03f04dad758c80268d0`
  - `basalt-device.exe` `daf5e0ad1f3f6e18d3b8e0cc40b6242086e983e19db3f0f11da280ed1007efa5`

## Archive SHA-256 (v4.2)

- `basaltere-v4.2-win64-sm86.zip`: `ec908df4b1a17432d69f967f4233a12fa3fb5fc1ffe001e864a6f08db13bb300`

## v4.1

- **Built on Basalt-Ada `v0.10.0-ada.2` (`349ca9f79`)** — inherits the 0.10.0 line and the Ada.2 fixes: Mistral 5
  mixed GGUF experts and selective prompt reads, opt-in ZHA attention for Inkling 2 and Muse Glimmer, Muse Glimmer
  streaming tool arguments, router and expert-plan geometry/ordering fixes for non-multiple-of-32 and 512-expert
  cases, and the CPU gateless-tanh skip. The full Ampere (`sm_86`) 10-model build (Muse Glimmer 1.5, Mistral 5 Nano,
  Qwen4, Inkling 2, Gemma 4, Qwen3.8/Qwen3.6, Hy4-flash, ERNIE-5.5-Flash, GLM-5.3-Flash) is preserved; `deepseek41`
  remains left out below `sm_90`.
- **Elastic-KV prompt-chunk recovery** — after elastic KV growth temporarily trims the expert cache, a prompt read
  now reclaims spare KV cells, regrows the expert-cache tail and restores the full prompt chunk instead of staying
  stuck at half size until a restart. The reclaim keeps the active request's needed cells and never trims reused
  prefix cells; a host test covers the shrink/restore path.
- **Post-0.10 correctness fixes** — parked conversations are retained when the KV pool refuses a sizing probe;
  pinned expert-cache lookups require CUDA pinning on pageable RAM homes; benchmark prefill-depth parsing rejects
  overflow in the count and scaled prompt; and an unknown-config error names a model flag the build intentionally
  left out instead of reporting an unknown flag.
- **Runtime** — Windows 10 1903+ / Windows 11 x64; NVIDIA driver R580+ (CUDA 13); `cublas64_13.dll` and
  `cublasLt64_13.dll` beside the executable or on `PATH`; Python 3.12+ with `requirements.txt`. Video input optionally
  uses FFmpeg's `avformat-*.dll` (not shipped). No CUDA runtime DLL or Visual C++ redistributable is needed at run time.
- **Reference benchmark** — refreshed single-machine v4.1 results are in the README reference table and
  **[docs/ampere-sm86.md](docs/ampere-sm86.md)**; optimal flags and throughput depend on GPU, VRAM, CPU, system RAM
  and workload. Binary hashes are listed below; the archive SHA-256 is published beside the release archive.

## Verified binaries (v4.1)

- `cuobjdump --list-elf`: `basalt.exe` **178/178 `sm_86`** (0 other), `basalt-vision.exe` 2/2 `sm_86`,
  `basalt-device.exe` 1/1 `sm_86`; `basalt-bench.exe` host-only.
- `strings -a` across all four executables: 0 builder/local path strings; no data written to model packs.
- Static CUDA runtime and static MSVC CRT (PE imports only `ADVAPI32.dll`, `KERNEL32.dll`, `dxgi.dll` for the engine).
- SHA-256:
  - `basalt.exe` `2a083eb69a9b044f859efda6539405627851771221a380c76eaad5008dbc95e6`
  - `basalt-vision.exe` `d370ff110f2962a387700fcc5158aeefadf5be2684219743e709919a22d61cd1`
  - `basalt-bench.exe` `97b64166cfd12478c6a8413ed1602b4b50ff13edcd0f76a2c9f3cbf34e67912f`
  - `basalt-device.exe` `c2216236c448ec52b68aad38bd1771c658b416b131478caf2d7e3242f478327c`

## Archive SHA-256 (v4.1)

- `basaltere-v4.1-win64-sm86.zip`: `adc88cbf69248e4db9f5dee04b245c442a330dc82da7248b774c59b6975a0a6b`

## v4.0

- **Built on Basalt-Ada `v0.10.0-ada.1` (`417b5c4bd`)** — inherits Basalt `0.10.0` and the Ada line: Muse Glimmer 1.5
  (text, images, video, DFlash 2) with its converter and metadata path; Qwen4 DFlash 2 drafter CUDA graphs and
  image-loan slot refill; Inkling 2 pageable expert fallback and lower pin pressure; Mistral 5 shared prompt staging;
  Windows available-RAM commit-charge accounting and `VirtualLock` working-set headroom; and the 0.10 model registry.
- **Ampere (`sm_86`) coverage** — a single `-DCMAKE_CUDA_ARCHITECTURES=86` build compiles the 10-model registry with
  `deepseek41` left out below `sm_90` (its attention index needs thread-block clusters). Muse Glimmer 1.5 builds with
  the below-`sm_90` prompt/attention fallback (no `sm_90+` TMA/mbarrier PTX in the binary); its converter and synthetic
  kernel parity suites run on `sm_86`. The v3.0 `sm_86` port and its fused INT8/MoE, zero-write `0.7` pack,
  `vision: dynamic` and WDDM fixes are preserved.
- **Windows memory planning and explicit reserves** — an explicit `--vram-reserve-mib` remains honored down to the
  platform's 256 MiB floor on paged drivers while 700 MiB stays the unset default; when an explicit reserve is given,
  expert-cache sizing, cache allocation checks and elastic-KV room use the card's physical free memory. The Inkling 2
  card plan keeps its 196K-context fit beside the new commit-charge planning, and the warm-up vision staging continues
  to be released before the expert tiers are sized. Windows builds link the MSVC runtime statically (the CUDA runtime
  is linked statically too), so no Visual C++ redistributable is required at run time.
- **Post-0.10 correctness fixes** — `max-queue` and `queue-timeout` now cover requests waiting for a slot; Mistral 5
  grown expert slots are released under prompt/image/KV pressure and KV growth can use the prompt reserve before
  refusing; expert-tier residency is preserved across mixed-size cache loans and rebalancing; grammar accepts
  object-form `tool_choice` for required/none and rejects leading zeros in negative maximum-only integer schemas; bench
  integer options reject trailing text and overflow; Inkling 2 DFlash 2 post-convolution add and fused norm/pack match
  bitwise on `sm_86`. The Glimmer multi-tool-call fixes from the 0.10 base are retained.
- **Runtime** — Windows 10 1903+ / Windows 11 x64; NVIDIA driver R580+ (CUDA 13); `cublas64_13.dll` and
  `cublasLt64_13.dll` beside the executable or on `PATH`; Python 3.12+ with `requirements.txt`. Video input optionally
  uses FFmpeg's `avformat-*.dll` (not shipped). No CUDA runtime DLL or Visual C++ redistributable is needed at run time.
- **Reference benchmark** — the v2.1 single-machine table remains the historical reference in
  **[docs/ampere-sm86.md](docs/ampere-sm86.md)**; v4.0 makes no new throughput claims. Binary hashes are listed below; the archive SHA-256 is published beside the
  release archive.

## Verified binaries (v4.0)

- `cuobjdump --list-elf`: `basalt.exe` **177/177 `sm_86`**, `basalt-vision.exe` 2/2 `sm_86`,
  `basalt-device.exe` 1/1 `sm_86`; `basalt-bench.exe` host-only.
- `strings -a` across all four executables: 0 builder/local path strings; no data written to model packs.
- SHA-256:
  - `basalt.exe` `9123ad38ef7764d2b8645f168a60f472ea57cf881621649bd4347cfcfa985aac`
  - `basalt-vision.exe` `35622dec7e6478db94ec1b95f4774665d0a290ac6c747334e802ad14d7ff651b`
  - `basalt-bench.exe` `f36547654b856294a5cd7c926a19821da979bd88ff56672ebfb5aa821de617c6`
  - `basalt-device.exe` `8f13467e151bc30ac013941176c90f5bb95312d58e93961c7590e362313c4b97`

## Archive SHA-256 (v4.0)

- `basaltere-v4.0-win64-sm86.zip`: `7e5efaa5229e17509c526a1637aa59d4989f4b146213425bd442f0133bdf9b0d`

## v3.0

- **Built on Basalt-Ada `v0.9.0-ada.1` (`d3fd97d13`)** — inherits upstream Basalt `0.9.0`: Mistral 5 Nano, Gemma 4,
  GLM-5.3-Flash, ERNIE-5.5-Flash, Qwen3.8 / Qwen3.6 family updates, Qwen4 batched MTP drafts and QSA pair selection,
  Inkling 2 wide-chunk recovery, Windows memory planning and the one-file `.basalt` v2 format. The release stack keeps
  only Basaltere's `sm_86` port and the verified fixes below over the new base.
- **Ampere (`sm_86`) port expanded** — `-DCMAKE_CUDA_ARCHITECTURES=86` builds the full `0.9.0` model set
  except `deepseek41` (needs `sm_90+` thread-block clusters and is left out with a configure note).
  Software E4M3 conversion covers the Q8_0 tile kernel, expert tile kernels, FP4/FP8 dense stubs and the `narrow_bf16`
  helpers; `mma.sync.m16n8k32.s8` + `cp.async` paths are enabled from `sm_80`; hardware FP8/MXFP8 paths log a named
  refusal below `sm_89` instead of trapping or writing empty results. Mistral 5 kernels compile and pass their parity
  suites on `sm_86` (software E4M3 where hardware FP8/MXFP8 is unavailable); Gemma 4 MXFP8 parity checks are skipped
  below `sm_89` while the model refuses that path cleanly.
- **Fused INT8 prefill and MoE coverage** — fused INT8 v2 prompt kernels cover the `IQ3_XXS` packs' `IQ3_S`, `IQ4_XS`
  and i-quant down rows; the stream-all threshold follows the chunk an expert cache can lend; the device-planned MoE
  tail includes `IQ4_XS` down projections; `IQ3_XXS+IQ4_XS` and `IQ4_XS+Q4_K` mixed gate/up pairs are supported.
- **Zero-write stock `0.7` `NVFP4` packs** — packs carrying only E4M3 hyper-connection matrices are decoded to the
  8-bit copies in RAM while the pack is read, including injection copies read from the pack's own BF16 rows; **0 B**
  written to the pack and no cache tree.
- **Low-VRAM, Windows and stability** — `vision: dynamic` warm-up fits a 6 GB card and its pinned host staging is
  released until the first image; F16 projector tensors are served as BF16/F32 copies on first use; an explicit
  `--vram-reserve-mib` is respected down to 256 MiB on paged drivers while 700 MiB remains the unset default; Inkling 2
  free-memory planning avoids double-counting the WDDM runtime reserve, so 196K context loads on 6 GB WDDM cards;
  one-row GDN windows commit correctly below `sm_90`; Windows console VT mode, job-object checks and privacy-safe
  build paths are preserved. `POST /shutdown` stops the server gracefully (Ctrl+C's exit path, engine `QUIT` and
  join), loopback-only without an API key; `--prompt-cache-every` periodic checkpoints are taken again.
- **Grammar, parser and converter fixes** — Qwen's literal closing tag is handled (upstream) and an empty parameter can
  use the short close; token-ref masks keep explicit `end_ids` bits; Qwen4 calls in reasoning are held until thinking
  ends; Gemma 4 tool calls survive split Unicode escapes; GLM parser finish/schema decoding and non-dict tool
  parameter validation are fixed; Mistral 5 accepts the Tekken pre-tokenizer alias; Inkling 2 UD conversion handles
  mixed NVFP4 + stored layers with per-expert `.scale` sidecars and `--compat-bf16` Q8_0 heads; `split_in_place`
  truncates outputs to the planned size; Swagger UI and ReDoc assets are pinned and verified.

Reference benchmarks, PPL/task results and context ceilings for the v2.1 baseline are in
**[docs/ampere-sm86.md](docs/ampere-sm86.md)**. The reference table remains the published v2.1 baseline.

## Verified binaries (v3.0)

- `cuobjdump --list-elf`: `basalt.exe` **172/172 `sm_86`**, `basalt-vision.exe` 2/2 `sm_86`,
  `basalt-device.exe` 1/1 `sm_86`; `basalt-bench.exe` host-only.
- `strings -a` across all four executables: 0 builder/local path strings; no data written beside model packs.
- SHA-256:
  - `basalt.exe` `3ed91fb25c993a9acfdf57f90e30e633ab841fe964e1f963e078a110adbfdfad`
  - `basalt-vision.exe` `2c14f3125e7f02f4d8e39b002165f1bd14d6e3acdc974943d8b45ef1d8be259c`
  - `basalt-bench.exe` `fab2b8029d2ce014af61fd60d6808869023ff5d825a26ab86b9e1ad06a6160a6`
  - `basalt-device.exe` `e25a021eb320bc8c384abdfbe36b536962050011f86c1dbea36f83e8e4f19b17`

## Archive SHA-256 (v3.0)

- `basaltere-v3.0-win64-sm86.zip`: `1a47cec3588df268b5b298d23b5c8d5753b4d4775bd697761f6787c34722e9cd`

## v2.1

- **Built on Basalt-Ada `main` `985cb8031`** — includes `#71` (adaptive-swap fencing and recovery of cancelled
  promotions and failed refills in the expert tiers), continued-reply prefill in the chat server, and the doctor /
  idle-sleep notes. Host-side changes only; the binaries are 100 % `sm_86`.
- **Speculative decode defaults (`--spec 8` + `--suffix-draft 3`)** — `--spec` sets the verify window ceiling (up to 8
  rows for DFlash 2 / MTP drafters; the suffix-lookup drafter fills up to 7 drafts per window) and `--suffix-draft 3`
  is the default suffix-lookup match length. Improves long-answer and code-repetition decode with prefill unchanged;
  optimal values depend on workload and hardware.
- **`--kv nvfp4` KV cache format** — 4-bit K/V (E2M1 codes with an E4M3 scale per 16 values, Hadamard-rotated K):
  about half of `int8`'s memory, shares windows resident or streamed. For large contexts on constrained-RAM systems it
  halves the host KV memory and avoids SSD expert spill; zero bytes written to model packs.
- **Inkling 2 Mini support and Linux verified** — `tools/convert/convert.py` converts mixed Unsloth dynamic quants
  (NVFP4 experts with per-expert `.scale` sidecars and stored i-quants) into a pack that runs on `sm_86`. Linux x64
  is verified end-to-end on the same Qwen4 packs (CachyOS, GCC 16.2, CUDA 13.4, `ntfs3` `O_DIRECT`).

## v2.0

- **Built on Basalt-Ada `v0.8.0-ada.1`** — upstream Basalt `0.8.0` (one-file packs v2, fused int8 v2 prefill,
  grammar fixes) plus the Ada port (`qsa_select`, `sm_80+` peer expert tiers).
- **Native standalone `sm_86` build** — 100 % `sm_86` cubins, software E4M3 fallback where Ampere has no FP8 tensor
  core, INT8 tensor cores (`m16n8k32.s8`) + `dp4a`, the `Q8_0` tile kernel and FP8 prefill library on Ampere, the
  expert tile kernels (NVFP4 / MXFP8) on Ampere, and safe `< sm_90` gating.
- **Zero-write stock `0.7` pack loading** — E4M3 hyper-connection rows are decoded to the 8-bit copies in RAM on open;
  0 B written to any pack.
- **Fused INT8 v2 prompt kernels and complete MoE coverage** — the fused kernels cover the `IQ3_XXS` pack's `IQ3_S` /
  `IQ4_XS` down rows too (the stream-all threshold follows the chunk a card can lend), and all 40 expert layers run on
  the device-planned MoE tail (`IQ4_XS` down projections included).
- **Small-GPU vision, Windows hardening and grammar** — `vision: dynamic` warm-up sized for its own image and
  released to the expert tier; clean abrupt process exit (no wedged CUDA teardown), process-lifeline job object
  kill-on-close, sustained RAM floor guard, `cmd.exe` ANSI console fix and Basaltere naming across the web UI,
  monitor and Swagger page titles; `grammar: true` handles bare-type unions, literal closing tags inside values and
  empty `<parameter>` values.

## Runtime requirements (exact PE imports)

- `basalt.exe` links the CUDA runtime and the MSVC C++ runtime **statically** — the import table holds no
  `cudart`/`cublas`/`MSVCP140`/`VCRUNTIME140`/`api-ms-win-crt-*` DLLs — and imports only `KERNEL32.dll`,
  `ADVAPI32.dll` and `dxgi.dll`. `basalt-vision.exe` and `basalt-device.exe` import only `KERNEL32.dll`;
  `basalt-bench.exe` imports `KERNEL32.dll` and `ADVAPI32.dll` (no `dxgi.dll`).
- At run time the engine loads `nvcuda.dll` (**NVIDIA driver**, R580+ / CUDA 13) and cuBLAS (`cublas64_13.dll`,
  `cublasLt64_13.dll` from the **CUDA 13 runtime**, beside the executable or on `PATH`); `basalt doctor` names what is
  missing.
- Needs: Windows 10 1903+ / Windows 11 x64, a CUDA 13 driver, the CUDA 13 cuBLAS DLLs on `PATH`, and a Python 3.12+
  environment from `requirements.txt` (`python -m venv .venv`, then `.venv\Scripts\pip install -r requirements.txt`).
  No Visual C++ redistributable is required — the MSVC CRT is linked statically. Video input optionally uses FFmpeg's
  `avformat-*.dll` (not shipped).

Run: `bin\basalt.exe serve --config basalt_config.json` — web UI `http://127.0.0.1:8080`, API under `/v1`.

## Verified binaries (v2.1)

- `cuobjdump --list-elf`: `basalt.exe` 127/127 `sm_86`, `basalt-vision.exe` 2/2 `sm_86`, `basalt-device.exe` 1/1
  `sm_86`; `basalt-bench.exe` host-only.
- `strings -a` across the four executables: no builder paths; no data written beside model packs (engine log only).
- SHA-256:
  - `basalt.exe` `31617811210c21123f2f7510a75102853a59a986e98cda7c5e3dcdfda77171b8`
  - `basalt-vision.exe` `a9354d13744c46b210c563cb1b7fdadf94ddb9cbf1adf2584d9fd413b71f887d`
  - `basalt-bench.exe` `08947f0d9b568a72cd08788e815a0f01b1a3f994c613d76d8a850c005233252a`
  - `basalt-device.exe` `de562cf710cc88c61ce01042202ab8527b14c7eb82b74cfa6e32ab5c2a364e94`

## Archive SHA-256

- `basaltere-v2.1-win64-sm86.zip`: `6c57cc5be859fcb6802bda466659e731ea62ad567500d878c60ac0677f86267e`
- `basaltere-v2.0-win64-sm86.zip`: `8ae1829981528015db3b968449fd54438957b2518846779141c52f1c7ef111bd`
