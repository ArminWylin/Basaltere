# Basaltere — Release Notes (Windows x64, `sm_86`, Basalt-Ada 0.11.0 line)

A fork of [Basalt](https://github.com/jesdga95/basalt) `0.11.0` through
[Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) (`v0.11.0-ada.3`, main `9cee10da1`), ported to
**NVIDIA Ampere (`sm_86`, optional `sm_80` peer build)** and optimized for low-VRAM and constrained-RAM setups.

## v5.2

- **Late-December engine fixes and kernel alignment** — looped-window expert rings and batch states count steps
  rather than model layers; shared blocks in window GEMM and QSA prompt union start on a 32-byte `cp.async`
  boundary; the 7/8-row hyper-connection read stays in registers instead of spilling at the 2048-wide geometry;
  LoRA adapter files that are not regular files are refused portably on every standard library; verifier
  score/logit buffers are shared and cell scores are sized by block; the stall watchdog can exit while a protocol
  writer holds stdout; startup skips retries for incompatible native projection matrices; timed-out cache clears
  drain before a retry; and batch identity reports the correct RAM expert count.
- **Quality and gates on the v5.2 reference run** — `v4_quality` **18/18** (IQ3 9/9, stock `0.7` NVFP4 9/9),
  `v20_tasks` **42/42** greedy, `v3_tasks_hard` **79/85** greedy, fresh 6-domain 64K PPL mean **3.0727**; `0.000 GiB`
  load writes on IQ3 and stock `0.7` NVFP4; qwen4 262K/524K, stock `0.7` NVFP4 262K and Inkling 2 196K smokes pass
  with math and tool calls and 0 MiB VRAM left after graceful shutdown.
- **ABAB parity with v5.1** — 5 alternating pairs: IQ3 64K prefill 2,703.4 vs 2,686.2 tok/s (**+0.64 %**),
  decode 67.1 vs 67.6 tok/s (**−0.74 %**); stock `0.7` NVFP4 prefill 2,252.5 vs 2,257.5 tok/s (**−0.22 %**), decode
  61.1 vs 60.2 tok/s (**+1.50 %**); reserve-1024 cliff 3-pair check keeps its large prompt chunk (1,274.9 vs
  1,268.0 tok/s prefill, 59.5 vs 58.2 tok/s decode). All deltas are within run variance; 0 B written.
- **Runtime requirements** — Windows x64; NVIDIA Ampere `sm_86` GPU (optional peer build adds `sm_80`); NVIDIA driver
  R580 or newer; CUDA 13 cuBLAS libraries (`cublas64_13.dll`, `cublasLt64_13.dll`) beside the executable or on
  `PATH` (CUDA runtime linked statically); static MSVC CRT (no Visual C++ redistributable needed); Python 3.12+ for
  the server. Linux x64 builds from source (`ntfs3`, never FUSE `ntfs-3g`); the `0.11.0` line is pending live Linux
  verification.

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

- **Rebased onto Basalt-Ada `v0.11.0-ada.3` (`9cee10da1`)** — keeps the full v5.0 Ampere enablement and fixes and
  inherits the late-December Ada.3 work: Windows working-set trimming and the trim-before-stop grace window;
  `--kv-disk` IOCP/read-deadline fixes; multi-slot `--kv-resident`; 256-row NVFP4 down tiles below `sm_90`; E2M1
  byte-permute conversion; INT8 prompt products for Muse Glimmer on compute capability 8.x; GDN split recurrence at
  32 rows across widths; `--lora`, `--chat-template-file`, `--prompt-tight-staging`, `--route-tail-skip` and
  `--prompt-replay`; Mistral 5 Nano Q8_0 vision tower; and `--legacy-pack` conversion fixes.
- **Quality-preserving prompt accumulation below `sm_90`** — wide FP16 prompt products keep FP32 accumulation on
  Ampere, preserving the v5.0 tool-calling quality behavior while taking the other Ada.3 engine improvements.
- **Hybrid-CPU P-core worker pinning** — `--pool-affinity p-cores` restricts CPU expert workers to a hybrid CPU's
  performance cores; low-power efficiency cores are classified separately; `auto` (default) stays unpinned.
- **Profile-aware GPU planning and low-VRAM controls** — the automatic Qwen4 expert cache is sized from the ranked
  profile's padded expert blobs, CPU spill remains visible when peers hold duplicate experts, explicit cache counts
  are never raised by the planner, and `--min-free-vram-wait` controls how long a load waits for
  `--min-free-vram-mib` to be satisfied. Explicit `--vram-reserve-mib` values are honored down to zero MiB on Qwen4
  models (the unset default is unchanged) with a warning on paged/WDDM drivers, and the load-time free-VRAM headroom
  check warns when free memory falls below the safe floor.
- **Ampere and verifier correctness** — narrow verifier plans stay within their staging buffer capacity; layer splits
  hand over the pending write between stages; Mistral 5 tensor mode refuses unsupported `< sm_120` builds and
  non-MXFP4 packs before allocation.
- **NVFP4 pack behavior** — on `sm_86` the stock `0.7` NVFP4 layout (pre-quantized int8 dense/head copies) loads with
  **0 B written** and measured **+6.3 %** prefill / **+7.0 %** decode over a repacked variant with identical NVFP4
  expert blobs. The `v5.1` build measured **+6.3 %** prefill over the earlier `0.10`-line build on the stock pack
  and is ABAB parity-neutral with v5.0 on IQ3 and both NVFP4 layouts (within run variance).
- **Quality and gates on the v5.1 reference run** — `v4_quality` **27/27** (IQ3, stock 0.7 NVFP4, repacked NVFP4),
  `v20_tasks` **42/42** greedy, `v3_tasks_hard` **80/85** greedy, fresh 6-domain PPL mean **3.0727**; `0.000 GiB`
  load writes on IQ3 and both NVFP4 layouts; qwen4 262K/524K and Inkling 2 196K smokes pass with 0 MiB VRAM left
  after graceful shutdown. Runtime requirements are unchanged from v5.0
  (Windows 10 1903+/11 x64; NVIDIA driver R580 or newer; CUDA 13 cuBLAS libraries beside the executable or on `PATH`;
  static CUDA runtime and static MSVC CRT; Python 3.12+; Linux x64 build-ready, live Linux verification pending).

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

- **Rebased onto Basalt-Ada `v0.11.0-ada.1` (`d432326f4`)** — inherits the `0.11.0` engine and Ada line:
  `--kv-disk DIR` disk-backed INT8 KV streaming (unbuffered Direct I/O for committed K/V blocks; requires
  `kv: int8`, an explicit `kv-resident` above the window minimum and one active conversation), `--gpu-mode tensor`
  two-card tensor mode for Qwen4-35B-A3B and Mistral 5 Nano, wider `--spec` verify windows (up to 32 rows),
  Mistral 5 Nano improvements, Muse Glimmer MXFP8 support, a web console editor and the `0.11` model registry.
  `--kv-disk`, `--gpu-mode`, `--profile` and the full flag table are exposed through `--list-flags`.
- **Adaptive fused INT8 prefill and low-VRAM cliff recovery** — `--fused-prefill auto|on|off` (default `auto`)
  plans the fused INT8 prompt path and the MMQ path against the live expert cache: it keeps the fused path when it
  does not shrink the affordable chunk and reads the larger MMQ chunk otherwise. A prompt reserve floor
  (`vram-reserve-mib`) keeps the prompt's own buffers from starving decode slots. At `vram-reserve-mib: 1024` the
  64K prompt keeps a 1024-token fused chunk and ~1,490 tok/s prefill (an earlier build collapsed to ~1,048 tok/s at
  a 512-token MMQ chunk under the same reserve).
- **Elastic-KV prompt-chunk recovery and robust prompt loans** — when elastic KV growth trims the expert cache, the
  next prompt read reclaims spare KV cells, regrows the cache tail and restores the full prompt chunk without
  touching active request or reused-prefix cells. The elastic index + RoPE arena stays streamed under
  `--kv-resident`, keeping the VRAM floor; a prompt read clamps its loan chunk to the cache slots available at read
  time, so long prompts no longer fail with a buffer-fit error after a transient KV grow.
- **Ampere kernel and platform work** — software E4M3 conversion paths for Ampere (no FP8 tensor cores on `sm_86`),
  a software E4M3x2-to-bf16 fallback below `sm_89`, stale INT8 mask clearing below `sm_90`, a safe compile-out path
  for the MXFP8 tile kernels on `sm_86`, a clearer `doctor` architecture report, Muse Glimmer `Q2_0` pack support,
  and a solo decode `--profile` GPU stage breakdown (single-request decode and DFlash 2).
- **Correctness fixes** — Mistral 5 resolves its shipped `72 x 512` expert profile again (the next-token layer is
  counted apart from its 72 blocks); the Mistral 5 sampled top-k waits before clearing its candidate count (fixes a
  rare race and wrong picks on long prompts); the Qwen4 batched GDN split recurrence clamps to its segment width so
  17–32-row batch decode windows run instead of exiting.
- **Optional `sm_80` peer build** — `-DPEER_AMPERE=ON` compiles the `sm_86` engine plus the designed `sm_80` peer
  kernels (194 `sm_86` + 53 `sm_80` cubins); the default `build-sm86` remains 100 % `sm_86`. Peer kernels are
  parity- and memcheck-verified on one card; dual-GPU speed is untested.
- **Reference benchmark (single-machine)** — Qwen4-35B-A3B (IQ3_XXS), `kv: int8`, `spec: 8`, `vram-reserve-mib: 256`,
  medians of 5 alternating paired runs: load 19.1 s, 36K / 64K prompt prefill 2,660 / 2,841 tok/s, 36K
  reused-prefix decode 69 tok/s, long-answer decode 67 tok/s, peak VRAM 5,535 MiB, 0 B written. At
  `vram-reserve-mib: 1024`: 64K prefill 1,491 tok/s, decode 59.3 tok/s, peak 4,767 MiB, 0 B written. 42-task suite
  42/42 greedy (grammar on), 85-task hard suite 79/85 greedy, 6-domain 64K PPL mean 3.0783, 9-check quality suite
  9/9 on both Qwen4 IQ3 and NVFP4 (18/18), zero-write I/O gate 0.000 GiB on both. Hardware-specific tables in
  [docs/ampere-sm86.md](docs/ampere-sm86.md).
- **Runtime requirements** — Windows x64; NVIDIA Ampere `sm_86` GPU (optional peer build adds `sm_80`); NVIDIA
  driver R580 or newer; CUDA 13 cuBLAS libraries (`cublas64_13.dll`, `cublasLt64_13.dll`) beside the executable or on
  `PATH` (CUDA runtime linked statically); static MSVC CRT (no Visual C++ redistributable needed); Python 3.12+ for
  the server. Linux x64 builds from source (`ntfs3`, never FUSE `ntfs-3g`); the `0.11.0` line is pending live Linux
  verification.

## Verified binaries (v5.0)

- `cuobjdump --list-elf`: `basalt.exe` **194/194 `sm_86`** (0 other), `basalt-vision.exe` 2/2 `sm_86`,
  `basalt-device.exe` 1/1 `sm_86`; `basalt-bench.exe` host-only.
- `strings -a` across all four executables: 0 builder/local path strings; no data written to model packs.
- Static CUDA runtime and static MSVC CRT (PE imports only `ADVAPI32.dll`, `KERNEL32.dll`, `dxgi.dll` for the engine).
- SHA-256:
  - `basalt.exe` `13c780ba5c657fd5695658716050391d4fc6c34449e03ae58b08aa6ff3d73f77`
  - `basalt-vision.exe` `144f4fc4d78add82fa5464cc1c9e8cb4308fb7ef9b7e831d418bcf237ba85753`
  - `basalt-bench.exe` `345cabf8bd45e41480aca70bc5cb409857fdb44bb188d8e286910bb78b706880`
  - `basalt-device.exe` `c65f7df1cb9021c09231f38181153d6ec37e13815b3a958d788ac514b51dde9d`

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
