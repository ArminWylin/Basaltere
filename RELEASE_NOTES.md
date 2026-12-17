# Basaltere v2.0 — Windows x64, `sm_86` (Basalt-Ada 0.8.0-ada.1)

A fork of [Basalt](https://github.com/jesdga95/basalt) `0.8.0` through
[Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) (`v0.8.0-ada.1`, `d55dc5a0b`), ported to **NVIDIA Ampere
(`sm_86`)** and optimized for low-VRAM and constrained-RAM setups.

## What is new in v2.0

`v1.0` was built on Basalt `0.5.7`. `v2.0` rebases the `sm_86` port on **Basalt-Ada `v0.8.0-ada.1`** (upstream Basalt
`0.8.0` + the Ada port: `qsa_select`, one-file packs v2, fused int8 v2, grammar fixes, `sm_80+` peer expert tiers) with
the `sm_86` delta on top:

- **Native standalone `sm_86` build** — 100 % `sm_86` cubins (`basalt.exe` 127/127, `basalt-vision.exe` 2/2,
  `basalt-device.exe` 1/1), software E4M3 fallback, INT8 tensor cores (`m16n8k32.s8`) + `dp4a`, safe `< sm_90` gating.
- **Fused INT8 v2 prompt kernels on the IQ3 pack (+30 %)**: 36K prompt prefill **2,815–2,828 tok/s** (2,263 on v1.0;
  2,158 without them), 64K prompt **2,842–2,980 tok/s** back-to-back, reused-prefix decode **88.9 tok/s**, 4096-token
  answer **83.0–84.2 tok/s**, load **19–21 s** (28.2 s on v1.0).
- **Zero-write stock `0.7` pack loading** — `hc_fp8` is decoded to `hc8` in RAM on open; **0 B written** to any pack.
- **All 40 expert layers on the device-planned MoE tail** (`IQ4_XS` down projections included).
- **`vision: dynamic` fits small cards** — warm-up sized for its own image; staging released to the expert tier.
- **`grammar: true` works on Qwen tool calls** — bare-type unions, a literal `</parameter>` inside values, empty
  `<parameter>` values.
- **Windows / low-VRAM hardening** — `hard_exit`, Job Object kill-on-close, sustained RAM floor guard, `cmd.exe` ANSI
  console fix, Basaltere naming across the web UI / monitor / Swagger page titles, and the daily RAM-floor tuning
  (`ram-reserve-mib 768`, `resident-budget-gib 9.0`).
- **Long context on a 6 GB card** — 524K (503K-token needle ✓) and 768K preset (703K-token needle ✓, elastic-KV ceiling
  ~720K cells); 1M does not fit and is refused cleanly. *(Measured on the `0.7.3-ada.6` build of this branch; the
  `v0.8.0-ada.1` base keeps the same elastic-KV arithmetic.)*
- **Tasks & quality** — 85 hard tasks **80/85** greedy, 75/85 seed 11 (IQ3); 42 grammar tasks 42/42 greedy, 42/42
  seed 11, 41/42 seed 29. PPL slice A **7.1861** IQ3 fused (7.1698 MMQ), 7.2582 repack, 7.3405 stock `0.7`; 6-domain
  mean 3.0753.

Full numbers, PPL tables, kernel details, ceiling arithmetic and the untested matrix are in
**[docs/ampere-sm86.md](docs/ampere-sm86.md)**.

## What is in the archive

```
basaltere-v2.0-win64-sm86/
  bin/basalt.exe            the engine (serve, generate, bench, doctor)
  bin/basalt-vision.exe     the image-encoder sidecar
  bin/basalt-bench.exe      the benchmark driver
  bin/basalt-device.exe     host-to-device timer the bench uses
  serve/                    the Python server: OpenAI + Anthropic APIs, web UI, request monitor
  tools/                    the converter and the pack tools the server imports
  data/                     reference expert profiles and benchmark fixtures
  docs/                     documentation (docs/ampere-sm86.md is the sm_86 deep dive)
  README.md  LICENSE  THIRD_PARTY_LICENSES  CREDITS.md  RELEASE_NOTES.md
  requirements.txt
```

## Runtime requirements (exact PE imports)

- `basalt.exe` links the CUDA runtime **statically** and imports only `KERNEL32.dll`, `ADVAPI32.dll`, `dxgi.dll`, the
  MSVC runtime (`MSVCP140.dll`, `MSVCP140_ATOMIC_WAIT.dll`, `VCRUNTIME140.dll`, `VCRUNTIME140_1.dll`) and the Universal
  CRT (`api-ms-win-crt-*.dll`). `basalt-vision.exe`, `basalt-device.exe` and `basalt-bench.exe` import the same set
  without `dxgi.dll`.
- At run time the engine loads `nvcuda.dll` (**NVIDIA driver**, R580+ / CUDA 13) and cuBLAS (`cublas64_13.dll`,
  `cublasLt64_13.dll` from the **CUDA 13 runtime**, beside the executable or on `PATH`); `basalt doctor` names what is
  missing.
- Needs: Windows 10 1903+ / Windows 11 x64, a CUDA 13 driver, the CUDA 13 cuBLAS DLLs on `PATH`, the **Visual C++
  2015–2022 x64 Redistributable**, and a Python 3.12+ environment from `requirements.txt` (`python -m venv .venv`, then
  `.venv\Scripts\pip install -r requirements.txt`). Video input optionally uses FFmpeg's `avformat-*.dll` (not shipped).

Run: `bin\basalt.exe serve --config basalt_config.json` — web UI `http://127.0.0.1:8080`, API under `/v1`.

## Verified binaries

- `cuobjdump --list-elf`: `basalt.exe` 127/127 `sm_86`, `basalt-vision.exe` 2/2 `sm_86`, `basalt-device.exe` 1/1
  `sm_86`; `basalt-bench.exe` host-only.
- `strings -a` across the four executables: no builder paths; 0 B written beside the three test packs (engine log only).
- SHA-256:
  - `basalt.exe` `1af331f7ccbc847f6e22e2055ae6a2cf98b5ffcd7c58e65845fccbf6be757cd7`
  - `basalt-vision.exe` `87763b4e5d5bb917a940fb36e06b28eaff4ca33d7658231abbb69061ce8c46eb`
  - `basalt-bench.exe` `682104b906c62e55802904b3015bc5fd5d6978e6e0a386b2b9484d2762366e45`
  - `basalt-device.exe` `b990218b3e393c2434819abe71099ae0bcb644bbe866cff3137e58ef4d8527e2`

## Archive SHA-256

- `basaltere-v2.0-win64-sm86.zip`: `8ae1829981528015db3b968449fd54438957b2518846779141c52f1c7ef111bd`
