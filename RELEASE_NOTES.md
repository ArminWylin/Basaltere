# Basaltere v2.1 — Windows x64, `sm_86` (Basalt-Ada 0.8.0 line, main `985cb8031`)

A fork of [Basalt](https://github.com/jesdga95/basalt) `0.8.0` through
[Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) (`v0.8.0-ada.1`, `d55dc5a0b`, plus main through `985cb8031`),
ported to **NVIDIA Ampere (`sm_86`)** and optimized for low-VRAM and constrained-RAM setups.

## What is new in v2.1

- **Rebased onto Basalt-Ada `main` `985cb8031`** (7 commits after `v0.8.0-ada.1`, including #71: adaptive-swap
  fencing and cancelled-promotion / failed-refill recovery in the serve tiers; continued-reply prefill in the chat
  server; doctor config hint + idle-sleep notes; edited-reply tests; benchmark issue template). Host-side C++/Python
  only; 100 % `sm_86` build and every v2.1 behaviour unchanged (gates re-run).
- **Faster decode — `spec: 8` + `--suffix-draft 3` (the defaults):** config-file A/B (v2.0 vs v2.1 JSONs, same binary):
  long-answer (`d4096`) decode 83.6 → **92.3 tok/s (+10.4 %)**, reused-prefix decode ten-pair median 90.2 →
  **96.5 tok/s (+7 %)**, quoted-code prompt 97.7 → **115.2–115.5 tok/s (+17.7 %)**; 36K/64K prefill unchanged
  (~2,803–2,980 tok/s); fresh 128-token decodes −1.5 to −3.4 % (short replies; `spec: 4` stays a one-line fallback).
- **Deep context on 6 GB — `--kv nvfp4` for the 524K preset:** at 524,288 cells the KV host reservoir halves
  (~2.6 GiB vs ~5.2 GiB for `int8`), keeping the 9.3 GiB RAM expert tier placed instead of 6.7 GiB. A 522,973-token
  needle prompt reads at **1,360.5 tok/s vs 461.7** with `int8` (**2.95×**, needle ✓ `AMBER-5521`, follow-up
  1,088.5 tok/s reusing 507,904 tokens, slice A PPL 7.2046 vs 7.1861); 36K probe **2.1× prefill / +22 % decode**;
  **0.000 GiB** written to the packs.
- **Inkling 2 Mini (`inkling2`) runs on `sm_86` (sandbox):** `tools/convert/inkling2_gguf.py` now converts Unsloth
  dynamic quants — mixed NVFP4 (type 40) experts with per-expert `.scale` sidecars and stored i-quants — into one
  pack. A converted UD-Q3_K_XL pack (15.50 GiB) loads in 19–22 s on the 6 GB card and answers at **36–40 tok/s**
  with 2.3 GiB on the GPU and 12.2 GiB of experts in RAM (`2+2 → 4`, a five-word greeting and a two-line poem all
  correct). Covered by a synthetic unit test (`test_ud_nvfp4_scale_gguf`).
- **GA106 kernel/resource audit** in `docs/ampere-sm86.md`: fused int8 v2 coverage complete for the Qwen4 packs,
  4096-token prompt chunk optimal on 6 GB, decode fully CUDA-graph captured, occupancy numbers for the hot kernels
  (no kernel changes beyond v2.0).
- **Docs:** `docs/ampere-sm86.md` carries the v2.1 A/B tables (CLI and config-file), the 524K NVFP4 KV deep-dive,
  the Inkling sandbox notes, the `985cb8031` rebase gates and the Linux x64 verification (CachyOS, kernel 7.3, GCC
  16.2, CUDA 13.4, `ntfs3` `O_DIRECT`).

Full numbers, tables and notes: **[docs/ampere-sm86.md](docs/ampere-sm86.md)**.

## v2.0 in one paragraph

`v2.0` rebased the `sm_86` port from Basalt `0.5.7` onto **Basalt-Ada `v0.8.0-ada.1`** with a 100 % `sm_86` binary
(127/127 cubins, software E4M3 fallback, INT8 tensor cores), zero-write stock `0.7` pack loading (`hc_fp8` → `hc8`
in RAM, 0 B written), fused INT8 v2 prompt kernels (+30 % on the IQ3 pack, 2,815–2,980 tok/s), all 40 layers on the
device-planned MoE tail, `vision: dynamic` sized for small cards, `grammar: true` Qwen tool calls, `hard_exit` and
Job Object kill-on-close on Windows, 85 hard tasks 80/85 greedy (75/85 seed 11), 42 grammar tasks 42/42 greedy
(41/42 seed 29), 524K/768K needles verified.

## What is in the archive

```
basaltere-v2.1-win64-sm86/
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
  - `basalt.exe` `31617811210c21123f2f7510a75102853a59a986e98cda7c5e3dcdfda77171b8`
  - `basalt-vision.exe` `a9354d13744c46b210c563cb1b7fdadf94ddb9cbf1adf2584d9fd413b71f887d`
  - `basalt-bench.exe` `08947f0d9b568a72cd08788e815a0f01b1a3f994c613d76d8a850c005233252a`
  - `basalt-device.exe` `de562cf710cc88c61ce01042202ab8527b14c7eb82b74cfa6e32ab5c2a364e94`

## Notes

- The release binary is built with `-DBASALT_MODELS=qwen4exp` (as in v2.0). Inkling 2 Mini needs a build with
  `-DBASALT_MODELS=inkling2` (or the default all-models configure); the converter in `tools/` is included here.
- Capacity: 524K (`nvfp4` KV) and ~700K contexts (`k8v4`) work on 6 GB; 1M does not fit (elastic-KV ceiling ~721K
  cells) and is refused cleanly. Linux on the `0.8.0` base was verified live by the branch tip; multi-GPU and the
  other six architectures (beyond Qwen4-35B-A3B and Inkling 2 Mini) are untested on live weights here, and
  `deepseek41` is skipped below `sm_90`.

## Archive SHA-256

- `basaltere-v2.1-win64-sm86.zip`: `3cde8501c41e7fb242cfaf78fa187a7a019ae6cee47eb8e057aefb24afdd88f5`
