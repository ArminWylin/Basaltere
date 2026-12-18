# Basaltere v2.1 — Windows x64, `sm_86` (Basalt-Ada 0.8.0 line, main `985cb8031`)

A fork of [Basalt](https://github.com/jesdga95/basalt) `0.8.0` through
[Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) (`v0.8.0-ada.1` plus main through `985cb8031`), ported to
**NVIDIA Ampere (`sm_86`)** and optimized for low-VRAM and constrained-RAM setups.

## What is new in v2.1

- **Rebased on Basalt-Ada `main` `985cb8031`** — includes `#71` (adaptive-swap fencing and recovery of cancelled
  promotions and failed refills in the expert tiers), continued-reply prefill in the chat server and the doctor /
  idle-sleep notes. Host-side changes only; the binaries are 100 % `sm_86` and every v2.1 behaviour was re-verified.
- **Faster decode with default `--spec 8` + `--suffix-draft 3`:** long-answer and code-repetition decode improve by
  **~10–17 %** (92 tok/s long answers, ~115 tok/s quoted code on the RTX 3060 6 GB reference machine), reused-prefix
  decode ~96 tok/s, prefill unchanged at ~2,803–2,980 tok/s; short replies stay within ±3 %.
- **`--kv nvfp4` for 512K+ contexts on constrained-RAM systems:** halves host KV memory and avoids SSD expert spill —
  about **3× faster prefill** vs `int8` at 524K depth (1,360.5 vs 461.7 tok/s), +22 % decode, zero bytes written to the
  pack. Pair `--kv nvfp4` with `--kv-resident 32768` and `--max-context 524288`; for ~700K contexts keep `kv: k8v4`
  (~720K-cell ceiling).
- **Inkling 2 Mini support and Linux verified:** `tools/convert/convert.py` converts mixed Unsloth dynamic quants
  (NVFP4 experts with per-expert `.scale` sidecars and stored i-quants) into a pack that runs on `sm_86` — a converted
  UD-Q3_K_XL pack loads in 19–22 s and decodes at 36–40 tok/s on 6 GB. Linux x64 is verified end-to-end on the same
  Qwen4 packs (CachyOS, GCC 16.2, CUDA 13.4, `ntfs3` `O_DIRECT`).

Full numbers, tables and notes: **[docs/ampere-sm86.md](docs/ampere-sm86.md)**.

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
- `strings -a` across the four executables: no builder paths; no data written beside model packs (engine log only).
- SHA-256:
  - `basalt.exe` `31617811210c21123f2f7510a75102853a59a986e98cda7c5e3dcdfda77171b8`
  - `basalt-vision.exe` `a9354d13744c46b210c563cb1b7fdadf94ddb9cbf1adf2584d9fd413b71f887d`
  - `basalt-bench.exe` `08947f0d9b568a72cd08788e815a0f01b1a3f994c613d76d8a850c005233252a`
  - `basalt-device.exe` `de562cf710cc88c61ce01042202ab8527b14c7eb82b74cfa6e32ab5c2a364e94`

## Archive SHA-256

- `basaltere-v2.1-win64-sm86.zip`: `6c57cc5be859fcb6802bda466659e731ea62ad567500d878c60ac0677f86267e`
