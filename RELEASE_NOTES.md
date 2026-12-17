# Basaltere v2.0 — Windows x64, `sm_86` (Basalt-Ada 0.8.0-ada.1)

A fork of [Basalt](https://github.com/jesdga95/basalt) `0.8.0` through
[Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) (`v0.8.0-ada.1`, `d55dc5a0b`), ported to NVIDIA Ampere `sm_86`
and tuned for a 35B-A3B mixture-of-experts model on a **6 GB laptop GPU with 24 GB of RAM** (RTX 3060 Laptop, i7-12700H,
24 GB DDR5, Windows 11, CUDA 13.4).

## What is new in v2.0

`v1.0` was built on Basalt `0.5.7`. `v2.0` rebases the `sm_86` port on **Basalt-Ada `v0.8.0-ada.1`** — upstream Basalt
`0.8.0` plus the Ada port rebased onto it (`qsa_select`, one-file packs v2, fused int8 v2 for 2048×512 / Q4_K / Q8_0 /
IQ4_XS, the grammar bare-type-union fixes, `sm_80+` peer expert tiers) — with an `sm_86` delta on top, and adds:

- **Faster, lighter `0.8.0` engine on `sm_86`.** Load **19.1–21.2 s** vs 28.2 s on `v1.0`; **36K prompt prefill
  2,815–2,828 tok/s vs 2,263 on `v1.0`** (fused int8 v2 expert kernels now cover the IQ3 pack's `IQ3_S` / `IQ4_XS` down
  rows as well as gate/up, and on a 6 GB card the stream-all threshold follows the prompt chunk the expert cache can
  lend — 4096 against the link's 8192; 2,158 tok/s without them on this build); 36K prefix-reuse decode **88.9 tok/s**
  vs 70.5; 4096-token decode **83.0–84.2 tok/s** vs 76.4; **64K prompt prefill 2,842–2,980 tok/s** back-to-back on the
  daily config (2,978–2,980 on a fresh server). Perplexity: slice A **7.1861** (IQ3, fused; 7.1698 on the MMQ path),
  7.2582 (NVFP4 repack), 7.3405 (stock `0.7` pack); 6-domain mean **3.0753** (gate ≤ 3.08).
- **Stock `0.7` packs run as they are, with 0 bytes written.** `hc_fp8` and the BF16 injection matrices are decoded to
  the `hc8` copies in RAM while the pack is read; `dense_i8` and the bit-plane `head_i8` are read natively. All three
  packs keep their size and mtime; the only writes are the engine's own ~21 KiB log (`v20_io.py`: 0.000 GiB).
- **85 hard machine-graded tasks** (`v3_tasks_hard.py`: 20 hard RE, 20 executed coding, 20 tool/schema stress, 15
  math/logic, 10 multi-hop 64K–96K) — **80/85 greedy, 75/85 seed 11** on the IQ3 pack; **80/85, 77/85** on the stock
  `0.7` pack. The original 42 machine-graded tasks with **`grammar: true`**: **42/42 greedy, 42/42 seed 11, 41/42
  seed 29** (one sampled miss on `re-02`; 42/42/42 on the `0.7.3-ada.6` build of this branch).
- **`grammar: true` works on Qwen tool calls.** The base carries the bare-type-union fixes (#2301 and `_text_kinds`),
  #2540 and the token-cap tool-call drop; on the `<parameter=P>VALUE</parameter>` markup a literal `</parameter>` inside
  a value is text unless the next tag follows, and an empty value takes the short close the parser already reads.
  `tool_choice: required` calls; `tool_choice: none` skips the call and reuses the prefix cache.
- **All 40 expert layers on the device-planned MoE tail.** The IQ3 pack's `IQ3_S` gate/up × `IQ4_XS` down layers (32–39)
  now have their tail kernels (`dec_moe_parity --a3b-gsq` bitwise equal, memcheck-clean).
- **`vision: dynamic` fits 6 GB** (warm-up sized for its own image; the pinned staging copy is released to the expert
  tier after warm-up and the first image stages the weights again from the pack).
- **Long context on 6 GB + 24 GB**: **524K** (`kv int8`, `kv-resident 32768`, `prefill 8192`) answered a 503,249-token
  needle (`AMBER-5521`), 799 tok/s prefill, 43 tok/s decode; **768K** (`kv k8v4`, `kv-resident 24576`, `prefill 4096`)
  answered a 703,873-token needle (`VIOLET-3317`) with an elastic-KV ceiling of **720,896 cells**; these two rows were
  measured on the `0.7.3-ada.6` build of this branch — `v0.8.0-ada.1` keeps the same elastic-KV arithmetic (the daily
  64K run and the 1M probe were re-run on it). **1M (1,048,576)** does not fit on 6 GB: the 1M config loads (21.2 s)
  and serves below the ceiling, and a prompt above it is refused with a clear error — requests are never truncated.
- **Windows / 6 GB hardening**: `hard_exit` (`TerminateProcess`) for abrupt exits, a Job Object with kill-on-close
  verified with `IsProcessInJob`, the RAM guard on a 10 s sustained floor, `/d1trimfile` + relative benchmark paths (no
  personal paths in any binary), **`cmd.exe` VT colour fix** (the engine turns on
  `ENABLE_VIRTUAL_TERMINAL_PROCESSING` at startup and the Python server falls back to plain text when a console refuses
  VT), the **Basaltere name** in the web UI, monitor, share cards, Salty's prompt and the OpenAPI / Swagger page titles,
  and the **daily RAM-floor tuning** (`ram-reserve-mib 768`, `resident-budget-gib 9.0`: 0.8.0's floor stays at 3.1 GiB
  with no file-cache keep, the 9.0 GiB RAM tier is placed in full and 2.1 GiB stays on the SSD → 64K prefill
  2,842–2,980 tok/s back-to-back, vs 2,525–2,834 when the old 1536 / 8.5 let the floor grow to 4.4–5.6 GiB and spill
  3.1 GiB to the SSD).

Daily example config (replace `model` and, if you have one, `expert-profile` with your own paths):

```json
{
  "version": 2,
  "models": [{
    "model": "models/Qwen4-35B-A3B-UD-IQ3_XXS-opt-v4.basalt",
    "alias": "qwen4",
    "kv": "int8",
    "kv-resident": 32768,
    "drafter": "dflash2",
    "spec": 4,
    "prefill": 8192,
    "max-context": 262144,
    "ple-io": "direct",
    "vram-reserve-mib": 256,
    "vision": "dynamic",
    "temperature": 1.0,
    "top-p": 0.95,
    "top-k": 20,
    "fit-max-tokens": true,
    "grammar": true
  }],
  "engine": {
    "resident-experts": true,
    "resident-budget-gib": 9.0,
    "ram-reserve-mib": 768,
    "checkpoint-pool-mib": 512,
    "eos-ids": 248046,
    "adapt-swaps": 12,
    "conversation-cache-mib": 0,
    "conversation-cache-disk-mib": 0,
    "release-vram-commit": true,
    "pool-workers": 9
  },
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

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
  docs/                     documentation (docs/ampere-sm86.md is the sm_86 port)
  README.md  LICENSE  THIRD_PARTY_LICENSES  CREDITS.md  RELEASE_NOTES.md
  requirements.txt
```

## Runtime requirements (exact PE imports)

- `basalt.exe` links the CUDA runtime **statically** and imports only `KERNEL32.dll`, `ADVAPI32.dll`, `dxgi.dll`, the
  MSVC runtime (`MSVCP140.dll`, `MSVCP140_ATOMIC_WAIT.dll`, `VCRUNTIME140.dll`, `VCRUNTIME140_1.dll`) and the Universal
  CRT (`api-ms-win-crt-*.dll`). `basalt-vision.exe`, `basalt-device.exe` and `basalt-bench.exe` import the same set
  without `dxgi.dll`.
- At run time the engine loads `nvcuda.dll` (**NVIDIA display driver**, CUDA 13 capable) and cuBLAS
  (`cublas64_13.dll`, `cublasLt64_13.dll` from the **CUDA 13 runtime**, beside the executable or on `PATH`).
  `basalt doctor` prints what is missing.
- Needs: Windows 10 1903+ / Windows 11 x64, a CUDA 13 driver, the CUDA 13 runtime's cuBLAS DLLs on `PATH`, the
  **Visual C++ 2015–2022 x64 Redistributable**, and a Python 3.11+ environment made from `requirements.txt`
  (`python -m venv .venv` then `pip install -r requirements.txt`). Video input optionally uses FFmpeg's
  `avformat-*.dll` when present; it is not shipped.

Run: `bin\basalt.exe serve --config basalt_config.json` (the web UI is `http://127.0.0.1:8080`, the API under `/v1`).

## Verified binaries

- `cuobjdump --list-elf`: `basalt.exe` **127/127 `sm_86`**, `basalt-vision.exe` **2/2 `sm_86`**,
  `basalt-device.exe` **1/1 `sm_86`**; `basalt-bench.exe` host-only.
- `strings -a` across the four executables: no `BasaltWork`, `LOCALSTRATA`, `C:\Users` or user name.
- 0 bytes written beside any of the three packs (the engine's own log only).
- The exact SHA-256 of each executable and of this archive is in the release's `SHA256SUMS.txt` and appended to the
  release notes; `dist/SHA256SUMS.txt` in the release build holds the same values.

## Untested matrix (honest)

- **Linux on the `0.8.0` base**: the `sm_86` delta is host-side plus device code with no platform branch
  (`enable_console_vt` is a no-op there), but every measurement above is from Windows; Linux was not exercised live.
- **Multi-GPU / peer GPUs** (`gpu-mode peer`, the `sm_86`/`sm_80` expert tiers): not tested here (one 6 GB card).
- **Non-Qwen4 models**: the other eight architectures compile and their CPU/parity tests run, but no live weights for
  them were loaded on this card. `deepseek41` is left out of a below-`sm_90` build automatically (its attention index
  needs thread-block clusters).
- **Video**: needs FFmpeg shared libraries that are not shipped.
