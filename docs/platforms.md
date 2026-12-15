# Platforms

Linux x64 and Windows x64 with one NVIDIA GPU of compute capability **8.6, 8.9, 12.0 or 12.1** — Ampere, Ada Lovelace or
Blackwell — and Linux Arm64 with the integrated Blackwell GPU (sm_121) of the DGX Spark, described in [arm64](arm64.md). A
build is for exactly one of those four: it is chosen at configure time with `-DCMAKE_CUDA_ARCHITECTURES` and nothing else
spells the number (see [`docs/ampere-sm86.md`](ampere-sm86.md#1-one-build-one-compute-capability)).

**What this fork verifies:** Windows x64 and Linux x64 on `sm_86`, end to end. The other three capabilities build from the
same source, and the CPU tests run on each in upstream's CI; the GPU paths below `sm_90` are this fork's work and `sm_86`
is the one with recorded runs on both OSes.

Two families of kernel cannot exist below `sm_90`: the FP4 / block-scaled tensor-core expert stage (gated off) and
thread-block clusters (DeepSeek's attention index, which a `sm_86` configure leaves out with a `STATUS` line naming why).
The `cp.async.bulk.prefetch.L2` read-ahead is guarded: below `sm_90` a `__ldcg` read is the read-ahead instead.

| | Linux | Windows | Linux Arm64 |
| --- | --- | --- | --- |
| OS | x86-64, AVX2 (AVX-512 used when present) | Windows 10 1903+ x64 | Armv8.2 with the dot product, an integrated sm_121 GPU |
| Compiler, build | GCC 13+, CMake 3.24+ | MSVC 19.44 (VS 2022), CMake 3.24+, Ninja | GCC 13+, CMake 3.24+ |
| CUDA, Python | 13, 3.10+ | 13, 3.10+ | 13, 3.10+ |
| Verified by this fork | **`sm_86`, end to end** | **`sm_86`, end to end** | build only |

## Linux x64 verification

The same 6 GB / 24 GB machine and `IQ3_XXS` pack on Linux 7.3, GCC 16.2, CUDA 13.4, packs on `ntfs3` with `--ple-io direct`:

- **Build:** `-DCMAKE_CUDA_ARCHITECTURES=86 -DBASALT_MODELS=all -DBUILD_TESTING=ON`; 139/139 `sm_86` cubins in
  `basalt`, 2/2 in `basalt-vision`.
- **Live:** 4.2 s engine load; 37,081-token prefill at 2,092 tok/s; decode 67.5 tok/s at 76% draft acceptance; short warm
  prompts 63–65 tok/s.
- **Quality:** slice A PPL **7.171260166978** against Windows' 7.176297298421 (−0.07%, 7,999 tokens).
- **Packs:** `O_DIRECT` works on `ntfs3` (aligned reads; 9.13 GB read unbuffered at load). The IQ3 pack and the stock
  `0.7` NVFP4 pack both load with **0 bytes written** beside them and no conversion cache.
- **Suites:** CTest `cpu` **135/136** (1 skip); CTest `gpu` **131/163** (15 skipped, 17 failed); `serve/tests`
  **1589/1600** (7 skipped, 4 failed). The CTest failures are the `sm_120` FP4/FP8/MXFP8 gates, the Inkling-2 and
  Gemma-4 NVFP4 parities, GQA's frozen `sm_120` hashes, the 6 GB `gdn_chunk_parity` OOM, `mixed_gu_parity`'s coverage
  check, `adapter_builtin_test`'s host registry, `hy4flash_dfly_parity`, and `dec_moe_parity_kq`'s own late-landing tag
  race (its combined output is bitwise equal). The four `serve/tests` failures are the pre-existing budget-wrap cases.

## Release archives

Basaltere's release carries `basaltere-vX.Y.Z-win64-sm86.zip`: `bin/` (`basalt.exe`, `basalt-vision.exe`,
`basalt-bench.exe`, `basalt-probe.exe`), `serve/`, `tools/` (what the server imports), `data/`, `docs/`, `requirements.txt`,
`README.md`, `LICENSE`, `THIRD_PARTY_LICENSES`, `CREDITS.md` and `RELEASE_NOTES.md`. It holds no CUDA libraries and no
Python environment. Needs:

- An NVIDIA driver of the R580 branch or newer. The Windows binaries are built with CUDA 13.4; NVIDIA publishes no Windows
  minimum since CUDA 13.0, so use a current driver there. The upstream notes about the R580 Linux minimum (580.95.05) and
  about 615 builds before 615.71.09 looping apply to Linux, which this fork does not ship a binary for.
- The CUDA 13 runtime libraries (cudart, cuBLAS) on the library path (`PATH` on Windows), and on Windows the
  **Microsoft Visual C++ 2015-2022 x64 Redistributable** (`MSVCP140.dll`, `VCRUNTIME140.dll`, `VCRUNTIME140_1.dll`).
- Python 3.10+ with the requirements in a `.venv` at the archive's top directory, which `bin/basalt serve` uses when it is there:

```sh
cd basaltere-vX.Y.Z-win64-sm86              # unzip the archive first
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

On Windows: `py -3 -m venv .venv` then `.venv\Scripts\pip install -r requirements.txt`. Then follow the README's quick start from the
model download on: `bin/basalt serve --config basalt_config.json`. `bin/basalt-bench` starts the `basalt` beside it and
reads the archive's `data/bench`.

## Container image

`Dockerfile` builds the engine, the server and the server's venv into one image on a CUDA 13 base: the release archive's tree,
with the venv already installed. Building it needs no GPU.

```sh
docker build -t basalt .
docker run --rm --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all \
    -v "$PWD/appdata/basalt:/data" -v "$PWD/models:/models" -p 8080:8080 basalt
```

`/data` holds `basalt_config.json` (v2; `tools/migrations/config_v1_to_v2.py` converts an older file) and takes the server's
folder per model under `~/.cache/basalt`, where `HOME` points: its engine log and, when the conversation disk tier is on, that
tier. A pack is read where it lies, so the packs go on `/models` and the config names them by their mount path
(`/models/<pack>.basalt`); paths in the config are relative to the config file. The entrypoint is
`basalt serve --config /data/basalt_config.json --host 0.0.0.0` and arguments after the image name follow it (`--api-key KEY`).
The served port is `server.port` (8080) and the mapped host port has to match it; `--gpu` names the cards the container sees.

Benchmark and quality numbers describe native runs, not the container.

## Platform code

OS code lives only behind the platform layer: [platform code](architecture/platform-code.md).

## FFmpeg for video

Video input loads FFmpeg's shared libraries at run time (libavformat, libavcodec, libavutil and libswscale of release 6, 7, 8 or 9; nothing
is linked or shipped). Linux: the distribution's runtime packages (`libavformat62` and its siblings on Ubuntu 26.04, `libavformat60`
on 24.04), found by the system loader. Windows: a shared FFmpeg build (`avformat-62.dll` for 8, `avformat-63.dll` for 9, and the rest, from gyan.dev or BtbN) beside
`basalt.exe` or in a `PATH` directory; the current directory is never searched. Without them video is off and the server says why.
GPU decoding needs an FFmpeg build with NVDEC (the distribution packages and the gyan.dev and BtbN builds have it); without it
frames decode on the CPU.

## Windows limitations

- Portable host registrations stay within the visible adapters' DXGI non-local allowances, leaving driver headroom.
  Whole-expert slices retain their own device aliases; the unregistered tail is locked in the working set.
  Qwen and DeepSeek's resident RAM tiers share CUDA host VMM when supported, with ordinary registration as the fallback.
  Allocation-backed pins stay in RAM across SLEEP/WAKE; the expert caches can still return their VRAM.
- Large pages need "Lock pages in memory" (Administrators). Without it the engine uses 4 KiB pages and says so at start.
- No shared arena files and no cgroup limits. `--ple-io direct` reads through the file cache.
- `basalt serve` runs the Python server as a child.
- A display-attached GPU can hit the driver's timeout (TDR). Raise `TdrDelay` under `HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers`.
- A card that drives the desktop has VRAM that moves between starts, so greedy output can differ run to run. Pin `expert-cache` and raise
  `vram-reserve-mib` for reproducible output.
- Quality is not measured on Windows, and there are no headline benchmark numbers for it. Report Windows problems as issues labelled `windows`.

## Building on Windows

From a Developer command prompt (or after `vcvarsall.bat x64`):

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DBASALT_MODELS=all
cmake --build build -j
ctest --test-dir build -L cpu -j 8 --output-on-failure
```

The executables land in `bin/` whatever the generator is (a Visual Studio generator would otherwise put them in `bin/Release`, away from `data/`).

`-DBASALT_MODELS` is required here as everywhere: `all`, or the ids of the models you want ([building](building.md#building-only-some-models)).

If tests fail to create fixtures, point `TEMP` and `TMP` into the build tree. CUDA 13.2+ headers need `/Zc:preprocessor`; the CMakeLists
passes it to nvcc's host compiler.

## Numerics across the two builds

The CPU expert kernel is compiled by MSVC on Windows and GCC on Linux. On one commit, `expert_parity` and `pool_test` give 0 failures
on both, and the pool output matches the serial run bit for bit.

Greedy tokens can differ across the builds. One build matches itself run to run, so the difference is the host compiler's CPU expert code. Slice A PPL has been run on both: **7.176297298421** on Windows and **7.171260166978** on Linux, 0.07% apart (not a same-session A/B). The full quality suite has not been run on either ([quality](precision/quality-suite.md)).
