# Building and testing

The build commands are in the [README](../README.md#option-b--build-from-source). Windows: [platforms](platforms.md).
What a build is for: [Ampere `sm_86`](ampere-sm86.md#1-one-build-one-compute-capability).

**The compute capability is chosen at configure time** and is one value, `86`, `89`, `120` or `121`:

```sh
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=86 -DBASALT_MODELS=qwen4exp
```

It sets `BASALT_CUDA_CC`, which every architecture gate, kernel choice and message reads. `cuobjdump --list-elf bin/basalt`
should report only that capability. A build below `sm_90` leaves `deepseek41` out (its attention index needs thread-block
clusters) and gates the FP4 expert stage and `cp.async.bulk.prefetch` read-ahead off; the configure and the start log say so.

> **Visual Studio and `.cu` header dependencies.** MSBuild's CUDA integration does not track headers for `.cu` sources, so an
> edit to a `.cuh` can leave a stale object behind. Touch the affected `.cu` files or build with `--clean-first`. Ninja and
> `make` track them.

## What is in the repository

- `src/`, `include/`: the engine (`basalt`, `basalt-bench`, `basalt-probe`, `basalt-vision`).
- `serve/`: the Python server with the OpenAI and Anthropic API and the stats page.
- `tools/`: the converter (`tools/convert/convert.py`), the `.basalt` reader (`model_file.py`), the quality suite (`quality_suite/`), the wikitext KLD gate (`ppl_gate.py`), the
  greedy-identity check and the tokenizer.
- `tests/`: parity and unit tests. `data/`: expert profiles (`data/profiles`) and benchmark fixtures (`data/bench`).

The build fetches nothing. The ggml and llama.cpp parts Basalt uses (quantization formats, CPU dot products, MMQ) are in `src/` and
`include/basalt/ggml/`, under the MIT licence in `THIRD_PARTY_LICENSES`.

`-DWERROR=ON` makes project warnings errors (CI sets it on Linux).

## Building only some models

`-DBASALT_MODELS=<ids>` is a semicolon list of architecture ids, or `all`, which builds every model, including any added later. The option is required: a configure that leaves it out stops and says so. A model left out is not compiled at
all: its C++ and CUDA sources, its kernels and its tests are skipped, which is most of the build time for DeepSeek.

| Model | Id |
| --- | --- |
| Qwen3.8-Flash-Next | `qwen4exp` |
| DeepSeek-V4.1-Flash | `deepseek41` |
| Qwen3.8-27B | `qwen35` |
| Qwen3.6-35B-A3B-MTP | `qwen35moe` |
| Hy4-flash | `hy4flash` |
| Inkling 2 Mini | `inkling2` |
| ERNIE-5.5-Flash | `ernie55` |
| Gemma 4 | `gemma4` |
| Ling-3.2-Air | `bailingmoe3` |

Which of them a `sm_86` build contains, and which are verified: [the model matrix](../README.md#model-status).

```sh
cmake -S . -B build -DBASALT_MODELS=qwen4exp                  # Flash-Next only
cmake -S . -B build -DBASALT_MODELS=deepseek41                # DeepSeek only
cmake -S . -B build -DBASALT_MODELS=qwen35                    # the 27B only
cmake -S . -B build -DBASALT_MODELS=hy4flash                  # Hy4-flash only
cmake -S . -B build -DBASALT_MODELS=inkling2                  # Inkling 2 Mini only
cmake -S . -B build -DBASALT_MODELS=ernie55                   # ERNIE-5.5-Flash only
cmake -S . -B build "-DBASALT_MODELS=qwen4exp;deepseek41"     # a list; quote the semicolon
```

An unknown id, an empty value or no value stops the configure and names the valid ids. A pack of a model the build left out fails at load with
`architecture is 'deepseek41', a Basalt model this build left out (built with BASALT_MODELS=qwen4exp); rebuild with cmake
-DBASALT_MODELS="qwen4exp;deepseek41;qwen35" to load it`. The value is kept in the build folder's cache: to change it, pass the option again (`-DBASALT_MODELS=all` goes back to every
model).

## Tests

Configure with `-DBUILD_TESTING=ON`, build, and run `ctest --test-dir build`.

- Kernel parity tests need the GPU. `expert_parity` and `pool_test` use a synthetic fixture; `--file experts.bin` checks real blobs.
- Server tests: `python -m unittest discover -s serve/tests -t .` after `pip install -r requirements-test.txt`.
- Tokenizer parity: register `tokenizer_parity` with `-DBASALT_TOKENIZER_DIR=<a pack's tokenizer/ directory>`.

`basalt-bench` reads its prompts from `data/bench` (run from the repository root, or pass `--fixtures DIR`).
