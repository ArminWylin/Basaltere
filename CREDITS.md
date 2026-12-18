# Credits

Basaltere is a fork, and nearly all of its code belongs to someone else. This file says who, and where each licence lives.
The full licence texts are in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES); the project's own is [LICENSE](LICENSE) (MIT).

## The line this fork comes down

| Project | Author | Licence | What is here from it |
| --- | --- | --- | --- |
| [Basalt](https://github.com/jesdga95/basalt) | jesdga95 and contributors | MIT | The engine, in full: the `0.8.0` line (`v0.8.0`) this fork is built on, its loader, expert tiers, kernels, server and documentation. `LICENSE` is Basalt's. |
| [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) | KurrynDev13 | MIT (inherited) | The `0.8.0-ada.1` line (main through `985cb8031`) this fork builds on: the Ada (`sm_89`) port, the hybrid MoE, DFlash 2 drafting, QSA decode/segment attention, elastic KV with `kv-resident`, resident RAM tiers, and the start-log/WebUI work. Most of what makes a 35B-A3B model run on a consumer card is this project. |
| Basalt-Ampere / Basalt-RTX40 | dunkman, FahadAlAlawi | MIT (inherited) | Prior art for running this engine below Blackwell, and the review notes this fork's deferred-commit and split-GPU audit came from. |

Basaltere's own contribution on this line is the `sm_86` port of `0.8.0`, the fused int8 v2 prompt kernels for the
IQ3 pack (`IQ3_S`/`IQ4_XS` down rows, +30 % 36K prefill), the in-RAM `hc_fp8` → `hc8` reader for a stock `0.7` pack,
the 6 GB vision / Windows hardening (including the `cmd.exe` VT colour fix and the RAM-floor tuning of the daily
config), the Qwen grammar fixes that let `grammar: true` pass the tool suite, the `IQ4_XS` down projection in the
device-planned MoE tail, the `deepseek41` cmake skip below `sm_90`, the 524K/768K long-context presets, the `spec: 8`
decode window and `nvfp4` KV 524K-context tuning, and the Inkling 2 Mini mixed-quant GGUF converter support described
in [docs/ampere-sm86.md](docs/ampere-sm86.md).

## Vendored and derived code

| Project | Author | Licence | Where |
| --- | --- | --- | --- |
| [Strata](https://github.com/Niko1221/Strata) | Niko1221 and contributors | MIT | Code foundations throughout the engine |
| [Project Maya](https://github.com/mw00/project-maya) | Peasant Smith and contributors | MIT | DeepSeek-V4.1 cache roundings, in `src/models/deepseek41/kernels/cache_rows.cuh` |
| [ggml](https://github.com/ggml-org/ggml) / [llama.cpp](https://github.com/ggml-org/llama.cpp) | The ggml authors | MIT | Quantization formats, CPU dot products, MMQ, in `include/basalt/ggml/` and `src/prefill/mmq/` |
| [stb_image](https://github.com/nothings/stb) | Sean Barrett | MIT / public domain | `src/vision/stb_image.h` |
| [Infernix](https://github.com/Wallawalla47/Infernix) | Wallawalla47 and contributors | Apache-2.0 | Ported kernel and serving work |
| [ninfer](https://github.com/Neroued/ninfer) | Neroued | Apache-2.0 | Ported work |
| [ingine-batch](https://github.com/satellitedown/ingine-batch) | satellitedown | Apache-2.0 | Ported work |
| [PolyStrata](https://github.com/simplexai-labs/PolyStrata) | simplexai-labs | see upstream | The WDDM NVML free-VRAM fold and `--release-vram-commit` |
| FFmpeg | The FFmpeg project | LGPL/GPL, **not shipped** | Only declarations in `include/basalt/vision/ffmpeg_abi.hpp`; the shared libraries are loaded at run time if you have them |
| ERNIE-5.5-Flash-Preview, DeepSeek-V4.1-Flash | Baidu, DeepSeek | Model licences, **not shipped** | Tokenizer and chat-encoding details implemented from the published reference |

No model weights are in this repository, and none are redistributed by it. The converts in `tools/convert/` read weights you
already have.

## Models and quantizations

The numbers in the README come from weights nobody here wrote: [Qwen](https://huggingface.co/Qwen),
[Unsloth](https://huggingface.co/unsloth), [bartowski](https://huggingface.co/bartowski),
[NVIDIA](https://huggingface.co/nvidia), [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2),
[inclusionAI](https://huggingface.co/inclusionAI), [DeepSeek](https://huggingface.co/deepseek-ai),
[Tencent](https://huggingface.co/tencent), [Baidu](https://huggingface.co/baidu), [Google](https://huggingface.co/google),
Thinking Machines Lab, [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4) and
[z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2).

## Upstream's own support links

The web UI's heart button, `.github/FUNDING.yml` and `assets/donate/` point at **Basalt's** author, not at this fork. They
are kept because the work they support is the work this fork is built on.
