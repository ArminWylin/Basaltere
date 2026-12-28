# Credits

Basaltere is a fork, and nearly all of its code belongs to someone else. This file says who, and where each licence lives.
The full licence texts are in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES); the project's own is [LICENSE](LICENSE) (MIT).

## The line this fork comes down

| Project | Author | Licence | What is here from it |
| --- | --- | --- | --- |
| [Basalt](https://github.com/jesdga95/basalt) | jesdga95 and contributors | MIT | The engine, in full: the `0.10.0` line (`v0.10.0`) this fork is built on, its loader, expert tiers, kernels, server and documentation. `LICENSE` is Basalt's. |
| [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) | KurrynDev13 | MIT (inherited) | The `0.10.0-ada.2` line (main through `349ca9f79`) this fork builds on: the Ada (`sm_89`) port, the hybrid MoE, DFlash 2 drafting and CUDA graphs, QSA decode/segment attention, elastic KV with `kv-resident`, resident RAM tiers, Muse Glimmer 1.5, opt-in ZHA attention, router/MoE geometry fixes and the start-log/WebUI work. Most of what makes a 35B-A3B model run on a consumer card is this project. |
| Basalt-Ampere / Basalt-RTX40 | dunkman, FahadAlAlawi | MIT (inherited) | Prior art for running this engine below Blackwell, and the review notes this fork's deferred-commit and split-GPU audit came from. |

Basaltere's own contribution on this line is the `sm_86` port of the `0.10.0` line (`v0.10.0-ada.2`) in v4.0–v4.2, including the Muse Glimmer 1.5 `sm_86` build/converter coverage, the DFlash 2 rounding parity fix, elastic-KV prompt-chunk recovery, the post-0.10 expert-tier, Mistral 5 KV-growth and serving fixes, beside the Fused INT8 v2
prompt kernels for the IQ3 pack's down rows and the stream-all threshold that follows a small card's prompt chunk,
the in-RAM E4M3-to-8-bit hyper-connection reader for a stock `0.7` pack, the 6 GB vision / Windows hardening
(`vision: dynamic` staging release, `cmd.exe` VT colour fix, explicit low `--vram-reserve-mib` on paged drivers
with a 700 MiB unset default, WDDM-aware Inkling 2 free-memory planning), the `sm_86` GDN one-row commit fix, Qwen grammar short-empty-close and tool-call parser
fixes, `IQ4_XS` down projection and mixed IQ gate/up pairs in the device-planned MoE tail, the `deepseek41` cmake
exclusion below `sm_90`, the Inkling 2 Mini mixed-quant GGUF converter support, the F16 vision projector conversion,
the graceful `POST /shutdown` endpoint and the verified upstream parser/tokenizer/converter fixes listed in
[docs/ampere-sm86.md](docs/ampere-sm86.md). Ported fixes from Basalt-Ada PRs #74 (Oscar) and #82 (FloStyleHome),
Basalt-Ampere PR #14 (palashj3) and Basalt-RTX40 PRs #33/#40/#44 (FahadAlAlawi, lededev) are credited there.

## Ported fixes credited

The v5.4 pass ports small fixes from [Basalt](https://github.com/jesdga95/basalt) and
[Basalt-Ampere](https://github.com/dunkman/Basalt-Ampere), each keeping its upstream author: Jay Rodge
(`71315698d`, `7a3e85348`, `1c11b9601`, `44f35f2d3`, `09ba19058`, `8f17a38f0`, `ba78c5dfd`, `8a972083a`),
Lil' Sassy (`dd8829666`), Duncan (`da76a6703`), Marc Sterenseher (`ba78c5dfd`), leoncjgjk (`d0edd5e7d`),
jemo19 (`16c67cbae`), Chiconey (`87fe6db86`), florian862-art (`06a21ed7b`), jhumbo (`32c94d56b`), gdrv (`95e713ec6`).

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
