# Credits

Basaltere is a fork, and nearly all of its code belongs to someone else. This file says who, and where each licence lives.
The full licence texts are in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES); the project's own is [LICENSE](LICENSE) (MIT).

## The line this fork comes down

| Project | Author | Licence | What is here from it |
| --- | --- | --- | --- |
| [Basalt](https://github.com/jesdga95/basalt) | jesdga95 and contributors | MIT | The engine, in full: the `0.12.0` line this fork is built on, its loader, expert tiers, kernels, server and documentation. `LICENSE` is Basalt's. |
| [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) | KurrynDev13 | MIT (inherited) | The `0.12.0-ada.3` line (main through `f0a841c90`) this fork builds on: the Ada (`sm_89`) port, the hybrid MoE, unified `--adapter` support for LoRA adapters and control vectors, DFlash 2 and DFly2.1 drafting, CUDA graphs, QSA decode and segment attention, elastic KV with `kv-resident host|auto`, resident RAM tiers, Muse Glimmer 1.5, Hy4.1-flash, opt-in ZHA attention, `--no-ui`, prompt progress on `/v1/responses`, discrete-GPU prefill slicing, the register-held GDN commit, EXL3 byte permutes, the Mistral 5 GDP scans, the STQ prompt tile slots, the two-stage `Q6_K` head, and the start-log and web-UI work. |
| [Basalt-Ampere](https://github.com/dunkman/Basalt-Ampere) / Basalt-RTX40 | dunkman, FahadAlAlawi | MIT (inherited) | The Ampere (`sm_86`/`sm_80`) work below Blackwell this release takes named fixes from (listed under "Cherry-picked fixes" below). |

## Cherry-picked fixes in v6.1

This release is a linear history on `Basalt-Ada` `v0.12.0-ada.3` (`f0a841c90`): no merge commits, and every commit taken from
another branch was cherry-picked individually with its original author and a `(cherry picked from commit ...)` trailer.

From [dunkman/Basalt-Ampere](https://github.com/dunkman/Basalt-Ampere) (`ampere-sm86` line):

| Commit | Change |
| --- | --- |
| `fb32b5bcd` | `f16_gemm`: the FP16-accumulate wide product runs on `sm_89` and later only, leaving sub-`sm_89` builds to cuBLAS |
| `95413ef7d` + `75c1422bb` | resident NVFP4 chunked prefill with INT8 activations and an FP16 group-middle product (`group_h_f16`) |
| `d468a9d30` | `hc_bf16` beside the FP8 tap on sub-`sm_89` builds, and the `sm_89` guard on the MXFP8 sector test |
| `d1bc0c659` | a misspelled parameter tag no longer corrupts the parameter before it |
| `353371a61` | a slot landed by a split-pipeline drain is backed before its next window |
| `46a63a601` | the server log stream survives a lone UTF-16 surrogate |
| `5354ecede` | a Mistral 5 MTP block's key/value rows are FP8, as the documentation says |
| `726759008` | no L2 hyper-connection slicing when the weights or the minimum slice already exceed L2 |
| `fd0a35815` | the two-stage Q6_K head takes 2,048-wide rows |
| `06d4e7c80` | DFlash 2 scores its drafts with the two-stage Q6_K head |
| `7980cfbf0` | NVFP4 cache rows decode with E2M1 byte permutes and an in-lane Hadamard, bitwise identical to the previous decoder (new in v6.1) |

From [jesdga95/basalt](https://github.com/jesdga95/basalt) (pull requests merged after `0.12.0`):

| Commit | Pull request | Change |
| --- | --- | --- |
| `c8a9a064b` | #5351 | the loan return's wait is counted as prompt time |
| `23ee62316` | #5350 | an expert whose copy to a card failed is not used |
| `e778bed7a` | #5350 | a copy the driver refused is not published |
| `a8da0d5a8` | #5350 | a refused fetch or gap mark fails the tier |
| `2b34e6abe` | #5350 | the tier says why `fetch()` waits for its copies after a refused event |
| `bbd2107c7` | #5350 | the refused second-card piece path is tested through `issue_peer()` |
| `9e1897728` | #5350 | the refused second-card piece test has room for a token's experts |
| `e29b377b9` + `8864017cc` | #5349 | lazy kernel loading stays on when the experts are larger than the card |
| `df34721e0` | #5349 | keep lazy kernel loading when the experts are larger than the card |
| `df7a43ccb` | #5349 | the CLI skips the read-beside probe when kernel loading is set explicitly |
| `3f0d40d70` | #5363 | transient disk-tier park refusals are classified as retryable |
| `1e691cc96` | #5363 | the disk-tier park case is skipped when the temp volume is below the store floor |
| `7cf66b35b` | #5662 | the signed NVFP4 single-token CPU rows consume each decoded row instead of staging both decoded blocks on MSVC (new in v6.1) |
| `af3b3e117` | — | the BF16 prefill chunk stays whole when even its minimum slice exceeds L2 (new in v6.1) |
| `41c92ebc0` | — | DMTP activation storage reduced and the duplicate BF16 drafter weights dropped (new in v6.1) |

Already in `0.12.0-ada.3`, so not carried again by this rebase: `9a628b29b` (the two-stage Q6_K head, dunkman `#176`),
the per-request VRAM commit sweep, `51d457002` (#5359, the server sizes parked Qwen4 state before growing the destination
KV), `0909f0789` (#5363, idle conversations that can never be parked are dropped under sustained expert pressure), and
the L2 read-ahead below `sm_90` (`l2_read.cu` with its `L2Ranges` helpers), which `0.12.0-ada.3` ships with its
`read_ahead_half` extension.

## Basaltere's own work on this line

The `sm_86` port of the `0.10.0` line in v4.0–v4.2, the low-VRAM, KV and QSA features of v5.0–v5.4 and the v6.0–v6.1
engine work are Basaltere's own:

- Ampere builds from one tree (`-DCMAKE_CUDA_ARCHITECTURES=86`, optional `-DPEER_AMPERE=ON` for `sm_80` peer kernels), software
  E4M3 conversion where Ampere has no FP8 tensor cores, and safe `< sm_90` gating of the paths that need them.
- The fused INT8 v2 prompt kernels, and the fused-versus-MMQ prompt plan that follows the live expert cache (`--fused-prefill`).
- The in-RAM 8-bit copy of hyper-connection rows stored as E4M3, so an NVFP4 pack loads with no repack and no writes.
- The low-VRAM and constrained-RAM behaviour: paged-card physical free-VRAM sizing for the expert cache and KV room, the
  per-request VRAM commit sweep, the prompt-loan clamp, explicit `--vram-reserve-mib` down to `0 MiB`, `--release-vram-commit`,
  and the spill-plan sizing for Inkling 2.
- `--kv-disk` for rotated 4-bit KV (`nvfp4`), `--kv-xpool`, `--qsa-top-k`, `--qsa-tail-mode` and `--expert-residency`, all
  opt-in and off or auto by default.
- The 64-row peer expert window with its EXL3 staging in dynamic shared memory.
- Partial host-VMM pinning: a resident RAM complement larger than the adapter's mapping budget registers up to the driver's
  page-lock budget slice by slice and keeps only the remainder pageable.
- Graceful `POST /shutdown`, Windows console VT setup, the Basaltere web-UI and OpenAPI branding, and `tools/qwen4_optimize.py`.

## Ported fixes and reviewers

Ported fixes from Basalt-Ada pull requests #74 (Oscar) and #82 (FloStyleHome) are listed in the older release notes. The
expert-tier, prompt and serving reviews that the v6.0 and v6.1 ports rely on came from the Basalt-Ada and Basalt-Ampere
maintainers named in the tables above.

## Licences

Everything here is MIT or Apache-2.0 as recorded in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES): Basalt and Basalt-Ada (MIT),
Strata (MIT), Infernix (Apache-2.0), ggml and llama.cpp (MIT), NInfer (Apache-2.0), LatentPort (Apache-2.0), plus the model
licences of the packs themselves.
