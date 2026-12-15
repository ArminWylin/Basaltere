# Example configurations

Start with `bin/basalt serve --config basalt_config.json`. Model paths are relative to the config file; every other key is
an engine flag without its `--`, under `"engine"` (or on a model entry, where it belongs to that model). Settings:
[configuration](index.md). The knobs this page spends the most time on are listed in
[the tier knobs](#the-tier-knobs) below.

> **Copy these, do not commit them.** A config names a pack on your disk and the RAM your box has. `basalt_config*.json`
> is in `.gitignore` on purpose.

## The tier knobs

The engine is a three-tier expert store: VRAM → pinned system RAM → NVMe SSD. Four numbers decide where the line between
the tiers falls, and each one is a different resource:

| Key | What it spends | How to pick it |
| --- | --- | --- |
| `resident-budget-gib` | system RAM | The most experts the RAM tier holds, hottest first. Raise it until the start log's `ram ... RAM copy <=` figure stops warning, then stop: past that the RAM is needed by the page cache and CUDA's own host allocations. |
| `pin-budget-gib` | page-locked RAM | Overrides the pin allowance the driver reports (DXGI non-local on Windows). On a 6 GB laptop card that allowance is 8.5–11 GiB, which is less than the RAM you have. Set it to what you know is safe, e.g. `17` of 24 GiB. |
| `ram-reserve-mib` | system RAM left free | The floor the serving RAM guard holds. Raising it makes the engine give experts back before Windows starts paging; lowering it fits more experts. 1536 is the verified value on 24 GiB. |
| `checkpoint-pool-mib` | page-locked RAM | The pool every slot's conversation checkpoints share (default 4096). On 6 GB / 24 GiB, 256 leaves the RAM to experts and reads a long system prompt again instead of keeping it. |
| `adapt-swaps` | PCIe traffic | Experts one adaptive round moves into VRAM. `0` freezes the tier, a small number (12) keeps the per-request cost of a round down on a card that is already full, the default (96) catches up fastest. |
| `kv-resident` | VRAM ↔ pinned RAM | Cells of KV held in VRAM; the rest stream. With `parallel`, every slot streams its own K/V this way. `32768` is what fits beside a full expert cache at 6 GB. |
| `eos-ids` | nothing | The pack's end-of-turn token(s). A pack whose vocabulary names none must be given one; `248046` is Qwen4's. |

`"kv": "int8"` stores the KV cache as int8 (half of fp16, lossless in practice for this model), `"q4_0"` is 4-bit after a
rotation, and `"k8v4"` keeps K int8 and V 4-bit — the cheapest, for the longest contexts. `--kv-resident` is not
compatible with `k8v4`.

## Tier 1 — 6 GB VRAM, 24 GB RAM (verified)

This is the configuration in [the README](../../README.md#verified-benchmarks): 2,227–2,277 pp, 59–72 tg depending on draft
acceptance, nothing written beside the pack, 262K context, dynamic vision.

```json
{
  "version": 2,
  "models": [
    {
      "model": "models/Qwen4-35B-A3B-UD-IQ3_XXS-opt.basalt",
      "alias": "qwen4",
      "kv": "int8",
      "kv-resident": 32768,
      "drafter": "dflash2",
      "spec": 4,
      "prefill": 8192,
      "max-context": 262144,
      "expert-profile": "profiles/qwen4exp-40x256.prof",
      "ple-io": "direct",
      "vram-reserve-mib": 256,
      "vision": "dynamic",
      "temperature": 1.0,
      "top_p": 0.95,
      "top_k": 20,
      "min_p": 0.0
    }
  ],
  "engine": {
    "resident-experts": true,
    "resident-budget-gib": 8.5,
    "pin-budget-gib": 17,
    "file-cache-floor-mib": 0,
    "post-plan-host-mib": 1024,
    "ram-reserve-mib": 1536,
    "checkpoint-pool-mib": 256,
    "eos-ids": 248046,
    "adapt-swaps": 12,
    "conversation-cache-mib": 0,
    "conversation-cache-disk-mib": 0,
    "release-vram-commit": true,
    "pool-workers": 9,
    "fit-max-tokens": true
  },
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

What the numbers are for: `8.5` GiB of RAM tier beside `17` GiB of pin budget keeps the whole `IQ3_XXS` pack off the
SSD; `256` MiB of checkpoint pool and `0` conversation caches put every spare MiB into experts; `pool-workers: 9` is two
fewer than the physical cores, which is where the CPU expert kernels stopped scaling here; `vram-reserve-mib: 256` is the
smallest the kernels accept and the elastic KV takes it back as context grows.

## Tier 2 — 8–12 GB VRAM, 32 GB RAM

The same shape with the room a bigger card and more RAM give you: a bigger pack (`NVFP4` or `UD-Q4_K_XL`), more RAM tier,
a larger checkpoint pool, and the adaptive tier left at its default so it can use the spare VRAM.

```json
{
  "version": 2,
  "models": [
    {
      "model": "models/Qwen4-35B-A3B-NVFP4.basalt",
      "alias": "qwen4",
      "kv": "int8",
      "kv-resident": 65536,
      "drafter": "dflash2",
      "spec": 4,
      "prefill": 8192,
      "max-context": 262144,
      "vram-reserve-mib": 700,
      "vision": "dynamic",
      "temperature": 1.0,
      "top_p": 0.95,
      "top_k": 20
    }
  ],
  "engine": {
    "resident-experts": true,
    "resident-budget-gib": 14,
    "pin-budget-gib": 24,
    "post-plan-host-mib": 2048,
    "ram-reserve-mib": 2048,
    "checkpoint-pool-mib": 1024,
    "eos-ids": 248046,
    "release-vram-commit": true
  },
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

Not measured here — this box has 6 GB and 24 GiB. Start from these values, then read the start log:
`placed ram`, `RAM copy <=` and the `experts on SSD` warning say how much of the pack is still cold.

## Tier 3 — 24 GB VRAM, 64 GB RAM

Enough RAM for the whole pack and enough card for a large KV cache: no SSD path, no adapt rounds needed.

```json
{
  "version": 2,
  "models": [
    {
      "model": "models/Qwen4-35B-A3B-UD-Q5_K_XL.basalt",
      "alias": "qwen4",
      "kv": "int8",
      "drafter": "dflash2",
      "spec": 8,
      "prefill": 16384,
      "max-context": 524288,
      "vram-reserve-mib": 1024,
      "vision": "dynamic"
    }
  ],
  "engine": {
    "resident-experts": true,
    "resident-budget-gib": 24,
    "pin-budget-gib": 48,
    "post-plan-host-mib": 4096,
    "ram-reserve-mib": 4096,
    "adapt-swaps": 0,
    "eos-ids": 248046
  },
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

## A stock 0.7 `NVFP4.basalt`, untouched

A `0.6`/`0.7` pack is read as it lies: `pack_compat07.cpp` materializes the `dense_i8`, `head_i8` and `hc_fp8` forms in
memory at open (see [Ampere `sm_86`](../ampere-sm86.md#loading-a-07-pack-without-repacking-it)). Nothing is written
beside the pack, so there is nothing to run first:

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen3.8-Flash-Next-NVFP4.basalt", "alias": "qwen4", "kv": "q4_0", "max-context": 262144 }],
  "engine": { "resident-experts": true, "resident-budget-gib": 8.5, "eos-ids": 248046 },
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

The first load converts into a validated cache under `~/.cache/basalt`; a second load of the same pack reads it back
instead of converting again, and writes nothing.

## Generating an expert profile

The `expert-profile` names which routed experts sit where. Without one the engine uses `data/profiles`' own profile for
the model, which is a decent default; with one, place it yourself:

```powershell
# let the run learn it: written on QUIT and every 10 minutes
.\bin\basalt.exe serve models\Qwen4-35B-A3B-UD-IQ3_XXS-opt.basalt `
  --expert-profile-save profiles\qwen4exp-40x256.prof --port 8080
```

`40x256` in the name is the shape: 40 MoE layers × the 256 hottest experts per layer. A larger shape (`48x512`) claims
more of the cache for fewer layers; on a 6 GB card it ends up evicting more than it helps.

## Shrinking an `IQ3_XXS` pack

The `0.5.7` single-GPU loader holds the hyper-connection down-matrices as the `hc8` copies, so the BF16 copies in a pack
are dead weight (679 MiB in this model). Drop them, and optionally graft the vision sections from another pack:

```powershell
python tools\convert\pack_shrink_iq3.py `
  --in models\Qwen4-35B-A3B-UD-IQ3_XXS.basalt `
  --out models\Qwen4-35B-A3B-UD-IQ3_XXS-opt.basalt `
  --vision-from models\Qwen4-35B-A3B-NVFP4-v3.basalt
```

The result is a **single-GPU** pack: a `--gpu-mode split` run keeps the BF16 form by design and would find zeroed rows.

## Several models, and other shapes

A GPU and a smaller second card as a peer expert tier: `"gpu": "0,1"`, `"gpu-mode": "peer"`, and `"vision": 1` to run the
encoder on the second card too. A low-VRAM card: `"max-context": 65536`, `"kv": "q4_0"`, `"vram-reserve-mib": 1024`.
Several models behind one server: [models and the router](models.md). `"relaxed-drafting": 0.5` on an entry trades
exactness under sampling for speed ([precision](../precision/qwen38-flash-next.md#relaxed-drafting)).
