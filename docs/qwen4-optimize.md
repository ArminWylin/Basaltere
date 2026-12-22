# Qwen4 configuration helper (`tools/qwen4_optimize.py`)

A portable Python helper that checks whether a Qwen4 `.basalt` pack fits this machine, audits the pack read-only, and
sweeps a small bounded set of configs to pick one. It never writes to the pack and refuses a context that cannot fit
instead of emitting a config the machine cannot back.

## Quick start

```bash
# 1. Validate, audit the pack and print the plan (no server starts)
python tools/qwen4_optimize.py --pack MODEL.basalt --context 262144 --plan-only

# 2. Probe a bounded grid (one server at a time on port 8080), print the table + trade-offs, then pick a row
python tools/qwen4_optimize.py --pack MODEL.basalt --context 262144 --sweep --out basalt_config.json

# 3. Non-interactive: save the recommended row, or a specific table row
python tools/qwen4_optimize.py --pack MODEL.basalt --context 262144 --sweep --auto --out basalt_config.json
python tools/qwen4_optimize.py --pack MODEL.basalt --context 262144 --sweep --pick 2 --out basalt_config.json
```

`--json` prints the plan or sweep report as one JSON object (it implies `--auto` unless `--pick` is given), and
`--hw-json FILE` feeds hardware readings from a file for tests and plan-only runs.

## What it does

1. **Pack validation and feasibility.** Opens the pack read-only, requires `general.architecture = qwen4exp`, reads
   the Qwen4 geometry (QSA layers, KV heads, head width, indexer size, context length) and estimates VRAM and RAM from
   conservative reference constants for Qwen4-35B-A3B (fixed VRAM overhead, reserve, expert-cache keep, KV and
   indexer/RoPE arena, streamed-KV host reservoir, expert-tier RAM floor). An infeasible context is refused with the
   largest context that fits and the KV format it suggests; no config is written.
2. **Pack audit (read-only).** Reports whether the pack carries DFlash 2 / MTP drafter sections, a vision `mmproj`
   tower, `hc8` vs legacy `hc_fp8` hyper-connections, and the expert quant mix/blob size, with conversion advice.
3. **Bounded sweep (`--sweep`).** Builds a base config plus one-axis variants (KV format, spec window, suffix draft,
   prefill chunk, kv-resident, pool workers, RAM reserve, resident budget), capped by `--max-configs` (default 12) —
   never a full Cartesian product. Each config starts one server at a time: it checks 0 MiB VRAM used and at least
   12 GiB free RAM first, loads the pack, runs a ~4096-token prompt probe (one completion token) and a reused-prefix
   decode probe (`128` tokens), samples peak VRAM/RAM, stops the server gracefully with `POST /shutdown`, checks 0 MiB
   VRAM afterwards, and confirms the pack file is unchanged.

## Sweep output and choosing a config

After the sweep the tool prints a comparison table (load seconds, prefill `pp`, decode `tg`, peak VRAM, post VRAM,
status; `*` marks the recommended row) and a plain-English trade-off summary:

- `int8` — best quality and the default KV when RAM fits.
- `nvfp4` — about 50% less host KV RAM than `int8` with a minor PPL dip; best for 512K+ contexts.
- `k8v4` — asymmetric K8/V4 (slower prefill); pushes the maximum context ceiling.
- `spec` / drafter notes — larger spec windows draft more tokens per window and help decode when acceptance is high;
  `spec 0` disables speculation for the lowest memory.
- Probe note — the probe is short; gaps under ~8% are noise. Below a 512K context the recommended default keeps
  `int8` when it fits unless `nvfp4` wins clearly.

The recommended row is the default in an interactive prompt:

```text
Pick config [1-N, default]:
```

Press Enter for the default, or type a row number. `--pick N` selects a row (1-based) without prompting and
`--auto` saves the recommended row (used automatically when stdin is not a terminal). A row that did not finish
cleanly (error, non-zero post VRAM) cannot be picked. The chosen config is written to `--out` (default
`basalt_config.json`), and the CLI line to run it is printed.

## Dual-GPU hint

The sweep runs one card only. For a second card, `basalt serve --gpu 0,1 --gpu-mode peer` can use a peer-capable
build for the expert tier, but dual-GPU peer operation is **not swept** by this tool: plan and re-tune it on two cards.

## Options

| Option | Meaning |
|---|---|
| `--pack PATH` | Qwen4 `.basalt` pack (else prompted when run in a terminal) |
| `--context N` | target `max-context` in tokens |
| `--plan-only`, `--dry-run` | validate, audit and print the grid; never start a server |
| `--sweep` | run the bounded sweep, print the table and save a config |
| `--out PATH` | output config path (default `basalt_config.json`) |
| `--max-configs N` | upper bound on swept configs (default 12) |
| `--pick N` | save sweep table row N (1-based) |
| `--auto` | save the recommended row without prompting |
| `--json` | print one JSON report object |
| `--hw-json FILE` | read hardware metrics from JSON instead of probing |
| `--basalt PATH` | `basalt` executable (default `bin/basalt.exe` / `bin/basalt`, else on `PATH`) |
| `--python PATH` | Python for `basalt serve` (default the tree's `.venv`, else this interpreter) |

Exit codes: `0` success, `2` bad pack/arguments/selection, `3` infeasible context (no config written), `4` no clean
config in the sweep (nothing written).

Probe numbers and optimal flags are hardware-specific (GPU, VRAM, CPU, system RAM and workload); re-tune on other
hardware. Tests: `pytest tools/tests/test_qwen4_optimize.py`.
