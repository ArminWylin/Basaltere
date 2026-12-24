"""Tests for tools/qwen4_optimize.py: pack validation, feasibility refusal, pack audit, bounded grid, JSON CLI,
sweep trade-offs, probe sizing and row selection (interactive, --pick, --auto)."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import model_file as MF  # noqa: E402
import qwen4_optimize as Q  # noqa: E402


def _layout(n_layers: int = 40, blob: int = 1_253_376) -> bytes:
    rows = ["# experts v5: layer gu_type d_type offset blob_bytes (n_expert 256, total X)"]
    rows += [f"{i} 18 21 {i * blob} {blob}" for i in range(n_layers)]
    return ("\n".join(rows) + "\n").encode()


def _recurrent(n_layers: int = 40, extra_mtp: bool = False) -> list[bool]:
    r = [(i % 4) != 3 for i in range(n_layers)]
    if extra_mtp:
        r.append(False)
    return r


def make_pack(path: Path, *, arch: str = "qwen4exp", drafter: str | None = "dflash2", vision: bool = True,
              hc: str = "hc8", n_layers: int = 40, extra_mtp: bool = False, max_ctx: int = 1048576) -> Path:
    gk = {
        "general.architecture": arch,
        "qwen4exp.block_count": n_layers + (1 if extra_mtp else 0),
        "qwen4exp.nextn_predict_layers": 1 if extra_mtp else 0,
        "qwen4exp.attention.recurrent_layers": json.dumps(_recurrent(n_layers, extra_mtp)).replace("true", "True").replace("false", "False"),
        "qwen4exp.attention.head_count_kv": 2,
        "qwen4exp.attention.key_length": 256,
        "qwen4exp.attention.value_length": 256,
        "qwen4exp.attention.indexer.key_length": 128,
        "qwen4exp.context_length": max_ctx,
        "qwen4exp.expert_count": 256,
        "qwen4exp.expert_used_count": 8,
    }
    meta = {"format": "basalt", "version": 2, "name": "Qwen4-Test", "gguf_kv": gk}
    if drafter == "dflash2":
        meta["dflash2"] = {"layers": 1}
    if vision:
        meta["vision"] = {"encoder": "test"}
    w = MF.ModelWriter(str(path))
    w.add_bytes("meta", json.dumps(meta).encode())
    w.add_bytes("experts.layout", _layout(n_layers))
    w.add_bytes("experts", bytes(64))
    w.add_bytes("dense", bytes(64))
    if drafter == "dflash2":
        w.add_bytes("dflash2/data", bytes(64))
    elif drafter == "mtp":
        w.add_bytes("mtp/dense", bytes(64))
    if vision:
        w.add_bytes("vision/mmproj", bytes(64))
    if hc:
        w.add_bytes(hc, bytes(64))
    w.close()
    return path


def hw_6gb(ram_avail: float = 18.5) -> Q.Hardware:
    return Q.Hardware(os="Windows", wddm=True, cpu_logical=20, ram_total_gib=23.7, ram_avail_gib=ram_avail,
                      gpu_name="RTX 3060 Laptop GPU", gpu_arch="8.6", vram_total_gib=6.0)


def hw_24gb() -> Q.Hardware:
    return Q.Hardware(os="Linux", wddm=False, cpu_logical=16, ram_total_gib=64.0, ram_avail_gib=56.0,
                      gpu_name="RTX 3090", gpu_arch="8.6", vram_total_gib=24.0)


# ------------------------------------------------------------------ 1. non-Qwen4 refusal
def test_non_qwen4_pack_is_refused(tmp_path):
    p = make_pack(tmp_path / "inkling.basalt", arch="inkling2")
    with pytest.raises(Q.PackError, match="not a Qwen4 pack"):
        Q.read_pack(str(p))
    assert Q.main(["--pack", str(p), "--context", "8192", "--plan-only"]) == 2


def test_missing_and_broken_pack_refused(tmp_path):
    missing = tmp_path / "nope.basalt"
    with pytest.raises(Q.PackError, match="not found"):
        Q.read_pack(str(missing))
    broken = tmp_path / "broken.basalt"
    broken.write_bytes(b"not a pack")
    with pytest.raises(Q.PackError, match="not a readable"):
        Q.read_pack(str(broken))


# ------------------------------------------------------------------ 2. infeasible context refusal
def test_infeasible_context_refused_with_max_and_suggestion(tmp_path):
    pack = Q.read_pack(str(make_pack(tmp_path / "q4.basalt")))
    plan = Q.recommend(pack, hw_6gb(), 1_048_576)
    assert plan["ok"] is False
    assert any("VRAM" in r or "RAM" in r for r in plan["reasons"])
    assert 0 < plan["max_feasible_context"] < 1_048_576
    assert plan["suggested_kv"] in Q.KV_FORMATS
    assert plan["suggested_config"] is not None
    m = plan["suggested_config"]["models"][0]
    assert m["max-context"] == plan["max_feasible_context"]
    ok, reasons, _ = Q.check_config(pack, hw_6gb(), m["max-context"], m["kv"], m.get("kv-resident", 0),
                                    m.get("drafter"))
    assert ok, reasons


def test_feasible_contexts_accept_reference_ceiling_set(tmp_path):
    pack = Q.read_pack(str(make_pack(tmp_path / "q4.basalt")))
    # the reference sm_86 6 GB ceilings measured in docs/ampere-sm86.md
    assert Q.recommend(pack, hw_6gb(), 262_144)["ok"]
    plan524 = Q.recommend(pack, hw_6gb(), 524_288)
    assert plan524["ok"] and plan524["kv"] == "nvfp4"
    assert Q.recommend(pack, hw_6gb(), 1_048_576)["ok"] is False
    # a 24 GB card fits 1M
    ok1m = Q.recommend(pack, hw_24gb(), 1_048_576)
    assert ok1m["ok"]
    # a pack whose own context length is smaller is refused above it
    small = Q.read_pack(str(make_pack(tmp_path / "small.basalt", max_ctx=65536)))
    bad = Q.recommend(small, hw_24gb(), 131072)
    assert bad["ok"] is False and any("exceeds the pack" in r for r in bad["reasons"])


def test_invalid_kv_or_resident_refused(tmp_path):
    pack = Q.read_pack(str(make_pack(tmp_path / "q4.basalt")))
    ok, reasons, _ = Q.check_config(pack, hw_6gb(), 65536, "k8v5", 0, "dflash2")
    assert not ok and any("kv" in r for r in reasons)
    ok, reasons, _ = Q.check_config(pack, hw_6gb(), 65536, "int8", 4096, "dflash2")
    assert not ok and any("kv-resident" in r for r in reasons)


# ------------------------------------------------------------------ 3. pack audit recommendations
def test_pack_audit_advice_for_minimal_legacy_pack(tmp_path):
    p = make_pack(tmp_path / "bare.basalt", drafter=None, vision=False, hc="hc_fp8")
    pack = Q.read_pack(str(p))
    assert pack.drafter is None and not pack.has_vision and pack.hc == "hc_fp8"
    text = "\n".join(pack.upgrades)
    assert "--drafter" in text and "DFlash 2" in text
    assert "mmproj" in text and "vision" in text
    assert "hc_fp8" in text and "hc8" in text
    metrics = Q.check_config(pack, hw_6gb(), 262144, "int8", 32768, None)[2]
    assert metrics["need_vram_gib"] > 0 and metrics["streamed"]


def test_pack_audit_no_advice_for_complete_pack(tmp_path):
    pack = Q.read_pack(str(make_pack(tmp_path / "full.basalt")))
    assert pack.drafter == "dflash2" and pack.has_vision and pack.hc == "hc8"
    assert pack.upgrades == []
    assert pack.n_qsa == 10
    assert pack.expert_blob_bytes == 1_253_376
    assert pack.expert_formats == {"gu=18/down=21": 40}
    # a 41-block pack with the MTP layer listed still counts the 10 target QSA layers
    p2 = Q.read_pack(str(make_pack(tmp_path / "dflash-mtp.basalt", extra_mtp=True)))
    assert p2.n_qsa == 10


def test_pack_audit_mtp_only(tmp_path):
    p = make_pack(tmp_path / "mtp.basalt", drafter="mtp")
    pack = Q.read_pack(str(p))
    assert pack.drafter == "mtp"
    assert any("MTP" in u for u in pack.upgrades)
    plan = Q.recommend(pack, hw_6gb(), 262144)
    assert plan["ok"] and plan["config"]["models"][0].get("drafter") == "mtp"


def test_read_pack_never_mutates_pack(tmp_path):
    p = make_pack(tmp_path / "ro.basalt")
    before = (p.read_bytes(), p.stat().st_mtime_ns)
    Q.read_pack(str(p))
    Q.recommend(Q.read_pack(str(p)), hw_6gb(), 262144)
    after = (p.read_bytes(), p.stat().st_mtime_ns)
    assert before == after


# ------------------------------------------------------------------ 4. plan-only grid generation
def test_grid_is_bounded_and_all_variants_feasible(tmp_path):
    pack = Q.read_pack(str(make_pack(tmp_path / "q4.basalt", drafter="dflash2")))
    base = Q.recommend(pack, hw_6gb(), 262_144)["config"]
    grid = Q.build_grid(pack, hw_6gb(), base, max_configs=8)
    assert 1 < len(grid) <= 8
    assert grid[0]["label"] == "base"
    labels = [g["label"] for g in grid]
    assert any(l.startswith("kv=") for l in labels)
    assert any(l.startswith("spec=") for l in labels)
    assert not any("k8v5" in l for l in labels)
    seen = set()
    for g in grid:
        cfg = g["config"]
        key = json.dumps(cfg, sort_keys=True)
        assert key not in seen
        seen.add(key)
        m = cfg["models"][0]
        assert cfg["version"] == 2 and cfg["server"]["port"] == 8080
        for req in ("model", "alias", "kv", "max-context", "prefill", "vram-reserve-mib", "grammar"):
            assert req in m
        for req in ("resident-experts", "ram-reserve-mib", "pool-workers", "suffix-draft"):
            assert req in cfg["engine"]
        ok, reasons, _ = Q.check_config(pack, hw_6gb(), m["max-context"], m["kv"], m.get("kv-resident", 0),
                                        m.get("drafter"))
        assert ok, reasons
        assert "resident-budget-gib" not in cfg["engine"] or cfg["engine"]["resident-budget-gib"] > 0
        # no removed 0.5.7 flags
        for bad in ("pin-budget-gib", "file-cache-floor-mib", "post-plan-host-mib"):
            assert bad not in cfg["engine"]


def test_grid_no_drafter_has_no_spec_variants(tmp_path):
    pack = Q.read_pack(str(make_pack(tmp_path / "nodraft.basalt", drafter=None)))
    base = Q.recommend(pack, hw_6gb(), 65_536)["config"]
    assert "spec" not in base["models"][0]
    grid = Q.build_grid(pack, hw_6gb(), base, max_configs=12)
    assert not any(g["label"].startswith("spec=") for g in grid)


# ------------------------------------------------------------------ 5. JSON CLI output validation
def test_plan_only_json_cli_output(tmp_path, capsys):
    pack = make_pack(tmp_path / "q4.basalt")
    hw = tmp_path / "hw.json"
    hw.write_text(json.dumps({"os": "Windows", "wddm": True, "cpu_logical": 20, "ram_total_gib": 23.7,
                              "ram_avail_gib": 18.5, "gpu": "RTX 3060 Laptop GPU", "gpu_arch": "8.6",
                              "vram_total_gib": 6.0}), encoding="utf-8")
    out = tmp_path / "planned_config.json"
    rc = Q.main(["--pack", str(pack), "--context", "262144", "--plan-only", "--json", "--hw-json", str(hw),
                 "--out", str(out)])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    for k in ("pack", "hardware", "plan", "grid", "disclaimer"):
        assert k in doc
    assert doc["pack"]["architecture"] == "qwen4exp" and doc["pack"]["qsa_layers"] == 10
    assert doc["plan"]["ok"] and doc["plan"]["kv"] == "int8"
    assert 1 <= len(doc["grid"]) <= 12
    assert all("label" in g and "config" in g for g in doc["grid"])
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["models"][0]["max-context"] == 262144
    assert saved["models"][0]["model"] == str(pack.resolve())
    assert saved["server"]["port"] == 8080


def test_infeasible_json_cli_exit_code(tmp_path, capsys):
    pack = make_pack(tmp_path / "q4.basalt")
    hw = tmp_path / "hw.json"
    hw.write_text(json.dumps({"os": "Windows", "wddm": True, "cpu_logical": 20, "ram_total_gib": 23.7,
                              "ram_avail_gib": 18.5, "gpu": "RTX 3060 Laptop GPU", "gpu_arch": "8.6",
                              "vram_total_gib": 6.0}), encoding="utf-8")
    out = tmp_path / "never.json"
    rc = Q.main(["--pack", str(pack), "--context", "1048576", "--plan-only", "--json", "--hw-json", str(hw),
                 "--out", str(out)])
    assert rc == 3
    doc = json.loads(capsys.readouterr().out)
    assert doc["plan"]["ok"] is False
    assert doc["plan"]["max_feasible_context"] < 1048576
    assert not out.exists()       # a refused context writes no config


# ------------------------------------------------------------------ 6. sweep trade-offs, probe length and row choice
def _row(pack, hw, label: str, kv: str, tg: float, pp: float, *, ok: bool = True, post: int = 0,
         ctx: int = 262144, error: str = None) -> dict:
    cfg = Q.make_config(pack, hw, ctx, kv, 32768, "dflash2")
    r = {"label": label, "config": cfg, "ok": ok, "load_s": 19.1, "pp_tok_s": pp, "tg_tok_s": tg,
         "peak_vram_mib": 5520, "post_vram_mib": post, "prompt_tokens": 4096, "completion_tokens": 128}
    if error:
        r["error"] = error
    return r


def test_tradeoff_summary_lists_tested_kv_spec_probe_and_dual_gpu(tmp_path):
    pack = Q.read_pack(str(make_pack(tmp_path / "q4.basalt")))
    hw = hw_6gb()
    base = Q.recommend(pack, hw, 262144)["config"]
    rows = [_row(pack, hw, "base", "int8", 56, 290), _row(pack, hw, "kv=nvfp4", "nvfp4", 57, 295),
            _row(pack, hw, "kv=k8v4", "k8v4", 44, 150)]
    text = "\n".join(Q.tradeoff_summary(base, rows))
    assert "plain-English trade-offs:" in text
    assert "kv=int8:" in text and "best quality" in text and "default" in text
    assert "kv=nvfp4:" in text and "50%" in text and "512K" in text and "PPL" in text
    assert "kv=k8v4:" in text and "K8/V4" in text and "slower prefill" in text and "ceiling" in text
    assert "dflash2" in text and "spec" in text
    assert str(Q.PROBE_PROMPT_TOKENS) in text and "noise" in text
    assert "--gpu-mode peer" in text and "not swept on single GPU" in text
    # an untested KV format is not listed, and a pack without a drafter says so
    nodraft = Q.recommend(Q.read_pack(str(make_pack(tmp_path / "nd.basalt", drafter=None))), hw, 262144)["config"]
    text2 = "\n".join(Q.tradeoff_summary(nodraft, rows[:1]))
    assert "kv=nvfp4:" not in text2 and "kv=int8:" in text2
    assert "no drafter in this pack" in text2 and "dflash2" not in text2


def test_probe_prompt_is_long_enough_and_flagged():
    assert Q.PROBE_PROMPT_TOKENS >= 2048 and Q.PROBE_DECODE_TOKENS >= 96
    txt = Q.probe_prompt()
    assert txt.startswith("Summarize the following note")
    assert 0.9 * Q.PROBE_PROMPT_TOKENS * 4.0 <= len(txt) <= 1.1 * Q.PROBE_PROMPT_TOKENS * 4.6
    assert Q.probe_prompt(1024) != txt


def test_pick_recommended_keeps_int8_in_noise_and_takes_clear_nvfp4(tmp_path):
    pack = Q.read_pack(str(make_pack(tmp_path / "q4.basalt")))
    hw = hw_6gb()
    base = Q.recommend(pack, hw, 262144)["config"]
    int8 = _row(pack, hw, "base", "int8", 56.0, 290.0)          # score 114.0
    nv = _row(pack, hw, "kv=nvfp4", "nvfp4", 57.0, 295.0)       # score 116.0: +1.8% -> noise
    nv_big = _row(pack, hw, "kv=nvfp4", "nvfp4", 70.0, 350.0)   # score 140.0: +23% -> clear win
    best, note = Q.pick_recommended([int8, nv], base)
    assert best is int8 and "noise" in note
    best, note = Q.pick_recommended([int8, nv_big], base)
    assert best is nv_big and note == ""
    # at 512K+ nvfp4 is taken on its own merit
    base524 = Q.recommend(pack, hw, 524288)["config"]
    slow = _row(pack, hw, "base", "int8", 50.0, 250.0, ctx=524288)
    best, note = Q.pick_recommended([slow, _row(pack, hw, "kv=nvfp4", "nvfp4", 56.0, 290.0, ctx=524288)], base524)
    assert best["label"] == "kv=nvfp4" and note == ""


def test_choose_row_auto_pick_errors_and_interactive_prompt(tmp_path):
    pack = Q.read_pack(str(make_pack(tmp_path / "q4.basalt")))
    hw = hw_6gb()
    rows = [_row(pack, hw, "base", "int8", 56, 290), _row(pack, hw, "kv=nvfp4", "nvfp4", 57, 295),
            _row(pack, hw, "bad", "k8v4", 0, 0, ok=False, post=12, error="load timeout")]
    # auto / no ask -> the recommended default
    row, idx, err = Q.choose_row(rows, "base", auto=True)
    assert idx == 1 and row["label"] == "base" and err == ""
    row, idx, err = Q.choose_row(rows, "base", ask=None)
    assert idx == 1 and err == ""
    # --pick N (1-based) and its refusals
    row, idx, err = Q.choose_row(rows, "base", pick=2)
    assert idx == 2 and row["label"] == "kv=nvfp4"
    assert "expected a row 1-3" in Q.choose_row(rows, "base", pick=0)[2]
    assert "expected a row 1-3" in Q.choose_row(rows, "base", pick=9)[2]
    assert "did not complete cleanly" in Q.choose_row(rows, "base", pick=3)[2]
    # interactive: prompt names the range and default; empty answer = default; bad input re-prompts
    seen = []

    def ask(prompt):
        seen.append(prompt)
        return ["", ""][len(seen) - 1]

    row, idx, err = Q.choose_row(rows, "kv=nvfp4", ask=ask)
    assert seen == ["Pick config [1-3, 2]: "] and idx == 2 and row["label"] == "kv=nvfp4"
    replies = iter(["9", "3", "1"])

    def ask2(prompt):
        seen.append(prompt)
        return next(replies)

    row, idx, err = Q.choose_row(rows, "base", ask=ask2)
    assert idx == 1 and row["label"] == "base"
    assert seen[-1] == "Pick config [1-3, 1]: "
    assert Q.choose_row(rows, "base", ask=lambda _p: (_ for _ in ()).throw(EOFError()))[1] == 1


def test_sweep_cli_auto_pick_json_and_interactive(tmp_path, monkeypatch, capsys):
    pack = make_pack(tmp_path / "q4.basalt")
    hw = tmp_path / "hw.json"
    hw.write_text(json.dumps({"os": "Windows", "wddm": True, "cpu_logical": 20, "ram_total_gib": 23.7,
                              "ram_avail_gib": 18.5, "gpu": "RTX 3060 Laptop GPU", "gpu_arch": "8.6",
                              "vram_total_gib": 6.0}), encoding="utf-8")
    loaded = Q.read_pack(str(pack))
    hwc = hw_6gb()
    rows = [_row(loaded, hwc, "base", "int8", 56, 290), _row(loaded, hwc, "kv=nvfp4", "nvfp4", 57, 295),
            _row(loaded, hwc, "kv=k8v4", "k8v4", 44, 150)]
    sweep = {"ok": True, "rows": rows, "recommended": "base", "note": "", "disclaimer": "hardware-specific",
             "probe": {"prompt_tokens_target": Q.PROBE_PROMPT_TOKENS, "decode_tokens": Q.PROBE_DECODE_TOKENS}}
    monkeypatch.setattr(Q, "run_sweep", lambda *a, **k: copy.deepcopy(sweep))
    # --auto: writes the recommended row, prints the table and the trade-offs
    out = tmp_path / "auto.json"
    assert Q.main(["--pack", str(pack), "--context", "262144", "--sweep", "--auto", "--hw-json", str(hw),
                   "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "plain-English trade-offs:" in text and "kv=int8:" in text and "kv=nvfp4:" in text
    assert "Pick config" not in text and "selected 1 (base)" in text
    assert "  1*" in text and "recommended" in text
    assert json.loads(out.read_text(encoding="utf-8"))["models"][0]["kv"] == "int8"
    # --pick 2: saves row 2 and JSON reports the selection and trade-offs
    out2 = tmp_path / "pick.json"
    assert Q.main(["--pack", str(pack), "--context", "262144", "--sweep", "--pick", "2", "--json",
                   "--hw-json", str(hw), "--out", str(out2)]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["sweep"]["selected_index"] == 2 and doc["sweep"]["selected"] == "kv=nvfp4"
    assert doc["sweep"]["recommended"] == "base"
    assert doc["sweep"]["probe"]["prompt_tokens_target"] == Q.PROBE_PROMPT_TOKENS
    assert any("kv=nvfp4:" in t for t in doc["sweep"]["tradeoffs"])
    assert any("--gpu-mode peer" in t for t in doc["sweep"]["tradeoffs"])
    assert json.loads(out2.read_text(encoding="utf-8"))["models"][0]["kv"] == "nvfp4"
    # --pick out of range: refused, nothing written
    out3 = tmp_path / "bad.json"
    assert Q.main(["--pack", str(pack), "--context", "262144", "--sweep", "--pick", "9", "--hw-json", str(hw),
                   "--out", str(out3)]) == 2
    assert not out3.exists()
    # interactive: a TTY prompt picks row 2 ("Pick config [1-3, 1]: ")
    class TTY:
        def isatty(self):
            return True

    prompts = []

    def fake_input(prompt):
        prompts.append(prompt)
        return "2"

    monkeypatch.setattr(Q.sys, "stdin", TTY())
    monkeypatch.setattr("builtins.input", fake_input)
    out4 = tmp_path / "interactive.json"
    assert Q.main(["--pack", str(pack), "--context", "262144", "--sweep", "--hw-json", str(hw),
                   "--out", str(out4)]) == 0
    assert prompts == ["Pick config [1-3, 1]: "]
    assert json.loads(out4.read_text(encoding="utf-8"))["models"][0]["kv"] == "nvfp4"
    assert "selected 2 (kv=nvfp4)" in capsys.readouterr().out
