import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import run_session as rs  # noqa: E402
from vnie.datasets import LOADERS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_plan_matches_manifest_and_known_systems():
    plan = json.load(open(ROOT / "experiments" / "run_plan.json", encoding="utf-8"))
    import yaml
    manifest = yaml.safe_load(open(ROOT / "kaggle-run.yml", encoding="utf-8"))
    assert manifest["sessions"] == [s["session"] for s in plan["sessions"]]
    for s in plan["sessions"]:
        for job in s["jobs"]:
            name, seed, dataset = rs.parse_job(job)
            assert name in rs.SYSTEMS and seed.isdigit() and dataset in LOADERS


def test_fits():
    assert rs.fits(0, 1, 11.5) and not rs.fits(10.8, 1, 11.5)


def test_find_dir_and_resolve_model(tmp_path):
    (tmp_path / "models/kit2003/vit5-base/transformers/default/1").mkdir(parents=True)
    (tmp_path / "models/kit2003/vit5-base/transformers/default/1/config.json").write_text("{}")
    (tmp_path / "models/x/xlm-roberta-base/transformers/default/1").mkdir(parents=True)
    (tmp_path / "models/x/xlm-roberta-base/transformers/default/1/config.json").write_text("{}")
    assert "vit5-base" in rs.resolve_model("vit5-base", tmp_path)
    with pytest.raises(FileNotFoundError):
        rs.resolve_model("xlm-roberta-large", tmp_path)   # only the base model is attached: it must not match "large"
    with pytest.raises(FileNotFoundError):
        rs.resolve_model("phobert-large", tmp_path)


def test_job_command():
    cmd = rs.job_command("g1_vit5:42", "/d", "/o", "/m")
    assert cmd[cmd.index("--seed") + 1] == "42" and "train_seq2seq.py" in cmd[2] and "--format" in cmd
    assert cmd[cmd.index("--dataset") + 1] == "phoner"
    cmd = rs.job_command("c6_vit5:123:vietmed", "/d", "/o", "/m")
    assert cmd[cmd.index("--dataset") + 1] == "vietmed" and cmd[cmd.index("--seed") + 1] == "123"


def test_dry_run_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("CI_OUTPUT_DIR", str(tmp_path))
    for k in ("VIT5_BASE", "PHOBERT_LARGE", "XLM_ROBERTA_LARGE"):  # whatever round is planned
        monkeypatch.setenv(f"MODEL_{k}", f"/m/{k}")
    import subprocess
    plan = json.loads((ROOT / "experiments" / "run_plan.json").read_text(encoding="utf-8"))
    first = plan["sessions"][0]["session"]
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_session.py"), "--session", str(first), "--dry-run"],
                       capture_output=True, text=True, cwd=ROOT)
    assert f"session {first} of round {plan['round']}" in r.stdout
    script = rs.SYSTEMS[plan["sessions"][0]["jobs"][0].split(":")[0]]["script"]
    assert "dry run:" in r.stdout and script in r.stdout


def test_online_fallbacks(tmp_path, monkeypatch):
    assert rs.resolve_model("phobert-large", tmp_path, online=True) == "vinai/phobert-large"
    with pytest.raises(FileNotFoundError):
        rs.resolve_model("phobert-large", tmp_path, online=False)
    called = {}
    monkeypatch.setattr(rs, "download_phoner", lambda d: called.setdefault("d", str(d)) or str(d))
    monkeypatch.setattr(rs, "ROOT", tmp_path)  # no local copy of the data in this root
    assert rs.resolve_data(tmp_path / "none", online=True, download_dir=tmp_path / "dl") == str(tmp_path / "dl")
    with pytest.raises(FileNotFoundError):
        rs.resolve_data(tmp_path / "none", online=False)
