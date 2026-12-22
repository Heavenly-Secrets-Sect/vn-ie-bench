import json

from vnie.runio import run_dir, sha256, update_run_config, write_jsonl, write_run_config


def test_layout_and_config(tmp_path):
    d = run_dir(tmp_path, "c6", "phoner", "base", 42)
    assert d == tmp_path / "c6_phoner_base" / "seed_42" and d.is_dir()
    data = tmp_path / "x.txt"
    data.write_text("abc", encoding="utf-8")
    cfg = write_run_config(d, system="c6", dataset="phoner", variant="base", seed=42, model_id="VietAI/vit5-base",
                           hyperparameters={"lr": 3e-5}, data_files=[data])
    on_disk = json.loads((d / "run_config.json").read_text(encoding="utf-8"))
    assert on_disk["data_sha256"][str(data)] == sha256(data) == cfg["data_sha256"][str(data)]
    assert on_disk["seed"] == 42 and "python" in on_disk and "git_commit" in on_disk
    update_run_config(d, best_epoch=7, minutes=12.5)
    assert json.loads((d / "run_config.json").read_text(encoding="utf-8"))["best_epoch"] == 7


def test_write_jsonl_keeps_unicode(tmp_path):
    write_jsonl(tmp_path / "p.jsonl", [{"t": "Đà Nẵng"}])
    assert "Đà Nẵng" in (tmp_path / "p.jsonl").read_text(encoding="utf-8")
