"""S3: chọn cấu hình chỉ theo validation; plan `configs: best`; summary mean ± std."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from expkit.analysis import summary
from expkit.run import run_plan, select_best, train


def _write(root: Path, ds, model, cfg, seed, valid, test):
    d = train.run_dir(ds, model, cfg, seed, root)
    d.mkdir(parents=True)
    metrics = {"dataset": ds, "model": model, "cfg": cfg, "seed": seed,
               "valid": {"ndcg@10": valid, "recall@10": valid * 2},
               "test": {"ndcg@10": test, "recall@10": test * 2, "ndcg@20": test * 1.2, "recall@20": test * 3},
               "best_epoch": 3, "time_s": {"train": 60.0}}
    (d / "metrics.json").write_text(json.dumps(metrics))


class _NoTest(dict):
    """metrics.json giả: truy cập trường test là lỗi."""

    def __getitem__(self, key):
        if key == "test":
            raise AssertionError("select_best đã đọc trường test")
        return super().__getitem__(key)

    def get(self, key, default=None):
        return self[key] if key in self else default

    def items(self):
        raise AssertionError("select_best đã duyệt toàn bộ metrics")

    values = items


def test_selects_by_valid_not_test(tmp_path):
    # d0.2 tốt hơn ở test nhưng kém hơn ở valid → phải chọn d0.5
    _write(tmp_path, "scientific", "SASRec", "d0.2", 2023, valid=0.020, test=0.050)
    _write(tmp_path, "scientific", "SASRec", "d0.5", 2023, valid=0.025, test=0.010)
    best = select_best.select(["scientific"], ["SASRec"], runs_root=tmp_path)
    assert best["scientific"]["SASRec"]["cfg"] == "d0.5"
    assert best["scientific"]["SASRec"]["candidates"] == {"d0.2": 0.020, "d0.5": 0.025}


def test_never_reads_test_field(tmp_path, monkeypatch):
    _write(tmp_path, "scientific", "SASRec", "d0.2", 2023, valid=0.03, test=0.0)
    _write(tmp_path, "scientific", "SASRec", "d0.5", 2023, valid=0.02, test=0.0)
    real_load = json.load
    monkeypatch.setattr(select_best.json, "load", lambda f: _NoTest(real_load(f)))
    assert select_best.select(["scientific"], ["SASRec"], runs_root=tmp_path)["scientific"]["SASRec"]["cfg"] == "d0.2"


def test_source_has_no_test_key():
    src = Path(select_best.__file__).read_text(encoding="utf-8")
    assert not re.search(r"""["']test["']""", src)


def test_tie_keeps_grid_order_and_missing_raises(tmp_path):
    _write(tmp_path, "games", "SASRec", "d0.2", 2023, valid=0.02, test=0.0)
    _write(tmp_path, "games", "SASRec", "d0.5", 2023, valid=0.02, test=0.0)
    assert select_best.select(["games"], ["SASRec"], runs_root=tmp_path)["games"]["SASRec"]["cfg"] == "d0.2"
    with pytest.raises(FileNotFoundError):
        select_best.select(["games"], ["GRU4Rec"], runs_root=tmp_path)


def test_plan_configs_best():
    plan = train.load_yaml(train.CONFIG_DIR / "plans" / "s3_seeds.yaml")
    best = {ds: {m: {"cfg": train.grid_names(m)[-1]} for m in plan["models"]} for ds in plan["datasets"]}
    runs = run_plan.expand(plan, best)
    assert len(runs) == 2 * 8 * 2
    assert {r[3] for r in runs} == {2024, 2025}
    assert all(r[2] == train.grid_names(r[1])[-1] for r in runs)


def test_tune_plan_size():
    runs = run_plan.expand(train.load_yaml(train.CONFIG_DIR / "plans" / "s3_tune.yaml"))
    assert len(runs) == 2 * (1 + 8 * 2)  # Pop 1 cấu hình, 8 model × 2 cấu hình
    assert {r[3] for r in runs} == {2023}


def test_summary_mean_std(tmp_path):
    for seed, t in zip([2023, 2024, 2025], [0.01, 0.02, 0.03]):
        _write(tmp_path, "scientific", "SASRec", "d0.5", seed, valid=0.02, test=t)
    _write(tmp_path, "scientific", "SASRec", "d0.2", 2023, valid=0.01, test=0.9)  # cấu hình không chọn
    best = {"scientific": {"SASRec": {"cfg": "d0.5"}}}
    s = summary.summarize(summary.collect(best, tmp_path))
    row = s.iloc[0]
    assert row["n_seeds"] == 3 and row["cfg"] == "d0.5"
    assert row["test_ndcg@10_mean"] == pytest.approx(0.02)
    assert row["test_ndcg@10_std"] == pytest.approx(np.std([0.01, 0.02, 0.03], ddof=1))
    assert "0.0200 ± 0.0100" in summary.to_markdown(s)


def test_s4_plans():
    tune = run_plan.expand(train.load_yaml(train.CONFIG_DIR / "plans" / "s4_tune.yaml"))
    assert len(tune) == 2 * 2 * 2 and {r[3] for r in tune} == {2023}
    plan = train.load_yaml(train.CONFIG_DIR / "plans" / "s4_seeds.yaml")
    best = {ds: {m: {"cfg": "d0.5"} for m in plan["models"]} for ds in plan["datasets"]}
    runs = run_plan.expand(plan, best)
    assert len(runs) == 2 * 2 * 2 and {r[3] for r in runs} == {2024, 2025}


def test_merge_best_keeps_baselines():
    old = {"scientific": {"SASRec": {"cfg": "d0.2"}, "AGF-SASRec": {"cfg": "d0.2"}}}
    new = {"scientific": {"AGF-SASRec": {"cfg": "d0.5"}}, "games": {"AGF-SASRec": {"cfg": "d0.2"}}}
    merged = select_best.merge_best(old, new)
    assert merged["scientific"] == {"SASRec": {"cfg": "d0.2"}, "AGF-SASRec": {"cfg": "d0.5"}}
    assert merged["games"] == {"AGF-SASRec": {"cfg": "d0.2"}}
    assert old["scientific"]["AGF-SASRec"]["cfg"] == "d0.2"  # không sửa bản cũ
