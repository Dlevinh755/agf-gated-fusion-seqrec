"""S5 — biến thể cờ, plan, SASRecF + text, nhóm độ phổ biến, Wilcoxon + Holm,
nạp lại run (cổng, latency), report."""
from __future__ import annotations

import json
from pathlib import Path

import expkit.compat  # noqa: F401  (phải import trước recbole)

import numpy as np
import pandas as pd
import pytest
import torch

from expkit.analysis import per_user, report, stats
from expkit.run import run_plan, select_best, train


# ---------------------------------------------------------------- biến thể + plan
def test_variant_overrides_applied():
    c = train.build_config("scientific", "AGF-SASRec", "d0.2+no_text", 2023)
    assert c["use_text"] is False and c["hidden_dropout_prob"] == 0.2 and c["fusion"] == "gate"
    assert train.build_config("s", "AGF-SASRec", "d0.5+no_gate", 1)["fusion"] == "sum"
    assert train.build_config("s", "AGF-SASRec", "d0.2+id_only", 1)["fusion"] == "id_only"
    assert train.build_config("s", "AGF-SASRec", "d0.2+no_output_fusion", 1)["output_fusion"] is False
    assert train.build_config("s", "AGF-SASRec", "d0.2+no_popularity", 1)["use_popularity"] is False
    assert train.build_config("s", "SASRec", "d0.2+len10", 1)["MAX_ITEM_LIST_LENGTH"] == 10
    assert train.split_cfg("d0.2+len10") == ("d0.2", "len10") and train.split_cfg("d0.2") == ("d0.2", None)
    with pytest.raises(KeyError):
        train.build_config("s", "AGF-SASRec", "d0.2+nope", 1)
    with pytest.raises(KeyError):
        train.build_config("s", "AGF-SASRec", "d0.9+no_text", 1)
    # biến thể không đổi giao thức chung
    c = train.build_config("s", "AGF-SASRec", "d0.2+no_text", 1)
    assert c["embedding_size"] == 64 and c["loss_type"] == "CE" and c["learning_rate"] == 0.001


def test_s5_plans():
    best = {"scientific": {"AGF-SASRec": {"cfg": "d0.2"}, "SASRec": {"cfg": "d0.2"}}}
    abl = run_plan.expand(train.load_yaml(train.CONFIG_DIR / "plans" / "s5_ablation.yaml"), best)
    assert len(abl) == 5 * 3
    assert {r[2] for r in abl} == {f"d0.2+{v}" for v in stats.ABLATION}
    len10 = run_plan.expand(train.load_yaml(train.CONFIG_DIR / "plans" / "s5_len10.yaml"), best)
    assert sorted({(r[1], r[2]) for r in len10}) == [("AGF-SASRec", "d0.2+len10"), ("SASRec", "d0.2+len10")]
    assert {r[3] for r in abl + len10} == {2023, 2024, 2025}
    text = run_plan.expand(train.load_yaml(train.CONFIG_DIR / "plans" / "s5_text.yaml"))
    assert len(text) == 3 and {r[1] for r in text} == {"SASRecF-text"}


def test_sasrecf_text_uses_sasrecf_selected_config():
    """Cấu hình của SASRecF + text = cấu hình SASRecF đã chọn theo validation ở S3."""
    best = select_best.load_best()["best"]
    assert stats.sasrecf_text_cfg() == best["scientific"]["SASRecF"]["cfg"]
    a = train.build_config("scientific", "SASRecF", best["scientific"]["SASRecF"]["cfg"], 1)
    b = train.build_config("scientific", "SASRecF-text", stats.sasrecf_text_cfg(), 1)
    assert {k: v for k, v in b.items() if k != "use_text"} == a


# ---------------------------------------------------------------- thống kê
def test_holm_matches_reference():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    # thứ tự 0.005, 0.01, 0.03, 0.04 → ×4, ×3, ×2, ×1 rồi lấy max tích luỹ
    np.testing.assert_allclose(stats.holm(p), [0.03, 0.06, 0.06, 0.02])
    assert stats.holm([0.5, 0.9]).max() <= 1.0


def _user_frame(values, items=None):
    idx = pd.Index([f"u{i}" for i in range(len(values))], name="user_id")
    return pd.DataFrame({"item_id": items or ["i"] * len(values), "ndcg@10": values}, index=idx)


def test_compare_wilcoxon():
    rng = np.random.default_rng(0)
    base = rng.random(500) * 0.1
    better = _user_frame(base + 0.02 + rng.normal(0, 0.005, 500))
    r = stats.compare(better, _user_frame(base))
    assert r["p"] < 1e-10 and r["diff"] > 0 and r["wins_a"] > r["wins_b"]
    same = stats.compare(_user_frame(base), _user_frame(base))
    assert same["p"] == 1.0 and same["n_nonzero"] == 0
    with pytest.raises(AssertionError):
        stats.compare(_user_frame([0.1, 0.2], ["a", "b"]), _user_frame([0.1, 0.2], ["a", "c"]))


def test_strongest_baseline_uses_valid_only():
    s = pd.DataFrame({"dataset": ["d"] * 4, "model": ["FDSA", "SASRecF", "AGF-SASRec", "SASRec"],
                      "valid_ndcg@10_mean": [0.03, 0.02, 0.05, 0.01],
                      "test_ndcg@10_mean": [0.01, 0.09, 0.09, 0.09]})
    assert stats.strongest_baseline(s, "d") == "FDSA"


# ---------------------------------------------------------------- nhóm độ phổ biến
def test_popularity_groups():
    counts = np.array([0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377] * 7)
    edges = per_user.group_edges(counts)
    groups = per_user.assign_groups(counts, edges)
    assert len(edges) == 4 and set(groups) == {1, 2, 3, 4, 5}
    for c in np.unique(counts):  # cùng n → cùng nhóm
        assert len(set(groups[counts == c])) == 1
    order = np.argsort(counts, kind="stable")
    assert (np.diff(groups[order]) >= 0).all()  # nhóm tăng theo độ phổ biến
    shares = np.bincount(groups)[1:] / len(counts)
    assert shares.max() < 0.35
    labels = per_user.group_labels(edges, counts)
    assert labels[1].startswith("G1 [0–")


def _fake_runs(root: Path, ds="d", models=("A", "B"), seeds=(1, 2)):
    rng = np.random.default_rng(0)
    users = [f"u{i}" for i in range(50)]
    items = [f"i{i % 10}" for i in range(50)]
    for m in models:
        for s in seeds:
            d = root / ds / m / "c" / f"seed{s}"
            d.mkdir(parents=True)
            pd.DataFrame({"user_id": users[::-1], "item_id": items[::-1],
                          "rank": 1, "ndcg@10": rng.random(50)}).to_parquet(d / "per_user.parquet")
    data = root / "data" / ds
    data.mkdir(parents=True)
    (data / "item_popularity.json").write_text(json.dumps({f"i{k}": k * 3 for k in range(10)}))
    return root


def test_user_ndcg_mean_over_seeds_and_table(tmp_path):
    root = _fake_runs(tmp_path)
    df = per_user.user_ndcg("d", "A", "c", seeds=(1, 2), runs_root=root)
    raw = [pd.read_parquet(root / "d" / "A" / "c" / f"seed{s}" / "per_user.parquet").set_index("user_id")
           .loc[df.index, "ndcg@10"] for s in (1, 2)]
    np.testing.assert_allclose(df["ndcg@10"], (raw[0] + raw[1]) / 2)
    table, edges = per_user.popularity_table("d", {"A": "c", "B": "c"}, seeds=(1, 2), runs_root=root,
                                             data_dir=root / "data")
    groups = table[table["group"] > 0]
    assert groups["n_users"].sum() == 50
    np.testing.assert_allclose((groups["A"] * groups["n_users"]).sum() / 50, df["ndcg@10"].mean())


# ---------------------------------------------------------------- report
def test_report_formatting():
    assert report.pm(0.0123456, 0.000123) == "0.0123 ± 0.0001"
    assert report.pm(0.5, float("nan")) == "0.5000"
    tex = report._tex_cell("**0.0270 ± 0.0003**†")
    assert tex == "\\textbf{0.0270 $\\pm$ 0.0003}$^\\dagger$"
    assert report._tex_cell("+6.6%") == "+6.6\\%"
    df = pd.DataFrame({"Model": ["A", "---", "B"], "x": ["1", "", "2"]})
    assert report.to_tex(df, "c", "tab:x").count("\\midrule") == 2  # sau header + dòng phân cách
    assert "| --- |" not in report.to_md(df[df.Model != "---"], "c")


def test_table1_and_table2_from_real_results():
    t1 = report.table1()
    assert list(t1.columns) == ["Statistic", "Scientific", "Games"] and t1.iloc[0, 1] == "50,985"
    summary = pd.read_csv(report.TABLES / "summary.csv")
    t2 = report.table2(summary, None)
    assert "AGF-SASRec" in set(t2["Model"]) and "Scientific N@10" in t2.columns
    # đúng 1 ô đậm mỗi cột metric
    for c in t2.columns[1:]:
        assert t2[c].str.startswith("**").sum() == 1


# ---------------------------------------------------------------- RecBole: SASRecF + text, nạp run
@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    pytest.importorskip("recbole")
    from test_agf import _write_fake

    root = tmp_path_factory.mktemp("s5")
    return root, _write_fake(root)


def test_sasrecf_text_wrapper(fake):
    from test_agf import _build

    root, info = fake
    ds, train_data, net = _build(root, "SASRecF-text")
    _, _, ref = _build(root, "SASRecF")
    _, _, off = _build(root, "SASRecF-text", {"use_text": False})
    assert off.concat_layer.in_features == ref.concat_layer.in_features == 64 * 4
    assert net.concat_layer.in_features == 64 * 5
    n_extra = sum(p.numel() for p in net.parameters()) - sum(p.numel() for p in ref.parameters())
    assert n_extra == 384 * 64 + 64 + 64 * 64  # text_proj + 1 khối thêm của concat_layer
    assert sum(p.numel() for p in off.parameters()) == sum(p.numel() for p in ref.parameters())
    id2token = ds.field2id_token["item_id"]
    for i in np.random.default_rng(2).choice(np.arange(1, len(id2token)), size=20, replace=False):
        np.testing.assert_array_equal(net.text_table[i].numpy(), info["emb"][info["text_order"].index(id2token[i])])
    batch = next(iter(train_data))
    loss = net.calculate_loss(batch)
    loss.backward()
    assert torch.isfinite(loss) and net.text_proj.weight.grad.abs().sum() > 0
    net.eval()
    with torch.no_grad():
        assert net.full_sort_predict(batch).shape == (len(batch), net.n_items)
    assert not any(k.startswith("text_table") for k in net.state_dict())


@pytest.mark.parametrize("model, cfg", [("AGF-SASRec", "d0.2"), ("SASRec", "d0.2+len10")])
def test_train_then_load_run_gates_latency(fake, tmp_path, monkeypatch, model, cfg):
    from expkit.analysis import latency
    from expkit.run import load

    root, _ = fake
    monkeypatch.setattr(train, "DATA_DIR", root)
    out = tmp_path / "runs"
    m = train.run("fake", model, cfg, 2023, gpu="0", out_root=out, overrides={"epochs": 2})
    run = train.run_dir("fake", model, cfg, 2023, out)
    net, ds, test_data, info = load.load_run(run, "cpu")
    assert info["cfg"] == cfg and net.max_seq_length == (10 if "len10" in cfg else 50)
    ms = latency.measure(net, test_data, n_users=20, warmup=5)
    assert len(ms) == 20 and (ms > 0).all()
    if model.startswith("AGF-"):
        path = per_user.export_gates(run, "cpu")
        g = pd.read_parquet(path)
        assert len(g) == net.n_items - 1 and g["gate_mean"].between(0, 1, inclusive="neither").all()
        assert set(g["item_id"]) == set(ds.field2id_token["item_id"][1:])
    assert m["test"]["ndcg@10"] >= 0


# ---------------------------------------------------------------- S6: chọn phương pháp
def test_select_method_never_reads_test():
    import re

    from expkit.analysis import select_method

    src = Path(select_method.__file__).read_text(encoding="utf-8")
    assert not re.search(r"""["']test["']|\["test""", src)
    assert select_method.within_1std(1.0, 0.006, 0.992, 0.006)  # 0.008 < 0.0085
    assert not select_method.within_1std(1.0, 0.003, 0.99, 0.003)


def test_method_config_loads_into_trainer(tmp_path):
    import yaml

    from expkit.analysis import select_method
    from expkit.handoff.trainer import MethodConfig

    best = select_best.load_best()["best"]
    for model in ["AGF-SASRec", "AGF-GRU4Rec"]:
        mc = select_method.method_config(best, model, 10)
        p = tmp_path / f"{model}.yaml"
        p.write_text(yaml.safe_dump({"model": model, "method": mc}))
        cfg = MethodConfig.from_yaml(p)
        assert cfg.max_len == 10 and cfg.d == 64 and cfg.lr == 1e-3 and cfg.patience == 10
        assert cfg.backbone == select_method.PURE_TORCH[model]
