"""Test S2 không cần RecBole: ghép config, rank theo user, plan/resume, compat."""
from __future__ import annotations

import json
import sys

import numpy as np
import pytest
import torch

from expkit import compat
from expkit.run import run_plan, train


# ---------------------------------------------------------------- config
SEQUENTIAL = ["GRU4Rec", "SASRec", "BERT4Rec", "GRU4RecF", "SASRecF", "FDSA", "DIFSR", "AGF-GRU4Rec", "AGF-SASRec"]
FEATURE_MODELS = ["GRU4RecF", "SASRecF", "FDSA", "DIFSR", "AGF-GRU4Rec", "AGF-SASRec"]


@pytest.mark.parametrize("model", ["Pop", "BPR", *SEQUENTIAL])
def test_build_config_shared_protocol(model):
    for cfg in train.grid_names(model):
        c = train.build_config("scientific", model, cfg, 2024)
        assert c["seed"] == 2024
        assert c["embedding_size"] == 64 and c["hidden_size"] == 64
        assert c["MAX_ITEM_LIST_LENGTH"] == 50
        assert c["eval_args"]["mode"] == "full" and c["eval_args"]["split"] == {"LS": "valid_and_test"}
        assert c["valid_metric"] == "NDCG@10" and c["weight_decay"] == 0.0
        assert c["load_col"]["inter"] == ["user_id", "item_id", "timestamp"]
        if model in SEQUENTIAL:
            assert c["loss_type"] == "CE" and c["train_neg_sample_args"] is None
            assert c["learning_rate"] == 0.001
            assert c["epochs"] == (300 if model == "BERT4Rec" else 200)
            assert c["stopping_step"] == (20 if model == "BERT4Rec" else 10)
        if model in FEATURE_MODELS:  # cùng 3 thuộc tính, không có cột cấm
            assert c["selected_features"] == ["categories", "store", "price_bucket"]
            assert c["load_col"]["item"] == ["item_id", "categories", "store", "price_bucket"]
        else:
            assert "item" not in c["load_col"]


@pytest.mark.parametrize("model", SEQUENTIAL)
def test_dropout_grid_shared(model):
    key = "dropout_prob" if "GRU4Rec" in model else "hidden_dropout_prob"
    assert [train.build_config("s", model, g, 1)[key] for g in train.grid_names(model)] == [0.2, 0.5]


def test_custom_model_resolves():
    pytest.importorskip("recbole")
    cls = train.resolve_model("DIFSR")
    assert cls.__name__ == "DIFSR" and train.resolve_model("SASRec") == "SASRec"
    assert train.resolve_model("AGF-SASRec").__name__ == "AGFSASRec"
    assert train.resolve_model("AGF-GRU4Rec").__name__ == "AGFGRU4Rec"


def test_grid_values():
    assert [train.build_config("s", "SASRec", g, 1)["hidden_dropout_prob"] for g in train.grid_names("SASRec")] == [0.2, 0.5]
    assert [train.build_config("s", "GRU4Rec", g, 1)["dropout_prob"] for g in train.grid_names("GRU4Rec")] == [0.2, 0.5]
    assert [train.build_config("s", "BPR", g, 1)["learning_rate"] for g in train.grid_names("BPR")] == [1e-3, 5e-4]
    with pytest.raises(KeyError):
        train.build_config("s", "SASRec", "d0.9", 1)


def test_overrides_and_deep_merge():
    c = train.build_config("s", "SASRec", "d0.2", 1, {"train_batch_size": 1024, "eval_args": {"order": "RO"}})
    assert c["train_batch_size"] == 1024
    assert c["eval_args"]["order"] == "RO" and c["eval_args"]["mode"] == "full"  # không mất khoá khác
    assert train.parse_overrides(["a=1", "b=0.5", "c=[1,2]"]) == {"a": 1, "b": 0.5, "c": [1, 2]}


# ---------------------------------------------------------------- rank
def _recbole_ndcg10(scores, pos_rows, pos_items):
    """Sao lại cách RecBole tính: topk → pos_idx → DCG (1 item đúng nên IDCG = 1)."""
    _, topk = torch.topk(scores, 20, dim=-1)
    pos = torch.zeros_like(scores, dtype=torch.int)
    pos[pos_rows, pos_items] = 1
    pos_idx = torch.gather(pos, 1, topk).numpy()[:, :10]
    return (pos_idx / np.log2(np.arange(2, 12))).sum(1)


@pytest.mark.parametrize("ties", [False, True])
def test_ranks_match_recbole(ties):
    g = torch.Generator().manual_seed(0)
    n_users, n_items = 64, 300
    scores = torch.randn(n_users, n_items, generator=g)
    if ties:  # kiểu Pop: rất nhiều điểm bằng nhau
        scores = torch.round(scores * 2) / 2
    scores[:, 0] = -np.inf
    rows = torch.arange(n_users)
    items = torch.randint(1, n_items, (n_users,), generator=g)
    rank = train.ranks_from_scores(scores, rows, items).numpy()
    np.testing.assert_allclose(train.ndcg_from_rank(rank, 10), _recbole_ndcg10(scores, rows, items), atol=1e-12)
    assert (rank >= 1).all()


def test_rank_outside_topk():
    scores = torch.arange(100, dtype=torch.float).flip(0)[None, :]  # item 0 cao nhất
    rank = train.ranks_from_scores(scores, torch.tensor([0]), torch.tensor([49]))
    assert rank.item() == 50
    assert train.ndcg_from_rank(np.array([1, 10, 11]), 10).tolist() == [1.0, pytest.approx(1 / np.log2(11)), 0.0]


# ---------------------------------------------------------------- plan / resume
def test_expand_s2_plan():
    plan = train.load_yaml(train.CONFIG_DIR / "plans" / "s2.yaml")
    runs = run_plan.expand(plan)
    assert runs == [("scientific", "Pop", "default", 2023), ("scientific", "BPR", "lr1e-3", 2023),
                    ("scientific", "GRU4Rec", "d0.2", 2023), ("scientific", "SASRec", "d0.2", 2023)]


def test_select_configs_and_shard():
    assert run_plan.select_configs("SASRec", "all") == ["d0.2", "d0.5"]
    assert run_plan.select_configs("SASRec", ["d0.5"]) == ["d0.5"]
    with pytest.raises(KeyError):
        run_plan.select_configs("SASRec", ["d0.9"])
    runs = [(str(i),) for i in range(5)]
    assert run_plan.shard(runs, "0/2") + run_plan.shard(runs, "1/2") == runs[0::2] + runs[1::2]
    assert sorted(run_plan.shard(runs, "0/2") + run_plan.shard(runs, "1/2")) == sorted(runs)


def test_shard_heavy_models_never_parallel():
    plan = train.load_yaml(train.CONFIG_DIR / "plans" / "s3_tune.yaml")
    runs = run_plan.expand(plan)
    heavy = tuple(plan["heavy"])
    s0, s1 = run_plan.shard(runs, "0/2", heavy), run_plan.shard(runs, "1/2", heavy)
    assert sorted(s0 + s1) == sorted(runs)  # đủ, không trùng
    assert all(r[1] not in heavy for r in s1)
    assert sum(r[1] in heavy for r in s0) == 4  # 2 dataset × 2 cấu hình
    cost = lambda s: sum(run_plan.run_cost(r, heavy) for r in s)
    assert abs(cost(s0) - cost(s1)) <= run_plan.HEAVY_COST * run_plan.GAMES_COST  # cân theo thời gian


def test_runner_skips_done(tmp_path, monkeypatch, capsys):
    plan = tmp_path / "p.yaml"
    plan.write_text("datasets: [scientific]\nmodels: [SASRec]\nconfigs: all\nseeds: [2023]\n")
    done = train.run_dir("scientific", "SASRec", "d0.2", 2023, tmp_path)
    done.mkdir(parents=True)
    (done / "metrics.json").write_text("{}")
    calls = []
    monkeypatch.setattr(run_plan.subprocess, "run", lambda cmd, cwd: calls.append(cmd) or
                        type("P", (), {"returncode": 0})())
    assert run_plan.main([str(plan), "--out-root", str(tmp_path)]) == 0
    assert len(calls) == 1 and "d0.5" in calls[0]
    assert "1 đã xong" in capsys.readouterr().out


# ---------------------------------------------------------------- compat
class _Obj:  # lớp tuỳ ý: torch.load(weights_only=True) sẽ từ chối
    x = 1


def test_compat_torch_load(tmp_path):
    path = tmp_path / "ckpt.pth"
    torch.save({"obj": _Obj(), "epoch": 3}, path)
    assert torch.load(path)["epoch"] == 3  # không truyền weights_only → mặc định False


def test_compat_ray_stub():
    compat.apply()
    from ray import tune  # noqa: F401
    assert "ray" in sys.modules


@pytest.mark.parametrize("model", ["BPR", "Pop"])
def test_general_models_eval_many_users_per_batch(model):
    # RecBole: model không tuần tự có số user/batch = eval_batch_size // n_item.
    for g in train.grid_names(model):
        assert train.build_config("s", model, g, 1)["eval_batch_size"] // 26_000 >= 128
