"""S6 — gói bàn giao thuần PyTorch: features.py khớp prepare.py, trainer tạo mẫu và
đánh giá đúng như RecBole, model thuần torch cho cùng điểm với wrapper RecBole,
item_table.npy khớp điểm trực tiếp. Phần so với RecBole tự bỏ qua khi không có
RecBole; phần còn lại chạy được trong môi trường không cài RecBole."""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from expkit.handoff import features as F
from expkit.handoff import trainer as T

HANDOFF_FILES = [Path(F.__file__), Path(T.__file__)]


# ---------------------------------------------------------------- không phụ thuộc RecBole
def test_handoff_does_not_import_recbole():
    for path in HANDOFF_FILES:
        mods = set()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                mods |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods.add(node.module)
        assert not any(m.split(".")[0] == "recbole" for m in mods), (path, mods)
        expkit = {m for m in mods if m.startswith("expkit")}
        assert expkit <= {"expkit.handoff", "expkit.models.agf_core"}, (path, expkit)
    code = ("import sys, expkit.handoff.trainer, expkit.handoff.features; "
            "bad = [m for m in sys.modules if m.split('.')[0] in ('recbole', 'expkit.compat')]; assert not bad, bad")
    subprocess.run([sys.executable, "-c", code], check=True)


def _synthetic_meta(n=40):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        cats = [f"Top", f"Mid {i % 4}", f"Leaf  {i % 9}", "Deep"][: rng.integers(0, 5)]
        price = [None, f"${rng.uniform(1, 90):.2f}", float(rng.uniform(1, 90)), "N/A", "1,299.00", -1][i % 6]
        rows.append({"parent_asin": f"i{i}", "title": None if i == 3 else f" Item  {i} ", "categories": cats,
                     "main_category": None if i % 7 == 0 else "Main Cat", "store": None if i % 5 == 0 else f"s{i % 6}",
                     "price": price, "average_rating": 4.5, "rating_number": 10})
    return pd.DataFrame(rows)


def test_features_match_prepare():
    from expkit.data import prepare, text_embed

    meta = _synthetic_meta()
    items = [f"i{i}" for i in range(40)][::-1] + ["missing_item"]
    ours, edges = F.build_item_features(meta, items)
    ref_meta = meta[list(prepare.META_FIELDS)].rename(columns={"parent_asin": "item_id"})
    ref, info = prepare.build_item_features(ref_meta, items)
    pd.testing.assert_frame_equal(ours, ref)
    assert edges == info["price_bucket_edges"]
    ref_text = text_embed.build_texts(info["text"], items)
    assert F.build_texts(meta, items) == ref_text
    assert "average_rating" not in F._meta_frame(meta, items).columns


def test_vocab_and_encoding():
    feats, _ = F.build_item_features(_synthetic_meta(), [f"i{i}" for i in range(40)])
    vocab = F.fit_vocab(feats)
    assert all(v[F.PAD] == 0 and sorted(v.values()) == list(range(len(v))) for v in vocab.values())
    enc = F.encode_features(feats, vocab)
    inv = {f: {i: t for t, i in v.items()} for f, v in vocab.items()}
    for r, row in feats.iterrows():
        assert [inv["categories"][c] for c in enc["categories"][r] if c] == row["categories"].split(" ")
        assert inv["store"][enc["store"][r]] == row["store"]
        assert inv["price_bucket"][enc["price"][r]] == row["price_bucket"]
    # item mới có token lạ → [UNK] (nếu vocab có) hoặc 0
    new = pd.DataFrame({"item_id": ["x"], "categories": ["Never_Seen"], "store": ["nope"], "price_bucket": ["p3"]})
    e = F.encode_features(new, vocab)
    assert e["categories"][0, 0] == vocab["categories"].get(F.UNK, 0)


def _toy_inter(n_users=60, n_items=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_users):
        start, step, n = rng.integers(n_items), rng.integers(1, 4), rng.integers(4, 12)
        for t in range(n):
            rows.append((f"u{u}", f"i{(start + t * step) % n_items}", float(1000 + t // 2)))  # có timestamp trùng
    return pd.DataFrame(rows, columns=["user_id", "item_id", "timestamp"])


def test_train_counts_only_train_part():
    inter = T.sort_interactions(_toy_inter())
    items = list(dict.fromkeys(inter["item_id"]))
    counts = F.train_counts(inter, items)
    from_end = inter.groupby("user_id", sort=False).cumcount(ascending=False)
    expected = inter[from_end >= 2]["item_id"].value_counts()
    assert dict(zip(items, counts)) == {i: int(expected.get(i, 0)) for i in items}


def test_build_samples_leave_one_out():
    inter = T.sort_interactions(_toy_inter())
    index = {it: k + 1 for k, it in enumerate(dict.fromkeys(inter["item_id"]))}
    smp = T.build_samples(inter, index, max_len=5)
    n_per_user = inter.groupby("user_id", sort=False).size().to_numpy()
    assert len(smp["valid"]) == len(smp["test"]) == len(n_per_user)
    assert len(smp["train"]) == int((n_per_user - 3).sum())
    assert (smp["train"].seq_len <= 5).all() and (smp["train"].seq_len >= 1).all()
    for s in smp.values():  # căn trái, padding 0 ở cuối
        L = s.seq.shape[1]
        assert ((s.seq != 0).sum(1) == s.seq_len).all()
        assert all((s.seq[i, s.seq_len[i]:] == 0).all() for i in range(len(s)))
    # user 0: valid đích = item kế cuối, lịch sử = mọi item trước đó
    u0 = inter[inter["user_id"] == inter["user_id"].iloc[0]]["item_id"].map(index).to_numpy()
    v = smp["valid"]
    assert v.target[0] == u0[-2] and list(v.hist_idx[v.hist_ptr[0]:v.hist_ptr[1]]) == list(u0[:-2])
    assert list(v.seq[0, :v.seq_len[0]]) == list(u0[:-2][-5:])
    assert smp["test"].target[0] == u0[-1]


def _items_from_inter(inter, use_text=True, seed=0):
    rng = np.random.default_rng(seed)
    items = list(dict.fromkeys(T.sort_interactions(inter)["item_id"]))
    meta = pd.DataFrame({"parent_asin": items, "title": [f"t {i}" for i in items],
                         "categories": [["A", f"B{k % 3}"] for k in range(len(items))],
                         "main_category": "M", "store": [f"s{k % 4}" for k in range(len(items))],
                         "price": [float(k + 1) for k in range(len(items))]})
    text = rng.standard_normal((len(items), 384)).astype(np.float32) if use_text else None
    return T.prepare_items(inter, meta, use_text, text=text)


@pytest.mark.parametrize("backbone", ["sasrec", "gru4rec"])
def test_train_export_and_item_table(tmp_path, backbone):
    inter = _toy_inter()
    items = _items_from_inter(inter)
    cfg = T.MethodConfig(backbone=backbone, max_len=8, epochs=40, patience=5, dropout=0.0, lr=5e-3,
                         batch_size=256)
    res = T.train(cfg, inter, items, seed=1, device="cpu", log=lambda *_: None)
    assert res["valid"]["ndcg@10"] > 0.3  # dữ liệu có cấu trúc → học được
    m = T.export(res, cfg, items, tmp_path, seed=1)
    for f in ["model_state.pt", "item_table.npy", "item_vocab.json", "feature_vocab.json",
              "price_bucket_edges.json", "metrics.json"]:
        assert (tmp_path / f).exists()
    assert m["item_table_max_abs_diff"] < 1e-5
    # nạp lại từ artifact rồi phục vụ chỉ bằng item_table.npy
    state = torch.load(tmp_path / "model_state.pt", weights_only=False)
    model = T.build_model(T.MethodConfig(**state["method_config"]), items)
    model.load_state_dict(state["state_dict"])
    model.eval()
    h = torch.as_tensor(np.load(tmp_path / "item_table.npy"))
    v = res["samples"]["valid"]
    seq, lens = torch.as_tensor(v.seq[:64]), torch.as_tensor(v.seq_len[:64])
    with torch.no_grad():
        torch.testing.assert_close(model.score_with_tables(seq, lens, h, h), model(seq, lens), atol=1e-5, rtol=0)
    assert json.loads((tmp_path / "item_vocab.json").read_text())[0] == T.PAD


def test_seed_reproducible():
    inter = _toy_inter(30)
    items = _items_from_inter(inter)
    cfg = T.MethodConfig(max_len=6, epochs=3, patience=5)
    a = T.train(cfg, inter, items, seed=7, device="cpu", log=lambda *_: None)
    b = T.train(cfg, inter, items, seed=7, device="cpu", log=lambda *_: None)
    assert a["valid"] == b["valid"]


# ---------------------------------------------------------------- so với RecBole (bỏ qua nếu không có)
@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    pytest.importorskip("recbole")
    from test_agf import _write_fake

    root = tmp_path_factory.mktemp("handoff")
    return root, _write_fake(root)


def _fake_inter(root):
    return T.read_atomic_inter(root / "fake" / "fake.inter")


def test_samples_match_recbole(fake):
    from test_agf import _build

    root, _ = fake
    ds, train_data, net = _build(root, "AGF-SASRec")
    tok = ds.field2id_token["item_id"]
    utok = ds.field2id_token["user_id"]
    index = {t: i for i, t in enumerate(tok) if i > 0}
    ours = T.build_samples(T.sort_interactions(_fake_inter(root)), index, max_len=50)["train"]
    users = list(dict.fromkeys(T.sort_interactions(_fake_inter(root))["user_id"]))
    mine = sorted((users[u], tuple(s[:n]), t) for u, s, n, t in zip(ours.user, ours.seq, ours.seq_len, ours.target))
    theirs = []
    for batch in train_data:
        for u, s, n, t in zip(batch["user_id"], batch["item_id_list"], batch["item_length"], batch["item_id"]):
            theirs.append((utok[int(u)], tuple(int(x) for x in s[:int(n)]), int(t)))
    assert mine == sorted(theirs)


@pytest.mark.parametrize("model, backbone", [("AGF-SASRec", "sasrec"), ("AGF-GRU4Rec", "gru4rec")])
def test_pure_torch_model_matches_recbole_wrapper(fake, model, backbone):
    """Cùng trọng số + cùng thuộc tính → cùng điểm, cùng loss, cùng metric valid."""
    from recbole.config import Config
    from recbole.data import create_dataset, data_preparation
    from recbole.utils import get_trainer, init_seed

    from expkit.run import train

    root, _ = fake
    conf = train.build_config("fake", model, "d0.2", 2023)
    conf.update(data_path=str(root), use_gpu=False, gpu_id="", checkpoint_dir=str(root / "ckpt"))
    config = Config(model=train.resolve_model(model), dataset="fake", config_dict=conf)
    init_seed(2023, True)
    ds = create_dataset(config)
    train_data, valid_data, _ = data_preparation(config, ds)
    net = train.resolve_model(model)(config, train_data._dataset)
    pure = T.AGFSequentialModel(net.n_items, ds.num("categories"), ds.num("store"), ds.num("price_bucket"),
                                backbone=backbone, max_len=50)
    pure.set_item_features(net.attr_categories, net.attr_store, net.attr_price, net.text_table, net.train_counts)
    pure.load_state_dict(net.state_dict(), strict=True)
    net.eval(), pure.eval()
    batch = next(iter(train_data))
    seq, lens = batch["item_id_list"], batch["item_length"]
    with torch.no_grad():
        torch.testing.assert_close(pure(seq, lens), net.full_sort_predict(batch), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(pure.loss(seq, lens, batch["item_id"]), net.calculate_loss(batch))
    # metric valid: evaluate() của trainer thuần torch = Trainer.evaluate của RecBole
    rb = get_trainer(config["MODEL_TYPE"], config["model"])(config, net).evaluate(
        valid_data, load_best_model=False, show_progress=False)
    index = {t: i for i, t in enumerate(ds.field2id_token["item_id"]) if i > 0}
    smp = T.build_samples(T.sort_interactions(_fake_inter(root)), index, 50)["valid"]
    ours = T.evaluate(pure, smp, device="cpu")
    for k in ["ndcg@10", "recall@10", "ndcg@20", "recall@20"]:
        assert ours[k] == pytest.approx(float(rb[k]), abs=1e-6), k


# ---------------------------------------------------------------- dữ liệu thật (bỏ qua nếu chưa có)
ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("dataset, raw", [("scientific", "meta_Industrial_and_Scientific.jsonl")])
def test_real_features_match_item_file(dataset, raw):
    proc = ROOT / "data" / "processed" / dataset
    meta_path = ROOT / "data" / "raw" / raw
    if not (proc / f"{dataset}.item").exists() or not meta_path.exists():
        pytest.skip("chưa có dữ liệu thật")
    item = pd.read_csv(proc / f"{dataset}.item", sep="\t", dtype=str, keep_default_na=False)
    item.columns = [c.split(":")[0] for c in item.columns]
    items = item["item_id"].tolist()
    meta = T.read_meta_jsonl(meta_path, set(items))
    feats, edges = F.build_item_features(meta, items)
    pd.testing.assert_frame_equal(feats, item[["item_id", "categories", "store", "price_bucket"]])
    assert edges == json.loads((proc / "price_bucket_edges.json").read_text())
    inter = T.sort_interactions(T.read_atomic_inter(proc / f"{dataset}.inter"))
    pop = json.loads((proc / "item_popularity.json").read_text())
    assert dict(zip(items, F.train_counts(inter, items).tolist())) == pop
    # text: cùng chuỗi đầu vào với text_embed (S1)
    from expkit.data import text_embed
    assert F.build_texts(meta, items) == text_embed.build_texts(pd.read_parquet(proc / "items_text.parquet"), items)
