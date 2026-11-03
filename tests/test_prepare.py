"""Test S1 trên dữ liệu giả nhỏ (không tải dữ liệu thật)."""
from __future__ import annotations

import json
import random

import numpy as np
import pandas as pd
import pytest

from expkit.data import prepare, text_embed

N_USERS, N_ITEMS = 40, 25


@pytest.fixture(scope="module")
def raw_files(tmp_path_factory):
    d = tmp_path_factory.mktemp("raw")
    rng = random.Random(0)
    rows = []
    for u in range(N_USERS):
        for i in rng.sample(range(N_ITEMS), rng.randint(6, 12)):
            rows.append((f"U{u}", f"I{i}", rng.randint(1, 50) * 1000))
    # trùng (user, item): bản sau có timestamp muộn hơn → phải bị bỏ
    rows += [(u, i, t + 10**9) for u, i, t in rows[:15]]
    # Loại dây chuyền: I_rare có 4 user → bị loại vòng 1; U_weak (5 tương tác,
    # gồm I_rare) còn 4 → bị loại vòng 2; I_cascade (5 user, gồm U_weak) còn 4
    # → bị loại vòng 3.
    rows += [("U_weak", f"I{i}", 1000 * i) for i in range(3)]
    rows += [("U_weak", "I_rare", 5), ("U_weak", "I_cascade", 6)]
    rows += [(f"U{u}", "I_rare", 999_000) for u in range(3)]
    rows += [(f"U{u}", "I_cascade", 998_000) for u in range(4)]
    inter = pd.DataFrame(rows, columns=["user_id", "parent_asin", "timestamp"])
    inter.insert(2, "rating", 5.0)
    inter_path = d / "inter.csv"
    inter.to_csv(inter_path, index=False)

    meta_path = d / "meta.jsonl"
    with open(meta_path, "w", encoding="utf-8") as f:
        for i in range(N_ITEMS):
            if i == 0:
                continue  # item không có metadata
            rec = {
                "parent_asin": f"I{i}",
                "title": None if i == 1 else f"Item number {i}",
                "main_category": "Main Cat",
                # 5 item rỗng categories → fallback "Main Cat" đủ ngưỡng 5
                "categories": [] if i % 5 == 2 else ["Top Level", f"Mid {i % 2}", f"Leaf {i}", "Too Deep"],
                "store": None if i == 3 else ("Big Store" if i < 15 else f"Tiny {i}"),
                "price": [None, "$12.50", "—", 7][i % 4] if i < 8 else float(i),
                "average_rating": 4.5, "rating_number": 99, "bought_together": ["I1"],
            }
            f.write(json.dumps(rec) + "\n")
    return inter_path, meta_path, inter


@pytest.fixture(scope="module")
def out(raw_files, tmp_path_factory):
    inter_path, meta_path, _ = raw_files
    d = tmp_path_factory.mktemp("processed")
    stats = prepare.process(inter_path, meta_path, d, "toy")
    inter = pd.read_csv(d / "toy.inter", sep="\t", dtype={"user_id:token": str, "item_id:token": str})
    item = pd.read_csv(d / "toy.item", sep="\t", dtype=str)
    return d, stats, inter, item


def test_atomic_headers(out):
    _, _, inter, item = out
    assert list(inter.columns) == prepare.INTER_HEADER
    assert list(item.columns) == prepare.ITEM_HEADER


def test_k_core(out):
    _, _, inter, _ = out
    assert inter["user_id:token"].value_counts().min() >= 5
    assert inter["item_id:token"].value_counts().min() >= 5
    assert "U_weak" not in set(inter["user_id:token"])
    assert {"I_rare", "I_cascade"}.isdisjoint(set(inter["item_id:token"]))


def test_no_duplicates_and_keep_earliest(out, raw_files):
    _, _, inter, _ = out
    assert not inter.duplicated(["user_id:token", "item_id:token"]).any()
    raw = raw_files[2]
    earliest = raw.groupby(["user_id", "parent_asin"])["timestamp"].min()
    got = inter.set_index(["user_id:token", "item_id:token"])["timestamp:float"]
    assert (got == earliest.reindex(got.index).to_numpy()).all()


def test_timestamp_non_decreasing_per_user(out):
    _, _, inter, _ = out
    users = inter["user_id:token"]
    assert (users != users.shift()).cumsum().is_monotonic_increasing  # mỗi user một khối liền
    assert inter.groupby("user_id:token")["timestamp:float"].apply(lambda s: s.is_monotonic_increasing).all()


def test_no_forbidden_columns(out):
    d, _, inter, item = out
    cols = set(inter.columns) | set(item.columns) | set(pd.read_parquet(d / "items_text.parquet").columns)
    names = {c.split(":")[0] for c in cols}
    assert names.isdisjoint({*prepare.FORBIDDEN_FIELDS, "rating"})
    assert set(prepare.META_FIELDS).isdisjoint(prepare.FORBIDDEN_FIELDS)


def test_item_file_matches_inter(out):
    _, _, inter, item = out
    assert set(item["item_id:token"]) == set(inter["item_id:token"])
    assert item["item_id:token"].is_unique


def test_attributes(out):
    _, stats, _, item = out
    item = item.set_index("item_id:token")
    assert item.loc["I0"].tolist() == [prepare.MISSING] * 3  # không có metadata
    assert item.loc["I3", "store:token"] == prepare.MISSING
    assert item.loc["I20", "store:token"] == prepare.UNK  # store chỉ 1 item
    assert item.loc["I5", "store:token"] == "Big Store"
    cats = item.loc["I5", "categories:token_seq"].split(" ")
    assert len(cats) <= prepare.MAX_CATEGORY_LEVELS and "Top_Level" in cats
    assert prepare.UNK in cats  # "Leaf 5" chỉ 1 item
    assert item.loc["I2", "categories:token_seq"] == "Main_Cat"  # rỗng → main_category
    assert item.loc["I4", "price_bucket:token"] == prepare.MISSING  # price None
    assert item.loc["I6", "price_bucket:token"] == prepare.MISSING  # "—"
    assert item.loc["I5", "price_bucket:token"].startswith("p")  # "$12.50"
    assert 0 < stats["missing_rate"]["meta"] < 1


def test_price_buckets():
    edges = prepare.price_edges(list(range(1, 101)))
    assert len(edges) == prepare.N_PRICE_BUCKETS - 1
    buckets = {prepare.price_bucket(float(p), edges) for p in range(1, 101)}
    assert buckets == {f"p{b}" for b in range(prepare.N_PRICE_BUCKETS)}
    assert prepare.parse_price("$1,299.00") == 1299.0
    assert prepare.parse_price("None") is None and prepare.parse_price(0) is None


def test_popularity_counts_train_only(out):
    d, _, inter, item = out
    pop = json.load(open(d / "item_popularity.json", encoding="utf-8"))
    assert set(pop) == set(item["item_id:token"])
    train = inter[inter.groupby("user_id:token").cumcount(ascending=False) >= 2]
    expected = train["item_id:token"].value_counts()
    for k, v in pop.items():
        assert v == expected.get(k, 0)
    assert sum(pop.values()) == len(inter) - 2 * inter["user_id:token"].nunique()


def test_stats(out):
    _, stats, inter, item = out
    assert stats["n_interactions"] == len(inter)
    assert stats["n_items"] == len(item)
    assert stats["removed_duplicates"] == 15
    assert len(stats["sha256"]["inter"]) == 64


def test_text_embed_rows_match_items(out):
    d, _, _, item = out

    def fake_encoder(texts):
        assert all(isinstance(t, str) for t in texts)
        return np.ones((len(texts), 384), dtype=np.float32)

    emb = text_embed.run(d, "toy", encoder=fake_encoder)
    assert emb.shape == (len(item), 384)
    assert json.load(open(d / "text_emb_index.json", encoding="utf-8")) == item["item_id:token"].tolist()
    assert np.load(d / "text_emb.npy").shape[0] == len(item)


def test_build_texts():
    df = pd.DataFrame({"item_id": ["a", "b", "c"], "title": ["T", None, None], "categories": ["X > Y", "Z", ""]})
    assert text_embed.build_texts(df, ["c", "a", "b"]) == ["", "T | X > Y", "Z"]
