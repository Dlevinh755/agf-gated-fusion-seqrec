"""S1 — tải và tiền xử lý dữ liệu (thiết kế mục 3.1–3.3).

    python -m expkit.data.prepare --dataset scientific

Đầu ra trong data/processed/<ds>/:
    <ds>.inter, <ds>.item        file atomic của RecBole
    item_popularity.json         số lần xuất hiện của item trong TRAIN
    price_bucket_edges.json      biên quantile của price_bucket
    items_text.parquet           title + categories thô, đầu vào của text_embed
    stats.json                   Table 1 của paper
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]

MIN_CORE = 5
MIN_TOKEN_COUNT = 5  # categories: token xuất hiện ở dưới 5 item → [UNK]
MIN_STORE_ITEMS = 5  # store có dưới 5 item → [UNK]
N_PRICE_BUCKETS = 10
MAX_CATEGORY_LEVELS = 3
UNK = "[UNK]"
MISSING = "[MISSING]"

# Chỉ đọc đúng các trường này từ metadata. Các trường gây rò rỉ
# (average_rating, rating_number, bought_together) không bao giờ được giữ lại.
META_FIELDS = ("parent_asin", "title", "main_category", "categories", "store", "price")
FORBIDDEN_FIELDS = ("average_rating", "rating_number", "bought_together")

INTER_HEADER = ["user_id:token", "item_id:token", "timestamp:float"]
ITEM_HEADER = ["item_id:token", "categories:token_seq", "store:token", "price_bucket:token"]


# ---------------------------------------------------------------- tải dữ liệu
def load_dataset_config(name: str) -> dict:
    with open(ROOT / "configs" / "datasets" / f"{name}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> Path:
    """Tải về dest nếu chưa có (ghi ra .part rồi đổi tên để không để lại file dở)."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as resp, open(part, "wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    part.rename(dest)
    return dest


# ---------------------------------------------------------------- tương tác
def read_interactions(path: Path) -> pd.DataFrame:
    """Đọc file rating_only, bỏ rating (coi mọi review là tương tác ngầm).
    Cột `row` giữ thứ tự dòng gốc để phá hoà timestamp."""
    df = pd.read_csv(
        path,
        usecols=["user_id", "parent_asin", "timestamp"],
        dtype={"user_id": str, "parent_asin": str, "timestamp": np.int64},
    )
    df = df.rename(columns={"parent_asin": "item_id"})
    df["row"] = np.arange(len(df), dtype=np.int64)
    return df[["user_id", "item_id", "timestamp", "row"]]


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Giữ lần tương tác sớm nhất của mỗi cặp (user, item)."""
    df = df.sort_values(["user_id", "item_id", "timestamp", "row"], kind="stable")
    return df.drop_duplicates(["user_id", "item_id"], keep="first")


def k_core(df: pd.DataFrame, k: int = MIN_CORE) -> pd.DataFrame:
    """Lọc lặp tới khi mọi user và item có ≥ k tương tác."""
    while True:
        u = df["user_id"].map(df["user_id"].value_counts())
        i = df["item_id"].map(df["item_id"].value_counts())
        keep = (u >= k) & (i >= k)
        if keep.all():
            return df
        df = df[keep]


def sort_sequences(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["user_id", "timestamp", "row"], kind="stable").reset_index(drop=True)


def train_mask(df_sorted: pd.DataFrame) -> pd.Series:
    """Leave-one-out: item cuối → test, kế cuối → valid, còn lại → train.
    df_sorted phải đã qua sort_sequences."""
    from_end = df_sorted.groupby("user_id", sort=False).cumcount(ascending=False)
    return from_end >= 2


def item_popularity(df_sorted: pd.DataFrame, items: list[str]) -> dict[str, int]:
    counts = df_sorted.loc[train_mask(df_sorted), "item_id"].value_counts()
    return {item: int(counts.get(item, 0)) for item in items}


# ---------------------------------------------------------------- metadata
def read_meta(path: Path, items: set[str]) -> pd.DataFrame:
    """Đọc JSONL theo dòng, chỉ giữ item thuộc 5-core và các trường META_FIELDS."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("parent_asin") in items:
                rows.append({k: rec.get(k) for k in META_FIELDS})
    meta = pd.DataFrame(rows, columns=list(META_FIELDS))
    return meta.drop_duplicates("parent_asin", keep="first").rename(columns={"parent_asin": "item_id"})


def _clean(value) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = " ".join(str(value).split())
    return s or None


def raw_categories(categories, main_category) -> list[str]:
    """Tối đa 3 cấp đầu của categories; rỗng thì dùng main_category."""
    cats = [c for c in (_clean(x) for x in (categories or [])) if c][:MAX_CATEGORY_LEVELS]
    if not cats and _clean(main_category):
        cats = [_clean(main_category)]
    return cats


def parse_price(value) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        p = float(value)
    else:
        try:
            p = float(str(value).replace("$", "").replace(",", "").strip())
        except ValueError:
            return None
    return p if np.isfinite(p) and p > 0 else None


def price_edges(prices: list[float]) -> list[float]:
    qs = np.linspace(0, 1, N_PRICE_BUCKETS + 1)[1:-1]
    return [float(x) for x in np.quantile(np.asarray(prices, dtype=float), qs)]


def price_bucket(p: float | None, edges: list[float]) -> str:
    if p is None:
        return MISSING
    return f"p{int(np.searchsorted(edges, p, side='right'))}"


def build_item_features(meta: pd.DataFrame, items: list[str]) -> tuple[pd.DataFrame, dict]:
    """Trả về (bảng thuộc tính theo thứ tự `items`, thông tin phụ cho stats)."""
    in_meta = pd.Index(items).isin(meta["item_id"])
    meta = meta.set_index("item_id").reindex(items)

    cats = [
        raw_categories(c if isinstance(c, list) else None, m)
        for c, m in zip(meta["categories"], meta["main_category"])
    ]
    cat_tokens = [[c.replace(" ", "_") for c in cs] for cs in cats]
    token_freq = Counter(t for ts in cat_tokens for t in set(ts))
    categories = []
    for ts in cat_tokens:
        mapped = list(dict.fromkeys(t if token_freq[t] >= MIN_TOKEN_COUNT else UNK for t in ts))
        categories.append(" ".join(mapped) if mapped else MISSING)

    stores_raw = [_clean(s) for s in meta["store"]]
    store_freq = Counter(s for s in stores_raw if s)
    stores = [
        MISSING if s is None else (s if store_freq[s] >= MIN_STORE_ITEMS else UNK)
        for s in stores_raw
    ]

    prices = [parse_price(p) for p in meta["price"]]
    edges = price_edges([p for p in prices if p is not None])
    buckets = [price_bucket(p, edges) for p in prices]

    features = pd.DataFrame(
        {"item_id": items, "categories": categories, "store": stores, "price_bucket": buckets}
    )
    titles = [_clean(t) for t in meta["title"]]
    text = pd.DataFrame(
        {"item_id": items, "title": titles, "categories": [" > ".join(cs) for cs in cats]}
    )
    n = len(items)
    info = {
        "price_bucket_edges": edges,
        "text": text,
        "missing_rate": {
            "meta": float((~in_meta).mean()),
            "categories": sum(not cs for cs in cats) / n,
            "store": sum(s is None for s in stores_raw) / n,
            "price": sum(p is None for p in prices) / n,
            "title": sum(t is None for t in titles) / n,
        },
        "unk_rate": {
            "categories_item": sum(UNK in c.split(" ") for c in categories) / n,
            "store": sum(s == UNK for s in stores) / n,
        },
        "vocab_size": {
            "categories": len({t for c in categories for t in c.split(" ")}),
            "store": len(set(stores)),
            "price_bucket": len(set(buckets)),
        },
    }
    return features, info


# ---------------------------------------------------------------- ghi file
def write_atomic(df: pd.DataFrame, header: list[str], path: Path) -> None:
    out = df.copy()
    out.columns = header
    out.to_csv(path, sep="\t", index=False, lineterminator="\n")


def process(inter_path: Path, meta_path: Path, out_dir: Path, name: str) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = read_interactions(inter_path)
    dedup = drop_duplicates(raw)
    core = sort_sequences(k_core(dedup))

    # Thứ tự item cố định: theo lần xuất hiện đầu tiên trong file .inter.
    items = list(dict.fromkeys(core["item_id"]))
    meta = read_meta(meta_path, set(items))
    features, info = build_item_features(meta, items)

    # File đã sắp theo (user, timestamp, row). Timestamp giữ nguyên (ms); khi
    # hoà, thứ tự dòng trong file là thứ tự chuỗi. S2 phải kiểm tra RecBole
    # sort ổn định để không đảo thứ tự các tương tác cùng timestamp.
    write_atomic(core[["user_id", "item_id", "timestamp"]], INTER_HEADER, out_dir / f"{name}.inter")
    write_atomic(features, ITEM_HEADER, out_dir / f"{name}.item")
    info["text"].to_parquet(out_dir / "items_text.parquet", index=False)

    with open(out_dir / "item_popularity.json", "w", encoding="utf-8") as f:
        json.dump(item_popularity(core, items), f)
    with open(out_dir / "price_bucket_edges.json", "w", encoding="utf-8") as f:
        json.dump(info["price_bucket_edges"], f)

    seq_len = core.groupby("user_id").size()
    n_users, n_items, n_inter = int(core["user_id"].nunique()), len(items), len(core)
    stats = {
        "dataset": name,
        "n_users": n_users,
        "n_items": n_items,
        "n_interactions": n_inter,
        "density": n_inter / (n_users * n_items),
        "seq_len_mean": float(seq_len.mean()),
        "seq_len_median": float(seq_len.median()),
        "seq_len_max": int(seq_len.max()),
        "raw_interactions": len(raw),
        "removed_duplicates": len(raw) - len(dedup),
        "removed_by_kcore": len(dedup) - len(core),
        "missing_rate": info["missing_rate"],
        "unk_rate": info["unk_rate"],
        "vocab_size": info["vocab_size"],
        "sha256": {"inter": sha256_file(inter_path), "meta": sha256_file(meta_path)},
    }
    with open(out_dir / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    return stats


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True, choices=["scientific", "games"])
    ap.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--skip-download", action="store_true", help="chỉ dùng file đã có trong raw-dir")
    args = ap.parse_args(argv)

    cfg = load_dataset_config(args.dataset)
    inter_path = args.raw_dir / Path(cfg["inter_url"]).name
    meta_path = args.raw_dir / Path(cfg["meta_url"]).name
    if not args.skip_download:
        download(cfg["inter_url"], inter_path)
        download(cfg["meta_url"], meta_path)
    out_dir = args.out_dir or ROOT / "data" / "processed" / args.dataset

    stats = process(inter_path, meta_path, out_dir, args.dataset)
    stats["source"] = {"inter_url": cfg["inter_url"], "meta_url": cfg["meta_url"]}
    with open(out_dir / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps({k: v for k, v in stats.items() if k != "sha256"}, indent=2))


if __name__ == "__main__":
    main()
