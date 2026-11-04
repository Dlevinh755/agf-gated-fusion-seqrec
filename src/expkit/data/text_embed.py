"""S1 — text embedding cho item (chỉ AGF dùng).

    python -m expkit.data.text_embed --dataset scientific [--device cuda]

Đọc <ds>.item (thứ tự hàng) và items_text.parquet, ghi:
    text_emb.npy          float32 [n_items, 384], chuẩn hoá L2
    text_emb_index.json   danh sách item_id theo đúng thứ tự hàng của text_emb.npy
Căn hàng với ID nội bộ của RecBole làm ở S4 (theo field2id_token['item_id']).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def build_texts(text: pd.DataFrame, items: list[str]) -> list[str]:
    """Text = title + categories; thiếu phần nào thì bỏ phần đó."""
    text = text.set_index("item_id").reindex(items)
    out = []
    for title, cats in zip(text["title"], text["categories"]):
        parts = [p for p in (title, cats) if isinstance(p, str) and p]
        out.append(" | ".join(parts))
    return out


def encode(texts: list[str], device: str | None = None, batch_size: int = 256) -> np.ndarray:
    from sentence_transformers import SentenceTransformer  # import muộn: nặng

    model = SentenceTransformer(MODEL_NAME, device=device)
    emb = model.encode(
        texts, batch_size=batch_size, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=True,
    )
    return emb.astype(np.float32)


def read_item_order(item_file: Path) -> list[str]:
    return pd.read_csv(item_file, sep="\t", usecols=[0], dtype=str).iloc[:, 0].tolist()


def run(data_dir: Path, name: str, encoder=encode, **encode_kwargs) -> np.ndarray:
    items = read_item_order(data_dir / f"{name}.item")
    texts = build_texts(pd.read_parquet(data_dir / "items_text.parquet"), items)
    emb = encoder(texts, **encode_kwargs)
    assert emb.shape[0] == len(items), (emb.shape, len(items))
    np.save(data_dir / "text_emb.npy", emb)
    with open(data_dir / "text_emb_index.json", "w", encoding="utf-8") as f:
        json.dump(items, f)
    return emb


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True, choices=["scientific", "games"])
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args(argv)
    data_dir = args.data_dir or ROOT / "data" / "processed" / args.dataset
    emb = run(data_dir, args.dataset, device=args.device, batch_size=args.batch_size)
    print(f"text_emb.npy {emb.shape}")


if __name__ == "__main__":
    main()
