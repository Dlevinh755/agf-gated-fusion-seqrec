"""S5 — phân tích theo độ phổ biến của item (RQ4, Fig. 2–3). Không train thêm.

    python -m expkit.analysis.per_user gates     # cần checkpoint: ghi gates.parquet cho mỗi run AGF
    python -m expkit.analysis.per_user groups    # từ per_user.parquet + gates.parquet → bảng nhóm

Nhóm độ phổ biến: n_i = số lần item xuất hiện trong TRAIN (item_popularity.json).
Biên nhóm = ngũ phân vị của n_(item đúng) trên các user test (mỗi nhóm ~20% user;
item cùng n luôn chung nhóm). Cổng: g_i trung bình theo chiều d, rồi trung bình
theo item trong nhóm (cùng biên với Fig. 2). Kết quả lấy trung bình qua seed.

Ghi results/tables/popularity_groups.csv và gate_groups.csv.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from expkit.run.select_best import BEST_FILE, load_best
from expkit.run.train import DATA_DIR, RUNS_DIR

SEEDS = [2023, 2024, 2025]
N_GROUPS = 5
# Fig. 2: backbone so với AGF, kèm baseline có thuộc tính mạnh nhất
GROUP_MODELS = ["GRU4Rec", "AGF-GRU4Rec", "SASRec", "SASRecF", "FDSA", "AGF-SASRec"]
GATE_MODELS = ["AGF-SASRec", "AGF-GRU4Rec"]
TABLES = RUNS_DIR.parent / "tables"


def train_counts(dataset: str, data_dir: Path = DATA_DIR) -> pd.Series:
    with open(Path(data_dir) / dataset / "item_popularity.json", encoding="utf-8") as f:
        return pd.Series(json.load(f), dtype="int64")


def group_edges(target_counts: np.ndarray, n_groups: int = N_GROUPS) -> np.ndarray:
    """Biên trong (n_groups-1 giá trị, không trùng) theo phân vị trên user test."""
    qs = np.quantile(np.asarray(target_counts, dtype=float), np.linspace(0, 1, n_groups + 1)[1:-1])
    return np.unique(qs)


def assign_groups(counts, edges: np.ndarray) -> np.ndarray:
    """Nhóm 1..k: nhóm j gồm n ∈ (edge_{j-1}, edge_j] (nhóm 1: n ≤ edge_1)."""
    return np.searchsorted(edges, np.asarray(counts, dtype=float), side="left") + 1


def group_labels(edges: np.ndarray, counts) -> dict[int, str]:
    counts = np.asarray(counts)
    groups = assign_groups(counts, edges)
    return {g: f"G{g} [{counts[groups == g].min()}–{counts[groups == g].max()}]" for g in np.unique(groups)}


def user_ndcg(dataset: str, model: str, cfg: str, seeds=SEEDS, runs_root: Path = RUNS_DIR) -> pd.DataFrame:
    """NDCG@10 theo user, trung bình qua seed. Báo lỗi nếu thiếu seed hoặc user/item lệch."""
    frames = []
    for s in seeds:
        p = Path(runs_root) / dataset / model / cfg / f"seed{s}" / "per_user.parquet"
        df = pd.read_parquet(p, columns=["user_id", "item_id", "ndcg@10"]).set_index("user_id").sort_index()
        frames.append(df)
    base = frames[0]
    for df in frames[1:]:
        if not (df.index.equals(base.index) and (df["item_id"] == base["item_id"]).all()):
            raise AssertionError(f"{dataset}/{model}/{cfg}: user hoặc item test lệch giữa các seed")
    out = base[["item_id"]].copy()
    out["ndcg@10"] = np.mean([df["ndcg@10"].to_numpy() for df in frames], axis=0)
    return out


def popularity_table(dataset: str, models: dict[str, str], seeds=SEEDS, runs_root: Path = RUNS_DIR,
                     data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, np.ndarray]:
    """models: {model: cfg}. Trả về bảng (group, label, n_users, mean n, NDCG@10 của từng model) và biên."""
    counts = train_counts(dataset, data_dir)
    per_model = {m: user_ndcg(dataset, m, c, seeds, runs_root) for m, c in models.items()}
    first = next(iter(per_model.values()))
    target = counts.reindex(first["item_id"]).fillna(0).astype(int).to_numpy()
    edges = group_edges(target)
    groups = assign_groups(target, edges)
    labels = group_labels(edges, target)
    rows = []
    for g in sorted(labels):
        mask = groups == g
        row = {"dataset": dataset, "group": int(g), "label": labels[g], "n_users": int(mask.sum()),
               "share_users": float(mask.mean()), "mean_count": float(target[mask].mean())}
        for m, df in per_model.items():
            row[m] = float(df["ndcg@10"].to_numpy()[mask].mean())
        rows.append(row)
    rows.append({"dataset": dataset, "group": 0, "label": "all", "n_users": len(target), "share_users": 1.0,
                 "mean_count": float(target.mean()),
                 **{m: float(df["ndcg@10"].mean()) for m, df in per_model.items()}})
    return pd.DataFrame(rows), edges


# ---------------------------------------------------------------- cổng
def export_gates(run_path: Path, device: str = "cpu") -> Path:
    """g_i trung bình theo chiều d cho mọi item (cần model.pth) → gates.parquet."""
    from expkit.run.load import load_run

    net, ds, _, _ = load_run(run_path, device)
    g = net.gate_table()
    if g is None:
        raise ValueError(f"{run_path}: model không có cổng (fusion != gate)")
    tokens = ds.field2id_token[ds.iid_field]
    df = pd.DataFrame({"item_id": tokens[1:], "train_count": net.train_counts[1:].cpu().numpy(),
                       "gate_mean": g[1:].mean(dim=1).cpu().numpy(), "gate_std_d": g[1:].std(dim=1).cpu().numpy()})
    out = Path(run_path) / "gates.parquet"
    df.to_parquet(out, index=False)
    return out


def gate_table(dataset: str, model: str, cfg: str, edges: np.ndarray, seeds=SEEDS,
               runs_root: Path = RUNS_DIR) -> pd.DataFrame:
    """Giá trị cổng trung bình theo nhóm độ phổ biến của item (biên của Fig. 2)."""
    frames = [pd.read_parquet(Path(runs_root) / dataset / model / cfg / f"seed{s}" / "gates.parquet")
              .set_index("item_id").sort_index() for s in seeds]
    gate = np.mean([f["gate_mean"].to_numpy() for f in frames], axis=0)
    counts = frames[0]["train_count"].to_numpy()
    groups = assign_groups(counts, edges)
    labels = group_labels(edges, counts)
    rows = [{"dataset": dataset, "model": model, "group": int(g), "label": labels[g],
             "n_items": int((groups == g).sum()), "gate_mean": float(gate[groups == g].mean()),
             "gate_std_items": float(gate[groups == g].std())} for g in sorted(labels)]
    cold = counts == 0
    rows.append({"dataset": dataset, "model": model, "group": -1, "label": "cold (n=0)", "n_items": int(cold.sum()),
                 "gate_mean": float(gate[cold].mean()) if cold.any() else float("nan"),
                 "gate_std_items": float(gate[cold].std()) if cold.any() else float("nan")})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- CLI
def _best(best: dict, ds: str, model: str) -> str:
    return best[ds][model]["cfg"]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["gates", "groups"])
    ap.add_argument("--datasets", nargs="+", default=["scientific", "games"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out-dir", type=Path, default=TABLES)
    args = ap.parse_args(argv)
    best = load_best(BEST_FILE)["best"]

    if args.cmd == "gates":
        for ds in args.datasets:
            for m in GATE_MODELS:
                for s in SEEDS:
                    run = RUNS_DIR / ds / m / _best(best, ds, m) / f"seed{s}"
                    if (run / "gates.parquet").exists():
                        print("[skip]", run)
                        continue
                    print("→", export_gates(run, args.device))
        return

    pop, gates = [], []
    for ds in args.datasets:
        table, edges = popularity_table(ds, {m: _best(best, ds, m) for m in GROUP_MODELS})
        pop.append(table)
        gates += [gate_table(ds, m, _best(best, ds, m), edges) for m in GATE_MODELS]
    pop, gates = pd.concat(pop), pd.concat(gates)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pop.to_csv(args.out_dir / "popularity_groups.csv", index=False)
    gates.to_csv(args.out_dir / "gate_groups.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(pop.round(4).to_string(index=False))
        print(gates.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
