"""S5 — kiểm định (thiết kế mục 5): Wilcoxon signed-rank trên NDCG@10 theo user
(trung bình qua 3 seed), hai phía, hiệu chỉnh Holm trong từng họ so sánh, α = 0,05.

    python -m expkit.analysis.stats

Họ "main" (Table 2), mỗi dataset: AGF-SASRec vs SASRec, AGF-GRU4Rec vs GRU4Rec,
AGF-SASRec vs baseline mạnh nhất còn lại. "Mạnh nhất" chọn theo VALID NDCG@10
trung bình (summary.csv), không theo test. Họ "ablation" (Table 3): AGF-SASRec
đầy đủ vs từng biến thể trên scientific. Holm áp dụng cho cả họ (mọi dataset).

Ghi results/tables/stats_main.csv và stats_ablation.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from expkit.analysis.per_user import SEEDS, user_ndcg
from expkit.run.select_best import BEST_FILE, load_best
from expkit.run.train import CONFIG_DIR, RUNS_DIR, VARIANT_SEP, load_yaml

ALPHA = 0.05
TABLES = RUNS_DIR.parent / "tables"
AGF = {"AGF-SASRec": "SASRec", "AGF-GRU4Rec": "GRU4Rec"}
ABLATION = ["no_output_fusion", "no_gate", "no_popularity", "no_text", "id_only"]


def holm(pvalues) -> np.ndarray:
    """p đã hiệu chỉnh Holm–Bonferroni (đơn điệu, chặn ở 1)."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def compare(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """a, b: user_ndcg() của 2 model trên cùng dataset. Hiệu = a − b."""
    if not (a.index.equals(b.index) and (a["item_id"] == b["item_id"]).all()):
        raise AssertionError("hai model khác tập user/item test")
    x, y = a["ndcg@10"].to_numpy(), b["ndcg@10"].to_numpy()
    diff = x - y
    nonzero = int((diff != 0).sum())
    p = float(wilcoxon(x, y, zero_method="wilcox", alternative="two-sided").pvalue) if nonzero else 1.0
    return {"n_users": len(x), "n_nonzero": nonzero, "mean_a": float(x.mean()), "mean_b": float(y.mean()),
            "diff": float(diff.mean()), "rel_diff": float(diff.mean() / y.mean()) if y.mean() else float("nan"),
            "wins_a": int((diff > 0).sum()), "wins_b": int((diff < 0).sum()), "p": p}


def strongest_baseline(summary: pd.DataFrame, dataset: str) -> str:
    """Baseline (không phải AGF) có VALID NDCG@10 trung bình cao nhất."""
    part = summary[(summary["dataset"] == dataset) & ~summary["model"].str.startswith("AGF-")]
    return part.loc[part["valid_ndcg@10_mean"].idxmax(), "model"]


def with_holm(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df["p"])
    df["significant"] = df["p_holm"] < ALPHA
    return df


def main_family(best: dict, summary: pd.DataFrame, datasets, runs_root: Path = RUNS_DIR,
                seeds=SEEDS) -> pd.DataFrame:
    rows = []
    for ds in datasets:
        cache: dict[str, pd.DataFrame] = {}

        def get(m):
            if m not in cache:
                cache[m] = user_ndcg(ds, m, best[ds][m]["cfg"], seeds, runs_root)
            return cache[m]

        pairs = list(AGF.items())
        strong = strongest_baseline(summary, ds)
        if strong not in AGF.values():
            pairs.append(("AGF-SASRec", strong))
        for a, b in pairs:
            rows.append({"family": "main", "dataset": ds, "a": a, "b": b, **compare(get(a), get(b))})
    return with_holm(rows)


def ablation_family(best: dict, dataset: str = "scientific", model: str = "AGF-SASRec",
                    runs_root: Path = RUNS_DIR, seeds=SEEDS) -> pd.DataFrame:
    cfg = best[dataset][model]["cfg"]
    full = user_ndcg(dataset, model, cfg, seeds, runs_root)
    rows = []
    for v in ABLATION:
        other = user_ndcg(dataset, model, f"{cfg}{VARIANT_SEP}{v}", seeds, runs_root)
        rows.append({"family": "ablation", "dataset": dataset, "a": model, "b": f"{model}{VARIANT_SEP}{v}",
                     **compare(full, other)})
    text_cfg = sasrecf_text_cfg()
    rows.append({"family": "ablation", "dataset": dataset, "a": "SASRecF-text", "b": "SASRecF",
                 **compare(user_ndcg(dataset, "SASRecF-text", text_cfg, seeds, runs_root),
                           user_ndcg(dataset, "SASRecF", best[dataset]["SASRecF"]["cfg"], seeds, runs_root))})
    return with_holm(rows)


def sasrecf_text_cfg() -> str:
    """Cấu hình của SASRecF-text = cấu hình SASRecF đã chọn (ghi trong plan s5_text)."""
    return load_yaml(CONFIG_DIR / "plans" / "s5_text.yaml")["configs"][0]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--datasets", nargs="+", default=["scientific", "games"])
    ap.add_argument("--out-dir", type=Path, default=TABLES)
    ap.add_argument("--skip-ablation", action="store_true")
    args = ap.parse_args(argv)
    best = load_best(BEST_FILE)["best"]
    summary = pd.read_csv(args.out_dir / "summary.csv")
    main_df = main_family(best, summary, args.datasets)
    main_df.to_csv(args.out_dir / "stats_main.csv", index=False)
    print(main_df.round(6).to_string(index=False))
    if not args.skip_ablation:
        abl = ablation_family(best)
        abl.to_csv(args.out_dir / "stats_ablation.csv", index=False)
        print(abl.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
