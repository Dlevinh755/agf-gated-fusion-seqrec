"""S3 — gộp kết quả theo seed: mean ± std cho cấu hình đã chọn theo validation.

    python -m expkit.analysis.summary

Cấu hình lấy từ results/tables/best_configs.json (select_best.py, chỉ dựa trên
validation). File này chỉ BÁO CÁO metric test, không chọn gì.
Ghi results/tables/summary.csv và summary.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from expkit.run.select_best import BEST_FILE, load_best
from expkit.run.train import RUNS_DIR

METRICS = ["ndcg@10", "recall@10", "ndcg@20", "recall@20"]
SEEDS = [2023, 2024, 2025]


def collect(best: dict, runs_root: Path = RUNS_DIR, seeds: list[int] = SEEDS) -> pd.DataFrame:
    rows = []
    for ds, models in best.items():
        for model, b in models.items():
            for path in sorted((Path(runs_root) / ds / model / b["cfg"]).glob("seed*/metrics.json")):
                m = json.loads(path.read_text(encoding="utf-8"))
                if m["seed"] not in seeds:
                    continue
                rows.append({"dataset": ds, "model": model, "cfg": b["cfg"], "seed": m["seed"],
                             "valid_ndcg@10": m["valid"]["ndcg@10"],
                             **{f"test_{k}": m["test"][k] for k in METRICS},
                             "best_epoch": m["best_epoch"], "train_min": m["time_s"]["train"] / 60})
    return pd.DataFrame(rows)


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    cols = ["valid_ndcg@10", *[f"test_{k}" for k in METRICS], "best_epoch", "train_min"]
    g = runs.groupby(["dataset", "model", "cfg"], sort=False)
    out = g[cols].agg(["mean", "std"])  # std mẫu (ddof=1); 1 seed → NaN
    out.columns = [f"{c}_{s}" for c, s in out.columns]
    out.insert(0, "n_seeds", g.size())
    return out.reset_index()


def to_markdown(summary: pd.DataFrame) -> str:
    def pm(r, c):
        std = r[f"{c}_std"]
        return f"{r[f'{c}_mean']:.4f}" + ("" if pd.isna(std) else f" ± {std:.4f}")

    lines = []
    for ds, part in summary.groupby("dataset", sort=False):
        lines += [f"### {ds}", "", "| Model | cfg | seeds | valid N@10 | test N@10 | test R@10 | test N@20 | test R@20 |",
                  "|---|---|---|---|---|---|---|---|"]
        for _, r in part.iterrows():
            lines.append(f"| {r['model']} | {r['cfg']} | {r['n_seeds']} | {pm(r, 'valid_ndcg@10')} | "
                         + " | ".join(pm(r, f"test_{k}") for k in METRICS) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--best", type=Path, default=BEST_FILE)
    ap.add_argument("--out-dir", type=Path, default=BEST_FILE.parent)
    args = ap.parse_args(argv)
    summary = summarize(collect(load_best(args.best)["best"]))
    summary.to_csv(args.out_dir / "summary.csv", index=False)
    md = to_markdown(summary)
    (args.out_dir / "summary.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
