"""Chọn cấu hình tốt nhất của mỗi (dataset, model) theo VALIDATION.

    python -m expkit.run.select_best [--seed 2023]

Chỉ đọc trường `valid` của metrics.json (nguyên tắc 1: không dùng test để
chọn bất cứ thứ gì; tests/test_select_best.py kiểm tra điều này). Tiêu chí:
NDCG@10 validation của run seed tuning; hoà thì lấy cấu hình đứng trước trong
grid. Ghi results/tables/best_configs.json — `configs: best` trong plan đọc file này.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from expkit.run.train import RUNS_DIR, grid_names, run_dir

TUNING_SEED = 2023
METRIC = "ndcg@10"
BEST_FILE = RUNS_DIR.parent / "tables" / "best_configs.json"


def read_valid(path: Path) -> dict:
    """Chỉ trả về trường valid của metrics.json; các trường khác bị bỏ ngay khi đọc."""
    with open(path, encoding="utf-8") as f:
        metrics = json.load(f)
    return dict(metrics["valid"])


def select(datasets: list[str], models: list[str], seed: int = TUNING_SEED,
           runs_root: Path = RUNS_DIR) -> dict:
    """{dataset: {model: {"cfg", "valid", "candidates"}}}. Báo lỗi nếu lưới chưa chạy đủ."""
    out: dict = {}
    for ds in datasets:
        for model in models:
            candidates, missing = {}, []
            for cfg in grid_names(model):
                path = run_dir(ds, model, cfg, seed, runs_root) / "metrics.json"
                if not path.exists():
                    missing.append(cfg)
                    continue
                candidates[cfg] = read_valid(path)[METRIC]
            if missing:
                raise FileNotFoundError(f"{ds}/{model}: chưa chạy xong cấu hình {missing} (seed {seed})")
            best = max(candidates, key=lambda c: candidates[c])  # max giữ phần tử đầu khi hoà
            out.setdefault(ds, {})[model] = {"cfg": best, "valid": candidates[best], "candidates": candidates}
    return out


def merge_best(old: dict, new: dict) -> dict:
    """Gộp kết quả chọn của plan mới vào file cũ (vd S4 thêm AGF, giữ baseline S3);
    (dataset, model) trùng thì lấy bản mới."""
    out = {ds: dict(models) for ds, models in old.items()}
    for ds, models in new.items():
        out.setdefault(ds, {}).update(models)
    return out


def load_best(path: Path = BEST_FILE) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main(argv: list[str] | None = None) -> None:
    from expkit.run.train import load_yaml, CONFIG_DIR

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plan", type=Path, default=CONFIG_DIR / "plans" / "s3_tune.yaml",
                    help="plan tuning: lấy danh sách dataset và model từ đây")
    ap.add_argument("--seed", type=int, default=TUNING_SEED)
    ap.add_argument("--out", type=Path, default=BEST_FILE)
    args = ap.parse_args(argv)

    plan = load_yaml(args.plan)
    best = select(plan["datasets"], plan["models"], args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    merged = merge_best(load_best(args.out)["best"] if args.out.exists() else {}, best)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"metric": f"valid {METRIC}", "seed": args.seed, "best": merged}, f, indent=2)
    for ds, models in best.items():
        for model, b in models.items():
            others = ", ".join(f"{c}={v:.4f}" for c, v in b["candidates"].items())
            print(f"{ds:10s} {model:9s} → {b['cfg']:8s} ({others})")
    print("→", args.out)


if __name__ == "__main__":
    main()
