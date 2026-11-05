"""S6 — kiểm chứng gói bàn giao trong môi trường KHÔNG cài RecBole (docs/03 mục Kiểm chứng).

    python -m expkit.handoff.verify --config configs/handoff/method_config.yaml \
        --recbole-model AGF-GRU4Rec --recbole-cfg d0.2 [--seeds 2023 2024 2025]

1. Tái tạo: train bằng trainer.py trên `scientific` (thuộc tính dựng lại từ
   metadata thô bằng features.py, text encode lại), 3 seed; NDCG@10 valid trung bình
   phải nằm trong mean ± 2 std của run RecBole tương ứng (results/runs, chỉ đọc
   trường valid của metrics.json).
2. Nhất quán train/serve: điểm từ item_table.npy khớp điểm trực tiếp, sai số < 1e-5.

Ghi results/handoff/<dataset>/seed<k>/metrics.json (artifact .npy/.pt không commit)
và results/handoff/verify.json.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

from expkit.handoff import trainer as T

ROOT = Path(__file__).resolve().parents[3]
RAW_META = {"scientific": "meta_Industrial_and_Scientific.jsonl", "games": "meta_Video_Games.jsonl"}
TOL_TABLE = 1e-5


def recbole_valid(dataset: str, model: str, cfg: str, seeds) -> list[float]:
    vals = []
    for s in seeds:
        with open(ROOT / "results" / "runs" / dataset / model / cfg / f"seed{s}" / "metrics.json") as f:
            vals.append(float(json.load(f)["valid"]["ndcg@10"]))
    return vals


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--dataset", default="scientific")
    ap.add_argument("--recbole-model", required=True)
    ap.add_argument("--recbole-cfg", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[2023, 2024, 2025])
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "handoff")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    if importlib.util.find_spec("recbole") is not None:
        raise SystemExit("Môi trường này có RecBole; kiểm chứng S6 phải chạy ở venv không có RecBole")

    cfg = T.MethodConfig.from_yaml(args.config)
    proc = ROOT / "data" / "processed" / args.dataset
    t0 = time.time()
    inter = T.read_atomic_inter(proc / f"{args.dataset}.inter")
    meta = T.read_meta_jsonl(ROOT / "data" / "raw" / RAW_META[args.dataset], set(inter["item_id"]))
    items = T.prepare_items(inter, meta, cfg.use_text, text_device=args.device)
    prep_s = time.time() - t0
    print(f"chuẩn bị dữ liệu + text: {prep_s:.0f} s, {len(items.tokens) - 1} item")

    runs = []
    for seed in args.seeds:
        res = T.train(cfg, inter, items, seed, args.device)
        out = args.out / args.dataset / f"seed{seed}"
        m = T.export(res, cfg, items, out, seed, extra={"prep_s": prep_s})
        runs.append(m)
        print(f"seed {seed}: valid ndcg@10 {m['valid']['ndcg@10']:.6f}, best epoch {m['best_epoch']}, "
              f"item_table diff {m['item_table_max_abs_diff']:.2e}")

    ours = np.array([r["valid"]["ndcg@10"] for r in runs])
    ref = np.array(recbole_valid(args.dataset, args.recbole_model, args.recbole_cfg, args.seeds))
    lo, hi = ref.mean() - 2 * ref.std(ddof=1), ref.mean() + 2 * ref.std(ddof=1)
    max_diff = max(r["item_table_max_abs_diff"] for r in runs)
    report = {
        "dataset": args.dataset, "method_config": str(args.config.as_posix()), "seeds": args.seeds,
        "handoff_valid_ndcg@10": ours.tolist(), "handoff_mean": float(ours.mean()), "handoff_std": float(ours.std(ddof=1)),
        "handoff_test_ndcg@10": [r["test"]["ndcg@10"] for r in runs],
        "recbole_run": f"{args.recbole_model}/{args.recbole_cfg}", "recbole_valid_ndcg@10": ref.tolist(),
        "recbole_mean": float(ref.mean()), "recbole_std": float(ref.std(ddof=1)), "band_2std": [float(lo), float(hi)],
        "reproduce_ok": bool(lo <= ours.mean() <= hi),
        "item_table_max_abs_diff": max_diff, "consistency_ok": bool(max_diff < TOL_TABLE),
        "recbole_installed": False, "train_s": [r["train_s"] for r in runs], "best_epoch": [r["best_epoch"] for r in runs],
        "env": runs[0]["env"],
    }
    (args.out / "verify.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("handoff_mean", "recbole_mean", "band_2std", "reproduce_ok",
                                              "item_table_max_abs_diff", "consistency_ok")}, indent=2))
    if not (report["reproduce_ok"] and report["consistency_ok"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
