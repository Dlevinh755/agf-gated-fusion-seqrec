"""Chạy các run trong một plan, bỏ qua run đã xong.

    python -m expkit.run.run_plan configs/plans/s2.yaml [--max-hours 11] [--gpu 0] [--shard 0/2]

Plan (YAML): datasets, models, seeds, configs (first | all | best | [tên]),
variants (tuỳ chọn, tên trong configs/variants.yaml → cfg "<cấu hình>+<biến thể>");
`best` đọc results/tables/best_configs.json do select_best.py sinh. Mỗi run chạy
trong một tiến trình con (`python -m expkit.run.train`) để cô lập GPU và trạng
thái toàn cục của RecBole; run lỗi được ghi lại và runner chạy tiếp.

Kaggle T4 ×2: mở 2 tiến trình với `--gpu 0 --shard 0/2` và `--gpu 1 --shard 1/2`.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from expkit.run.train import (RUNS_DIR, ROOT, VARIANT_SEP, grid_names, is_done, load_yaml, run_dir,
                              variant_overrides)

Run = tuple[str, str, str, int]  # (dataset, model, cfg, seed)


def select_configs(model: str, configs, dataset: str | None = None, best: dict | None = None,
                   variants: list[str] | None = None) -> list[str]:
    base = _select_base(model, configs, dataset, best)
    if not variants:
        return base
    for v in variants:
        variant_overrides(v)  # báo lỗi sớm nếu tên sai
    return [f"{c}{VARIANT_SEP}{v}" for c in base for v in variants]


def _select_base(model: str, configs, dataset: str | None, best: dict | None) -> list[str]:
    names = grid_names(model)
    if configs in (None, "all"):
        return names
    if configs == "first":
        return names[:1]
    if configs == "best":  # cấu hình chọn theo validation (select_best.py)
        if best is None:
            from expkit.run.select_best import load_best

            best = load_best()["best"]
        return [best[dataset][model]["cfg"]]
    missing = [c for c in configs if c not in names]
    if missing:
        raise KeyError(f"{model} không có cấu hình {missing}")
    return list(configs)


def expand(plan: dict, best: dict | None = None) -> list[Run]:
    return [
        (ds, model, cfg, int(seed))
        for ds in plan["datasets"]
        for model in plan["models"]
        for cfg in select_configs(model, plan.get("configs", "all"), ds, best, plan.get("variants"))
        for seed in plan["seeds"]
    ]


HEAVY_COST = 4  # 1 run model nặng ≈ 4 run thường (đo ở S3: BERT4Rec ~1 giờ/run scientific)
GAMES_COST = 2  # games nhiều tương tác gấp ~2 lần scientific


def run_cost(r: Run, heavy: tuple[str, ...]) -> int:
    return (HEAVY_COST if r[1] in heavy else 1) * (GAMES_COST if r[0] == "games" else 1)


def shard(runs: list[Run], spec: str | None, heavy: tuple[str, ...] = ()) -> list[Run]:
    """Chia run cho tiến trình i/n. Run của model nặng (`heavy` trong plan, vd
    BERT4Rec ~9 GB VRAM) dồn hết vào tiến trình 0 để hai run nặng không chạy
    cùng lúc trên một GPU; các run còn lại giao cho tiến trình đang có ước tính
    thời gian thấp nhất (tất định, mọi tiến trình tính ra cùng một cách chia)."""
    if not spec:
        return runs
    i, n = (int(x) for x in spec.split("/"))
    if not 0 <= i < n:
        raise ValueError(f"shard {spec} không hợp lệ")
    heavy_runs = [r for r in runs if r[1] in heavy] if heavy else []
    if not heavy_runs or n == 1:
        return runs[i::n]
    assign = {r: 0 for r in heavy_runs}
    load = [sum(run_cost(r, heavy) for r in heavy_runs)] + [0] * (n - 1)
    for r in runs:
        if r in assign:
            continue
        k = min(range(n), key=lambda s: (load[s], -s))  # hoà → tiến trình chỉ số lớn
        assign[r] = k
        load[k] += run_cost(r, heavy)
    return [r for r in runs if assign[r] == i]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("plan", type=Path)
    ap.add_argument("--max-hours", type=float, default=None,
                    help="không bắt đầu run mới nếu dự kiến vượt quá thời gian này")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--shard", default=None, help="i/n: chỉ chạy run thứ i, i+n, …")
    ap.add_argument("--out-root", type=Path, default=RUNS_DIR)
    ap.add_argument("--dry-run", action="store_true", help="chỉ liệt kê run sẽ chạy")
    args = ap.parse_args(argv)

    plan = load_yaml(args.plan)
    runs = shard(expand(plan), args.shard, tuple(plan.get("heavy", ())))
    todo = [r for r in runs if not is_done(run_dir(*r, root=args.out_root))]
    print(f"{len(runs)} run trong plan, {len(runs) - len(todo)} đã xong, {len(todo)} cần chạy")
    if args.dry_run:
        for r in todo:
            print("  ", *r)
        return 0

    start = time.time()
    durations: list[float] = []
    done, failed = [], []
    for k, r in enumerate(todo):
        elapsed = time.time() - start
        # ước lượng thận trọng: run lâu nhất đã chạy trong phiên này
        estimate = max(durations, default=0.0)
        if args.max_hours is not None and elapsed + estimate > args.max_hours * 3600:
            print(f"[stop] hết ngân sách {args.max_hours} giờ; còn {len(todo) - k} run chưa chạy")
            break
        ds, model, cfg, seed = r
        print(f"[{k + 1}/{len(todo)}] {ds} {model} {cfg} seed{seed}", flush=True)
        t = time.time()
        proc = subprocess.run(
            [sys.executable, "-m", "expkit.run.train", "--dataset", ds, "--model", model,
             "--cfg", cfg, "--seed", str(seed), "--gpu", str(args.gpu),
             "--out-root", str(args.out_root)],
            cwd=ROOT,
        )
        durations.append(time.time() - t)
        (done if proc.returncode == 0 else failed).append(r)
        print(f"    → {'ok' if proc.returncode == 0 else 'LỖI'} sau {durations[-1] / 60:.1f} phút", flush=True)

    print(f"Xong {len(done)}, lỗi {len(failed)}, tổng {(time.time() - start) / 3600:.2f} giờ")
    for r in failed:
        print("  lỗi:", *r, "→ xem error.json trong", run_dir(*r, root=args.out_root))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
