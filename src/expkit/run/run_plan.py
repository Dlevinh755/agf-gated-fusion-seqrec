"""Chạy các run trong một plan, bỏ qua run đã xong.

    python -m expkit.run.run_plan configs/plans/s2.yaml [--max-hours 11] [--gpu 0] [--shard 0/2]

Plan (YAML): datasets, models, seeds, configs (first | all | best | [tên]);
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

from expkit.run.train import RUNS_DIR, ROOT, grid_names, is_done, load_yaml, run_dir

Run = tuple[str, str, str, int]  # (dataset, model, cfg, seed)


def select_configs(model: str, configs, dataset: str | None = None, best: dict | None = None) -> list[str]:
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
        for cfg in select_configs(model, plan.get("configs", "all"), ds, best)
        for seed in plan["seeds"]
    ]


def shard(runs: list[Run], spec: str | None) -> list[Run]:
    if not spec:
        return runs
    i, n = (int(x) for x in spec.split("/"))
    if not 0 <= i < n:
        raise ValueError(f"shard {spec} không hợp lệ")
    return runs[i::n]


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

    runs = shard(expand(load_yaml(args.plan)), args.shard)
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
