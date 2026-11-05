"""S5 — latency CPU (Table 4): thời gian chấm điểm toàn bộ item + top-10 cho 1 user.

    python -m expkit.analysis.latency [--threads 1] [--n-users 500]

Chạy trên checkpoint seed 2023 (scientific) của SASRec, AGF-SASRec, GRU4Rec,
AGF-GRU4Rec, độ dài chuỗi 50 và 10 (bỏ qua run chưa có). Bảng item chỉ phụ thuộc item nên tính trước
một lần như lúc phục vụ (AGF: H = item_tables(); model khác: item_embedding),
không tính vào latency. Mỗi user đo 1 lần sau warm-up; báo p50/p95 (ms).
Ghi results/tables/latency.csv (kèm CPU, số luồng, torch).
"""
from __future__ import annotations

import argparse
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from expkit.run.select_best import BEST_FILE, load_best
from expkit.run.train import RUNS_DIR, VARIANT_SEP

TABLES = RUNS_DIR.parent / "tables"
DATASET = "scientific"
MODELS = ["SASRec", "AGF-SASRec", "GRU4Rec", "AGF-GRU4Rec"]
SEED = 2023


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def make_scorer(net):
    """Hàm (item_seq [1, L], item_len [1]) → top-10 item; bảng item tính trước."""
    with torch.no_grad():
        if hasattr(net, "item_tables"):
            h_in, h_out = (t.detach() for t in net.item_tables())

            def seq(s, n):
                return net._seq_output(s, n, h_in)
        else:
            h_out = net.item_embedding.weight.detach()

            def seq(s, n):
                return net.forward(s, n)

    @torch.no_grad()
    def score(item_seq, item_len):
        scores = seq(item_seq, item_len) @ h_out.T
        return torch.topk(scores, 10, dim=-1).indices

    return score


def measure(net, test_data, n_users: int = 500, warmup: int = 50, seed: int = 0) -> np.ndarray:
    """Latency (ms) cho n_users user test ngẫu nhiên, từng user một."""
    seqs, lens = [], []
    for batch in test_data:
        interaction = batch[0]
        seqs.append(interaction[net.ITEM_SEQ].cpu())
        lens.append(interaction[net.ITEM_SEQ_LEN].cpu())
    seqs, lens = torch.cat(seqs), torch.cat(lens)
    idx = np.random.default_rng(seed).choice(len(seqs), size=min(n_users + warmup, len(seqs)), replace=False)
    score = make_scorer(net)
    times = []
    for k, i in enumerate(idx):
        s, n = seqs[i:i + 1], lens[i:i + 1]
        t = time.perf_counter()
        score(s, n)
        dt = time.perf_counter() - t
        if k >= warmup:
            times.append(dt * 1000)
    return np.asarray(times)


def main(argv: list[str] | None = None) -> None:
    from expkit.run.load import load_run

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--n-users", type=int, default=500)
    ap.add_argument("--out", type=Path, default=TABLES / "latency.csv")
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    best = load_best(BEST_FILE)["best"]

    rows = []
    for model in MODELS:
        base = best[DATASET][model]["cfg"]
        for cfg, seq_len in [(base, 50), (f"{base}{VARIANT_SEP}len10", 10)]:
            run = RUNS_DIR / DATASET / model / cfg / f"seed{SEED}"
            if not (run / "config.yaml").exists():
                print(f"[bỏ qua] chưa có {run}")
                continue
            # Latency chỉ phụ thuộc kiến trúc: checkpoint S3 (máy cũ) đã mất thì đo trên model khởi tạo mới
            has_ckpt = (run / "model.pth").exists()
            net, _, test_data, _ = load_run(run, "cpu", checkpoint=has_ckpt)
            assert net.max_seq_length == seq_len, (run, net.max_seq_length)
            ms = measure(net, test_data, args.n_users)
            rows.append({"dataset": DATASET, "model": model, "cfg": cfg, "seq_len": seq_len, "seed": SEED,
                         "n_items": net.n_items, "n_users": len(ms), "checkpoint": has_ckpt,
                         "p50_ms": float(np.percentile(ms, 50)), "p95_ms": float(np.percentile(ms, 95)),
                         "mean_ms": float(ms.mean()), "threads": args.threads, "cpu": cpu_name(),
                         "torch": torch.__version__})
            print(rows[-1])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print("→", args.out)


if __name__ == "__main__":
    main()
