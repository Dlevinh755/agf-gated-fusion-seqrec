"""S6 — chọn phương pháp bàn giao theo docs/03-tich-hop-mlops.md (CHỈ dùng VALIDATION).

    python -m expkit.analysis.select_method

1. Điểm = NDCG@10 valid (TB 3 seed) chuẩn hoá theo SASRec trên mỗi dataset, TB 2 dataset.
   Std của điểm lan truyền từ std theo seed: sqrt(Σ (std_ds / SASRec_ds)²) / 2.
2. Ràng buộc: latency CPU p95 ≤ 50 ms và train lại được bằng PyTorch thuần
   (chỉ AGF có bản thuần torch trong gói bàn giao).
3. Hai model chênh nhau dưới 1 std thì chọn model đơn giản hơn (ít tham số hơn).
   "1 std" = std của hiệu hai điểm, sqrt(s_a² + s_b²) (quyết định của user 2026-11-05).
4. Độ dài chuỗi: so cấu hình +len10 với cấu hình gốc (L = 50) của model đã chọn trên
   scientific theo cùng quy tắc 3 (chênh dưới 1 std → chọn 10, ngắn hơn).

Ghi results/model_selection.md và configs/handoff/method_config.yaml (cấu hình đã chốt).
Nếu đã có results/handoff/verify.json thì thêm phần kiểm chứng.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from expkit.analysis import summary as summ
from expkit.run.select_best import BEST_FILE, load_best
from expkit.run.train import CONFIG_DIR, RUNS_DIR, VARIANT_SEP, build_config

RESULTS = RUNS_DIR.parent
DATASETS = ["scientific", "games"]
REF = "SASRec"
LATENCY_P95_MS = 50.0
PURE_TORCH = {"AGF-SASRec": "sasrec", "AGF-GRU4Rec": "gru4rec"}  # có trong gói bàn giao


def valid_runs(ds: str, model: str, cfg: str) -> pd.Series | None:
    """mean/std của valid NDCG@10 và tham số/thời gian — đọc metrics.json, KHÔNG dùng trường test."""
    rows = []
    for p in sorted((RUNS_DIR / ds / model / cfg).glob("seed*/metrics.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        rows.append({"valid": m["valid"]["ndcg@10"], "n_params": m["n_params"], "train_min": m["time_s"]["train"] / 60,
                     "best_epoch": m["best_epoch"]})
    if not rows:
        return None
    df = pd.DataFrame(rows)
    return pd.Series({"n_seeds": len(df), "valid_mean": df["valid"].mean(), "valid_std": df["valid"].std(ddof=1),
                      "n_params": df["n_params"].mean(), "train_min": df["train_min"].mean(),
                      "best_epoch": df["best_epoch"].mean()})


def scores(best: dict) -> pd.DataFrame:
    models = sorted({m for ds in DATASETS for m in best[ds]})
    ref = {ds: valid_runs(ds, REF, best[ds][REF]["cfg"]) for ds in DATASETS}
    rows = []
    for m in models:
        per = {ds: valid_runs(ds, m, best[ds][m]["cfg"]) for ds in DATASETS if m in best[ds]}
        if len(per) < len(DATASETS) or any(v is None for v in per.values()):
            continue
        norm = {ds: per[ds]["valid_mean"] / ref[ds]["valid_mean"] for ds in DATASETS}
        std = {ds: (per[ds]["valid_std"] if per[ds]["n_seeds"] > 1 else 0.0) / ref[ds]["valid_mean"] for ds in DATASETS}
        rows.append({"model": m, "score": np.mean(list(norm.values())),
                     "score_std": float(np.sqrt(sum(s ** 2 for s in std.values())) / len(DATASETS)),
                     **{f"norm_{ds}": norm[ds] for ds in DATASETS},
                     **{f"valid_{ds}": per[ds]["valid_mean"] for ds in DATASETS},
                     **{f"cfg_{ds}": best[ds][m]["cfg"] for ds in DATASETS},
                     "n_params": np.mean([per[ds]["n_params"] for ds in DATASETS]),
                     "pure_torch": m in PURE_TORCH})
    return pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)


def within_1std(a_mean, a_std, b_mean, b_std) -> bool:
    return abs(a_mean - b_mean) < np.sqrt(a_std ** 2 + b_std ** 2)


def choose(table: pd.DataFrame, latency: pd.DataFrame | None) -> tuple[str, list[str]]:
    """Áp quy tắc 2 rồi 1 và 3. Trả về (model, nhật ký lập luận)."""
    log = []
    ok = table[table["pure_torch"]].copy()
    log.append(f"Quy tắc 2 (train lại bằng PyTorch thuần): còn {', '.join(ok['model'])}.")
    if latency is not None:
        lat = latency[latency["seq_len"] == 50].set_index("model")["p95_ms"]
        fail = [m for m in ok["model"] if m in lat.index and lat[m] > LATENCY_P95_MS]
        if fail:
            log.append(f"Loại vì p95 > {LATENCY_P95_MS:.0f} ms: {', '.join(fail)}.")
        ok = ok[~ok["model"].isin(fail)]
        log.append("Latency p95 (L = 50, CPU): " + ", ".join(f"{m} {lat[m]:.2f} ms" for m in ok["model"] if m in lat.index)
                   + f" — đều ≤ {LATENCY_P95_MS:.0f} ms.")
    top = ok.iloc[0]
    log.append(f"Quy tắc 1: điểm cao nhất {top['model']} = {top['score']:.4f} ± {top['score_std']:.4f}.")
    close = [r for _, r in ok.iloc[1:].iterrows()
             if within_1std(top["score"], top["score_std"], r["score"], r["score_std"])]
    pick = top
    for r in close:
        d, s = top["score"] - r["score"], np.sqrt(top["score_std"] ** 2 + r["score_std"] ** 2)
        log.append(f"Quy tắc 3: {r['model']} = {r['score']:.4f} ± {r['score_std']:.4f}, chênh {d:.4f} < 1 std của hiệu "
                   f"({s:.4f}); tham số {r['n_params'] / 1e6:.2f}M so với {top['n_params'] / 1e6:.2f}M.")
        if r["n_params"] < pick["n_params"]:
            pick = r
    log.append(f"→ Chọn **{pick['model']}**.")
    return pick["model"], log


def choose_length(best: dict, model: str, ds: str = "scientific") -> tuple[int, list[str], dict]:
    cfg = best[ds][model]["cfg"]
    l50 = valid_runs(ds, model, cfg)
    l10 = valid_runs(ds, model, f"{cfg}{VARIANT_SEP}len10")
    if l10 is None:
        return 50, [f"Chưa có run {model} {cfg}+len10 → giữ L = 50."], {"50": l50}
    close = within_1std(l50["valid_mean"], l50["valid_std"], l10["valid_mean"], l10["valid_std"])
    L = 10 if (close or l10["valid_mean"] > l50["valid_mean"]) else 50
    s = np.sqrt(l50["valid_std"] ** 2 + l10["valid_std"] ** 2)
    log = [f"{ds}, valid NDCG@10: L = 50 {l50['valid_mean']:.5f} ± {l50['valid_std']:.5f}, "
           f"L = 10 {l10['valid_mean']:.5f} ± {l10['valid_std']:.5f}; chênh {l50['valid_mean'] - l10['valid_mean']:+.5f}, "
           f"1 std của hiệu = {s:.5f} → chọn **L = {L}**."]
    return L, log, {"50": l50, "10": l10}


def method_config(best: dict, model: str, L: int) -> dict:
    cfgs = {best[ds][model]["cfg"] for ds in DATASETS}
    if len(cfgs) != 1:
        raise ValueError(f"{model} chọn cấu hình khác nhau giữa dataset: {cfgs}")
    rb = build_config("scientific", model, cfgs.pop(), 2023)
    dropout = rb.get("dropout_prob", rb.get("hidden_dropout_prob"))
    m = {"backbone": PURE_TORCH[model], "d": int(rb["embedding_size"]), "max_len": int(L), "dropout": float(dropout),
         "fusion": rb["fusion"], "output_fusion": bool(rb["output_fusion"]),
         "use_popularity": bool(rb["use_popularity"]), "use_text": bool(rb["use_text"]),
         "lr": float(rb["learning_rate"]), "weight_decay": float(rb["weight_decay"]),
         "batch_size": int(rb["train_batch_size"]), "epochs": int(rb["epochs"]), "patience": int(rb["stopping_step"])}
    if m["backbone"] == "sasrec":
        m.update(n_layers=int(rb["n_layers"]), n_heads=int(rb["n_heads"]), inner_size=int(rb["inner_size"]))
    else:
        m.update(gru_layers=int(rb["num_layers"]))
    return m


def main(argv: list[str] | None = None) -> None:
    import subprocess

    import yaml

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=RESULTS / "model_selection.md")
    ap.add_argument("--config-out", type=Path, default=CONFIG_DIR / "handoff" / "method_config.yaml")
    args = ap.parse_args(argv)
    best = load_best(BEST_FILE)["best"]
    lat_path = RESULTS / "tables" / "latency.csv"
    latency = pd.read_csv(lat_path) if lat_path.exists() else None
    table = scores(best)
    model, log = choose(table, latency)
    L, len_log, len_runs = choose_length(best, model)
    mc = method_config(best, model, L)
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                         cwd=RESULTS.parent).stdout.strip()

    args.config_out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.config_out, "w", encoding="utf-8") as f:
        f.write(f"# Cấu hình AGF đã chốt cho pipeline (S6) — sinh bởi expkit.analysis.select_method, commit {sha}.\n"
                f"# Model: {model}; chọn theo validation, xem results/model_selection.md.\n")
        yaml.safe_dump({"model": model, "method": mc}, f, sort_keys=False, allow_unicode=True)

    # export_manifest.json (docs/03): commit SHA, dataset và metric valid dùng để chọn
    top = table.set_index("model").loc[model]
    vpath = RESULTS / "handoff" / "verify.json"
    manifest = {
        "experiment_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                            cwd=RESULTS.parent).stdout.strip(),
        "model": model, "method_config": f"configs/handoff/{args.config_out.name}",
        "files": ["src/expkit/models/agf_core.py", "src/expkit/handoff/trainer.py", "src/expkit/handoff/features.py",
                  f"configs/handoff/{args.config_out.name}"],
        "selection": {"metric": "valid ndcg@10, mean of 3 seeds, normalised by SASRec, mean over datasets",
                      "datasets": DATASETS, "score": float(top["score"]), "score_std": float(top["score_std"]),
                      "valid_ndcg@10": {ds: float(top[f"valid_{ds}"]) for ds in DATASETS},
                      "rule_log": log + len_log},
        "verification": json.loads(vpath.read_text(encoding="utf-8")) if vpath.exists() else None,
    }
    if manifest["verification"]:
        manifest["verification"].pop("env", None)
    (args.config_out.parent / "export_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["# Chọn phương pháp bàn giao (S6)", "",
             f"Sinh bởi `python -m expkit.analysis.select_method` (commit `{sha}`). Mọi lựa chọn chỉ dựa trên "
             "NDCG@10 **validation** (trung bình 3 seed); không đọc metric test.", "",
             "## Điểm theo quy tắc 1", "",
             "| Model | Điểm (chuẩn hoá theo SASRec, TB 2 dataset) | Scientific | Games | cfg | Tham số | Thuần torch |",
             "|---|---|---|---|---|---|---|"]
    for _, r in table.iterrows():
        lines.append(f"| {r['model']} | {r['score']:.4f} ± {r['score_std']:.4f} | {r['norm_scientific']:.4f} | "
                     f"{r['norm_games']:.4f} | {r['cfg_scientific']} / {r['cfg_games']} | {r['n_params'] / 1e6:.2f}M | "
                     f"{'có' if r['pure_torch'] else '—'} |")
    lines += ["", "## Quyết định", "", *[f"- {x}" for x in log], "", "## Độ dài chuỗi (quy tắc 4)", "",
              *[f"- {x}" for x in len_log]]
    if "10" in len_runs:
        lines.append(f"- Thời gian train TB (RTX 5090, 2 run/GPU): L = 50 {len_runs['50']['train_min']:.1f} phút, "
                     f"L = 10 {len_runs['10']['train_min']:.1f} phút; best epoch {len_runs['50']['best_epoch']:.1f} / "
                     f"{len_runs['10']['best_epoch']:.1f}.")
    if latency is not None:
        lat = latency[latency["model"] == model]
        lines.append("- Latency CPU (" + str(lat["cpu"].iloc[0]) + f", {int(lat['threads'].iloc[0])} luồng): "
                     + ", ".join(f"L = {r.seq_len}: p50 {r.p50_ms:.2f} ms, p95 {r.p95_ms:.2f} ms" for r in lat.itertuples()))
    lines += ["", "## Cấu hình đã chốt", "", f"`configs/handoff/{args.config_out.name}`:", "",
              "```yaml", yaml.safe_dump({"model": model, "method": mc}, sort_keys=False).strip(), "```"]
    vpath = RESULTS / "handoff" / "verify.json"
    if vpath.exists():
        v = json.loads(vpath.read_text(encoding="utf-8"))
        lines += ["", "## Kiểm chứng gói bàn giao (môi trường không có RecBole)", "",
                  f"- Tái tạo trên {v['dataset']}, seed {v['seeds']}: valid NDCG@10 thuần torch "
                  f"{v['handoff_mean']:.5f} ± {v['handoff_std']:.5f} so với RecBole `{v['recbole_run']}` "
                  f"{v['recbole_mean']:.5f} ± {v['recbole_std']:.5f}; dải ± 2 std [{v['band_2std'][0]:.5f}, "
                  f"{v['band_2std'][1]:.5f}] → **{'đạt' if v['reproduce_ok'] else 'KHÔNG đạt'}**.",
                  f"- Nhất quán train/serve: max |điểm từ item_table.npy − điểm trực tiếp| = "
                  f"{v['item_table_max_abs_diff']:.2e} (< 1e-5) → **{'đạt' if v['consistency_ok'] else 'KHÔNG đạt'}**.",
                  f"- Thời gian train thuần torch: {', '.join(f'{t / 60:.1f}' for t in v['train_s'])} phút/seed "
                  f"({v['env'].get('cuda')}); best epoch {v['best_epoch']}."]
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
