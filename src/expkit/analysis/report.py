"""S5 — sinh bảng và hình cho paper từ results/ (thiết kế mục 8).

    python -m expkit.analysis.report

Đầu vào (đã sinh trước): data_stats/<ds>.json, tables/summary.csv,
tables/stats_{main,ablation}.csv, tables/popularity_groups.csv,
tables/gate_groups.csv, tables/latency.csv, runs/ (biến thể S5).
Đầu ra: results/tables/paper/table{1..4}.{md,tex}, results/figures/fig{2,3}.{pdf,png}.
Thiếu đầu vào của bảng nào thì bỏ qua bảng đó và in cảnh báo.
Chỉ BÁO CÁO: mọi lựa chọn (cấu hình, baseline mạnh nhất) đã làm theo validation.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from expkit.analysis import summary as summ
from expkit.analysis.stats import ABLATION, sasrecf_text_cfg, strongest_baseline
from expkit.run.select_best import BEST_FILE, load_best
from expkit.run.train import RUNS_DIR, VARIANT_SEP, load_yaml, CONFIG_DIR

RESULTS = RUNS_DIR.parent
TABLES = RESULTS / "tables"
METRICS = ["ndcg@10", "recall@10", "ndcg@20", "recall@20"]
METRIC_NAMES = {"ndcg@10": "N@10", "recall@10": "R@10", "ndcg@20": "N@20", "recall@20": "R@20"}
DATASETS = ["scientific", "games"]
DS_NAMES = {"scientific": "Scientific", "games": "Games"}
MODEL_ORDER = ["Pop", "BPR", "GRU4Rec", "SASRec", "BERT4Rec", "GRU4RecF", "SASRecF", "FDSA", "DIFSR",
               "AGF-GRU4Rec", "AGF-SASRec"]
MODEL_NAMES = {"DIFSR": "DIF-SR"}
VARIANT_NAMES = {v: load_yaml(CONFIG_DIR / "variants.yaml")[v]["desc"].split(":")[0] for v in
                 load_yaml(CONFIG_DIR / "variants.yaml")}


# ---------------------------------------------------------------- định dạng
def pm(mean: float, std: float, digits: int = 4) -> str:
    return f"{mean:.{digits}f}" + ("" if pd.isna(std) else f" ± {std:.{digits}f}")


def to_md(df: pd.DataFrame, caption: str) -> str:
    head = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([f"**{caption}**", "", head, sep, *body, ""])


def _tex_cell(s: str) -> str:
    s = str(s)
    s = s.replace("\\", "\\textbackslash{}")
    for a, b in [("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#")]:
        s = s.replace(a, b)
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
    return (s.replace("±", "$\\pm$").replace("†", "$^\\dagger$").replace("‡", "$^\\ddagger$")
            .replace("−", "$-$").replace("–", "--").replace("π", "$\\pi$").replace("≤", "$\\le$"))


def to_tex(df: pd.DataFrame, caption: str, label: str) -> str:
    cols = "l" + "r" * (len(df.columns) - 1)
    lines = ["\\begin{table}[t]", "\\centering", f"\\caption{{{_tex_cell(caption)}}}", f"\\label{{{label}}}",
             "\\resizebox{\\linewidth}{!}{%", f"\\begin{{tabular}}{{{cols}}}", "\\toprule",
             " & ".join(_tex_cell(c) for c in df.columns) + " \\\\", "\\midrule"]
    for row in df.itertuples(index=False):
        if str(row[0]).startswith("---"):
            lines.append("\\midrule")
            continue
        lines.append(" & ".join(_tex_cell(v) for v in row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}", ""]
    return "\n".join(lines)


def write_table(df: pd.DataFrame, name: str, caption: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    md_df = df[~df.iloc[:, 0].astype(str).str.startswith("---")]
    (out_dir / f"{name}.md").write_text(to_md(md_df, caption), encoding="utf-8")
    (out_dir / f"{name}.tex").write_text(to_tex(df, caption, f"tab:{name}"), encoding="utf-8")
    print(f"→ {out_dir / name}.{{md,tex}}")


def model_name(m: str) -> str:
    return MODEL_NAMES.get(m, m)


# ---------------------------------------------------------------- Table 1
def table1(stats_dir: Path = RESULTS / "data_stats") -> pd.DataFrame:
    rows = {}
    for ds in DATASETS:
        s = json.loads((stats_dir / f"{ds}.json").read_text(encoding="utf-8"))
        miss, vocab = s["missing_rate"], s["vocab_size"]
        rows[DS_NAMES[ds]] = {
            "#Users": f"{s['n_users']:,}", "#Items": f"{s['n_items']:,}", "#Interactions": f"{s['n_interactions']:,}",
            "Density": f"{100 * s['density']:.3f}%", "Avg. seq. length": f"{s['seq_len_mean']:.2f}",
            "Missing categories": f"{100 * miss['categories']:.2f}%", "Missing store": f"{100 * miss['store']:.2f}%",
            "Missing price": f"{100 * miss['price']:.1f}%", "Missing title": f"{100 * miss['title']:.3f}%",
            "Vocab size (categories / store / price bucket)":
                f"{vocab['categories']} / {vocab['store']} / {vocab['price_bucket']}",
        }
    df = pd.DataFrame(rows)
    df.insert(0, "Statistic", df.index)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- Table 2
def table2(summary: pd.DataFrame, stats_main: pd.DataFrame | None) -> pd.DataFrame:
    """Kết quả chính (test). Đậm: tốt nhất cột; gạch dưới không dùng.
    †: AGF-X hơn X có ý nghĩa (Holm, p < 0,05); ‡: AGF-SASRec hơn baseline mạnh nhất."""
    sig = set()
    if stats_main is not None:
        for r in stats_main[stats_main["significant"] & (stats_main["diff"] > 0)].itertuples():
            sig.add((r.dataset, r.a, r.b))
    cols = {}
    for ds in DATASETS:
        part = summary[summary["dataset"] == ds].set_index("model")
        strong = strongest_baseline(summary, ds)
        for m in METRICS:
            means = part[f"test_{m}_mean"]
            top = means.idxmax()
            col = {}
            for model in MODEL_ORDER:
                if model not in part.index:
                    continue
                cell = pm(means[model], part.loc[model, f"test_{m}_std"])
                if model == top:
                    cell = f"**{cell}**"
                if m == "ndcg@10" and model.startswith("AGF-"):
                    backbone = model.removeprefix("AGF-")
                    cell += "†" if (ds, model, backbone) in sig else ""
                    cell += "‡" if model == "AGF-SASRec" and (ds, model, strong) in sig else ""
                col[model_name(model)] = cell
            if "AGF-SASRec" in part.index:
                col[f"Impr. vs {model_name(strong)}"] = f"{100 * (means['AGF-SASRec'] / means[strong] - 1):+.1f}%"
            cols[f"{DS_NAMES[ds]} {METRIC_NAMES[m]}"] = col
    df = pd.DataFrame(cols)
    df.insert(0, "Model", df.index)
    return df.reset_index(drop=True).fillna("")


# ---------------------------------------------------------------- Table 3
def run_summary(ds: str, model: str, cfg: str, runs_root: Path = RUNS_DIR) -> pd.Series | None:
    runs = summ.collect({ds: {model: {"cfg": cfg}}}, runs_root)
    if runs.empty:
        return None
    return summ.summarize(runs).iloc[0]


def table3(best: dict, stats_abl: pd.DataFrame | None, ds: str = "scientific",
           runs_root: Path = RUNS_DIR) -> pd.DataFrame:
    cfg = best[ds]["AGF-SASRec"]["cfg"]
    entries = [("AGF-SASRec (full)", "AGF-SASRec", cfg, None)]
    entries += [(VARIANT_NAMES[v], "AGF-SASRec", f"{cfg}{VARIANT_SEP}{v}", f"AGF-SASRec{VARIANT_SEP}{v}")
                for v in ABLATION]
    entries += [("---", None, None, None), ("SASRecF", "SASRecF", best[ds]["SASRecF"]["cfg"], None),
                ("SASRecF + text", "SASRecF-text", sasrecf_text_cfg(), "SASRecF-text")]
    sig = {}
    if stats_abl is not None:
        for r in stats_abl.itertuples():
            sig[r.a if r.a == "SASRecF-text" else r.b] = bool(r.significant)
    full = run_summary(ds, "AGF-SASRec", cfg, runs_root)
    rows = []
    for label, model, c, key in entries:
        if model is None:
            rows.append({"Variant": "---"})
            continue
        s = run_summary(ds, model, c, runs_root)
        if s is None:
            print(f"[cảnh báo] Table 3: chưa có run {ds}/{model}/{c}")
            continue
        row = {"Variant": label, "seeds": str(int(s["n_seeds"]))}
        for m in METRICS:
            row[METRIC_NAMES[m]] = pm(s[f"test_{m}_mean"], s[f"test_{m}_std"])
        ref = full if model == "AGF-SASRec" else run_summary(ds, "SASRecF", best[ds]["SASRecF"]["cfg"], runs_root)
        if key is not None:
            delta = 100 * (s["test_ndcg@10_mean"] / ref["test_ndcg@10_mean"] - 1)
            row["Δ N@10"] = f"{delta:+.1f}%" + ("†" if sig.get(key) else "")
        else:
            row["Δ N@10"] = ""
        rows.append(row)
    return pd.DataFrame(rows).fillna("")


# ---------------------------------------------------------------- Table 4
def table4(best: dict, latency: pd.DataFrame | None, ds: str = "scientific",
           runs_root: Path = RUNS_DIR) -> pd.DataFrame:
    rows = []
    for model in ["SASRec", "AGF-SASRec", "GRU4Rec", "AGF-GRU4Rec"]:
        base = best[ds][model]["cfg"]
        for cfg, L in [(base, 50), (f"{base}{VARIANT_SEP}len10", 10)]:
            s = run_summary(ds, model, cfg, runs_root)
            if s is None:
                print(f"[cảnh báo] Table 4: chưa có run {ds}/{model}/{cfg}")
                continue
            m = json.loads((Path(runs_root) / ds / model / cfg / "seed2023" / "metrics.json").read_text())
            row = {"Model": model, "L": L, "N@10": pm(s["test_ndcg@10_mean"], s["test_ndcg@10_std"]),
                   "R@10": pm(s["test_recall@10_mean"], s["test_recall@10_std"]),
                   "#Params": f"{m['n_params'] / 1e6:.2f}M",
                   "Train (min)": pm(s["train_min_mean"], s["train_min_std"], 1),
                   "Best epoch": pm(s["best_epoch_mean"], s["best_epoch_std"], 1)}
            if latency is not None:
                lat = latency[(latency["model"] == model) & (latency["seq_len"] == L)]
                if len(lat):
                    row["CPU p50 / p95 (ms)"] = f"{lat['p50_ms'].iloc[0]:.2f} / {lat['p95_ms'].iloc[0]:.2f}"
            rows.append(row)
    return pd.DataFrame(rows).fillna("")


# ---------------------------------------------------------------- hình
FIG_MODELS = ["GRU4Rec", "AGF-GRU4Rec", "SASRec", "FDSA", "AGF-SASRec"]


def fig2(pop: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(DATASETS), figsize=(5.2 * len(DATASETS), 3.4))
    for ax, ds in zip(np.atleast_1d(axes), DATASETS):
        part = pop[(pop["dataset"] == ds) & (pop["group"] > 0)].sort_values("group")
        x = np.arange(len(part))
        models = [m for m in FIG_MODELS if m in part.columns]
        w = 0.8 / len(models)
        for k, m in enumerate(models):
            ax.bar(x + (k - (len(models) - 1) / 2) * w, part[m], w, label=model_name(m),
                   hatch="//" if m.startswith("AGF-") else None, edgecolor="black", linewidth=0.4)
        ax.set_xticks(x, [lbl.split(" ", 1)[1] for lbl in part["label"]], fontsize=8)
        ax.set_xlabel("Train frequency of the target item (quintile groups)")
        ax.set_title(DS_NAMES[ds])
        ax.set_ylabel("NDCG@10")
    np.atleast_1d(axes)[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    _save(fig, out)


def fig3(gates: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(DATASETS), figsize=(5.2 * len(DATASETS), 3.2), sharey=True)
    for ax, ds in zip(np.atleast_1d(axes), DATASETS):
        part = gates[gates["dataset"] == ds]
        for m, marker in [("AGF-SASRec", "o"), ("AGF-GRU4Rec", "s")]:
            g = part[(part["model"] == m) & (part["group"] > 0)].sort_values("group")
            if g.empty:
                continue
            ax.errorbar(g["group"], g["gate_mean"], yerr=g["gate_std_items"], marker=marker, capsize=3,
                        label=model_name(m))
            cold = part[(part["model"] == m) & (part["group"] == -1)]
            if len(cold) and cold["n_items"].iloc[0] > 0:
                ax.scatter([0], cold["gate_mean"], marker=marker, facecolors="none", edgecolors="gray")
        labels = part[(part["group"] > 0)].drop_duplicates("group").sort_values("group")
        ax.set_xticks([0, *labels["group"]], ["cold", *[lbl.split(" ", 1)[1] for lbl in labels["label"]]],
                      fontsize=8)
        ax.axhline(0.5, color="gray", lw=0.6, ls="--")
        ax.set_title(DS_NAMES[ds])
        ax.set_xlabel("Train frequency of the item (groups of Fig. 2)")
    np.atleast_1d(axes)[0].set_ylabel("Mean gate g (weight on ID)")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.tight_layout()
    _save(fig, out)


def _save(fig, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=200)
    print(f"→ {out}.{{pdf,png}}")


# ---------------------------------------------------------------- CLI
def _read(path: Path) -> pd.DataFrame | None:
    if path.exists():
        return pd.read_csv(path)
    print(f"[cảnh báo] chưa có {path}")
    return None


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tables", type=Path, default=TABLES)
    ap.add_argument("--figures", type=Path, default=RESULTS / "figures")
    args = ap.parse_args(argv)
    out = args.tables / "paper"
    best = load_best(BEST_FILE)["best"]
    summary = pd.read_csv(args.tables / "summary.csv")

    write_table(table1(), "table1", "Dataset statistics after preprocessing (5-core) and attribute missing rates.", out)
    write_table(table2(summary, _read(args.tables / "stats_main.csv")), "table2",
                "Test results (mean ± std over 3 seeds; configuration chosen on validation). Bold: best per column. "
                "†/‡: AGF-X better than X / than the strongest baseline (chosen on validation), Wilcoxon on per-user "
                "NDCG@10 with Holm correction, p < 0.05.", out)
    write_table(table3(best, _read(args.tables / "stats_ablation.csv")), "table3",
                "Ablation on Scientific (AGF-SASRec, test, 3 seeds). Δ relative to the full model "
                "(SASRecF + text: relative to SASRecF); † significant (Wilcoxon + Holm, p < 0.05).", out)
    write_table(table4(best, _read(args.tables / "latency.csv")), "table4",
                "Sequence length, parameters, training time (RTX 5090, 2 runs per GPU) and CPU latency "
                "(score all items + top-10 for one user, 1 thread) on Scientific. Latency depends only on the "
                "architecture; rows whose checkpoint was not kept are timed with freshly initialised weights.", out)
    pop, gates = _read(args.tables / "popularity_groups.csv"), _read(args.tables / "gate_groups.csv")
    if pop is not None:
        fig2(pop, args.figures / "fig2_popularity")
    if gates is not None:
        fig3(gates, args.figures / "fig3_gate")


if __name__ == "__main__":
    main()
