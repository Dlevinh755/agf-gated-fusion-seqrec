"""Vẽ Hình 1 (kiến trúc AGF), Hình 2 (N@10 theo độ phổ biến) và Hình 3 (giá trị gate) bản tiếng Việt cho paper.

    python paper/make_figs_vi.py        (chạy từ thư mục experiment/)

Hình 2 đọc results/tables/popularity_groups.csv, Hình 3 đọc results/tables/gate_groups.csv
(do analysis/per_user.py sinh).
Nhãn dùng thuật ngữ thống nhất với main.tex: embedding item ID, gate, fused representation,
scoring, cold-start.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Nhúng font TrueType (Type 42) thay vì Type 3: IEEE PDF eXpress từ chối Type 3.
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper"


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("->", name)


# ------------------------------------------------------------------ Hình 1
def fig1():
    fig, ax = plt.subplots(figsize=(8.75, 8.8))
    ax.set_xlim(0, 875); ax.set_ylim(880, 0); ax.axis("off")
    fs = 13

    def box(x, y, w, h, edge, face, text):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=14",
                                    lw=2.2, edgecolor=edge, facecolor=face))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.5)

    def arrow(p, q, color, ls="-"):
        ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=color, lw=2.2,
                    linestyle=ls, mutation_scale=16, shrinkA=0, shrinkB=0))

    def line(xs, ys, color):
        ax.plot(xs, ys, color=color, lw=2.2, ls="--")

    blue, green, orange = "#2f6db5", "#2e8b4a", "#e0812a"
    purple, gold, teal, red = "#7b4fa6", "#c9a000", "#1f8a8a", "#c0392b"

    box(18, 17, 245, 107, blue, "#dceaf8", "Embedding item ID\n$\\mathbf{e}_i$")
    box(306, 17, 289, 107, green, "#dff1e3", "Thuộc tính: danh mục,\ncửa hàng, giá, văn bản")
    box(639, 17, 219, 107, orange, "#fde6cf", "Độ phổ biến\n$\\pi_i$")
    box(306, 212, 289, 89, green, "#dff1e3", "Vector thuộc tính\n$\\mathbf{f}_i$  (1)")
    box(105, 372, 665, 124, purple, "#eadcf3",
        "Gate theo từng chiều\n$\\mathbf{g}_i=\\sigma(\\mathbf{W}_g[\\mathbf{e}_i;\\mathbf{f}_i;\\pi_i]+\\mathbf{b}_g)$  (3)")
    box(105, 549, 665, 107, gold, "#fff2c4",
        "Fused representation\n$\\mathbf{h}_i=\\mathbf{g}_i\\odot\\mathbf{e}_i+(1-\\mathbf{g}_i)\\odot\\mathbf{f}_i$  (4)")
    box(18, 754, 367, 106, teal, "#d9f0f0", "Backbone\n(SASRec / GRU4Rec)")
    box(508, 754, 350, 106, red, "#f8dcdc", "Scoring\n$\\mathbf{s}_u^{\\top}\\mathbf{h}_i$  (5)")

    arrow((175, 124), (175, 372), blue)
    line([53, 53], [124, 603], blue); arrow((53, 603), (105, 603), blue, "--")
    arrow((450, 124), (450, 212), green)
    arrow((450, 301), (450, 372), green)
    line([595, 823], [257, 257], green); line([823, 823], [257, 603], green)
    arrow((823, 603), (770, 603), green, "--")
    arrow((717, 124), (717, 372), orange)
    arrow((437, 496), (437, 549), purple)
    arrow((262, 656), (205, 754), gold)
    arrow((612, 656), (672, 754), gold)
    arrow((385, 807), (508, 807), teal)
    ax.text(446, 790, "$\\mathbf{s}_u$", ha="center", fontsize=fs, color="#444")
    ax.text(130, 700, "đầu vào (chuỗi)", ha="center", fontsize=fs - 1, color="#444")
    ax.text(790, 700, "đầu ra (scoring)", ha="center", fontsize=fs - 1, color="#444")
    save(fig, "fig1_agf")


# ------------------------------------------------------------------ Hình 2
def fig2():
    pop = pd.read_csv(ROOT / "results" / "tables" / "popularity_groups.csv")
    models = [("GRU4Rec", "#4a7fd4"), ("AGF-GRU4Rec", "#f0a04b"), ("SASRec", "#4caf61"),
              ("FDSA", "#d9434b"), ("AGF-SASRec", "#9a6cc4")]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.4))
    for ax, ds, title in zip(axes, ["scientific", "games"], ["Scientific", "Games"]):
        part = pop[(pop["dataset"] == ds) & (pop["group"] > 0)].sort_values("group")
        x = np.arange(len(part)); w = 0.8 / len(models)
        for k, (m, c) in enumerate(models):
            ax.bar(x + (k - (len(models) - 1) / 2) * w, part[m], w, label=m, color=c,
                   hatch="//" if m.startswith("AGF-") else None, edgecolor="black", linewidth=0.5)
        ax.set_xticks(x, [l.split(" ", 1)[1] for l in part["label"]], fontsize=9)
        ax.set_xlabel("Tần suất của sản phẩm đúng trong tập huấn luyện")
        ax.set_ylabel("NDCG@10"); ax.set_title(title)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6); ax.set_axisbelow(True)
    axes[0].legend(fontsize=8.5, frameon=False)
    fig.tight_layout()
    save(fig, "fig2_popularity_vi")


# ------------------------------------------------------------------ Hình 3
def fig3():
    gates = pd.read_csv(ROOT / "results" / "tables" / "gate_groups.csv")
    styles = [("AGF-SASRec", "o", "#2f6db5"), ("AGF-GRU4Rec", "s", "#e0812a")]
    fig, axes = plt.subplots(2, 1, figsize=(4.35, 5.4))
    for ax, ds, title in zip(axes, ["scientific", "games"], ["Scientific", "Games"]):
        part = gates[gates["dataset"] == ds]
        for m, mk, c in styles:
            g = part[(part["model"] == m) & (part["group"] > 0)].sort_values("group")
            ax.errorbar(g["group"], g["gate_mean"], yerr=g["gate_std_items"], marker=mk, color=c,
                        capsize=3, lw=1.6, ms=6, label=m)
            cold = part[(part["model"] == m) & (part["group"] == -1)]
            if len(cold) and cold["n_items"].iloc[0] > 0:
                ax.scatter([0], cold["gate_mean"], marker=mk, facecolors="white", edgecolors=c,
                           s=40, lw=1.4, zorder=3)
        labels = part[part["group"] > 0].drop_duplicates("group").sort_values("group")
        ax.set_xticks([0, *labels["group"]],
                      ["cold-start", *[l.split(" ", 1)[1] for l in labels["label"]]], fontsize=7.5)
        ax.axhline(0.5, color="gray", lw=0.9, ls="--")
        ax.set_ylim(0.45, 0.95)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("Giá trị gate $g$ trung bình", fontsize=8.5)
        ax.tick_params(axis="y", labelsize=8)
    axes[0].legend(fontsize=8, frameon=False)
    axes[1].set_xlabel("Tần suất của sản phẩm trong tập huấn luyện (nhóm như Hình 2)", fontsize=8)
    fig.tight_layout()
    save(fig, "fig3_gate_vi")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
