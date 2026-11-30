"""
Analysis script for the cache locality study.

Reads results/results_*.csv and results/system_*.txt, then writes:
  figures/fig1_gflops_vs_size.png    performance of each loop order vs matrix size
  figures/fig2_slowdown.png          best-order / worst-order speed ratio vs size
  analysis/summary_median.csv        median GFLOP/s and IQR per machine/size/order

Usage (from the repository root):
  pip install pandas matplotlib
  python analysis/analyze.py
"""
import glob
import math
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)

# Fixed colour per loop order (colour follows the entity, never its rank)
COLORS = {
    "ikj": "#2a78d6", "kij": "#eb6834", "ijk": "#1baf7a", "jik": "#eda100",
    "jki": "#e87ba4", "kji": "#008300", "blocked": "#6250d6",
}
MARKERS = {"ikj": "o", "kij": "s", "ijk": "^", "jik": "v", "jki": "D", "kji": "P", "blocked": "*"}
ORDERS = ["ikj", "kij", "ijk", "jik", "jki", "kji", "blocked"]
INK, MUTED, GRID = "#2b2b2a", "#6b6a64", "#e4e3de"

LABEL = {"ABBOD": "Laptop: AMD Ryzen 7 4800H", "MSI": "Desktop: Intel Core i7-13700F"}


def read_caches(machine):
    """Return {'L2': bytes, 'L3': bytes} for the core the benchmark ran on.

    The benchmark was pinned to logical CPU 2. On the Intel hybrid CPU that is a
    performance core, whose L1d/L2 are the entries listed first by Windows.
    """
    caches = {}
    with open(os.path.join(ROOT, "results", f"system_{machine}.txt")) as f:
        for line in f:
            m = re.match(r"cache: L(\d) (data|unified), (\d+) KB", line)
            if m:
                key = "L" + m.group(1)
                caches.setdefault(key, int(m.group(3)) * 1024)  # first listed = P-core
    return caches


frames = []
for path in sorted(glob.glob(os.path.join(ROOT, "results", "results_*.csv"))):
    frames.append(pd.read_csv(path))
data = pd.concat(frames, ignore_index=True)

assert data["max_rel_error"].max() < 1e-9, "a run produced a wrong result"

grp = data.groupby(["machine", "size", "order"])
summary = grp["gflops"].median().rename("median_gflops").to_frame()
summary["q1_gflops"] = grp["gflops"].quantile(0.25)
summary["q3_gflops"] = grp["gflops"].quantile(0.75)
summary["median_seconds"] = grp["seconds"].median()
summary["runs"] = grp.size()
summary = summary.reset_index()
summary["working_set_MB"] = 3 * summary["size"] ** 2 * 8 / 2**20
summary.to_csv(os.path.join(ROOT, "analysis", "summary_median.csv"), index=False, float_format="%.4f")

machines = sorted(data["machine"].unique())

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
})

# ---------- Figure 1: GFLOP/s vs size, one panel per machine ----------
fig, axes = plt.subplots(1, len(machines), figsize=(10, 4.2), sharey=False)
for ax, mach in zip(axes, machines):
    s = summary[summary.machine == mach]
    caches = read_caches(mach)
    for lvl in ("L2", "L3"):
        if lvl in caches:
            n_fit = math.sqrt(caches[lvl] / 24)  # 3 matrices * 8 bytes
            ax.axvline(n_fit, color=MUTED, lw=1, ls="--", zorder=0)
            ax.text(n_fit * 0.97, 0.99, f"3 matrices\n= {lvl}", transform=ax.get_xaxis_transform(),
                    color=MUTED, fontsize=7.5, va="top", ha="right")
    for o in ORDERS:
        r = s[s.order == o].sort_values("size")
        ax.fill_between(r["size"], r["q1_gflops"], r["q3_gflops"], color=COLORS[o], alpha=0.15, lw=0)
        ax.plot(r["size"], r["median_gflops"], color=COLORS[o], lw=2, marker=MARKERS[o],
                ms=6, mec="white", mew=1, label=o)
    ax.set_xscale("log")
    ax.set_xticks([32, 64, 128, 250, 500, 750, 1000, 1500])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.minorticks_off()
    ax.set_ylim(0, s["q3_gflops"].max() * 1.12)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_title(LABEL.get(mach, mach), color=INK, fontsize=10, loc="left")
    ax.set_xlabel("Matrix size n (n × n, log scale)")
    ax.set_ylabel("Performance (GFLOP/s, median of 10)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=7, frameon=False, bbox_to_anchor=(0.5, 1.0),
           title="Loop order", title_fontsize=8.5)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(os.path.join(ROOT, "figures", "fig1_gflops_vs_size.png"), dpi=200)
plt.close(fig)

# ---------- Figure 2: best / worst ratio vs size ----------
fig, ax = plt.subplots(figsize=(6, 3.6))
mcolors = ["#2a78d6", "#eb6834"]
rows = []
for c, mach in zip(mcolors, machines):
    s = summary[(summary.machine == mach) & (summary.order != "blocked")]
    piv = s.pivot(index="size", columns="order", values="median_gflops")
    ratio = piv.max(axis=1) / piv.min(axis=1)
    for n, v in ratio.items():
        rows.append((mach, n, piv.loc[n].idxmax(), piv.loc[n].idxmin(), v))
    ax.plot(ratio.index, ratio.values, color=c, lw=2, marker="o", ms=6, mec="white", mew=1,
            label=LABEL.get(mach, mach))
    ax.annotate(f"{ratio.values[-1]:.0f}×", (ratio.index[-1], ratio.values[-1]), xytext=(6, 0),
                textcoords="offset points", va="center", color=INK, fontsize=9)
ax.set_xscale("log")
ax.set_xticks([32, 64, 128, 250, 500, 750, 1000, 1500])
ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.minorticks_off()
ax.set_ylim(bottom=0)
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_xlabel("Matrix size n (log scale)")
ax.set_ylabel("Fastest ÷ slowest loop order")
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "figures", "fig2_slowdown.png"), dpi=200)
plt.close(fig)

pd.DataFrame(rows, columns=["machine", "size", "fastest", "slowest", "ratio"]).to_csv(
    os.path.join(ROOT, "analysis", "speed_ratio.csv"), index=False, float_format="%.2f")
print("done")
