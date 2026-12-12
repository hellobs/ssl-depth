# -*- coding: utf-8 -*-
"""阈值扫描图：识别率与误触发随判据变化。

只读 runs/v7_resnet_scratch/task_metric_val.json，与表 3 同一份数据。
数据源是留出评测集（测试集），与论文表 3 同一份数据。
旧版由 plot_figs_v2.py 生成，默认参数跑的是 v5_imagenet，图与表不是同一次实验
（9 米处图里 11 帧、78.1%，表里 27 帧、82.9%），这里改为从 json 直接画。

用法：
  python scripts/fig_threshold_v7.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 9

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "runs/v7_resnet_scratch/task_metric_val.json"
OUT = ROOT / "paper/figs/plot/threshold.png"

INK = "#2b2b2b"
SUB = "#6b6b6b"
WARM = "#b4533a"
TRACK = "#c9d1d7"
FAINT = "#d5dade"


def bare(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(colors="#555555", length=2.5, width=0.6)
    ax.grid(axis="y", color="#e6e9eb", lw=0.6, zorder=0)


def main():
    d = json.loads(SRC.read_text(encoding="utf-8"))["by_threshold"]
    ts = sorted(d, key=float)
    rec = [100 * d[t]["recall"] for t in ts]
    fal = [d[t]["false"] for t in ts]
    x = np.arange(len(ts))

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(6.4, 3.9), sharex=True,
        gridspec_kw={"height_ratios": [1.45, 1.0], "hspace": 0.14})

    ax1.plot(x, rec, color=WARM, lw=1.4, marker="o", ms=4.2, zorder=5)
    for xi, v in zip(x, rec):
        ax1.text(xi, v + 2.6, "%.1f%%" % v, ha="center", va="bottom",
                 fontsize=8, color=INK, zorder=6)
    ax1.set_ylim(52, 108)
    ax1.set_yticks([60, 70, 80, 90, 100])
    ax1.set_ylabel("该触发帧的识别率（%）", color=INK, fontsize=8.5, labelpad=5)
    bare(ax1)
    ax1.spines["bottom"].set_visible(False)
    ax1.tick_params(axis="x", length=0, labelbottom=False)

    cols = [TRACK] * len(ts)
    cols[1] = WARM
    ax2.bar(x, fal, width=0.42, color=cols, edgecolor="none", zorder=3)
    for xi, v in zip(x, fal):
        ax2.text(xi, v + 1.6, "%d" % v, ha="center", va="bottom",
                 fontsize=8, color=SUB, zorder=4)
    ax2.set_ylim(0, 72)
    ax2.set_yticks([0, 20, 40, 60])
    ax2.set_ylabel("误触发帧数", color=INK, fontsize=8.5, labelpad=5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["%g 米" % float(t) for t in ts], fontsize=8.5, color=INK)
    ax2.tick_params(axis="x", length=0, pad=4)
    bare(ax2)

    for a in (ax1, ax2):
        a.axvline(1, color=FAINT, lw=0.9, ls=(0, (5, 3)), zorder=1)
    ax1.text(1.1, 104, "设计判据 9 米", fontsize=7.5, color=SUB,
             ha="left", va="center")

    fig.tight_layout(pad=0.35)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=220, facecolor="white")
    print("写出 %s" % OUT)
    print("阈值 %s" % ts)
    print("识别率 %s" % ["%.1f" % v for v in rec])
    print("误触发 %s" % fal)


if __name__ == "__main__":
    main()
