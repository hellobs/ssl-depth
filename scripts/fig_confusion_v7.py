# -*- coding: utf-8 -*-
"""9 米判据下的 2x2 决策矩阵，数据直接取自 v7_resnet_scratch 的留出评测集结果。

旧的 confusion.png 由一份手工写的图表配置渲染，格内数字写的是 105 与 11，
与 task_metric_held.json 里的 82 与 27 不一致。这里改为从 json 读，避免再手抄。
数据源是留出评测集（测试集，14 段 / 1,641 帧），与论文表 3 同一份数据。

用法：
  python scripts/fig_confusion_v7.py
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
OUT = ROOT / "paper/figs/plot/confusion.png"

INK = "#2b2b2b"
NEUTRAL = "#6b6b6b"
WARM = "#b4533a"


def main():
    d = json.loads(SRC.read_text(encoding="utf-8"))
    r = d["by_threshold"]["9.0"]
    hit, miss, false, pas = r["hit"], r["miss"], r["false"], r["pass"]
    cells = np.array([[hit, miss], [false, pas]])
    labels = [["该停 已停", "该停 未停"], ["不该停 却停", "不该停 未停"]]
    face = np.array([[0.0, 1.0], [1.0, 0.0]])
    cmap = matplotlib.colors.ListedColormap(["#e6ebf0", "#f0d8d0"])

    fig, ax = plt.subplots(figsize=(4.6, 3.1), dpi=220)
    ax.imshow(face, cmap=cmap, vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            bad = (i == 0 and j == 1) or (i == 1 and j == 0)
            ax.text(j, i - 0.14, labels[i][j], ha="center", va="center",
                    fontsize=7.5, color=NEUTRAL)
            ax.text(j, i + 0.16, "%d" % int(cells[i, j]), ha="center", va="center",
                    fontsize=17, color=WARM if bad else INK, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT, bbox_inches="tight")
    print("写出 %s，四格 %d / %d / %d / %d" % (OUT, hit, miss, false, pas))


if __name__ == "__main__":
    main()
