# -*- coding: utf-8 -*-
"""端到端延迟对照图，模型两档由本机实测得出，其余两项是设计假设。

旧图把模型两档写成 5.76 / 22.67 毫秒，这对数字在任何结果文件里都找不到出处，
只在绘图脚本里出现过。这里改为现测：v7_jepa_domain_v7 的编码器加同一个解码头，
单帧 108x192、batch 1、200 次取中位数。测法与数值写进 paper 正文，可复跑。

用法：
  python scripts/fig_timing_v7.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 9

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "runs/latency.json"
OUT = ROOT / "paper/figs/fig_timing.png"

INK = "#2b2b2b"
BLUE = "#3a7ca5"
GOLD = "#c8912a"
ORANGE = "#c25b34"
GRAY = "#8a8a8a"


def main():
    d = json.loads(SRC.read_text(encoding="utf-8"))
    budget, cloud, brake = 100, 300, 1000      # 设计假设，见正文
    rows = [
        ("模型推理（GPU）", d["gpu"]["median_ms"], BLUE, "{:.1f} ms"),
        ("模型推理（CPU）", d["cpu"]["median_ms"], BLUE, "{:.1f} ms"),
        ("避障延迟预算", budget, GOLD, "{:.0f} ms"),
        ("云端大模型响应", cloud, ORANGE, "{:.0f} ms"),
        ("制动时间", brake, GRAY, "{:.0f} ms"),
    ]
    labels = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    colors = [r[2] for r in rows]
    texts = [r[3].format(r[1]) for r in rows]

    fig, ax = plt.subplots(figsize=(7.0, 2.35), dpi=220)
    y = list(range(len(rows)))[::-1]
    ax.barh(y, vals, height=0.42, color=colors, edgecolor="none", zorder=3)
    for yi, v, t in zip(y, vals, texts):
        ax.text(v * 1.08, yi, t, va="center", ha="left", fontsize=8.5, color=INK)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(1, 2600)
    ax.set_ylim(-0.65, len(rows) - 0.35)
    ax.set_xlabel("端到端延迟（毫秒，对数刻度）", fontsize=8.5, color=INK)

    ax.axvline(budget, color=GOLD, lw=0.9, ls=(0, (4, 3)), zorder=2)
    ax.text(budget, len(rows) - 0.42, "预算上限", color=GOLD,
            fontsize=7.5, ha="center", va="bottom")

    ax.grid(axis="x", color="#dddddd", lw=0.6, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#999999")
    ax.tick_params(axis="both", colors="#555555", length=2.5, width=0.7)
    ax.tick_params(axis="y", length=0)

    fig.tight_layout(pad=0.4)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=220, facecolor="white")
    print("写出 %s" % OUT)


if __name__ == "__main__":
    main()
