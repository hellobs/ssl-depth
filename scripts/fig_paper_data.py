# -*- coding: utf-8 -*-
"""数据样例图：同一航段的 RGB 与渲染深度，按前方距离取近中远三帧。

数据取 wmdata 里一次采集的 observations（原生 256x256，float32 深度，
与训练用的 192x108 同源，训练时缩放）。前方距离按中心区域 5% 分位算，
与正文式（5）的定义一致。

用法：
  python scripts/fig_paper_data.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

import numpy as np
from PIL import Image

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 8

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("WM_DATA_ROOT", str(ROOT / "wmdata")))
EP = DATA_ROOT / ("runs_v2/counterfactual/run_20261205_101428_a88b6d42/"
                  "episode_0000/observations")
OUT = ROOT / "paper/figs/plot/data_sample.png"

INK = "#2b2b2b"
NEAR, FAR = 0.5, 80.0


def front(dep):
    h, w = dep.shape
    box = dep[h // 4: h * 3 // 4, w // 3: w * 2 // 3]
    return float(np.percentile(box, 5))


def scan():
    items = []
    for p in sorted(EP.glob("*_front_depth.npy")):
        idx = int(p.name[:6])
        dep = np.load(p)
        items.append((idx, front(dep)))
    want = [33, 26, 6]          # 近 / 中 / 远各一帧，人工从候选里挑定
    by_idx = {i: v for i, v in items}
    return [(i, by_idx[i]) for i in want]


def main():
    picks = scan()
    fig, axes = plt.subplots(2, 3, figsize=(6.3, 3.15), dpi=300,
                             gridspec_kw={"wspace": 0.04, "hspace": 0.06})
    cmap = plt.get_cmap("turbo_r")
    norm = plt.Normalize(NEAR, FAR)

    for j, (idx, gt) in enumerate(picks):
        rgb = Image.open(EP / f"{idx:06d}_front_rgb.png").convert("RGB")
        dep = np.load(EP / f"{idx:06d}_front_depth.npy")

        ax = axes[0, j]
        ax.imshow(rgb)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#999999"); s.set_linewidth(0.5)
        ax.text(0.035, 0.955, f"{gt:.1f} m", transform=ax.transAxes,
                ha="left", va="top", color="#ffffff", fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.2", fc="#2b2b2b", ec="none", alpha=0.7))

        ax = axes[1, j]
        im = ax.imshow(np.clip(dep, NEAR, FAR), cmap=cmap, norm=norm)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#999999"); s.set_linewidth(0.5)

    axes[0, 0].set_ylabel("RGB", color=INK, fontsize=8, labelpad=4)
    axes[1, 0].set_ylabel("深度", color=INK, fontsize=8, labelpad=4)

    cax = fig.add_axes([0.32, 0.06, 0.38, 0.026])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("深度真值（米）", fontsize=7, color=INK, labelpad=2)
    cb.ax.tick_params(labelsize=7, colors="#555555", length=2, width=0.5)
    cb.outline.set_linewidth(0.4)

    fig.subplots_adjust(left=0.052, right=0.995, top=0.99, bottom=0.21)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, facecolor="white")
    print("saved", OUT)
    for idx, gt in picks:
        print(f"  帧 {idx:06d}  前方 {gt:.2f} m")


if __name__ == "__main__":
    main()
