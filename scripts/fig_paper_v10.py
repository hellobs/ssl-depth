# -*- coding: utf-8 -*-
"""第六章改版后的三张图：训练曲线、9 米判据混淆矩阵、阈值扫描。

与 fig_paper_curves.py / fig_confusion_v7.py / fig_threshold_v7.py 同源同版式，
只是把「随机权重的 ResNet18 / ViT」换成「VisDrone 预训练的 ResNet18 / ViT」，
并把输出写成新文件名（*_v10.png），旧图不动。

数据来源：
  固定臂  resnet_vd -> runs/v10_resnet_vd_frozen/history.json
          vit_vd    -> runs/v10_vit_vd_frozen/history.json
          vae12w    -> runs/v9_vae12w_frozen/history.json
          jepa      -> runs/train_v7.log 的 jepa_domain_v7 段
  端到端  runs/v10_resnet_vd_ft, runs/v10_vit_vd_ft,
          runs/v9_vae12w_ft, runs/v8_jepa_domain_v7_ft 的 history.json
  混淆矩阵与阈值扫描  runs/v10_resnet_vd_frozen/task_metric_val.json

用法：python scripts/fig_paper_v10.py
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 9

ROOT = Path(__file__).resolve().parents[1]
PLOT = ROOT / "paper/figs/plot"

INK = "#2b2b2b"
SUB = "#6b6b6b"
WARM = "#b4533a"
TRACK = "#c9d1d7"
FAINT = "#d5dade"

SERIES = [
    ("resnet_vd", "ResNet18", "#b4533a"),
    ("vit_vd", "ViT", "#8a8f96"),
    ("vae12w", "VAE", "#4a7fa8"),
    ("jepa_domain_v7", "JEPA", "#c8963e"),
]

FROZEN_HIST = {
    "resnet_vd": "runs/v10_resnet_vd_frozen/history.json",
    "vit_vd": "runs/v10_vit_vd_frozen/history.json",
    "vae12w": "runs/v9_vae12w_frozen/history.json",
}
FROZEN_METRICS = {
    "resnet_vd": "runs/v10_resnet_vd_frozen/metrics.json",
    "vit_vd": "runs/v10_vit_vd_frozen/metrics.json",
    "vae12w": "runs/v9_vae12w_frozen/metrics.json",
    "jepa_domain_v7": "runs/v7_jepa_domain_v7/metrics.json",
}
FT_HIST = {
    "resnet_vd": "runs/v10_resnet_vd_ft/history.json",
    "vit_vd": "runs/v10_vit_vd_ft/history.json",
    "vae12w": "runs/v9_vae12w_ft/history.json",
    "jepa_domain_v7": "runs/v8_jepa_domain_v7_ft/history.json",
}
FT_METRICS = {
    "resnet_vd": "runs/v10_resnet_vd_ft/metrics.json",
    "vit_vd": "runs/v10_vit_vd_ft/metrics.json",
    "vae12w": "runs/v9_vae12w_ft/metrics.json",
    "jepa_domain_v7": "runs/v8_jepa_domain_v7_ft/metrics.json",
}
TASK_JSON = ROOT / "runs/v10_resnet_vd_frozen/task_metric_val.json"

PAT = re.compile(r"ep\s+(\d+)/15\s+loss\s+[\d.]+\s+\|\s+val AbsRel\s+([\d.]+)\s+d1\s+([\d.]+)")
LABEL_X = 16.4
X_MAX = 18.9
Y_TOP = 0.98


def parse_log(path, tag):
    out, inside = [], False
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("=== START"):
            inside = line.split()[2] == tag
        if line.startswith("=== END"):
            inside = False
        if inside:
            m = PAT.search(line)
            if m:
                out.append((int(m.group(1)), float(m.group(3))))
    return out


def parse_history(rel):
    rows = json.loads((ROOT / rel).read_text(encoding="utf-8"))
    return [(int(r["epoch"]), float(r["val_d1"])) for r in rows]


def read_best(rel):
    try:
        bv = json.loads((ROOT / rel).read_text(encoding="utf-8"))["best_val"]
        return int(bv["epoch"]), float(bv["d1"])
    except Exception:
        return None


def bare(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(colors="#555555", length=2.5, width=0.6)
    ax.grid(axis="y", color="#e6e9eb", lw=0.6, zorder=0)


def draw(ax, title, hist_map, metrics_map):
    ax.set_title(title, color=INK, fontsize=9.5, pad=6)
    ends, lo = [], 1.0
    for tag, label, color in SERIES:
        if tag in hist_map:
            rows = parse_history(hist_map[tag])
        else:
            rows = parse_log(ROOT / "runs/train_v7.log", tag)
        if not rows:
            print("缺数据:", title, tag)
            continue
        ep = [r[0] for r in rows]
        d1 = [r[1] for r in rows]
        lo = min(lo, min(d1))
        ax.plot(ep, d1, color=color, lw=1.5, marker="o", ms=2.6,
                mfc="white", mew=1.0, label=label, zorder=3)
        best = read_best(metrics_map[tag])
        if best and best[0] in ep:
            anchor_ep, anchor_val = best
        else:
            anchor_ep, anchor_val = ep[-1], d1[-1]
        ends.append((anchor_val, anchor_ep, color))

    ends.sort()
    gap, ys = 0.038, []
    for val, _, _ in ends:
        y = val if not ys else max(val, ys[-1] + gap)
        ys.append(y)
    for (val, ep_x, color), y in zip(ends, ys):
        ax.annotate("%.3f" % val, xy=(ep_x, val), xytext=(LABEL_X, y),
                    textcoords="data", fontsize=7, color=color,
                    va="center", ha="left", annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=color, lw=0.6,
                                    shrinkA=1, shrinkB=2))
    ax.set_xlim(0.5, X_MAX)
    ax.set_xticks([1, 5, 9, 13, 15])
    bare(ax)
    return lo


def fig_curves():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), dpi=300, sharey=True)
    lo = draw(axes[0], "编码器固定", FROZEN_HIST, FROZEN_METRICS)
    draw(axes[1], "端到端", FT_HIST, FT_METRICS)
    axes[0].set_ylabel("测试集 $\\delta_1$", color=INK, labelpad=4)
    axes[0].set_xlabel("训练轮数", color=INK, labelpad=3)
    axes[1].set_xlabel("训练轮数", color=INK, labelpad=3)
    axes[0].set_ylim(min(0.33, lo - 0.03), Y_TOP)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, ncol=4,
               loc="lower center", bbox_to_anchor=(0.5, -0.005),
               handlelength=1.6, labelcolor=INK, columnspacing=1.6)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.90, bottom=0.30, wspace=0.08)
    out = PLOT / "train_curves_v10.png"
    fig.savefig(out, dpi=300, facecolor="white")
    print("saved", out)


def fig_confusion():
    d = json.loads(TASK_JSON.read_text(encoding="utf-8"))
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
                    fontsize=7.5, color=SUB)
            ax.text(j, i + 0.16, "%d" % int(cells[i, j]), ha="center", va="center",
                    fontsize=17, color=WARM if bad else INK, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.tight_layout()
    out = PLOT / "confusion_v10.png"
    fig.savefig(out, bbox_inches="tight")
    print("写出 %s，四格 %d / %d / %d / %d" % (out, hit, miss, false, pas))


def fig_threshold():
    d = json.loads(TASK_JSON.read_text(encoding="utf-8"))["by_threshold"]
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
    lo = max(0, min(rec) - 8)
    hi = min(108, max(rec) + 8)
    ax1.set_ylim(lo, hi)
    ax1.set_yticks([t for t in (60, 70, 80, 90, 100) if lo < t < hi])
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
    ax2.set_ylim(0, max(72, max(fal) * 1.35))
    ax2.set_yticks([0, 20, 40, 60])
    ax2.set_ylabel("误触发帧数", color=INK, fontsize=8.5, labelpad=5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["%g 米" % float(t) for t in ts], fontsize=8.5, color=INK)
    ax2.tick_params(axis="x", length=0, pad=4)
    bare(ax2)
    for a in (ax1, ax2):
        a.axvline(1, color=FAINT, lw=0.9, ls=(0, (5, 3)), zorder=1)
    ax1.text(1.1, hi - 4, "设计判据 9 米", fontsize=7.5, color=SUB,
             ha="left", va="center")
    fig.tight_layout(pad=0.35)
    out = PLOT / "threshold_v10.png"
    fig.savefig(out, dpi=220, facecolor="white")
    print("写出 %s" % out)
    print("阈值 %s" % ts)
    print("识别率 %s" % ["%.1f" % v for v in rec])
    print("误触发 %s" % fal)


if __name__ == "__main__":
    PLOT.mkdir(parents=True, exist_ok=True)
    fig_curves()
    fig_confusion()
    fig_threshold()
