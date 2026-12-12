# -*- coding: utf-8 -*-
"""四路骨干在「编码器固定」与「端到端」两种设置下的测试集 δ1 随轮数变化。

左栏：编码器固定（表 1 的「编码器固定」行）
右栏：编码器一起训（表 1 的「端到端」行）

数据来源：
  编码器固定  resnet_scratch / scratch / jepa_domain_v7  -> runs/train_v7.log
              vae12w -> runs/v9_vae12w_frozen（修好输入归一化后重跑的权重，与表 1 同源）
  端到端      resnet_scratch / scratch / jepa_domain_v7  -> runs/v8_*_ft/history.json
              vae12w -> runs/v9_vae12w_ft

用法：
  python scripts/fig_paper_curves.py
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 9

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/figs/plot/train_curves.png"

INK = "#2b2b2b"
SUB = "#6b6b6b"

SERIES = [
    ("resnet_scratch", "ResNet18", "#b4533a"),
    ("scratch", "ViT", "#8a8f96"),
    ("vae12w", "VAE", "#4a7fa8"),
    ("jepa_domain_v7", "JEPA", "#c8963e"),
]

# 终值标签与论文表 1 同源：都取 metrics.json 里 best_val 的 δ1（各轮最好的一轮）
METRICS = {
    "frozen": {
        "resnet_scratch": "runs/v7_resnet_scratch/metrics.json",
        "scratch": "runs/v7_scratch/metrics.json",
        "vae12w": "runs/v9_vae12w_frozen/metrics.json",
        "jepa_domain_v7": "runs/v7_jepa_domain_v7/metrics.json",
    },
    "ft": {
        "resnet_scratch": "runs/v8_resnet_scratch_ft/metrics.json",
        "scratch": "runs/v8_scratch_ft/metrics.json",
        "vae12w": "runs/v9_vae12w_ft/metrics.json",
        "jepa_domain_v7": "runs/v8_jepa_domain_v7_ft/metrics.json",
    },
}

# 各骨干端到端那一轮的实际跑次：VAE 是修好输入归一化后重跑的那两个
FT_RUNS = {
    "resnet_scratch": "v8_resnet_scratch_ft",
    "scratch": "v8_scratch_ft",
    "vae12w": "v9_vae12w_ft",
    "jepa_domain_v7": "v8_jepa_domain_v7_ft",
}

PAT = re.compile(r"ep\s+(\d+)/15\s+loss\s+[\d.]+\s+\|\s+val AbsRel\s+([\d.]+)\s+d1\s+([\d.]+)")

LABEL_X = 16.4      # 终值标签所在列（曲线第 15 轮结束，右边留空）
X_MAX = 18.9        # 横轴上界，给标签列留位置
Y_TOP = 0.98        # 纵轴上界，最上面的标签也留在框内


def parse_log(path, tag=None):
    """从旧的训练日志里抠出 (轮数, δ1)。"""
    out = []
    inside = tag is None
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if tag and line.startswith("=== START"):
            inside = line.split()[2] == tag
        if tag and line.startswith("=== END"):
            inside = False
        if inside:
            m = PAT.search(line)
            if m:
                out.append((int(m.group(1)), float(m.group(3))))
    return out


def parse_history(path):
    """新脚本每个 run 都会写 history.json，逐轮 val δ1 在 val_d1。"""
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [(int(r["epoch"]), float(r["val_d1"])) for r in rows]


def read_best(rel_path):
    """从 metrics.json 取 best_val 的 (轮次, δ1)：与论文表 1 同一个口径。"""
    try:
        m = json.loads((ROOT / rel_path).read_text(encoding="utf-8"))
        bv = m["best_val"]
        return int(bv["epoch"]), float(bv["d1"])
    except Exception:
        return None


def frozen_series(tag):
    """编码器固定：优先用与表 1 同源的跑次。"""
    if tag == "vae12w":
        new = ROOT / "runs/v9_vae12w_frozen/history.json"
        if new.exists():
            return parse_history(new), "v9_vae12w_frozen", METRICS["frozen"][tag]
        old = ROOT / "runs/vae_w192.log"
        return [r for r in parse_log(old) if r[0] <= 15], "vae_w192.log", METRICS["frozen"][tag]
    return parse_log(ROOT / "runs/train_v7.log", tag), "train_v7.log", METRICS["frozen"][tag]


def ft_series(tag):
    name = FT_RUNS[tag]
    p = ROOT / ("runs/%s/history.json" % name)
    if not p.exists():
        return [], "缺", METRICS["ft"][tag]
    return parse_history(p), name, METRICS["ft"][tag]


def bare(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(colors="#555555", length=2.5, width=0.6)
    ax.grid(axis="y", color="#e6e9eb", lw=0.6, zorder=0)


def draw(ax, title, getter):
    ax.set_title(title, color=INK, fontsize=9.5, pad=6)
    ends = []
    for tag, label, color in SERIES:
        rows, src, mpath = getter(tag)
        if not rows:
            print("缺数据:", title, tag, src)
            continue
        ep = [r[0] for r in rows]
        d1 = [r[1] for r in rows]
        ax.plot(ep, d1, color=color, lw=1.5, marker="o", ms=2.6,
                mfc="white", mew=1.0, label=label, zorder=3)

        # 标签用 best_val 的 δ1（与表 1 同源），引线指向产出该值的那一轮
        best = read_best(mpath)
        if best and best[0] in ep:
            anchor_ep, anchor_val = best
        else:
            anchor_ep, anchor_val = ep[-1], d1[-1]
        ends.append((anchor_val, anchor_ep, color))

    # 终值标签统一排在曲线右侧的空白列里（所有曲线第 15 轮就结束了），
    # 竖向互相错开避免数字叠在一起，再用细引线连回各自终点
    ends.sort()
    gap = 0.038
    ys = []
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


def main():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), dpi=300, sharey=True)

    draw(axes[0], "编码器固定", frozen_series)
    draw(axes[1], "端到端", ft_series)

    axes[0].set_ylabel("测试集 $\\delta_1$", color=INK, labelpad=4)
    axes[0].set_xlabel("训练轮数", color=INK, labelpad=3)
    axes[1].set_xlabel("训练轮数", color=INK, labelpad=3)
    axes[0].set_ylim(0.33, Y_TOP)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, ncol=4,
               loc="lower center", bbox_to_anchor=(0.5, -0.005),
               handlelength=1.6, labelcolor=INK, columnspacing=1.6)

    fig.subplots_adjust(left=0.085, right=0.985, top=0.90, bottom=0.30, wspace=0.08)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, facecolor="white")
    print("saved", OUT)


if __name__ == "__main__":
    main()
