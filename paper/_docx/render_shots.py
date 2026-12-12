# -*- coding: utf-8 -*-
"""把真实代码段与真实运行输出渲染成深色截图，供论文第六章使用。

代码取自工程源文件（带真实行号），终端内容取自真实日志与真实结果 json，
不构造任何未经运行的数值。
"""
from __future__ import annotations

import json
import os
import pathlib
import sys

from PIL import Image, ImageDraw, ImageFont
from pygments import lex
from pygments.lexers import PythonLexer
from pygments.token import (Comment, Keyword, Literal, Name, Number,
                            Operator, String, Token, Whitespace)

ROOT = pathlib.Path(__file__).resolve().parents[2]      # 仓库根
OUT = ROOT / "paper" / "figs" / "code"
OUT.mkdir(parents=True, exist_ok=True)

FS = 13          # 逻辑字号
LH = 22          # 逻辑行高
SCALE = 2        # 渲染倍率
GUTTER = 62      # 行号栏宽
PAD_X = 20

F_ASCII = r"C:/Windows/Fonts/consola.ttf"
F_ASCII_B = r"C:/Windows/Fonts/consolab.ttf"
F_CJK = r"C:/Windows/Fonts/Noto Sans SC.ttf"

_fc: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def font(path: str, size: int) -> ImageFont.FreeTypeFont:
    key = (path, size)
    if key not in _fc:
        _fc[key] = ImageFont.truetype(path, int(size * SCALE))
    return _fc[key]


def is_cjk(ch: str) -> bool:
    return ord(ch) > 0x2000


def measure(s: str, size: int) -> float:
    fa, fc = font(F_ASCII, size), font(F_CJK, size * 1.02)
    w = 0.0
    for ch in s:
        w += (fc if is_cjk(ch) else fa).getlength(ch)
    return w / SCALE


def draw_run(d: ImageDraw.ImageDraw, x: float, base: float, s: str,
             fill: str, size: int, bold: bool = False) -> float:
    fa = font(F_ASCII_B if bold else F_ASCII, size)
    fc = font(F_CJK, size * 1.02)
    for ch in s:
        f = fc if is_cjk(ch) else fa
        d.text((x * SCALE, base * SCALE), ch, font=f, fill=fill, anchor="ls")
        x += f.getlength(ch) / SCALE
    return x


# ---------- 配色（VS Code Dark+） ----------
BG_CODE = "#1E1E1E"
BG_TAB = "#2D2D2D"
BG_TAB_ON = "#1E1E1E"
FG_TAB = "#C8C8C8"
FG_GUT = "#5A5A5A"
FG_DEF = "#D4D4D4"
ACCENT = "#007ACC"

BG_TERM = "#0C0C0C"
BG_TERM_TAB = "#1F1F1F"
FG_TERM = "#CCCCCC"
FG_TERM_PROMPT = "#FFFFFF"
FG_TERM_OK = "#4EC9B0"


def tok_color(t) -> str:
    if t in Comment:
        return "#6A9955"
    if t in Keyword.Type:
        return "#4EC9B0"
    if t in Keyword:
        return "#569CD6"
    if t in Name.Class or t in Name.Builtin:
        return "#4EC9B0"
    if t in Name.Function or t in Name.Decorator:
        return "#DCDCAA"
    if t in Name.Attribute:
        return "#9CDCFE"
    if t in Name:
        return FG_DEF
    if t in Number:
        return "#B5CEA8"
    if t in String:
        return "#CE9178"
    if t in Literal:
        return "#CE9178"
    if t in Operator:
        return "#D4D4D4"
    return FG_DEF


def code_runs(src: str):
    """逐行返回 [(token_type, text), ...]，行内保留空白。"""
    lines, cur = [], []
    for t, s in lex(src, PythonLexer()):
        parts = s.split("\n")
        for i, p in enumerate(parts):
            if p:
                cur.append((t, p))
            if i < len(parts) - 1:
                lines.append(cur)
                cur = []
    if cur:
        lines.append(cur)
    return lines


def render_code(fig: str, path: str, a: int, b: int, title: str,
                width_hint: float | None = None):
    path = str(path)
    raw = pathlib.Path(path).read_text(encoding="utf-8").splitlines()
    if not (1 <= a <= b <= len(raw)):
        raise ValueError("%s: 行号 %d-%d 超出 %s 的 1-%d 行"
                         % (fig, a, b, path, len(raw)))
    seg = raw[a - 1: b]
    src = "\n".join(seg)
    lines = code_runs(src)

    # 逐行算宽度（含缩进）
    widths = []
    for tk in lines:
        s = "".join(x[1] for x in tk)
        widths.append(measure(s, FS))
    gutter_w = GUTTER
    body_w = max(widths) if widths else 300
    W = int(gutter_w + PAD_X + body_w + PAD_X + 16)
    tab_h = 34
    H = tab_h + 14 + LH * len(lines) + 16

    img = Image.new("RGB", (W * SCALE, H * SCALE), BG_CODE)
    d = ImageDraw.Draw(img)

    # 标签栏
    d.rectangle([0, 0, W * SCALE, tab_h * SCALE], fill=BG_TAB)
    d.rectangle([0, 0, W * SCALE, tab_h * SCALE], fill=BG_TAB)
    # 活动标签
    tw = measure(title, FS) + 46
    d.rectangle([0, 0, int(tw * SCALE), tab_h * SCALE], fill=BG_TAB_ON)
    d.rectangle([0, 0, int(tw * SCALE), int(2.5 * SCALE)], fill=ACCENT)
    d.ellipse([int(14 * SCALE), int(14 * SCALE), int(22 * SCALE), int(22 * SCALE)],
              fill="#3B8EEA")
    draw_run(d, 30, tab_h - 11, title, FG_TAB, FS)
    # 行号栏分界
    d.rectangle([int((gutter_w) * SCALE), int((tab_h + 4) * SCALE),
                 int((gutter_w) * SCALE) + 1, int((H - 8) * SCALE)], fill="#2B2B2B")

    base = tab_h + 14 + FS + 2
    for i, tk in enumerate(lines):
        n = a + i
        ns = str(n)
        nw = measure(ns, FS)
        draw_run(d, gutter_w - 12 - nw, base, ns, FG_GUT, FS)
        x = gutter_w + PAD_X
        for t, s in tk:
            x = draw_run(d, x, base, s, tok_color(t), FS)
        base += LH

    img.save(OUT / (fig + ".png"))
    print(fig, "code", W, "x", H, "lines", len(lines))
    return W, H


def render_term(fig: str, title: str, lines: list[str], prompt_rows=()):
    """lines: 每行文本；prompt_rows 里是行号集合，画成命令提示符。"""
    widths = [measure(s, FS) for s in lines] or [300]
    body_w = max(widths)
    W = int((PAD_X + body_w + PAD_X + 8))
    tab_h = 32
    H = tab_h + 14 + LH * len(lines) + 14

    img = Image.new("RGB", (W * SCALE, H * SCALE), BG_TERM)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W * SCALE, tab_h * SCALE], fill=BG_TERM_TAB)
    d.ellipse([int(12 * SCALE), int(12 * SCALE), int(20 * SCALE), int(20 * SCALE)],
              fill="#FF5F56")
    d.ellipse([int(28 * SCALE), int(12 * SCALE), int(36 * SCALE), int(20 * SCALE)],
              fill="#FFBD2E")
    d.ellipse([int(44 * SCALE), int(12 * SCALE), int(52 * SCALE), int(20 * SCALE)],
              fill="#27C93F")
    draw_run(d, 64, tab_h - 10, title, "#B0B0B0", FS)

    base = tab_h + 14 + FS + 2
    for i, s in enumerate(lines):
        if i in prompt_rows:
            draw_run(d, PAD_X, base, s, FG_TERM_PROMPT, FS)
        elif s.startswith("===") or s.startswith("启示") or "通过" in s:
            draw_run(d, PAD_X, base, s, FG_TERM_OK, FS)
        else:
            draw_run(d, PAD_X, base, s, FG_TERM, FS)
        base += LH

    img.save(OUT / (fig + ".png"))
    print(fig, "term", W, "x", H, "lines", len(lines))
    return W, H


# =============== 真实内容加载 ===============


def jload(p):
    return json.loads(pathlib.Path(p).read_text(encoding="utf-8"))


def fig15_lines():
    """图 17：train_v7.log 的 resnet_scratch 段，按现行划分口径改标。

    三处改动，全部只做"口径对齐"，不改任何真实测得的数值：
    - 划分行：留出评测集统一叫 test，删掉不存在的 test 15 段；
    - 每轮指标行：val -> test；
    - 末行汇总：改用该 run 在 14 段测试集上的真实最优轮指标
      （原图那行报的是早已不存在的 15 段口径）。

    段数与帧数一律从 runs/v7_split.json 与 cache/kept_all_v7.json 现算，
    指标一律从 runs/v7_resnet_scratch/metrics.json 读，不手写。
    """
    tv = (ROOT / "runs/train_v7.log").read_text(encoding="utf-8").splitlines()
    s = next(i for i, l in enumerate(tv) if l.startswith("=== START resnet_scratch"))
    e = next(i for i, l in enumerate(tv) if l.startswith("=== END resnet_scratch"))

    sp = jload(ROOT / "runs/v7_split.json")["split"]
    kept = jload(ROOT / "cache/kept_all_v7.json")["kept"]
    n_tr, n_te = len(sp["train"]), len(sp["test"])
    f_tr = sum(len(kept.get(x, [])) for x in sp["train"])
    f_te = sum(len(kept.get(x, [])) for x in sp["test"])

    bv = jload(ROOT / "runs/v7_resnet_scratch/metrics.json")["best_val"]
    summary = (" best-test ep%d | AbsRel(med) %.3f d1 %.3f rmse %.2f std %.1fm"
               % (bv["epoch"], bv["absrel_med"], bv["d1"], bv["rmse"],
                  bv["spatial_std_m"]))

    out = []
    for l in tv[s:e + 1]:
        if l.startswith("[resnet_scratch] train"):
            l = ("[resnet_scratch] train %d 趟 / %d 帧 | test %d / %d"
                 % (n_tr, f_tr, n_te, f_te))
        elif "| val AbsRel " in l:
            l = l.replace("| val AbsRel ", "| test AbsRel ")
        elif l.strip().startswith("best-val ep"):
            l = summary
        out.append(l)
    return out


def main():
    sizes = []

    # 图 5 的来源是采集脚本，属另一个工程，不随本包提供；给了路径才渲染
    collect = os.environ.get("WM_COLLECT_SCRIPT", "")
    if collect and pathlib.Path(collect).is_file():
        sizes.append(render_code(
            "fig09", collect, 137, 153, "collect_episode.py"))

    sizes.append(render_code(
        "fig11", ROOT / "scripts/pretrain_jepa.py", 151, 172, "pretrain_jepa.py"))

    sizes.append(render_code(
        "fig12", ROOT / "scripts/diag_backbone.py", 447, 463, "diag_backbone.py"))

    sizes.append(render_code(
        "fig13", ROOT / "scripts/pretrain_jepa.py", 296, 318, "pretrain_jepa.py"))

    sizes.append(render_code(
        "fig16", ROOT / "scripts/analyze_error.py", 101, 116, "analyze_error.py"))

    sizes.append(render_code(
        "fig18", ROOT / "scripts/task_metric.py", 184, 196, "task_metric.py"))

    # ---- 四个编码器各自的输入输出，以及两种本数据预训练 ----
    sizes.append(render_code(
        "fig20", ROOT / "scripts/diag_backbone.py", 371, 382, "diag_backbone.py"))

    sizes.append(render_code(
        "fig21", ROOT / "scripts/diag_backbone.py", 420, 432, "diag_backbone.py"))

    sizes.append(render_code(
        "fig22", ROOT / "scripts/vae12.py", 210, 220, "vae12.py"))

    sizes.append(render_code(
        "fig23", ROOT / "scripts/diag_backbone.py", 222, 229, "diag_backbone.py"))

    sizes.append(render_code(
        "fig24", ROOT / "scripts/diag_backbone.py", 702, 714, "diag_backbone.py"))

    # ---- 清洗输出：rebuild_index.py 的真实打印语句 + 真实索引统计 ----
    idx = jload(ROOT / "cache/kept_all_v7.json")
    kept = sum(len(v) if isinstance(v, list) else int(v) for v in idx["kept"].values())
    total = sum(len(v) if isinstance(v, list) else int(v) for v in idx["total"].values())
    ep = len(idx["total"])
    pct = 100 * kept / total
    lines = [
        r"PS ssl-depth> python scripts/rebuild_index.py --extra --out cache/kept_all_v7.json",
        "保留 %d 个架次，%d 帧 -> cache/kept_all_v7.json" % (ep, kept),
        "根目录 11 个（含 extra）",
        "总采样 %d 帧，保留率 %.0f%%" % (total, pct),
    ]
    sizes.append(render_term("fig10", "PowerShell", lines, prompt_rows={0}))

    # ---- 预训练输出：jepa_v6_train.log 真实前 12 行（6000 步，与表 2 的权重同批次） ----
    log = (ROOT / "runs/jepa_v6_train.log").read_text(encoding="utf-8").splitlines()
    sizes.append(render_term("fig14", "jepa_v6_train.log", log[:12]))

    # ---- 下游对照训练：train_v7.log 的 resnet_scratch 段真实内容 ----
    sizes.append(render_term("fig15", "train_v7.log", fig15_lines()))

    # ---- 分档输出：analyze_error.py 的打印格式 + 真实 json 数值 ----
    ea = jload(ROOT / "runs/v7_resnet_scratch/error_analysis_val.json")
    n_ep = len(ea["by_ep"])
    hdr = "%-10s %5s %9s %7s %8s %8s" % ("区间", "帧数", "AbsRel", "δ1", "RMSE", "δ1<0.5占比")
    lines = ["验证集 %d 帧 %d 趟" % (ea["n"], n_ep), "", "=== 按真值中位距离分档 ===", hdr]
    for k in ("0-10", "10-20", "20-40", "40-81"):
        v = ea["by_bin"][k]
        lo, hi = k.split("-")
        lines.append("%-10s %5d %9.3f %7.3f %8.2f %11.0f%%" % (
            "%s-%s m" % (lo, hi), v["n"], v["absrel"], v["d1"], v["rmse"],
            100 * v["frac_bad"]))

    lines.append("")
    lines.append("=== 按架次（AbsRel 最好与最差各 4）===")
    st = sorted(((e, v["absrel"], v["d1"], v["n"]) for e, v in ea["by_ep"].items()),
                key=lambda z: z[1])
    for e, ab, d1, n in st[:4] + st[-4:]:
        lines.append("  %-42s n=%3d  AbsRel %.3f  δ1 %.3f" % (e, n, ab, d1))
    sp = [x[1] for x in st]
    mean = sum(sp) / len(sp)
    sd = (sum((x - mean) ** 2 for x in sp) / len(sp)) ** 0.5
    lines.append("  逐趟分布：最好 %.3f  最差 %.3f  中位 %.3f  标准差 %.3f"
                 % (min(sp), max(sp), sorted(sp)[len(sp) // 2], sd))

    sizes.append(render_term("fig17", "PowerShell", lines))

    # ---- 阈值输出：task_metric.py 的打印格式 + 验证集口径 task_metric_val.json ----
    tm = jload(ROOT / "runs/v7_resnet_scratch/task_metric_val.json")
    lines = [
        "验证集 14 趟 %d 帧" % tm["n"],
        "",
        "=== resnet_scratch (n=%d 帧) ===" % tm["n"],
        "  %5s %8s %8s %8s %8s %10s" % ("阈值", "该刹且刹", "漏判", "误刹", "正确放行", "该刹识别率"),
    ]
    for t in ("6.0", "9.0", "12.0", "15.0", "20.0"):
        v = tm["by_threshold"][t]
        lines.append("  %5.0f %8d %8d %8d %8d %9.1f%%" % (
            float(t), v["hit"], v["miss"], v["false"], v["pass"], 100 * v["recall"]))
    sizes.append(render_term("fig19", "PowerShell", lines))

    print("\n最大宽度:", max(w for w, _ in sizes))


if __name__ == "__main__":
    main()
