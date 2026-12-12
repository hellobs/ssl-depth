# -*- coding: utf-8 -*-
"""在用户改好的 docx 上插入第六章的代码与终端截图。

原则：只在原有段落之间插入新段，不修改任何既有段落的内容与格式。
图片段与图注段复用文档里现有图段/图注段的 pPr，保证间距与对齐一致。
"""
from __future__ import annotations

import copy
import pathlib
import sys

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]   # 仓库根目录

DOC = str(ROOT / "基于无人机的单目深度估计_误差分层与设计学分析_v10.docx")
FIG = pathlib.Path(str(ROOT) + "/paper/figs/code")
CM_PER_PX = 0.0199    # 逻辑像素到厘米，使等宽字符高约 7.3pt
MAX_CM = 16.0         # 版心宽度上限
# 少数图略作缩小，避免刚好差半厘米被推到下一页而留下大片空白
W_SCALE = {"fig15": 0.92, "fig16": 0.92, "fig17": 0.94, "fig30": 1.25, "fig31": 0.90}

d = Document(DOC)
body = d.element.body
kids = list(body.iterchildren())

IMG_TPL = kids[127]      # 图 105 的图片段
CAP_TPL = kids[128]      # 图 105 的图注段
TXT_TPL = kids[118]      # 普通正文段
TBL5_TPL = kids[109]     # 表 1，五列三线表
TBL3_TPL = kids[174]     # 项目分工表，三列
TBCAP_TPL = kids[108]    # 表 1 的题注段

img_ppr = copy.deepcopy(IMG_TPL.find(qn("w:pPr")))
cap_ppr = copy.deepcopy(CAP_TPL.find(qn("w:pPr")))


def text_para(tpl, text: str):
    """按正文段格式造一段文字。"""
    p = copy.deepcopy(tpl)
    rs = p.findall(qn("w:r"))
    rpr = None
    if rs:
        e = rs[0].find(qn("w:rPr"))
        rpr = copy.deepcopy(e) if e is not None else None
    for r in rs:
        p.remove(r)
    # 去掉段内可能存在的书签、域
    for tag in ("w:bookmarkStart", "w:bookmarkEnd"):
        for e in p.findall(qn(tag)):
            p.remove(e)
    r = OxmlElement("w:r")
    if rpr is not None:
        r.append(rpr)
    t = OxmlElement("w:t")
    t.set(qn("xml:space"), "preserve")
    t.text = text
    r.append(t)
    p.append(r)
    return p


def caption_para(text: str):
    p = copy.deepcopy(CAP_TPL)
    rs = p.findall(qn("w:r"))
    rpr = None
    if rs:
        e = rs[0].find(qn("w:rPr"))
        rpr = copy.deepcopy(e) if e is not None else None
    for r in rs:
        p.remove(r)
    r = OxmlElement("w:r")
    if rpr is not None:
        r.append(rpr)
    t = OxmlElement("w:t")
    t.set(qn("xml:space"), "preserve")
    t.text = text
    r.append(t)
    p.append(r)
    return p


def image_para(fig: str, cap_text: str):
    """图与图注放进同一个段落：图片后换行接文字。

    分成两个段落时，Word 会把图注单独推到下一页，出现"图在页底、图注在页顶"的断裂。
    同一段落内换行，图与注永远在一起，且不需要 keepNext（避免 Word 显示小黑方块）。
    """
    path = FIG / (fig + ".png")
    w_px, _ = Image.open(path).size
    w_cm = min(CM_PER_PX * (w_px / 2), MAX_CM) * W_SCALE.get(fig, 1.0)

    tmp = d.add_paragraph()
    tmp.add_run().add_picture(str(path), width=Cm(w_cm))
    p = tmp._p
    old = p.find(qn("w:pPr"))
    if old is not None:
        p.remove(old)
    p.insert(0, copy.deepcopy(cap_ppr))

    # 取图注段的字体属性
    cap_run = CAP_TPL.findall(qn("w:r"))[0]
    rpr_src = cap_run.find(qn("w:rPr"))
    r = OxmlElement("w:r")
    if rpr_src is not None:
        r.append(copy.deepcopy(rpr_src))
    r.append(OxmlElement("w:br"))
    t = OxmlElement("w:t")
    t.set(qn("xml:space"), "preserve")
    t.text = cap_text
    r.append(t)
    p.append(r)
    return p


def set_cell_text(tc, txt):
    """把一个单元格的文字换掉，保留原有 pPr 与 rPr。"""
    ps = tc.findall(qn("w:p"))
    keep = ps[0]
    for p in ps[1:]:
        tc.remove(p)
    rs = keep.findall(qn("w:r"))
    rpr = None
    if rs:
        e = rs[0].find(qn("w:rPr"))
        if e is not None:
            rpr = copy.deepcopy(e)
    for r in rs:
        keep.remove(r)
    r = OxmlElement("w:r")
    if rpr is not None:
        r.append(rpr)
    t = OxmlElement("w:t")
    t.set(qn("xml:space"), "preserve")
    t.text = txt
    r.append(t)
    keep.append(r)


def make_table(rows, tpl, widths=None):
    """按模板造三线表：第一行当表头，其余行复制模板的数据行。

    模板列数多于数据时，从右侧删掉多余的列，表头与网格一起删，
    这样三线表的边框设置能沿用，不会变成带竖线的网格表。
    """
    tbl = copy.deepcopy(tpl)
    ncol = len(rows[0])
    grid = tbl.find(qn("w:tblGrid"))
    cols = grid.findall(qn("w:gridCol"))
    for gc in cols[ncol:]:
        grid.remove(gc)
    trs = tbl.findall(qn("w:tr"))
    head = copy.deepcopy(trs[0])
    body = copy.deepcopy(trs[1])
    for tr in trs:
        tbl.remove(tr)
    tbl.append(head)
    for _ in range(len(rows) - 1):
        tbl.append(copy.deepcopy(body))
    if widths:
        for gc, w in zip(grid.findall(qn("w:gridCol")), widths):
            gc.set(qn("w:w"), str(w))
        tblW = tbl.find(qn("w:tblPr")).find(qn("w:tblW"))
        if tblW is not None:
            tblW.set(qn("w:w"), str(sum(widths)))
            tblW.set(qn("w:type"), "dxa")
    for tr, row in zip(tbl.findall(qn("w:tr")), rows):
        tcs = tr.findall(qn("w:tc"))
        if widths:
            for tc, w in zip(tcs, widths):
                tcW = tc.find(qn("w:tcPr")).find(qn("w:tcW"))
                if tcW is not None:
                    tcW.set(qn("w:w"), str(w))
        for tc in tcs[ncol:]:
            tr.remove(tc)
        for tc, val in zip(tcs[:ncol], row):
            set_cell_text(tc, str(val))
    return tbl


def table_block(caption: str, rows, tpl, widths=None):
    """题注段 + 表格，按顺序返回两个元素。"""
    cap = text_para(TBCAP_TPL, caption)
    return cap, make_table(rows, tpl, widths)


GROUPS = [
    # (anchor_index, [("text", 引导文字) / ("fig", 图号, 图注)])
    (105, [
        ("text", "采集脚本把取图放在独立线程里跑，控制循环不受落盘拖慢。RGB 与深度分两次请求，同一次请求多张图时浮点数组会错位；两路都按同一个帧号命名，像素天然对齐（图 105）。清洗按有效像素占比逐帧筛选，只留有效率过半的帧（图 106）。"),
        ("fig", "fig09", "图 105　采集取帧与落盘"),
        ("fig", "fig10", "图 106　清洗统计输出"),
    ]),
    (106, [
        ("text", "自监督这条路径需要自己造监督信号。同一 episode 的相邻帧配成 past 与 future，跨 episode 不组对，免得把场景切换当成运动；间隔拉到 4 至 5 帧，模型才没法用复制上一帧把损失压到零（图 107）。"),
        ("fig", "fig11", "图 107　帧对配对"),
        ("text", "四条路径的输入都是前视 RGB，归一化到 [-1,1]，输出统一是 192 维的 token 网格。ResNet18 取 ImageNet 权重，冻结后得到 4×6×512 的特征图，1×1 卷积压到 192 维（图 108）。VAE 在 108×192 上做 8 倍下采样，编码器输出 24×14×256 的卷积特征，同样压到 192 维（图 109）。ViT 与 JEPA 编码器同构，6 层、192 维、3 头，patch 6 把画面切成 18×32 共 576 个 token，两者的差别只在权重（图 110）。"),
        ("fig", "fig12", "图 108　ResNet18 编码器"),
        ("fig", "fig20", "图 109　VAE 编码器"),
        ("fig", "fig21", "图 110　JEPA 编码器"),
        ("text", "VAE 是四条里唯一在本数据上做重建的。图像送进编码器得到均值与对数方差，解码器还原原图，损失是像素 MSE 加 KL 正则，训练完只取编码器当特征提取器（图 111）。"),
        ("fig", "fig22", "图 111　VAE 重建训练"),
        ("text", "JEPA 不用标签。同一 episode 的 past 与 future 各前向一次，past 走编码器，future 走指数滑动平均的 teacher，预测头回归 teacher 的输出，隐空间用 L1 度量，另加方差与协方差正则防止表征塌缩（图 112）。"),
        ("fig", "fig13", "图 112　JEPA 预训练"),
        ("text", "预训练按总步数跑满 6000 步，约 3 个 epoch，每 100 步打印一次滑动的损失（图 113）。"),
        ("fig", "fig14", "图 113　预训练输出"),
    ]),
    (111, [
        ("text", "四个编码器的网格不同，解码头按各自的密度进入。token 先还原成二维特征图，两级上采样后统一拉到 108×192，最后 1×1 卷积出一个通道的视差（图 114）。编码器后面那个 1×1 投影是可训练层，必须进优化器，否则同一份解码头在别的进程里复现不出结果。"),
        ("fig", "fig23", "图 114　解码头"),
        ("text", "下游训练只更新解码头与投影，编码器全部冻结，损失是掩码内的 L1（图 115）。四个网络各训 15 轮、每轮 2704 步，验证集上取最后一轮的权重（图 116）。"),
        ("fig", "fig24", "图 115　解码头训练"),
        ("fig", "fig15", "图 116　对照训练输出"),
    ]),
    (116, [
        ("text", "分档统计按真值中位距离把留出集切成四段，每段各自算 δ1、AbsRel 与 RMSE，再按架次排序，给出最好与最差的各四趟（图 117、图 118）。"),
        ("fig", "fig16", "图 117　分档统计"),
        ("fig", "fig17", "图 118　分档输出"),
        ("tbl", "表 97　留出集里误差最大与最小的四个航段", [
            ["组别", "架次", "帧数", "AbsRel", "δ1"],
            ["最好", "1", "157", "0.036", "0.980"],
            ["最好", "2", "65", "0.056", "0.953"],
            ["最好", "3", "94", "0.060", "0.943"],
            ["最好", "4", "137", "0.064", "0.962"],
            ["最差", "1", "68", "0.475", "0.532"],
            ["最差", "2", "127", "0.307", "0.747"],
            ["最差", "3", "130", "0.291", "0.771"],
            ["最差", "4", "109", "0.237", "0.555"],
        ], TBL5_TPL),
    ]),
    (132, [
        ("text", "阈值判定在中心区域取 5% 分位数，与五个阈值分别比较，统计该刹且刹、漏判、误刹与正确放行（图 121、图 122）。"),
        ("fig", "fig18", "图 121　阈值判定"),
        ("fig", "fig19", "图 122　阈值输出"),
    ]),
    (129, [
        ("text", "9 米判据下的漏判可以落到具体的一帧。画面右侧的建筑立面几乎占满视野，模型给出的前方距离 9.0 米没有触发 9 米判据，真值 8.4 米仍在制动区内（图 97）。"),
        ("fig", "fig30", "图 97　9 米判据下的一帧漏判"),
    ]),
    (150, [
        ("text", "把判据从 6 米逐档放到 15 米，最小间隙从 3.65 米升到 12.90 米，漏判从 101 帧降到 41 帧，代价是绕行变大（图 98）。"),
        ("fig", "fig31", "图 98　判据扫描的间隙与漏判"),
        ("text", "每一帧的判据、真值、测距与动作在日志里连成一行。第 44 帧测距 9.3 米越过 9 米判据，真值 7.5 米，记为该触发而未触发（图 99）。"),
        ("fig", "fig32", "图 99　判定日志中的漏判"),
        ("text", "复核结论按固定字段导出，字段与取值见表 98。"),
        ("tbl", "表 98　复核记录的字段", [
            ["字段", "含义", "取值"],
            ["stamp", "导出时刻", "ISO 时间戳"],
            ["frame", "帧号", "整数"],
            ["criterion_m", "判据阈值", "米，一位小数"],
            ["truth_m", "深度真值", "米，一位小数"],
            ["measured_m", "模型测距", "米，一位小数"],
            ["braked", "该帧是否制动", "0 或 1"],
            ["verdict", "复核结论", "采信 / 有保留 / 不采信 / 无法判断"],
            ["reason", "理由标签", "该段漏判 / 该段误判 / 判据不合适 / 场景不可判"],
        ], TBL5_TPL, [2200, 2300, 4573]),
    ]),
]


def build(item):
    if item[0] == "text":
        return [text_para(TXT_TPL, item[1])]
    if item[0] == "fig":
        return [image_para(item[1], item[2])]
    if item[0] == "tbl":
        widths = item[4] if len(item) > 4 else None
        return list(table_block(item[1], item[2], item[3], widths))
    raise ValueError(item)


# 倒序处理：后面的锚点先插，前面锚点的元素引用不变
for anchor_i, items in reversed(GROUPS):
    anchor = kids[anchor_i]
    cur = anchor
    for it in items:
        for el in build(it):
            cur.addnext(el)
            cur = el

d.save(DOC)
print("saved", DOC)
print("段落总数", len(d.paragraphs), "图片", len(d.inline_shapes))
