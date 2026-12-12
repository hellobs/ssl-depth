# -*- coding: utf-8 -*-
"""把论文内容按课程论文模板填进 Word（封面六行信息表、题目与摘要、九章正文）。"""
import pathlib
import json
import sys

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = pathlib.Path(__file__).resolve().parents[2]   # 仓库根目录

TPL = str(ROOT) + "/paper/_docx/tpl.docx"
CONTENT = str(ROOT) + "/paper/_docx/content.json"
OUT = str(ROOT) + "/submission_20261210/基于无人机的单目深度估计_误差分层与设计学分析.docx"

SONG = "宋体"
EN = "Times New Roman"
BODY = 12        # 小四
LINE = 20        # 固定行距 20 磅
TITLE = 16       # 三号
SMALL = 10.5     # 五号
TEXT_W = 16.0    # 版心宽 cm

CN_NUM = "一二三四五六七八九十"


def tidy(text):
    for a, b in (("δ 1", "δ1"), ("Q 0.05", "Q0.05"), ("N TP", "NTP"), ("N FN", "NFN")):
        text = text.replace(a, b)
    return text


def set_run(run, size=BODY, bold=False, font=SONG):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.name = font
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia"):
        rfonts.set(qn(attr), font)
    return run


def fmt(p, indent=True, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=0, exact=True):
    pf = p.paragraph_format
    pf.alignment = align
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    if exact:
        pf.line_spacing_rule = WD_LINE_SPACING.EXACTLY
        pf.line_spacing = Pt(LINE)
    else:
        pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
    pf.first_line_indent = Pt(BODY * 2) if indent else Pt(0)
    pf.left_indent = Pt(0)
    return p


def par(doc, text="", size=BODY, bold=False, indent=True, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
        before=0, after=0, font=SONG, exact=True):
    p = doc.add_paragraph()
    fmt(p, indent=indent, align=align, before=before, after=after, exact=exact)
    if text:
        set_run(p.add_run(text), size, bold, font)
    return p


def add_table(doc, rows):
    cols = max(len(r) for r in rows)
    tbl = doc.add_table(rows=len(rows), cols=cols)
    tbl.autofit = True

    # 合并单元格会把同一文本复制到每一格，先做行内去重
    rows = [list(r) for r in rows]
    for r_i, row in enumerate(rows):
        vals = [c.strip() for c in row if c.strip()]
        if vals and len(set(vals)) == 1 and len(vals) > 1:
            rows[r_i] = [vals[0]] + [""] * (len(row) - 1)

    # 单格行（分组标题）先合并整行
    for r_i, row in enumerate(rows):
        filled = [c for c in row if c.strip()]
        if len(filled) == 1 and cols > 1:
            tbl.cell(r_i, 0).merge(tbl.cell(r_i, cols - 1))

    for r_i, row in enumerate(rows):
        filled = [c for c in row if c.strip()]
        for c_i in range(cols):
            cell = tbl.cell(r_i, c_i)
            txt = tidy(row[c_i]) if c_i < len(row) else ""
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            fmt(p, indent=False, align=WD_ALIGN_PARAGRAPH.CENTER, before=1, after=1, exact=False)
            set_run(p.add_run(txt), SMALL, bold=(r_i == 0 or len(filled) == 1))
            # 清掉单元格自身边框
            tcPr = cell._tc.get_or_add_tcPr()
            for old in tcPr.findall(qn("w:tcBorders")):
                tcPr.remove(old)
            tc = OxmlElement("w:tcBorders")
            for name in ("top", "left", "bottom", "right"):
                el = OxmlElement(f"w:{name}")
                el.set(qn("w:val"), "nil")
                tc.append(el)
            tcPr.append(tc)

    def display_len(t):
        return sum(2 if ord(ch) > 127 else 1 for ch in t)

    weights = []
    for c_i in range(cols):
        w = max(display_len(r[c_i]) if c_i < len(r) else 0 for r in rows)
        weights.append(max(w, 6))
    total = sum(weights)
    grid = tbl._tbl.find(qn("w:tblGrid"))
    cols_el = grid.findall(qn("w:gridCol"))
    for gc, wt in zip(cols_el, weights):
        gc.set(qn("w:w"), str(int(16.0 * 567 * wt / total)))
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tbl._tbl.tblPr.append(layout)

    tblPr = tbl._tbl.tblPr
    for tag in ("w:tblBorders", "w:jc"):
        for el in tblPr.findall(qn(tag)):
            tblPr.remove(el)

    def edge(name, sz, val="single"):
        el = OxmlElement(f"w:{name}")
        el.set(qn("w:val"), val)
        el.set(qn("w:sz"), str(sz))
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "000000")
        return el

    b = OxmlElement("w:tblBorders")
    b.append(edge("top", 12))
    b.append(edge("left", 0, "nil"))
    b.append(edge("bottom", 12))
    b.append(edge("right", 0, "nil"))
    b.append(edge("insideH", 0, "nil"))
    b.append(edge("insideV", 0, "nil"))
    tblPr.append(b)

    jc = OxmlElement("w:jc")
    jc.set(qn("w:val"), "center")
    tblPr.append(jc)

    # 表头下细线
    for cell in tbl.rows[0].cells:
        tcPr = cell._tc.get_or_add_tcPr()
        for old in tcPr.findall(qn("w:tcBorders")):
            tcPr.remove(old)
        tc = OxmlElement("w:tcBorders")
        for name, sz, val in (("top", 12, "single"), ("left", 0, "nil"), ("right", 0, "nil"),
                              ("bottom", 6, "single")):
            el = OxmlElement(f"w:{name}")
            el.set(qn("w:val"), val)
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), "000000")
            tc.append(el)
        tcPr.append(tc)

    # 行不跨页；除末行外与下段同页，使整表留在同一页
    total = len(tbl.rows)
    for r_i, row in enumerate(tbl.rows):
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if r_i == 0:
            trPr.append(OxmlElement("w:tblHeader"))
        if r_i < total - 1:
            for cell in row.cells:
                for pp in cell.paragraphs:
                    pp.paragraph_format.keep_with_next = True
    return tbl


def add_figure(doc, path, width_cm, caption):
    p = doc.add_paragraph()
    fmt(p, indent=False, align=WD_ALIGN_PARAGRAPH.CENTER, before=6, after=2, exact=False)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(path, width=Cm(width_cm))
    if caption:
        c = doc.add_paragraph()
        fmt(c, indent=False, align=WD_ALIGN_PARAGRAPH.CENTER, before=0, after=8, exact=False)
        set_run(c.add_run(caption), SMALL)


def add_equation(doc, path, width_cm, number):
    p = doc.add_paragraph()
    fmt(p, indent=False, align=WD_ALIGN_PARAGRAPH.LEFT, before=6, after=6, exact=False)
    tabs = p.paragraph_format.tab_stops
    tabs.add_tab_stop(Cm(TEXT_W / 2), WD_TAB_ALIGNMENT.CENTER)
    tabs.add_tab_stop(Cm(TEXT_W), WD_TAB_ALIGNMENT.RIGHT)
    set_run(p.add_run("\t"), BODY)
    p.add_run().add_picture(path, width=Cm(min(width_cm, 7.0)))
    set_run(p.add_run(f"\t（{number}）"), BODY)


def main():
    doc = Document(TPL)
    for s in doc.sections:
        s.top_margin = s.bottom_margin = s.left_margin = s.right_margin = Cm(2.5)
        s.different_first_page_header_footer = False
        for hdr in (s.header, s.footer):
            for p in list(hdr.paragraphs):
                p._p.getparent().remove(p._p)

    # ---------- 清空模板正文，只保留页面设置与节属性 ----------
    body0 = doc.element.body
    for k in list(body0):
        if k.tag != qn("w:sectPr"):
            body0.remove(k)

    # ---------- 封面 ----------
    logo = doc.add_paragraph()
    fmt(logo, indent=False, align=WD_ALIGN_PARAGRAPH.CENTER, before=0, after=4, exact=False)
    logo.add_run().add_picture(rstr(str(ROOT / "paper/_docx/print/scut_logo.png")), width=Cm(10.5))


    cover = [
        ("《小白学人工智能》课程论文", 22, 0, 2),
        ("（2026-2027 学年第一学期）", 12, 0, 30),
        ("基于无人机的单目深度估计", 16, 0, 2),
        ("—— 误差分层与设计学分析", 16, 0, 10),
        ("张子睿，盛祺，刘子瑄，马婧怡", 12, 0, 16),
    ]
    for text, size, before, after in cover:
        par(doc, text, size=size, bold=True, indent=False,
            align=WD_ALIGN_PARAGRAPH.CENTER, before=before, after=after, exact=False)

    info = [
        ["课程名称", "小白学人工智能", "任课教师", "李粤"],
        ["学　生", "姓　名", "学　院", "学　号"],
        ["1", "张子睿", "设计学院", "202530741632"],
        ["2", "盛祺", "自动化科学与工程学院", ""],
        ["3", "刘子瑄", "电子商务系", ""],
        ["4", "马婧怡", "材料科学与工程学院", ""],
    ]
    tbl = doc.add_table(rows=len(info), cols=4)
    widths = [Cm(2.6), Cm(3.6), Cm(6.4), Cm(3.4)]

    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tbl._tbl.tblPr.append(layout)
    grid = tbl._tbl.find(qn("w:tblGrid"))
    for gc, w in zip(grid.findall(qn("w:gridCol")), widths):
        gc.set(qn("w:w"), str(int(w.twips)))

    for r_i, row in enumerate(info):
        trPr = tbl.rows[r_i]._tr.get_or_add_trPr()
        trh = OxmlElement("w:trHeight")
        trh.set(qn("w:val"), str(int(1.7 * 567)))
        trh.set(qn("w:hRule"), "atLeast")
        trPr.append(trh)
        for c_i, txt in enumerate(row):
            cell = tbl.cell(r_i, c_i)
            cell.width = widths[c_i]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            fmt(p, indent=False, align=WD_ALIGN_PARAGRAPH.CENTER, before=0, after=0, exact=False)
            bold = (r_i <= 1) or (c_i in (1, 3))
            set_run(p.add_run(txt), BODY, bold=bold)

    tblPr = tbl._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "000000")
        borders.append(el)
    tblPr.append(borders)

    doc.add_page_break()

    # ---------- 题目与摘要 ----------
    par(doc, "基于无人机的单目深度估计", size=TITLE, bold=True, indent=False,
        align=WD_ALIGN_PARAGRAPH.CENTER, after=2, exact=False)
    par(doc, "—— 误差分层与设计学分析", size=TITLE, bold=True, indent=False,
        align=WD_ALIGN_PARAGRAPH.CENTER, after=8, exact=False)
    par(doc, "张子睿，盛祺，刘子瑄，马婧怡", bold=True, indent=False,
        align=WD_ALIGN_PARAGRAPH.CENTER, after=14, exact=False)

    p = doc.add_paragraph()
    fmt(p, indent=True)
    set_run(p.add_run("摘　要："), BODY, bold=True)
    set_run(p.add_run(
        "低空经济正在加速布局，无人机配送的规模化运营已成趋势。安全取决于飞行器能否拿到可用的世界表征。"
        "本文沿计算机视觉等路线，在城市配送避障这一窄任务上做了一次检验。四类视觉表征在同一协议下对照，"
        "其中域内自监督的 MicroJEPA 用来检验世界模型这条路线。"), BODY)
    par(doc, "团队在 Unreal Engine 驱动的 AirSim 平台的城市峡谷场景采集了 422 个航段、71956 帧图像与稠密深度真值，"
             "清洗后保留 48767 帧，以其中 375 个航段训练、29 个航段留出评测。")
    par(doc, "数据分析表明系统在特定区间显著不可靠，以同等确定性传达每一次判断会掩盖这种差异。本文因此提出 Human in the loop 机制，"
             "用判据沙盒来实现：让评审专家在沙盒里沉浸式体验一次判据改动的后果，改一次与避障有关的参数，看一次最小间隙与绕行。"
             "评审专家的判断经溯源、评判与聚合三个环节，转化为下一版模型的训练数据。")
    p = doc.add_paragraph()
    fmt(p, indent=True)
    set_run(p.add_run("关键词："), BODY, bold=True)
    set_run(p.add_run("设计+AI；人机交互；无人机；单目深度估计；世界模型；低空物流"), BODY)

    par(doc, "", after=6, exact=False)
    par(doc, "Monocular Depth Estimation for UAVs:", size=14, bold=True, indent=False,
        align=WD_ALIGN_PARAGRAPH.CENTER, after=2, exact=False, font=EN)
    par(doc, "Stratified Error Analysis and Design", size=14, bold=True, indent=False,
        align=WD_ALIGN_PARAGRAPH.CENTER, after=4, exact=False, font=EN)
    par(doc, "Zhang Zirui, Sheng Qi, Liu Zixuan, Ma Jingyi", bold=True, indent=False,
        align=WD_ALIGN_PARAGRAPH.CENTER, after=10, exact=False, font=EN)

    p = doc.add_paragraph()
    fmt(p, indent=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
    set_run(p.add_run("Abstract: "), BODY, bold=True, font=EN)
    set_run(p.add_run(
        "Delivery drones are moving into routine operation, and safety now hinges on whether the aircraft can build a usable "
        "representation of the world. Following the computer-vision line of work, this paper runs one test on a narrow task: "
        "obstacle avoidance in urban delivery. Four visual representations are compared under a single protocol, among them a "
        "domain-self-supervised MicroJEPA that serves as the test of the world-model route itself."), BODY, font=EN)
    p = doc.add_paragraph()
    fmt(p, indent=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
    set_run(p.add_run("Keywords: "), BODY, bold=True, font=EN)
    set_run(p.add_run("design and AI; human-computer interaction; UAV; monocular depth estimation; world model; low-altitude logistics"),
            BODY, font=EN)

    # ---------- 正文 ----------
    blocks = json.load(open(CONTENT, encoding="utf-8"))
    chap = sec = eq_no = 0
    for i, b in enumerate(blocks):
        kind = b["kind"]
        if kind == "h1":
            raw = b["text"]
            num, _, title = raw.partition("　")
            if num.isdigit():
                chap += 1
                sec = 0
                text = f"{CN_NUM[min(chap, 10) - 1]}、{title}"
            else:
                text = raw
            par(doc, text, bold=True, indent=False, align=WD_ALIGN_PARAGRAPH.LEFT, before=12, after=6)
        elif kind == "h2":
            _, _, title = b["text"].partition("　")
            sec += 1
            par(doc, f"（{CN_NUM[min(sec, 10) - 1]}）{title}", bold=True, indent=True,
                align=WD_ALIGN_PARAGRAPH.LEFT, before=6, after=3)
        elif kind == "text":
            par(doc, tidy(b["text"]))
        elif kind == "tabcap":
            c = doc.add_paragraph()
            fmt(c, indent=False, align=WD_ALIGN_PARAGRAPH.CENTER, before=6, after=3, exact=False)
            c.paragraph_format.keep_with_next = True
            set_run(c.add_run(tidy(b["text"])), SMALL)
        elif kind == "figure":
            cap = blocks[i + 1]["text"] if i + 1 < len(blocks) and blocks[i + 1]["kind"] == "figcap" else ""
            add_figure(doc, b["path"], min(b["w"], TEXT_W), cap)
        elif kind == "figcap":
            continue
        elif kind == "equation":
            eq_no += 1
            add_equation(doc, b["path"], b["w"], eq_no)
        elif kind == "table":
            if b["rows"] and b["rows"][0] and b["rows"][0][0].strip() == "课程名称":
                continue
            add_table(doc, b["rows"])
            par(doc, "", after=6, exact=False)
        elif kind == "ref":
            p = doc.add_paragraph()
            fmt(p, indent=False, exact=False)
            p.paragraph_format.left_indent = Pt(SMALL * 2)
            p.paragraph_format.first_line_indent = Pt(-SMALL * 2)
            set_run(p.add_run(b["text"]), SMALL)

    doc.save(OUT)
    print("saved", OUT)


if __name__ == "__main__":
    main()
