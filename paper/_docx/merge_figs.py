# -*- coding: utf-8 -*-
"""收尾处理：把「图片段 + 紧随的图注段」合并成一段，并统一图块的段落属性。

合并是必要的：图与图注分两段时，Word 会在页面底部把图注单独推到下一页。
合并后仍不能保证不分页（普通段落允许跨页），所以再由 protect_figs.py
在必要位置插入显式分页符——分页符是字符，不产生属性标记，也不会把图装进表格。

这里刻意不做的事：不加 keepLines / keepNext / pageBreakBefore，这三样都会让
Word 在页面左侧画一个小方块。
"""
import pathlib
import copy
import re
import sys

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = pathlib.Path(__file__).resolve().parents[2]   # 仓库根目录

DOC = str(ROOT / "基于无人机的单目深度估计_误差分层与设计学分析_v10.docx")
CAP_RE = re.compile(r"^图\s*\d+[　 ]")

d = Document(DOC)
body = d.element.body

# 第一遍：合并图与图注
merged = 0
for p in list(body.iterchildren(qn("w:p"))):
    has_img = bool(p.findall(".//" + qn("w:drawing"))) or bool(p.findall(".//" + qn("w:pict")))
    if not has_img:
        continue
    nxt = p.getnext()
    if nxt is None or nxt.tag != qn("w:p"):
        continue
    txt = "".join(t.text or "" for t in nxt.iter(qn("w:t"))).strip()
    if not CAP_RE.match(txt):
        continue
    if nxt.findall(".//" + qn("w:drawing")) or nxt.findall(".//" + qn("w:pict")):
        continue

    runs = nxt.findall(qn("w:r"))
    if not runs:
        continue
    br = OxmlElement("w:r")
    rpr = runs[0].find(qn("w:rPr"))
    if rpr is not None:
        br.append(copy.deepcopy(rpr))
    br.append(OxmlElement("w:br"))
    p.append(br)
    for r in runs:
        nxt.remove(r)
    for r in runs:
        p.append(r)
    body.remove(nxt)
    merged += 1

d.save(DOC)
print("合并图文段", merged)

# 第二遍：清掉任何分页属性，并统一图块段落属性
cleared = 0
normed = 0
for p in body.iter(qn("w:p")):
    ppr = p.find(qn("w:pPr"))
    if ppr is not None:
        for tag in ("w:keepLines", "w:keepNext", "w:pageBreakBefore"):
            for el in ppr.findall(qn(tag)):
                ppr.remove(el)
                cleared += 1

    has_img = bool(p.findall(".//" + qn("w:drawing"))) or bool(p.findall(".//" + qn("w:pict")))
    if not has_img:
        continue
    txt = "".join(t.text or "" for t in p.iter(qn("w:t"))).strip()
    if not CAP_RE.match(txt):
        continue
    if ppr is None:
        ppr = OxmlElement("w:pPr")
        p.insert(0, ppr)
    sp = ppr.find(qn("w:spacing"))
    if sp is None:
        sp = OxmlElement("w:spacing")
        ppr.append(sp)
    sp.set(qn("w:before"), "0")
    sp.set(qn("w:after"), "60")
    # 正文是 20 磅行网格，图块会被向上取整，白白多出半厘米；
    # snapToGrid 关掉后高度按实际计算，图块更容易落在本页。
    if ppr.find(qn("w:snapToGrid")) is None:
        sg = OxmlElement("w:snapToGrid")
        sg.set(qn("w:val"), "0")
        sp.addprevious(sg)
    normed += 1

d.save(DOC)
print("清掉分页属性", cleared, "| 规范图块", normed)
