# -*- coding: utf-8 -*-
"""把第七章原图 7、图 8 的编号让位给第六章新增的过程图。

新增的 11 张图插在第六章，出现在第七章之前，所以第七章的图整体后移两位：
图 7 → 图 18，图 8 → 图 19。只动这三处文字，段落格式沿用原段。
"""
import pathlib
import copy
import sys

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = pathlib.Path(__file__).resolve().parents[2]   # 仓库根目录

DOC = str(ROOT / "基于无人机的单目深度估计_误差分层与设计学分析_v10.docx")

d = Document(DOC)
kids = list(d.element.body.iterchildren())

TARGETS = {
    # 原图 5、6 被第六章新增的过程图挤后：5→19，6→20
    128: "图 19　9 米判据下的两类错误",
    129: "漏判是误触发的三倍（图 19）。",
    131: "图 20　阈值与识别率、误触发的关系",
    132: "判据越宽越不容易漏，代价是动作越频繁（图 20）。",
    # 第七章的两张图：7→23，8→24
    143: "图 23　专家复核面板",
    146: "本文把这个闭环做成了一个原型，运行画面见图 24。",
    148: "图 24　判据沙盒的运行画面",
}


def set_text(p, text: str):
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


for i, txt in TARGETS.items():
    el = kids[i]
    old = "".join(n.text or "" for n in el.iter(qn("w:t")))
    set_text(el, txt)
    print(f"[{i}] {old.strip()[:50]}  ->  {txt}")

d.save(DOC)
print("saved")
