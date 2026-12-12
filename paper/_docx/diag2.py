import pathlib
import sys, re
from docx import Document
from docx.oxml.ns import qn

ROOT = pathlib.Path(__file__).resolve().parents[2]   # 仓库根目录
DOC = str(ROOT / "基于无人机的单目深度估计_误差分层与设计学分析_v10.docx")
d = Document(DOC)
x = d.element.xml
for k in ("w:drawing", "wp:inline", "wp:anchor", "w:pict"):
    print(k, x.count("<" + k))
kids = list(d.element.body.iterchildren())
for i in range(60, 70):
    k = kids[i]
    tag = k.tag.split("}")[1]
    txt = "".join(t.text or "" for t in k.iter(qn("w:t"))).strip()
    flags = []
    if k.findall(".//" + qn("w:drawing")): flags.append("DRAW")
    if k.findall(".//" + qn("w:pict")): flags.append("PICT")
    print(f"[{i}] {tag:6s} {'/'.join(flags):9s} {txt[:50]}")
