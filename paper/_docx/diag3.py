import pathlib
import sys
from docx import Document
from docx.oxml.ns import qn

ROOT = pathlib.Path(__file__).resolve().parents[2]   # 仓库根目录
DOC = str(ROOT / "基于无人机的单目深度估计_误差分层与设计学分析_v10.docx")
d = Document(DOC)
kids = list(d.element.body.iterchildren())
for i, k in enumerate(kids):
    if k.tag != qn("w:p"): continue
    if not k.findall(".//" + qn("w:pict")): continue
    nxt = kids[i + 1]
    txt = "".join(t.text or "" for t in nxt.iter(qn("w:t"))).strip()
    print(f"[{i}] pict  ->  下一段: {txt[:40]!r}")
