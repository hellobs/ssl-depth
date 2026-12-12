import pathlib
import sys, re
from docx import Document
from docx.oxml.ns import qn

ROOT = pathlib.Path(__file__).resolve().parents[2]   # 仓库根目录
P = str(ROOT / "基于无人机的单目深度估计_误差分层与设计学分析_v10.docx")
d = Document(P)
kids = list(d.element.body.iterchildren())
for i, k in enumerate(kids):
    if k.tag != qn('w:p'): continue
    txt = "".join(n.text or "" for n in k.iter(qn('w:t')))
    if "图 7" in txt or "图 8" in txt or "图 5" in txt or "图 6" in txt:
        print(f"[{i}] {txt.strip()[:120]}")
