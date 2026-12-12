import pathlib
import sys
from docx import Document
from docx.oxml.ns import qn

ROOT = pathlib.Path(__file__).resolve().parents[2]   # 仓库根目录
P = str(ROOT / "基于无人机的单目深度估计_误差分层与设计学分析_v10.docx")
d = Document(P)
kids = list(d.element.body.iterchildren())
for i in range(103, 133):
    k = kids[i]
    tag = k.tag.split('}')[1]
    if tag == 'tbl':
        print(f"[{i}] <TABLE>")
        continue
    txt = "".join(n.text or "" for n in k.iter(qn('w:t')))
    has_img = bool(k.findall('.//' + qn('w:drawing')))
    has_math = bool(k.findall('.//' + qn('m:oMath')))
    mark = "IMG" if has_img else ("MATH" if has_math else "   ")
    print(f"[{i}] {mark} | {txt.strip()[:150]}")
