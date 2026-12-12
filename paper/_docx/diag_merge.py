import pathlib
import sys, re
from docx import Document
from docx.oxml.ns import qn

ROOT = pathlib.Path(__file__).resolve().parents[2]   # 仓库根目录
DOC = str(ROOT / "基于无人机的单目深度估计_误差分层与设计学分析_v10.docx")
d = Document(DOC); body = d.element.body
imgs = [p for p in body.iterchildren(qn("w:p")) if p.findall(".//" + qn("w:drawing"))]
print("含图段落", len(imgs))
for p in imgs:
    nxt = p.getnext()
    tag = nxt.tag.split("}")[1] if nxt is not None else "None"
    txt = ""
    if nxt is not None and nxt.tag == qn("w:p"):
        txt = "".join(t.text or "" for t in nxt.iter(qn("w:t"))).strip()
    cur = "".join(t.text or "" for t in p.iter(qn("w:t"))).strip()
    print(f"  next={tag:12s} cap={txt[:30]!r:34s} 本段文字={cur[:20]!r}")
