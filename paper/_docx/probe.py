import pathlib
import sys
from docx import Document
from docx.oxml.ns import qn
P = str(ROOT / "基于无人机的单目深度估计_误差分层与设计学分析_v10.docx")
d = Document(P)
body = d.element.body
kids = list(body.iterchildren())
print("body children:", len(kids))
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[2]   # 仓库根目录
print(Counter(k.tag.split('}')[1] for k in kids))

# 建立 body 索引 -> paragraph 文本
idx = 0
rows = []
for i, k in enumerate(kids):
    if k.tag == qn('w:p'):
        txt = "".join(n.text or "" for n in k.iter(qn('w:t')))
        rows.append((i, idx, txt))
        idx += 1
    elif k.tag == qn('w:tbl'):
        rows.append((i, None, "<TABLE>"))

for i, pi, txt in rows:
    t = txt.strip()
    if not t: continue
    if len(t) < 45 and (t[0] in "一二三四五六七八九十" or t.startswith("（") or t.startswith("图") or t.startswith("表")):
        print(f"body={i:4d} para={pi} | {t[:70]}")
