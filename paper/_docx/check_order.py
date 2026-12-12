import pathlib
import sys, re
from docx import Document
from docx.oxml.ns import qn

ROOT = pathlib.Path(__file__).resolve().parents[2]   # 仓库根目录

P = str(ROOT / "基于无人机的单目深度估计_误差分层与设计学分析_v10.docx")
d = Document(P)
body = d.element.body

caps, imgs = [], 0
for el in body.iter(qn("w:p")):
    txt = "".join(t.text or "" for t in el.iter(qn("w:t"))).strip()
    has = bool(el.findall(".//" + qn("w:drawing"))) or bool(el.findall(".//" + qn("w:pict")))
    if has:
        imgs += 1
    m = re.match(r"^图\s*(\d+)　", txt)
    if m and has:
        caps.append(int(m.group(1)))

print("含图段落", imgs, "图注", len(caps))
print("编号", caps)
print("严格递增", all(b == a + 1 for a, b in zip(caps, caps[1:])), "起始", caps[0], "结束", caps[-1])

# 正文引用
refs = set()
for p in d.paragraphs:
    t = p.text
    if re.match(r"^图\s*\d+　", t.strip()):
        continue
    for m in re.finditer(r"图\s*(\d+)", t):
        refs.add(int(m.group(1)))
missing = [n for n in caps if n not in refs]
print("未被正文引用的图", missing)
