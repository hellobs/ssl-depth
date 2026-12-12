import pathlib
import sys, re
from docx import Document
from docx.oxml.ns import qn

ROOT = pathlib.Path(__file__).resolve().parents[2]   # 仓库根目录
P = str(ROOT / "基于无人机的单目深度估计_误差分层与设计学分析_v10.docx")
d = Document(P)
x = d.element.xml
print("段落", len(d.paragraphs), "| drawing", x.count("<w:drawing"), "| pict", x.count("<w:pict"),
      "| oMath", x.count("<m:oMath>"))
print("keepNext", x.count("keepNext"), "| outlineLvl", x.count("outlineLvl"))
print()
print("=== 所有图引用 ===")
for i, p in enumerate(d.paragraphs):
    t = p.text.strip()
    for m in re.finditer(r"图\s*(\d+)", t):
        print(f"  图{m.group(1):>2s} | {t[:60]}")
print()
print("=== 表引用 ===")
for i, p in enumerate(d.paragraphs):
    t = p.text.strip()
    if re.match(r"^表\s*\d+", t):
        print(" ", t[:50])
print()
print("=== 空段落 ===")
empty = [i for i, p in enumerate(d.paragraphs) if not p.text.strip()]
print("空段数", len(empty))
