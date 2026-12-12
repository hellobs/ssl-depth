import pathlib
import sys
from docx import Document
from docx.oxml.ns import qn

ROOT = pathlib.Path(__file__).resolve().parents[2]   # 仓库根目录
P = str(ROOT / "基于无人机的单目深度估计_误差分层与设计学分析_v10.docx")
d = Document(P)
kids = list(d.element.body.iterchildren())
for i in (127, 128):
    print("="*20, i)
    print(kids[i].xml[:1400])
print("=== 所有图片宽度 ===")
for s in d.inline_shapes:
    print(round(s.width.cm, 2), "x", round(s.height.cm, 2))
