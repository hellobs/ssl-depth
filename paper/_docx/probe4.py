import pathlib
import sys, re
from docx import Document
from docx.oxml.ns import qn

ROOT = pathlib.Path(__file__).resolve().parents[2]   # 仓库根目录
P = str(ROOT / "基于无人机的单目深度估计_误差分层与设计学分析_v10.docx")
d = Document(P)
kids = list(d.element.body.iterchildren())

def short(el):
    x = el.xml
    x = re.sub(r'xmlns:[a-zA-Z0-9]+="[^"]*"\s*', '', x)
    return x

for i in (127, 128, 131):
    print("="*18, i)
    print(short(kids[i])[:1500])
    print()

body = d.element.body
print("inline:", len(body.findall('.//' + qn('wp:inline'))))
print("anchor:", len(body.findall('.//' + qn('wp:anchor'))))
