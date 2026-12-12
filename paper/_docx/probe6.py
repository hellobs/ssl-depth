import pathlib
import sys, re
from docx import Document
from docx.oxml.ns import qn

ROOT = pathlib.Path(__file__).resolve().parents[2]   # 仓库根目录
P = str(ROOT / "基于无人机的单目深度估计_误差分层与设计学分析_v10.docx")
d = Document(P)
kids = list(d.element.body.iterchildren())
seq = []
for i, k in enumerate(kids):
    if k.tag != qn('w:p'): continue
    txt = "".join(n.text or "" for n in k.iter(qn('w:t'))).strip()
    m = re.match(r'^图\s*(\d+)　', txt)
    if m:
        seq.append((i, int(m.group(1)), txt[:30]))
for i, n, t in seq:
    print(f"  {n:2d}  [{i}]  {t}")
nums = [n for _, n, _ in seq]
print("编号序列:", nums, "严格递增:", all(b > a for a, b in zip(nums, nums[1:])))
