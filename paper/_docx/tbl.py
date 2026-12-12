import pathlib
import sys
from docx import Document

ROOT = pathlib.Path(__file__).resolve().parents[2]   # 仓库根目录
P = str(ROOT / "基于无人机的单目深度估计_误差分层与设计学分析_v10.docx")
d = Document(P)
for ti, t in enumerate(d.tables):
    print(f"### 表{ti} {len(t.rows)}x{len(t.columns)}")
    for r in t.rows:
        print("  | " + " | ".join(c.text.strip()[:16] for c in r.cells))
