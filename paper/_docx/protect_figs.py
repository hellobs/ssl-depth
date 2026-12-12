# -*- coding: utf-8 -*-
"""在会跨页的图块前插入显式分页符。

分页符是段落里的一个字符（<w:br w:type="page"/>），不是段落属性，
所以 Word 不会在页面左侧画小方块，也不会把图装进表格。

需要断页的图号写在 breaks.json 里，由 check_pages.py 用 Word 判定后生成。
"""
import json
import pathlib
import re
import sys

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = pathlib.Path(__file__).resolve().parents[2]   # 仓库根目录

DOC = str(ROOT / "基于无人机的单目深度估计_误差分层与设计学分析_v10.docx")
CAP_RE = re.compile(r"^图\s*(\d+)　")
HERE = pathlib.Path(__file__).parent

nums = set(json.loads((HERE / "breaks.json").read_text(encoding="utf-8")))
print("需要断页的图号", sorted(nums))

d = Document(DOC)
body = d.element.body
done = []

for p in body.iter(qn("w:p")):
    has_img = bool(p.findall(".//" + qn("w:drawing"))) or bool(p.findall(".//" + qn("w:pict")))
    if not has_img:
        continue
    m = CAP_RE.match("".join(t.text or "" for t in p.iter(qn("w:t"))).strip())
    if not m:
        continue
    num = int(m.group(1))
    if num not in nums:
        continue

    # 已经有分页符就不再重复插
    if any(br.get(qn("w:type")) == "page" for br in p.iter(qn("w:br"))):
        done.append((num, "已存在"))
        continue

    r = OxmlElement("w:r")
    br = OxmlElement("w:br")
    br.set(qn("w:type"), "page")
    r.append(br)

    ppr = p.find(qn("w:pPr"))
    if ppr is not None:
        ppr.addnext(r)
    else:
        p.insert(0, r)
    done.append((num, "插入"))

print("处理", done)
d.save(DOC)
