#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把文档里的 6 个公式图片替换为 Word 原生公式（OMML）。"""
import pathlib
import re
import shutil
import zipfile
from pathlib import Path

ROOT = pathlib.Path(__file__).resolve().parents[2]   # 仓库根目录

DOCX = Path(str(ROOT) + "/submission_20261210/基于无人机的单目深度估计_误差分层与设计学分析.docx")
OMML = Path(str(ROOT) + "/paper/_docx/mathml")

with zipfile.ZipFile(DOCX) as z:
    names = z.namelist()
    items = {n: z.read(n) for n in names}

doc = items["word/document.xml"].decode("utf-8")

# 找出所有含图片的段落，按文档顺序
blocks = [m for m in re.finditer(r"<w:p\b[^>]*>.*?</w:p>", doc, re.S) if "<w:drawing" in m.group(0)]
print("paragraphs with drawing:", len(blocks))
assert len(blocks) >= 11, "图片段落数量不足"

targets = blocks[5:11]  # 第 6 至 11 个：eq1 到 eq6

new_doc = doc
for k in range(len(targets) - 1, -1, -1):
    m = targets[k]
    block = m.group(0)
    omml = OMML.joinpath(f"eq{k + 1}.omml.xml").read_text(encoding="utf-8-sig")
    omml = re.sub(r"^<\?xml[^>]*\?>", "", omml).strip()
    open_tag = re.match(r"<w:p\b[^>]*>", block).group(0)
    ppr = re.search(r"<w:pPr>.*?</w:pPr>", block, re.S)
    keep = ppr.group(0) if ppr else ""
    # 段落居中，公式作为行内对象
    keep = re.sub(r"<w:jc [^/]*/>", "", keep)
    keep = keep.replace("<w:pPr>", '<w:pPr><w:jc w:val="center"/>', 1) if keep else '<w:pPr><w:jc w:val="center"/></w:pPr>'
    new_block = f"{open_tag}{keep}{omml}</w:p>"
    new_doc = new_doc[: m.start()] + new_block + new_doc[m.end():]
    print(f"eq{k + 1}: replaced block of {len(block)} chars with {len(new_block)}")

items["word/document.xml"] = new_doc.encode("utf-8")

backup = DOCX.with_suffix(".docx.imgbak")
shutil.copy2(DOCX, backup)
tmp = DOCX.with_suffix(".docx.tmp")
with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
    for n in names:
        z.writestr(n, items[n])
shutil.move(tmp, DOCX)
print("written:", DOCX)
print("omml count in xml:", new_doc.count("<m:oMath"))
