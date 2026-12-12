# -*- coding: utf-8 -*-
"""从上一版 docx 备份中抽取正文块，供按模板重排使用。"""
import pathlib
import json
import sys

from docx import Document
from docx.oxml.ns import qn

ROOT = pathlib.Path(__file__).resolve().parents[2]   # 仓库根目录

SRC = str(ROOT) + "/paper/_docx/legacy/基于无人机的单目深度估计_误差分层与设计学分析.docx.bak"
DST = str(ROOT) + "/paper/_docx/content.json"
IMG_DIR = str(ROOT) + "/paper/_docx/extracted"


def para_kind(p):
    if p._p.findall(".//" + qn("m:oMath")):
        return "equation"
    if p._p.findall(".//" + qn("w:drawing")):
        return "figure"
    st = p.style.name
    if st == "Heading 1":
        return "h1"
    if st == "Heading 2":
        return "h2"
    return "text"


def main():
    import os
    os.makedirs(IMG_DIR, exist_ok=True)
    doc = Document(SRC)
    body = doc.element.body

    blocks = []
    started = False
    fig_no = 0
    tab_no = 0
    img_no = 0

    for child in body:
        if child.tag == qn("w:p"):
            from docx.text.paragraph import Paragraph
            p = Paragraph(child, doc)
            text = p.text.strip()
            kind = para_kind(p)

            if not started:
                if text.startswith("[1]") or text.startswith("1 引言") or text.startswith("1　引言"):
                    started = True
                else:
                    continue

            if kind == "figure":
                # 取图片二进制
                rid = child.find(".//" + qn("a:blip")).get(qn("r:embed"))
                part = doc.part.related_parts[rid]
                img_no += 1
                path = os.path.join(IMG_DIR, f"fig{img_no}.png")
                ext = child.find(".//" + qn("wp:extent"))
                wcm = round(int(ext.get("cx")) / 360000, 2) if ext is not None else 15.0
                with open(path, "wb") as f:
                    f.write(part.blob)
                blocks.append({"kind": "figure", "path": path.replace("\\", "/"), "w": wcm})
                if text:
                    blocks.append({"kind": "figcap", "text": text})
                continue

            if kind == "equation":
                blocks.append({"kind": "equation", "text": text or f"EQ{len([b for b in blocks if b['kind']=='equation'])+1}"})
                continue

            if kind in ("h1", "h2"):
                blocks.append({"kind": kind, "text": text})
                continue

            if not text:
                continue

            if text.startswith("[") and "]" in text[:5]:
                blocks.append({"kind": "ref", "text": text})
                continue

            if text.startswith("图 ") and len(text) < 80:
                blocks.append({"kind": "figcap", "text": text})
                continue
            if text.startswith("表 ") and len(text) < 80:
                blocks.append({"kind": "tabcap", "text": text})
                continue

            blocks.append({"kind": "text", "text": text})

        elif child.tag == qn("w:tbl"):
            from docx.table import Table
            t = Table(child, doc)
            rows = []
            for r in t.rows:
                rows.append([c.text.strip().replace("\n", " ") for c in r.cells])
            if len(rows) <= 2 and len(rows[0]) <= 3 and child.findall(".//" + qn("w:drawing")):
                blip = child.find(".//" + qn("a:blip"))
                if blip is not None:
                    rid = blip.get(qn("r:embed"))
                    part = doc.part.related_parts[rid]
                    eq_no = len([b for b in blocks if b["kind"] == "equation"]) + 1
                    path = os.path.join(IMG_DIR, f"eq{eq_no}.png")
                    with open(path, "wb") as f:
                        f.write(part.blob)
                    ext = child.find(".//" + qn("wp:extent"))
                    wcm = round(int(ext.get("cx")) / 360000, 2) if ext is not None else 6.0
                    blocks.append({"kind": "equation", "path": path.replace("\\", "/"), "w": wcm})
                continue
            tab_no += 1
            blocks.append({"kind": "table", "rows": rows})

    with open(DST, "w", encoding="utf-8") as f:
        json.dump(blocks, f, ensure_ascii=False, indent=1)

    counts = {}
    for b in blocks:
        counts[b["kind"]] = counts.get(b["kind"], 0) + 1
    print("blocks", len(blocks), counts)
    print("chars", sum(len(b.get("text", "")) for b in blocks))


if __name__ == "__main__":
    main()
