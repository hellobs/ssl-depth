# -*- coding: utf-8 -*-
"""在 15:57 版基础上只做两件事：去掉 keepNext 小黑方块、补齐英文摘要两段。"""
import pathlib
import zipfile, re, os, sys, json

ROOT = pathlib.Path(__file__).resolve().parents[2]   # 仓库根目录

SIZE = int(sys.argv[1]) if len(sys.argv) > 1 else 22   # 半磅
SRC = "versions/15-57_你的版本.docx"
DST = str(ROOT) + "/submission_20261210/基于无人机的单目深度估计_误差分层与设计学分析.docx"
en = json.load(open("en_abs.json", encoding="utf-8"))

zin = zipfile.ZipFile(SRC)
items = [(i, zin.read(i.filename)) for i in zin.infolist()]
data = {i.filename: b for i, b in items}
xml = data["word/document.xml"].decode("utf-8")

xml = re.sub(r"<w:keepNext\b[^>]*/>", "", xml)
xml = re.sub(r"<w:keepLines\b[^>]*/>", "", xml)

def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

def mk(t):
    return ('<w:p><w:pPr><w:spacing w:line="240" w:lineRule="auto"/></w:pPr><w:r><w:rPr>'
            '<w:rFonts w:ascii="Times New Roman" w:eastAsia="Times New Roman" w:hAnsi="Times New Roman"/>'
            '<w:sz w:val="%d"/></w:rPr><w:t xml:space="preserve">%s</w:t></w:r></w:p>' % (SIZE, esc(t)))

m = re.search(r"<w:p\b(?:(?!</w:p>).)*?Abstract:(?:(?!</w:p>).)*?</w:p>", xml, re.S)
anchor = m.group(0)
fixed = anchor.replace('<w:spacing w:line="400" w:lineRule="exact"/>',
                       '<w:spacing w:line="240" w:lineRule="auto"/>')
for sz in ('<w:sz w:val="24"/>',):
    fixed = fixed.replace(sz, '<w:sz w:val="%d"/>' % SIZE)
xml = xml.replace(anchor, fixed + mk(en[1]) + mk(en[2]), 1)

# Keywords 段同样收紧
mk_kw = re.search(r"<w:p\b(?:(?!</w:p>).)*?Keywords:(?:(?!</w:p>).)*?</w:p>", xml, re.S)
kw = mk_kw.group(0)
kw2 = kw.replace('<w:spacing w:line="400" w:lineRule="exact"/>', '<w:spacing w:line="240" w:lineRule="auto"/>')
kw2 = kw2.replace('<w:sz w:val="24"/>', '<w:sz w:val="%d"/>' % SIZE)
xml = xml.replace(kw, kw2, 1)

# 收回摘要页多余竖向留白：删掉英文题目前的空段、收紧作者行后距
m_sp = re.search(r"<w:p\b(?:(?!</w:p>).)*?Monocular Depth Estimation", xml, re.S)
head = xml[:m_sp.start()]
tail = xml[m_sp.start():]
m_empty = re.search(r"<w:p\b(?:(?!</w:p>).)*?<w:spacing w:after=\"120\"/>(?:(?!</w:p>).)*?</w:p>\s*$", head, re.S)
if m_empty:
    head = head[:m_empty.start()]
    print("删掉英文题目前的空段")
xml = head + tail.replace('<w:spacing w:after="200"/>', '<w:spacing w:after="60"/>', 1)

# 关键词段后留一点空，并让“一、引言”另起一页，避免标题落在页脚
kwx = re.search(r"<w:p\b(?:(?!</w:p>).)*?Keywords:(?:(?!</w:p>).)*?</w:p>", xml, re.S).group(0)
xml = xml.replace(kwx, kwx.replace('<w:spacing w:line="240" w:lineRule="auto"/>',
                                   '<w:spacing w:after="160" w:line="240" w:lineRule="auto"/>', 1), 1)
m_h = re.search(r"<w:p\b(?:(?!</w:p>).)*?>一、引言</w:t>", xml, re.S)
hp = m_h.group(0)
assert "<w:pageBreakBefore/>" not in hp
xml = xml.replace(hp, hp.replace("<w:pPr>", "<w:pPr><w:pageBreakBefore/>", 1), 1)
print("引言另起一页")

data["word/document.xml"] = xml.encode("utf-8")
if os.path.exists(DST): os.remove(DST)
with zipfile.ZipFile(DST, "w", zipfile.ZIP_DEFLATED) as z:
    for i, b in items:
        z.writestr(i, data[i.filename])
print("size", SIZE, "bytes", os.path.getsize(DST))
