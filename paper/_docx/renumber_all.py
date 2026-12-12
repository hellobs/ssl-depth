# -*- coding: utf-8 -*-
"""按出现顺序重排全文的图号与表号，并同步正文里的引用。

顺序：先扫出所有图注表注的旧编号，再改正文引用，最后重建图注文字。
这样图注只在最后被整体替换一次，不会被正文的映射重复施加。

图注常被 Word 拆成多个 run（图 / 空格 / 数字 / 全角空格 / 标题），
甚至和换行符挤在同一个 run 里，所以按段落处理：
清掉换行 run 里的旧标题文字与它后面的所有 run，再补一个新 run。
图片所在的 run 不动。
"""
import pathlib
import copy
import re
import sys

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = pathlib.Path(__file__).resolve().parents[2]   # 仓库根目录

DOC = str(ROOT / "基于无人机的单目深度估计_误差分层与设计学分析_v10.docx")
FIG_CAP = re.compile(r"^(图)\s*(\d+)　(.*)$")
TBL_CAP = re.compile(r"^(表)\s*(\d+)　(.*)$")
REF = re.compile(r"(图|表)(\s*)(\d+)")

d = Document(DOC)
body = d.element.body


def ptext(p):
    return "".join(t.text or "" for t in p.iter(qn("w:t"))).strip()


# 1. 扫图注与表注
caps = []
figs, tbls = [], []
for p in body.iter(qn("w:p")):
    txt = ptext(p)
    m = FIG_CAP.match(txt)
    kind = "图"
    if not m:
        m = TBL_CAP.match(txt)
        kind = "表"
    if not m:
        continue
    old, rest = int(m.group(2)), m.group(3)
    caps.append((p, kind, old, rest))
    (figs if kind == "图" else tbls).append(old)

print("图", figs)
print("表", tbls)
for name, seq in (("图", figs), ("表", tbls)):
    dup = [n for n in set(seq) if seq.count(n) > 1]
    if dup:
        raise SystemExit("%s 编号重复，无法安全重排: %s" % (name, dup))

fig_map = {old: i + 1 for i, old in enumerate(figs)}
tbl_map = {old: i + 1 for i, old in enumerate(tbls)}
print("图映射", fig_map)
print("表映射", tbl_map)

# 2. 正文引用：一个段落只施加一次映射
changed = 0
rebuilt = 0


def apply_map(txt):
    return REF.sub(
        lambda m: "%s%s%d" % (
            m.group(1), m.group(2),
            (fig_map if m.group(1) == "图" else tbl_map).get(int(m.group(3)), int(m.group(3)))),
        txt)


for p in list(body.iter(qn("w:p"))):
    txt = ptext(p)
    if not txt:
        continue
    if FIG_CAP.match(txt) or TBL_CAP.match(txt):
        continue
    new_txt = apply_map(txt)
    if new_txt == txt:
        continue

    nodes = list(p.iter(qn("w:t")))
    if len(nodes) == 1 and (nodes[0].text or "").strip() == txt:
        nodes[0].text = new_txt
        changed += 1
        continue
    if p.findall(".//" + qn("w:drawing")) or p.findall(".//" + qn("w:pict")):
        continue
    if p.findall(".//" + qn("m:oMath")):
        continue

    runs = p.findall(qn("w:r"))
    rpr = None
    if runs:
        e = runs[0].find(qn("w:rPr"))
        if e is not None:
            rpr = copy.deepcopy(e)
        for r in runs:
            p.remove(r)
    r = OxmlElement("w:r")
    if rpr is not None:
        r.append(rpr)
    t = OxmlElement("w:t")
    t.set(qn("xml:space"), "preserve")
    t.text = new_txt
    r.append(t)
    p.append(r)
    rebuilt += 1

print("节点级改写", changed, "处；段落级重建", rebuilt, "处")

# 4. 最后重建图注与表注
for p, kind, old, rest in caps:
    new = (fig_map if kind == "图" else tbl_map)[old]
    runs = p.findall(qn("w:r"))
    cut = -1
    for i, r in enumerate(runs):
        if r.find(qn("w:br")) is not None:
            cut = i
    if cut >= 0:
        for t in runs[cut].findall(qn("w:t")):
            runs[cut].remove(t)
    tail = runs[cut + 1:]
    rpr = None
    if tail:
        e = tail[0].find(qn("w:rPr"))
        if e is not None:
            rpr = copy.deepcopy(e)
        for r in tail:
            p.remove(r)
    elif runs:
        e = runs[-1].find(qn("w:rPr"))
        if e is not None:
            rpr = copy.deepcopy(e)
    r = OxmlElement("w:r")
    if rpr is not None:
        r.append(rpr)
    t = OxmlElement("w:t")
    t.set(qn("xml:space"), "preserve")
    t.text = "%s %d\u3000%s" % (kind, new, rest)
    r.append(t)
    p.append(r)

print("重建图注表注", len(caps), "处")
d.save(DOC)

# 5. 复查
d2 = Document(DOC)
b2 = d2.element.body


def ptext2(p):
    return "".join(t.text or "" for t in p.iter(qn("w:t"))).strip()


f2, t2 = [], []
for p in b2.iter(qn("w:p")):
    s = ptext2(p)
    m = FIG_CAP.match(s)
    if m:
        f2.append(int(m.group(2)))
        continue
    m = TBL_CAP.match(s)
    if m:
        t2.append(int(m.group(2)))
print("重排后 图", f2)
print("重排后 表", t2)
print("图连续", f2 == list(range(1, len(f2) + 1)))
print("表连续", t2 == list(range(1, len(t2) + 1)))
