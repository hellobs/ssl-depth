#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 main.tex 忠实转成 HTML，供 html-to-doc 转 DOCX。不改写正文内容。"""
import pathlib
import re
from pathlib import Path

PAPER = Path(str(ROOT) + "/paper")
DOCXDIR = PAPER / "_docx"
PRINT = DOCXDIR / "print"
TEX = PAPER / "main.tex"
OUT = DOCXDIR / "index.html"

src = TEX.read_text(encoding="utf-8")
body = src.split(r"\begin{document}", 1)[1].split(r"\end{document}")[0]
lines = body.split("\n")

# ---------- 参考文献编号 ----------
bib_block = re.search(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", body, re.S).group(0)
bib_keys = re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", bib_block)
cite_no = {k: i + 1 for i, k in enumerate(bib_keys)}

# ---------- 预扫描：章节 / 图 / 表 编号 ----------
labels = {}
sec_no, sub_no, fig_no, tab_no = 0, 0, 0, 0
eq_no = 0
cur_sec, cur_sub = 0, 0
in_fig = in_tab = in_eq = False
fig_buf = tab_buf = eq_buf = []

for ln in lines:
    s = ln.strip()
    if re.match(r"\\section\{", s):
        sec_no += 1; sub_no = 0; cur_sec, cur_sub = sec_no, 0
    elif re.match(r"\\subsection\{", s):
        sub_no += 1; cur_sub = sub_no
    m = re.match(r"\\label\{([^}]+)\}", s)
    if m and not in_fig and not in_tab and not in_eq:
        labels[m.group(1)] = f"{cur_sec}.{cur_sub}" if cur_sub else f"{cur_sec}"
    if s.startswith(r"\begin{figure}"):
        in_fig = True; fig_no += 1; fig_buf = []
    elif in_fig:
        fig_buf.append(s)
        if s.startswith(r"\end{figure}"):
            in_fig = False
            lm = re.search(r"\\label\{([^}]+)\}", "\n".join(fig_buf))
            if lm: labels[lm.group(1)] = str(fig_no)
    if s.startswith(r"\begin{table}"):
        in_tab = True; tab_no += 1; tab_buf = []
    elif in_tab:
        tab_buf.append(s)
        if s.startswith(r"\end{table}"):
            in_tab = False
            lm = re.search(r"\\label\{([^}]+)\}", "\n".join(tab_buf))
            if lm: labels[lm.group(1)] = str(tab_no)
    if s.startswith(r"\begin{equation}"):
        in_eq = True; eq_no += 1; eq_buf = []
    elif in_eq:
        eq_buf.append(s)
        if s.startswith(r"\end{equation}"):
            in_eq = False
            lm = re.search(r"\\label\{([^}]+)\}", "\n".join(eq_buf))
            if lm: labels[lm.group(1)] = str(eq_no)

# ---------- 行内公式 ----------
MATH_MAP = [
    (r"\mathbb{1}[\cdot]", "1[·]"),
    (r"N_{\mathrm{TP}}", "N<sub>TP</sub>"),
    (r"N_{\mathrm{FN}}", "N<sub>FN</sub>"),
    (r"Q_{0.05}", "Q<sub>0.05</sub>"),
    (r"\delta_1", "δ<sub>1</sub>"),
    (r"\delta", "δ"),
    (r"\xi^{*}", "ξ*"),
    (r"\xi_i", "ξ<sub>i</sub>"),
    (r"\xi", "ξ"),
    (r"\times", "×"),
    (r"\Omega", "Ω"),
    (r"\cdot", "·"),
    (r"p_i", "p<sub>i</sub>"),
    (r"g_i", "g<sub>i</sub>"),
    (r"d_i", "d<sub>i</sub>"),
    (r"\mid", "|"),
    (r"\in", "∈"),
    (r"\left", ""), (r"\right", ""),
]


def mathu(x: str) -> str:
    x = x.strip()
    for k, v in MATH_MAP:
        x = x.replace(k, v)
    x = re.sub(r"\^\{?(\d)\}?", lambda m: "⁰¹²³⁴⁵⁶⁷⁸⁹"[int(m.group(1))], x)
    x = x.replace("{", "").replace("}", "").replace("\\", "")
    return x


def inline(s: str) -> str:
    s = re.sub(r"\$([^$]+)\$", lambda m: mathu(m.group(1)), s)
    s = re.sub(
        r"\\cite\{([^}]+)\}",
        lambda m: "<sup>[" + ",".join(str(cite_no.get(k.strip(), "?")) for k in m.group(1).split(",")) + "]</sup>",
        s,
    )
    s = re.sub(r"\\ref\{([^}]+)\}", lambda m: labels.get(m.group(1), "?"), s)
    s = re.sub(r"\\textbf\{([^}]*)\}", r"<strong>\1</strong>", s)
    s = re.sub(r"\\textsc\{([^}]*)\}", r"\1", s)
    s = s.replace(r"\quad", "　").replace(r"\qquad", "　　")
    s = s.replace(r"\%", "%").replace(r"\&", "&amp;").replace("~", " ")
    s = s.replace(r"\_", "_")
    s = s.replace("``", "“").replace("''", "”")
    s = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", "", s)
    return s.strip()


# ---------- 环境解析 ----------
FIG_DIR = PAPER / "figs"


def render_figure(buf):
    text = "\n".join(buf)
    m = re.search(r"\\includegraphics\[width=([\d.]+)\\textwidth\]\{([^}]+)\}", text)
    cap = re.search(r"\\caption\{(.*?)\}\s*\n?\\label", text, re.S)
    if not cap:
        cap = re.search(r"\\caption\{(.*?)\}", text, re.S)
    path = (PRINT / Path(m.group(2)).name).resolve().as_posix()
    w = float(m.group(1)) * 100
    cap_txt = inline(cap.group(1).strip().replace("\n", "")) if cap else ""
    lab = re.search(r"\\label\{([^}]+)\}", text)
    num = labels.get(lab.group(1), "") if lab else ""
    return (
        f'<p class="figimg"><img src="{path}" alt="{cap_txt}" style="width:{w:.0f}%"></p>\n'
        f'<p class="figcap">图 {num}　{cap_txt}</p>'
    )


def render_table(buf):
    text = "\n".join(buf)
    cap = re.search(r"\\caption\{(.*?)\}\s*\n", text, re.S)
    cap_txt = inline(cap.group(1).strip()) if cap else ""
    lab = re.search(r"\\label\{([^}]+)\}", text)
    num = labels.get(lab.group(1), "") if lab else ""
    tab = re.search(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", text, re.S).group(1)
    rows = []
    for raw in re.split(r"\\\\", tab):
        raw = raw.strip()
        if not raw:
            continue
        raw = re.sub(r"\\(toprule|midrule|bottomrule|hline)\b", "", raw).strip()
        if not raw:
            continue
        mc = re.match(r"\\multicolumn\{(\d+)\}\{[^}]*\}\{(.*)\}$", raw, re.S)
        if mc:
            rows.append(("multi", int(mc.group(1)), inline(mc.group(2).strip())))
            continue
        cells = [inline(c.strip()) for c in raw.split("&")]
        rows.append(("row", len(cells), cells))

    out = [f'<table>', f'<caption>表 {num}　{cap_txt}</caption>']
    # 第一行作为表头
    head_done = False
    body_rows = []
    for r in rows:
        if r[0] == "multi":
            body_rows.append(r)
        elif not head_done:
            out.append("<thead><tr>" + "".join(f"<th>{c}</th>" for c in r[2]) + "</tr></thead>")
            head_done = True
        else:
            body_rows.append(r)
    out.append("<tbody>")
    for r in body_rows:
        if r[0] == "multi":
            out.append(f'<tr><td colspan="{r[1]}" style="text-align:left">{r[2]}</td></tr>')
        else:
            out.append("<tr>" + "".join(f"<td>{c}</td>" for c in r[2]) + "</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


from PIL import Image as _Img

ROOT = pathlib.Path(__file__).resolve().parents[2]   # 仓库根目录
EQ_IMGS = [PRINT / f"eq{i}.png" for i in range(1, 7)]
EQ_W = []
for _p in EQ_IMGS:
    _w = _Img.open(_p).size[0]
    EQ_W.append(_w / 300 * 2.54 / (16.0 * 0.8) * 100)
eq_idx = 0


def render_equation(buf):
    global eq_idx
    eq_idx += 1
    img = EQ_IMGS[eq_idx - 1].resolve().as_posix()
    return (
        '<table class="eqtable"><tbody><tr>'
        '<td class="eqpad"></td>'
        f'<td class="eqimg"><img src="{img}" alt="公式（{eq_idx}）" style="width:{EQ_W[eq_idx-1]:.0f}%"></td>'
        f'<td class="eqnum">（{eq_idx}）</td></tr></tbody></table>'
    )


# ---------- 封面与摘要 ----------
i_start = next(i for i, l in enumerate(lines) if l.strip().startswith(r"\section{"))

COVER = """
<section role="cover">
  <p class="cv-logo"><img src="paper/_docx/print/scut_logo.png" alt="华南理工大学" style="width:62%"></p>
  <p class="cv-course">《小白学人工智能》课程论文</p>
  <p class="cv-term">（2026-2027 学年第一学期）</p>
  <p class="cv-group">论文题目：<span class="cv-tt">基于无人机的单目深度估计</span></p>
  <p class="cv-group"><span class="cv-tt">—— 误差分层与设计学分析</span></p>
  <p class="cv-group">学生姓名：张子睿　盛祺　刘子瑄　马婧怡</p>
  <p class="cv-date">提交日期：　　　　年　　　月　　　日　　　　学生签名：</p>
  <table class="cover-table">
    <tbody>
      <tr><td class="k">课程名称</td><td>小白学人工智能</td><td class="k">任课教师</td><td>李粤</td></tr>
      <tr class="hd"><td>序　号</td><td>姓　名</td><td>学　院</td><td>学　号</td></tr>
      <tr><td>1</td><td>张子睿</td><td>设计学院</td><td>202530741632</td></tr>
      <tr><td>2</td><td>盛祺</td><td>自动化科学与工程学院</td><td></td></tr>
      <tr><td>3</td><td>刘子瑄</td><td>电子商务系</td><td></td></tr>
      <tr><td>4</td><td>马婧怡</td><td>材料科学与工程学院</td><td></td></tr>
      <tr><td class="k" style="text-align:left; vertical-align:top">教师评语：</td><td></td><td></td><td></td></tr>
      <tr><td class="k" style="text-align:left">本论文成绩评定：</td><td></td><td></td><td style="text-align:right">　　分</td></tr>
    </tbody>
  </table>
</section>
"""

abs_start = next(i for i, l in enumerate(lines[:i_start]) if r"{\bfseries 摘" in l)

# ---------- 标题块（中文题目 / 英文题目 / 预印本 / 作者 / 单位 / 邮箱）----------
center = "\n".join(lines[:abs_start])
cn_title = [inline(x) for x in re.findall(r"\{\\zihao\{3\}\\bfseries ([^}]*)\}", center)]
en_title = [inline(x) for x in re.findall(r"\{\\zihao\{4\}([^}]*)\}", center)]
au_m = re.search(r"\{\\zihao\{-4\}\\bfseries ([^}]*)\}", center)
aff_m = re.search(r"\{\\zihao\{5\}(South China University[^}]*)\}", center, re.S)
mail_m = re.search(r"\{\\zihao\{5\}(\$\^\{1\}\$2025[^}]*)\}", center, re.S)


def title_html():
    out = []
    for t in cn_title:
        t = t.replace("\\\\", " ").strip()
        if t:
            out.append(f'<p class="tt-cn">{t}</p>')
    for t in en_title:
        t = t.replace("\\\\", " ").strip()
        if t:
            out.append(f'<p class="tt-en">{t}</p>')
    out.append('<p class="tt-pre">预　印　本</p>')
    if au_m:
        a = inline(au_m.group(1)).replace("\\quad", "　")
        out.append(f'<p class="tt-au">{a}</p>')
    if aff_m:
        aff = inline(aff_m.group(1)).replace("\\\\", "<br>").replace("\\quad", "　")
        out.append(f'<p class="tt-aff">{aff}</p>')
    if mail_m:
        mail = inline(mail_m.group(1)).replace("\\\\", "<br>").replace("\\quad", "　")
        out.append(f'<p class="tt-aff">{mail}</p>')
    return "\n".join(out)


TITLE = title_html()
abs_lines = [l.strip() for l in lines[abs_start:i_start] if l.strip()]
abs_html, kws_html, en_html, en_kws = [], "", [], ""

for ln in abs_lines:
    if ln.startswith(r"\vspace") or re.fullmatch(r"\{[\d.]+cm\}", ln):
        continue
    m = re.match(r"\\noindent\{\\bfseries\s*(摘\\quad 要：|关键词：|Abstract:|Keywords:)\}\s*(.*)$", ln)
    if m:
        tag, rest = m.group(1), m.group(2)
        if tag.startswith("摘"):
            abs_html.append(f'<p class="abstract noind"><strong>摘　要：</strong>{inline(rest)}</p>')
        elif tag.startswith("关键词"):
            kws_html = f'<p class="abstract noind"><strong>关键词：</strong>{inline(rest)}</p>'
        elif tag == "Abstract:":
            en_html.append(f'<p class="en"><strong>Abstract:</strong> {inline(rest)}</p>')
        else:
            en_kws = f'<p class="en"><strong>Keywords:</strong> {inline(rest)}</p>'
        continue
    if re.match(r"^[A-Za-z]", ln):
        en_html.append(f'<p class="en">{inline(ln)}</p>')
    else:
        abs_html.append(f'<p class="abstract">{inline(ln)}</p>')

# ---------- 正文 ----------
out = []
buf = []
in_bib = False
bib_out = []


def flush():
    global buf
    if buf:
        txt = inline(" ".join(buf))
        if txt:
            out.append(f"<p>{txt}</p>")
        buf = []


i = i_start
while i < len(lines):
    ln = lines[i].strip()
    if not ln or ln.startswith("%"):
        flush(); i += 1; continue

    if ln.startswith(r"\begin{thebibliography}"):
        flush()
        in_bib = True
        i += 1
        continue
    if in_bib:
        if ln.startswith(r"\end{thebibliography}"):
            in_bib = False
            i += 1
            continue
        bm = re.match(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}\s*(.*)", ln)
        if bm:
            n = cite_no.get(bm.group(1), "")
            bib_out.append(f'<p class="ref">[{n}]　{inline(bm.group(2))}</p>')
        elif bib_out and ln:
            bib_out[-1] = bib_out[-1].replace("</p>", " " + inline(ln) + "</p>")
        i += 1
        continue

    if ln.startswith(r"\section*{"):
        flush()
        title = re.match(r"\\section\*\{(.*?)\}", ln).group(1)
        out.append(f"<h1>{title}</h1>")
        i += 1
        continue

    m = re.match(r"\\section\{(.*?)\}", ln)
    if m:
        flush()
        out.append(f"<h1>{m.group(1)}</h1>")
        i += 1
        continue

    m = re.match(r"\\subsection\{(.*?)\}", ln)
    if m:
        flush()
        out.append(f"<h2>{m.group(1)}</h2>")
        i += 1
        continue

    if ln.startswith(r"\label{"):
        i += 1
        continue
    if ln.startswith(r"\addcontentsline"):
        i += 1
        continue

    if ln.startswith(r"\begin{figure}"):
        flush()
        blk = []
        while i < len(lines):
            blk.append(lines[i].strip())
            if lines[i].strip().startswith(r"\end{figure}"):
                break
            i += 1
        out.append(render_figure(blk))
        i += 1
        continue

    if ln.startswith(r"\begin{table}"):
        flush()
        blk = []
        while i < len(lines):
            blk.append(lines[i].strip())
            if lines[i].strip().startswith(r"\end{table}"):
                break
            i += 1
        out.append(render_table(blk))
        i += 1
        continue

    if ln.startswith(r"\begin{equation}"):
        flush()
        blk = []
        while i < len(lines):
            blk.append(lines[i].strip())
            if lines[i].strip().startswith(r"\end{equation}"):
                break
            i += 1
        out.append(render_equation(blk))
        i += 1
        continue

    buf.append(ln)
    i += 1

flush()

# 给 section 标题补编号
sec_n = 0
sub_n = 0
final = []
for html in out:
    m = re.match(r"<h1>(.*?)</h1>", html)
    if m and not any(x in html for x in []):
        title = m.group(1)
        if title in ("致谢", "项目分工", "AI 辅助说明"):
            final.append(html)
        else:
            sec_n += 1; sub_n = 0
            final.append(f"<h1>{sec_n}　{title}</h1>")
        continue
    m = re.match(r"<h2>(.*?)</h2>", html)
    if m:
        sub_n += 1
        final.append(f"<h2>{sec_n}.{sub_n}　{m.group(1)}</h2>")
        continue
    final.append(html)

CSS = """
:root {
  --ff-heading: "SimSun";
  --ff-body: "SimSun";
  --ff-en: "Times New Roman";
  --fs-body: 12pt;
  --fs-small: 10.5pt;
  --lh-body: 20pt;
  --fs-h1: 12pt;
  --fs-h2: 12pt;
  --fs-en: 12pt;
  --fs-cov-title: 16pt;
  --fs-cv-course: 22pt;
  --fs-cov-author: 14pt;
  --fs-cov-label: 15pt;
  --fs-term: 16pt;
  --fs-cov-en: 12pt;
  --fs-sup: 70%;
  --color-text: #1A1A1A;
  --color-muted: #333333;
  --color-rule: #000000;
}
@page { margin: 2.5cm 2.5cm 2.5cm 2.5cm; @bottom-center { content: counter(page); } }
@page cover { @bottom-center { content: none; } }
section[role="cover"] { page: cover; }
body { font-family: var(--ff-body); font-size: var(--fs-body); color: var(--color-text); line-height: var(--lh-body); }
p { font-family: var(--ff-body); font-size: var(--fs-body); line-height: var(--lh-body); text-indent: 2em; margin: 0.1em 0; text-align: justify; }
h1 { font-family: var(--ff-heading); font-size: var(--fs-h1); font-weight: 700; color: var(--color-text); margin: 1.0em 0 0.4em 0; text-indent: 0; }
h2 { font-family: var(--ff-heading); font-size: var(--fs-h2); font-weight: 700; color: var(--color-text); margin: 0.8em 0 0.3em 0; text-indent: 0; }
sup { font-size: var(--fs-sup); }
.abstract { text-indent: 2em; }
.en { font-family: var(--ff-en); font-size: var(--fs-en); text-indent: 0; text-align: justify; }
.ref { text-indent: 0; padding-left: 2em; text-indent: -2em; font-size: var(--fs-small); margin: 0.2em 0; }
table { border-collapse: collapse; margin: 0.9em auto; page-break-inside: avoid; font-size: var(--fs-small); }
caption { caption-side: top; font-family: var(--ff-heading); font-size: var(--fs-small); font-weight: 700; text-align: center; margin-bottom: 0.35em; color: var(--color-text); }
thead th { border-top: 1.2pt solid var(--color-rule); border-bottom: 0.6pt solid var(--color-rule); border-left: none; border-right: none; padding: 0.28em 0.5em; font-family: var(--ff-heading); font-weight: 700; text-align: center; }
tbody td { border: none; padding: 0.26em 0.5em; text-align: center; line-height: 1.2; }
tbody tr:last-child td { border-bottom: 1.2pt solid var(--color-rule); }
tbody td:first-child { text-align: left; }
.eqtable { width: 100%; border-collapse: collapse; margin: 0.7em 0; }
.eqtable td { border: none; padding: 0; }
.eqtable td.eqpad { width: 10%; }
.eqtable td.eqimg { text-align: center; }
.eqtable td.eqnum { width: 10%; text-align: right; font-size: var(--fs-body); white-space: nowrap; }
.eqtable tbody tr:last-child td { border-bottom: none; }
.figimg { text-align: center; text-indent: 0; margin: 0.9em 0 0.25em 0; page-break-after: avoid; }
.figimg img { max-width: 100%; height: auto; }
.figcap { font-family: var(--ff-body); font-size: var(--fs-small); color: var(--color-text); text-align: center; text-indent: 0; margin: 0.25em 0 1em 0; page-break-before: avoid; }
.cv-logo { text-align: center; text-indent: 0; margin: 1.0cm 0 0.5cm 0; }
.cv-logo img { max-width: 100%; }
.cv-course { font-family: var(--ff-heading); font-size: var(--fs-cv-course); font-weight: 700; text-align: center; text-indent: 0; margin: 0.25em 0; }
.cv-term { font-family: var(--ff-body); font-size: var(--fs-term); text-align: center; text-indent: 0; margin: 0.2em 0 1.8cm 0; }
.cv-group { font-family: var(--ff-heading); font-size: var(--fs-cov-label); font-weight: 700; text-align: center; text-indent: 0; margin: 0.4em 0; }
.cv-group .cv-tt { font-size: var(--fs-cov-title); }
.cv-date { font-family: var(--ff-body); font-size: var(--fs-body); text-align: center; text-indent: 0; margin: 1.0em 0 0.6cm 0; }
table.cover-table { width: 100%; border-collapse: collapse; margin: 0 auto; page-break-inside: avoid; }
table.cover-table tbody td { border: 1pt solid var(--color-rule); padding: 0.45em 0.4em; text-align: center; vertical-align: middle; font-size: var(--fs-body); font-family: var(--ff-body); }
table.cover-table tbody td.k { font-family: var(--ff-heading); font-weight: 700; }
table.cover-table tbody tr.hd td { font-family: var(--ff-heading); font-weight: 700; }
table.cover-table tbody td.r { font-family: var(--ff-body); }
"""

html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="docx-page-size" content="A4">
<title>基于无人机的单目深度估计：误差分层与设计学分析</title>
<style>{CSS}</style>
</head>
<body>
{COVER}
<section role="body" data-page-restart="1">
{TITLE}
<p class="tt-gap"></p>
{chr(10).join(abs_html)}
{kws_html}
<p class="tt-gap"></p>
{chr(10).join(en_html)}
{en_kws}

{chr(10).join(final)}

<h1>参考文献</h1>
<section class="references">
{chr(10).join(bib_out)}
</section>
</section>
</body>
</html>
"""

OUT.write_text(html, encoding="utf-8")
print("wrote", OUT, len(html), "chars")
print("sections:", sec_n, "figs:", fig_no, "tables:", tab_no, "eqs:", eq_idx, "refs:", len(bib_out))
