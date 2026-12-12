#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 6 个独立公式写成 MathML，交给 MML2OMML.XSL 转成 Word 原生公式。"""
import pathlib
from pathlib import Path

ROOT = pathlib.Path(__file__).resolve().parents[2]   # 仓库根目录

OUT = Path(str(ROOT) + "/paper/_docx/mathml")
OUT.mkdir(exist_ok=True)

NS = 'xmlns="http://www.w3.org/1998/Math/MathML"'

formulas = {
    1: rf"""<math {NS}>
<mrow>
  <mi>ξ</mi><mo>=</mo><mfrac><mn>1</mn><mi>d</mi></mfrac>
  <mo>,</mo><mspace width="1em"/>
  <mi>ℒ</mi><mo>=</mo><mfrac><mn>1</mn><mi>N</mi></mfrac>
  <munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>N</mi></munderover>
  <mrow><mo>|</mo><msub><mi>ξ</mi><mi>i</mi></msub><mo>−</mo>
       <msubsup><mi>ξ</mi><mi>i</mi><mo>∗</mo></msubsup><mo>|</mo></mrow>
</mrow></math>""",

    2: rf"""<math {NS}>
<mrow>
  <msub><mi>δ</mi><mn>1</mn></msub><mo>=</mo><mfrac><mn>1</mn><mi>N</mi></mfrac>
  <munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>N</mi></munderover>
  <mrow>
    <mn>1</mn>
    <mrow><mo>[</mo>
      <mrow><mo>max</mo><mo>(</mo>
        <mfrac><msub><mi>p</mi><mi>i</mi></msub><msub><mi>g</mi><mi>i</mi></msub></mfrac>
        <mo>,</mo>
        <mfrac><msub><mi>g</mi><mi>i</mi></msub><msub><mi>p</mi><mi>i</mi></msub></mfrac>
      <mo>)</mo></mrow>
      <mo>&lt;</mo><mn>1.25</mn>
    <mo>]</mo></mrow>
  </mrow>
</mrow></math>""",

    3: rf"""<math {NS}>
<mrow>
  <mrow><mi>AbsRel</mi></mrow><mo>=</mo>
  <mfrac><mn>1</mn><mi>N</mi></mfrac>
  <munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>N</mi></munderover>
  <mrow>
    <mfrac>
      <mrow><mo>|</mo><msub><mi>p</mi><mi>i</mi></msub><mo>−</mo><msub><mi>g</mi><mi>i</mi></msub><mo>|</mo></mrow>
      <msub><mi>g</mi><mi>i</mi></msub>
    </mfrac>
  </mrow>
</mrow></math>""",

    4: rf"""<math {NS}>
<mrow>
  <mrow><mi>RMSE</mi></mrow><mo>=</mo>
  <msqrt>
    <mrow>
      <mfrac><mn>1</mn><mi>N</mi></mfrac>
      <munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>N</mi></munderover>
      <mrow>
        <msup>
          <mrow><mo>(</mo><msub><mi>p</mi><mi>i</mi></msub><mo>−</mo><msub><mi>g</mi><mi>i</mi></msub><mo>)</mo></mrow>
          <mn>2</mn>
        </msup>
      </mrow>
    </mrow>
  </msqrt>
</mrow></math>""",

    5: rf"""<math {NS}>
<mrow>
  <msub><mi>d</mi><mrow><mi>front</mi></mrow></msub><mo>=</mo>
  <msub><mi>Q</mi><mrow><mn>0.05</mn></mrow></msub>
  <mrow><mo>(</mo>
    <mrow><mo>{{</mo>
      <msub><mi>d</mi><mi>i</mi></msub>
      <mo>|</mo>
      <mi>i</mi><mo>∈</mo><mi>Ω</mi>
    <mo>}}</mo></mrow>
  <mo>)</mo></mrow>
</mrow></math>""",

    6: rf"""<math {NS}>
<mrow>
  <mi>R</mi><mo>=</mo>
  <mfrac>
    <msub><mi>N</mi><mrow><mi>TP</mi></mrow></msub>
    <mrow>
      <msub><mi>N</mi><mrow><mi>TP</mi></mrow></msub>
      <mo>+</mo>
      <msub><mi>N</mi><mrow><mi>FN</mi></mrow></msub>
    </mrow>
  </mfrac>
</mrow></math>""",
}

for i, f in formulas.items():
    (OUT / f"eq{i}.xml").write_text(f, encoding="utf-8")
print("wrote", len(formulas), "mathml files to", OUT)
