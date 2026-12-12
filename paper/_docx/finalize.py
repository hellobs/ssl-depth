"""后处理：去掉标题样式的大纲级别（消除 Word 折叠按钮），兼容模式升到 15。"""
import pathlib
import re
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = pathlib.Path(__file__).resolve().parents[2]   # 仓库根目录

DOCX = Path(str(ROOT) + "/submission_20261210/基于无人机的单目深度估计_误差分层与设计学分析.docx")
TMP = DOCX.with_suffix(".docx.tmp")


def patch_styles(xml: str) -> str:
    def fix(m):
        block = m.group(0)
        name = re.search(r'<w:name w:val="([^"]+)"', block)
        label = name.group(1) if name else ""
        if not label.lower().startswith("heading"):
            return block
        block = re.sub(r"<w:outlineLvl[^>]*/>", "", block)
        block = block.replace(f'<w:name w:val="{label}"/>', f'<w:name w:val="标题行{label[-1]}"/>')
        block = re.sub(r'<w:uiPriority w:val="\d+"/>', '<w:uiPriority w:val="99"/>', block)
        return block

    return re.sub(r"<w:style [^>]*>.*?</w:style>", fix, xml, flags=re.S)


def patch_settings(xml: str) -> str:
    if "compatibilityMode" not in xml:
        return xml
    return re.sub(
        r'(<w:compatSetting w:name="compatibilityMode"[^>]*w:val=")\d+(")',
        r"\g<1>15\g<2>",
        xml,
    )


def main() -> int:
    with zipfile.ZipFile(DOCX) as zin:
        items = [(i, zin.read(i.filename)) for i in zin.infolist()]

    with zipfile.ZipFile(TMP, "w", zipfile.ZIP_DEFLATED) as zout:
        for info, data in items:
            name = info.filename
            if name == "word/document.xml":
                text = data.decode("utf-8")
                before = text.count("<w:outlineLvl")
                text = re.sub(r"<w:outlineLvl[^>]*/>", "", text)
                print(f"document: outlineLvl {before} -> {text.count('<w:outlineLvl')}")
                data = text.encode("utf-8")
            elif name == "word/styles.xml":
                text = data.decode("utf-8")
                before = text.count("<w:outlineLvl")
                text = patch_styles(text)
                print(f"styles: outlineLvl {before} -> {text.count('<w:outlineLvl')}")
                data = text.encode("utf-8")
            elif name == "word/settings.xml":
                text = data.decode("utf-8")
                text = patch_settings(text)
                m = re.search(r'compatibilityMode"[^>]*w:val="(\d+)"', text)
                print("settings: compatibilityMode =", m.group(1) if m else "default(15)")
                data = text.encode("utf-8")
            zout.writestr(info, data)

    shutil.move(str(TMP), str(DOCX))
    with zipfile.ZipFile(DOCX) as z:
        doc = z.read("word/document.xml").decode("utf-8")
        sty = z.read("word/styles.xml").decode("utf-8")
        print("document outlineLvl:", doc.count("<w:outlineLvl"))
        print("styles outlineLvl:", sty.count("<w:outlineLvl"))
        print("omml:", doc.count("<m:oMath"), "drawings:", doc.count("<w:drawing"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
