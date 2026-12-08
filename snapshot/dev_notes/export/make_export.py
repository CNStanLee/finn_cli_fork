"""Export a markdown note to a landscape PDF (via headless Chrome) and an editable DOCX.
usage: make_export.py NOTE.md OUT_BASENAME"""
import re
import subprocess
import sys
from pathlib import Path

from markdown_it import MarkdownIt
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor

src, base = Path(sys.argv[1]), Path(sys.argv[2]).resolve()
text = src.read_text()
md = MarkdownIt("commonmark").enable("table").enable("strikethrough")
OURS = ("本工作", "网络 A：融合", "网络 B：融合", "网络 A：FINN+", "网络 B：FINN+", "本机 FINN+")

# ---------- HTML / PDF ----------
html = md.render(text)
html = re.sub(r'<a href="[^"]*">([^<]*)</a>', r"\1", html)  # local links mean nothing in the export
html = re.sub(r'<p><img src="([^"]+)" alt="([^"]*)"[^>]*></p>',
              lambda m: f'<figure><img src="{(src.parent / m.group(1)).resolve().as_uri()}"><figcaption>{m.group(2)}</figcaption></figure>', html)


def mark(m):
    row = m.group(0)
    cells = [re.sub(r"<[^>]+>", "", c) for c in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)]
    ours = any(c.startswith(OURS) for c in cells[:2])
    cls = "ours" if ours else "group" if row.count("<td></td>") >= 3 else ""
    return row.replace("<tr>", f'<tr class="{cls}">', 1) if cls else row


html = re.sub(r"<tr>.*?</tr>", mark, html, flags=re.S)
css = """
@page { size: A4 landscape; margin: 11mm 10mm 12mm 10mm; }
body { font-family: "Noto Sans CJK SC", "Noto Sans CJK HK", "Droid Sans Fallback", sans-serif; font-size: 9.5pt; line-height: 1.5; color: #1a1a1a; }
h1 { font-size: 17pt; margin: 0 0 6pt; }
h2 { font-size: 14pt; margin: 16pt 0 6pt; padding-bottom: 3pt; border-bottom: 1.2pt solid #333; break-after: avoid; }
h3 { font-size: 11.5pt; margin: 13pt 0 4pt; break-after: avoid; }
p { margin: 4pt 0; }
ul, ol { margin: 3pt 0 5pt; padding-left: 16pt; }
li { margin: 1.5pt 0; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 8.3pt; background: #f1f1f1; padding: 0 2pt; }
table { border-collapse: collapse; width: 100%; margin: 5pt 0 9pt; font-size: 8pt; line-height: 1.32; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
th, td { border: 0.5pt solid #9a9a9a; padding: 2pt 4pt; vertical-align: top; text-align: left; }
th { background: #e3e7ee; font-weight: 700; }
tbody tr:nth-child(even) td { background: #f7f8fa; }
tr.ours td { background: #fff3cc !important; }
tr.group td { background: #dfe9df !important; border-top: 1pt solid #555; }
figure { margin: 8pt 0 10pt; break-inside: avoid; text-align: center; }
figure img { max-width: 100%; max-height: 172mm; }
figcaption { font-size: 8.5pt; color: #444; margin-top: 2pt; }
"""
page = f'<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><title>{src.stem}</title><style>{css}</style></head><body>{html}</body></html>'
hp = base.with_suffix(".html")
hp.write_text(page)
subprocess.run(["google-chrome", "--headless=new", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer",
                f"--print-to-pdf={base.with_suffix('.pdf')}", hp.as_uri()], check=True, capture_output=True)

# ---------- DOCX ----------
doc = Document()
sec = doc.sections[0]
sec.orientation = WD_ORIENT.LANDSCAPE
sec.page_width, sec.page_height = Mm(297), Mm(210)
sec.left_margin = sec.right_margin = Mm(11)
sec.top_margin = sec.bottom_margin = Mm(12)
CJK = "Noto Sans CJK SC"


def font(run, size=None, bold=None, mono=False, color=None):
    run.font.name = "DejaVu Sans Mono" if mono else "Arial"
    run._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "Microsoft YaHei")
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color:
        run.font.color.rgb = RGBColor(*color)


for name in ("Normal", "List Bullet", "List Number", "List Bullet 2"):
    st = doc.styles[name]
    st.font.name, st.font.size = "Arial", Pt(10)
    st.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "Microsoft YaHei")
    st.paragraph_format.space_after = Pt(3)


def inline(par, tok, size=None, force_bold=False):
    bold = strike = False
    for c in tok.children or []:
        if c.type == "strong_open":
            bold = True
        elif c.type == "strong_close":
            bold = False
        elif c.type == "s_open":
            strike = True
        elif c.type == "s_close":
            strike = False
        elif c.type in ("text", "code_inline"):
            r = par.add_run(c.content)
            font(r, size=size, bold=bold or force_bold, mono=c.type == "code_inline")
            r.font.strike = strike
        elif c.type in ("softbreak", "hardbreak"):
            par.add_run(" ")
        elif c.type == "image":
            par.alignment = 1
            par.add_run().add_picture(str((src.parent / c.attrs["src"]).resolve()), width=Mm(262))
            cap = doc.add_paragraph()
            cap.alignment = 1
            font(cap.add_run(c.content), size=8.5, color=(0x44, 0x44, 0x44))


def shade(cell, fill):
    tcPr = cell._element.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


tokens = md.parse(text)
i, lists = 0, []
while i < len(tokens):
    t = tokens[i]
    if t.type == "heading_open":
        level = int(t.tag[1])
        h = doc.add_heading(level=min(level, 3))
        inline(h, tokens[i + 1], size={1: 18, 2: 14, 3: 12}.get(level, 11), force_bold=True)
        for r in h.runs:
            r.font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)
        i += 3
    elif t.type in ("bullet_list_open", "ordered_list_open"):
        lists.append(t.type[0]); i += 1
    elif t.type in ("bullet_list_close", "ordered_list_close"):
        lists.pop(); i += 1
    elif t.type == "paragraph_open":
        if lists:
            style = "List Number" if lists[-1] == "o" else ("List Bullet 2" if len(lists) > 1 else "List Bullet")
            par = doc.add_paragraph(style=style)
        else:
            par = doc.add_paragraph()
        inline(par, tokens[i + 1])
        i += 3
    elif t.type == "table_open":
        rows, j, head = [], i + 1, 0
        while tokens[j].type != "table_close":
            if tokens[j].type == "tr_open":
                rows.append([])
            elif tokens[j].type in ("th_open", "td_open"):
                rows[-1].append(tokens[j + 1]); head += tokens[j].type == "th_open" and len(rows) == 1
            j += 1
        ncol = max(len(r) for r in rows)
        tab = doc.add_table(rows=len(rows), cols=ncol)
        tab.style = "Table Grid"
        for ri, row in enumerate(rows):
            texts = ["".join(c.content for c in (cell.children or []) if c.type in ("text", "code_inline")) for cell in row[:2]]
            empty = sum(1 for c in row if not c.content.strip())
            fill = "E3E7EE" if ri == 0 else "FFF3CC" if any(t.startswith(OURS) for t in texts) else "DFE9DF" if empty >= 3 else None
            for ci in range(ncol):
                cell = tab.cell(ri, ci)
                par = cell.paragraphs[0]
                par.paragraph_format.space_after = Pt(0)
                if ci < len(row):
                    inline(par, row[ci], size=8, force_bold=ri == 0)
                if fill:
                    shade(cell, fill)
            if ri == 0:
                trPr = tab.rows[0]._tr.get_or_add_trPr()
                trPr.append(OxmlElement("w:tblHeader"))
        doc.add_paragraph().paragraph_format.space_after = Pt(2)
        i = j + 1
    else:
        i += 1
doc.save(str(base.with_suffix(".docx")))
print("written", base.with_suffix(".pdf"), base.with_suffix(".docx"))
