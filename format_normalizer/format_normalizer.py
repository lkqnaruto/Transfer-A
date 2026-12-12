#!/usr/bin/env python3
"""Format converter: one input file becomes a file in every supported format.

Supported formats (each one is an input format and an output format)
    PDF               native PDF, searchable PDF (page picture + invisible text layer),
                      scanned PDF (page picture only), fillable PDF form (values in form fields)
    Word, rich text   .docx, .docm, .doc, .rtf
    Text, markup      .txt, .log, .md, .html
    Images            .jpg, .jpeg, .png, .tif, .tiff, .heic, .heif

For one input, 19 outputs are attempted: the four PDF kinds and one file per extension.
The output in the input's own format is a copy of the input. Pure Python: no LibreOffice,
Microsoft Word, or OCR engine; runs on Linux, including Foundry transforms.

The format of each input is detected from its content, not its extension.

Routes
    Word, rich text, text, markup, PDF with text  ->  every format
        The content is read once into a layout (paragraphs, tables, pictures) and written
        out per format. Page pictures come from the native PDF of that layout.
    Image, scanned PDF  ->  scanned PDF, images, and .docx / .docm / .rtf / .html holding
        the page as a picture
    Fillable PDF form   ->  the fillable output is a copy with its fields intact. Every other
        output is made from the flattened pages (field values drawn into the page), so the
        values are part of the page pictures and of the text.

Fillable PDF output from a file that is not a form
    The values are found in the page text by three rules:
        colon rule   'Label: value' on one line; the value is the rest of that line segment
        table rule   label and value in two columns, aligned on two or more lines
        pipe rule    'Label | value' rows of a table written as text, on two or more lines
    Each value leaves the page content and becomes the value of a text field at the same
    place (no border, no fill, same size, closest standard font). All other text is redrawn
    in place; lines and pictures stay. The page looks the same as the native PDF, but a text
    reader that ignores form fields finds no values, and a page renderer that does not draw
    form fields shows empty places. The manifest lists every label and value moved into a
    field (details: fields).
    Limits: the rules can miss a value or pick up text that is not a value (a table heading
    row, a sentence with a colon); a value longer than 80 characters or wrapped over two
    lines stays page text; a file with no label and value pair gives no form ("unsupported").

Cannot be produced here (manifest status "unsupported", with the reason)
    .doc output from any other format   no pure-Python writer exists for the legacy Word
                                        format; LibreOffice is used if it is installed
    native PDF, searchable PDF, fillable PDF, .txt, .log, .md from an image or a scanned PDF
                                        these need the text, and reading text from a
                                        picture needs an OCR engine
Known limits
    From .docx / .docm: same text, tables, and pictures; fonts, spacing, and page breaks
        follow a simplified layout and differ from Word.
    From .doc, .rtf, and PDF: text only; formatting, tables, and pictures are dropped. PDF text
        repeats the running header and footer of each page, and a superscript footnote mark
        can land on a line of its own.
    From .html: text, headings, and lists; table rows become text lines; pictures are dropped.
    Searchable PDF to native PDF: the text is redrawn at its position; pictures are dropped.
    Fillable PDF input: check boxes and radio buttons reach the page pictures only; the text
        outputs do not state their state. Dynamic XFA forms are not readable here.
    Fillable PDF output from a native PDF of another producer: text is redrawn in the closest
        standard font (status "partial"); invisible text of the source becomes visible text.
    PDF page displayed with sideways text: the text outputs are marked "partial" (reading
        order unreliable); the searchable and fillable outputs are not produced.
    .jpg / .jpeg / .heic / .heif outputs are lossy. Single-page image formats give one file
        per page for a multi-page source.
    .docm outputs carry the macro-enabled file type and no macros.
    .jpg / .jpeg, .tif / .tiff, .heic / .heif, and .txt / .log outputs are pairs of the same
        content under two extensions. A .txt or .log input is copied to .md unchanged; a .md
        input goes to .txt and .log with the markup removed.
    Searchable and native PDF inputs are told apart by rule (page-size picture plus invisible
        text); a file from an unusual producer can land in the other class.
    Memory: page pictures are held in memory, about 11 MB per letter-size page at 200 DPI.
Input formats out of scope (one "unsupported" manifest row): spreadsheets, e-mail, ZIP,
    PowerPoint, OpenDocument, BMP, GIF, WebP, password-protected Office files.

Usage
    python format_normalizer.py --input incoming/ --output converted/
    python format_normalizer.py --input incoming/ --output converted/ --targets pdf_scanned,png,docx

Library use (for example inside a Foundry transform)
    rows = run_batch(sources, write_output, options=make_options())

Requirements
    pip install pypdfium2 pypdf pdfplumber reportlab pillow python-docx
    Optional: pillow-heif (.heic / .heif in and out), olefile (.doc input),
              cryptography (AES-protected PDFs)

Outputs are named <source key>/<source key><suffix>; the four PDFs use the suffixes
.native.pdf, .searchable.pdf, .scanned.pdf, and .fillable.pdf. <output>/manifest.csv has one
row per source and target, with status ok, partial, unsupported, or failed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import shutil
import sys
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Callable, Iterable

from PIL import Image, ImageOps, ImageSequence

# --------------------------------------------------------------------------- #
# Shared helpers and the page layout engine
# --------------------------------------------------------------------------- #

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

V_NS = "urn:schemas-microsoft-com:vml"

R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

RT_FOOTNOTES = R_NS + "/footnotes"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_").lower() or "field"


def source_key(rel_path: str) -> str:
    """Folder name and file-name prefix for a source. Path separators and the extension
    dot become underscores: "2026/q1/claim 7.pdf" -> "2026_q1_claim_7_pdf"."""
    path = PurePosixPath(str(rel_path).replace("\\", "/"))
    stem = "_".join(path.with_suffix("").parts)
    return re.sub(r"[^\w.-]+", "_", f"{stem}_{path.suffix.lstrip('.').lower()}").strip("_")


def pdf_page_sizes(pdf_path: Path) -> list[tuple[float, float]]:
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        return [pdf[i].get_size() for i in range(len(pdf))]
    finally:
        pdf.close()


def render_pdf(pdf_path: Path, dpi: int) -> list[Image.Image]:
    """Rasterize every page to an RGB image at the requested resolution."""
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        if pdf.get_formtype():
            pdf.init_forms()  # draws form-field values on the rendered page
        return [pdf[i].render(scale=dpi / 72.0).to_pil().convert("RGB") for i in range(len(pdf))]
    finally:
        pdf.close()


def to_rgb(frame: Image.Image) -> Image.Image:
    """Flatten onto white so transparent sources keep a white background."""
    if frame.mode in ("RGBA", "LA") or (frame.mode == "P" and "transparency" in frame.info):
        rgba = frame.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, (255, 255, 255))
        canvas.paste(rgba, mask=rgba.split()[-1])
        return canvas
    return frame.convert("RGB")


def count_form_fields(pdf_path: Path) -> int:
    from pypdf import PdfReader
    try:
        return len(PdfReader(str(pdf_path)).get_fields() or {})
    except Exception:
        return 0


def flatten_pdf_forms(src: Path, out: Path) -> None:
    """Bake form-field appearances into page content (the 'printed' twin of a fillable form)."""
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(str(src))
    try:
        pdf.init_forms()
        for i in range(len(pdf)):
            page = pdf[i]
            page.flatten()
            page.close()
        pdf.save(str(out))
    finally:
        pdf.close()

XML_NS = {
    "w": W_NS, "r": R_NS, "v": V_NS,
    "mc": "http://schemas.openxmlformats.org/markup-compatibility/2006",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
}

LAYOUT_PROFILES = {
    "standard": {"font": "Helvetica", "size": 10.5, "leading": 1.3, "margin_scale": 1.0},
    "alternate": {"font": "Times-Roman", "size": 12.0, "leading": 1.2, "margin_scale": 1.3},
}

HEADING_SIZES = {0: 20.0, 1: 16.0, 2: 14.0, 3: 12.5}

UNICODE_FONT_DIRS = (
    "/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/dejavu", "/usr/share/fonts/dejavu-sans-fonts",
    "/usr/share/fonts/TTF", "/usr/local/share/fonts",
)


def _xp(element, expression: str) -> list:
    from lxml import etree
    return etree._Element.xpath(element, expression, namespaces=XML_NS)


class _PartHolder:
    """Minimal parent for python-docx proxies built from raw XML elements."""
    def __init__(self, part) -> None:
        self.part = part


def _inherited(style, getter):
    for _ in range(10):
        if style is None:
            return None
        value = getter(style)
        if value is not None:
            return value
        style = style.base_style
    return None


def _para_block(p_el, part) -> dict:
    """One paragraph as plain data: runs with basic formatting, heading level, list kind,
    hard page breaks, inline pictures. Text boxes anchored in the paragraph are returned
    separately under "textboxes"."""
    from docx.text.paragraph import Paragraph as DocxParagraph
    from docx.text.run import Run as DocxRun
    para = DocxParagraph(p_el, _PartHolder(part))
    try:
        style = para.style
    except Exception:
        style = None
    name = (style.name if style is not None and style.name else "").lower()
    level = None
    if name == "title":
        level = 0
    elif name.startswith("heading ") and name[8:].strip().isdigit():
        level = int(name[8:])
    style_bold = bool(_inherited(style, lambda s: s.font.bold))
    style_italic = bool(_inherited(style, lambda s: s.font.italic))
    style_size = _inherited(style, lambda s: s.font.size)
    align = para.alignment
    if align is None:
        align = _inherited(style, lambda s: s.paragraph_format.alignment)
    has_numbering = bool(_xp(p_el, "./w:pPr/w:numPr"))
    list_kind = None
    if level is None:
        if name.startswith("list number"):
            list_kind = "number"
        elif name.startswith("list bullet") or has_numbering:
            list_kind = "bullet"

    runs, images, sizes, break_after = [], [], [], False
    # A paragraph inside a text box has text-box ancestors of its own; only deeper ones are excluded.
    depth = len(_xp(p_el, "ancestor::w:txbxContent"))
    selector = (f".//w:r[count(ancestor::w:txbxContent)={depth} and not(ancestor::w:del)"
                " and not(ancestor::mc:Fallback)]")
    for r_el in _xp(p_el, selector):
        run = DocxRun(r_el, para)
        if _xp(r_el, './w:br[@w:type="page"]'):
            break_after = True
        if run.font.size is not None:
            sizes.append(run.font.size.pt)
        for rid in _xp(r_el, ".//a:blip/@r:embed"):
            try:
                blob = part.related_parts[rid].blob
                with Image.open(io.BytesIO(blob)) as im:
                    rgb = to_rgb(im)
                buf = io.BytesIO()
                rgb.save(buf, format="PNG")
                extent = _xp(r_el, ".//wp:extent")
                if extent:
                    size = (int(extent[0].get("cx")) / 12700.0, int(extent[0].get("cy")) / 12700.0)
                else:
                    size = (rgb.width * 0.75, rgb.height * 0.75)
                images.append((buf.getvalue(), size[0], size[1]))
            except Exception:
                continue  # picture format not readable (for example EMF); text is unaffected
        notes = [str(n) for n in _xp(r_el, "./w:footnoteReference/@w:id")]
        text = run.text
        if text or notes:
            runs.append({
                "text": text,
                "bold": run.bold if run.bold is not None else style_bold,
                "italic": run.italic if run.italic is not None else style_italic,
                "underline": bool(run.underline),
                "notes": notes,
            })
    textboxes = []
    for box in _xp(p_el, f".//w:txbxContent[count(ancestor::w:txbxContent)={depth} and not(ancestor::mc:Fallback)]"):
        inner = [_para_block(el, part) for el in _xp(box, "./w:p")]
        textboxes.append([b for b in inner if b["runs"]])
    return {
        "type": "para", "runs": runs, "level": level, "list": list_kind,
        "align": int(align) if align is not None else 0,
        "size": max(sizes) if sizes else (style_size.pt if style_size is not None else None),
        "break_before": bool(para.paragraph_format.page_break_before),
        "break_after": break_after, "images": images,
        "textboxes": [t for t in textboxes if t],
    }


def _block_text(block: dict) -> str:
    return "".join(run["text"] for run in block["runs"])


def _text_block(text: str) -> dict:
    return {"type": "para", "runs": [{"text": text, "bold": False, "italic": False, "underline": False, "notes": []}],
            "level": None, "list": None, "align": 0, "size": None, "break_before": False,
            "break_after": False, "images": [], "textboxes": []}


def _table_block(tbl_el, part) -> dict:
    rows = []
    for tr in _xp(tbl_el, "./w:tr | ./w:sdt/w:sdtContent/w:tr"):
        cells = []
        for tc in _xp(tr, "./w:tc | ./w:sdt/w:sdtContent/w:tc"):
            span = _xp(tc, "./w:tcPr/w:gridSpan/@w:val")
            blocks = []
            for kind, el in _iter_block_elements(tc):
                if kind == "p":
                    blocks.append(_para_block(el, part))
                else:  # nested table: one text line per row
                    for row in _table_block(el, part)["rows"]:
                        line = " | ".join(" ".join(_block_text(b) for b in cell["blocks"]) for cell in row)
                        blocks.append(_text_block(line))
            cells.append({"blocks": blocks, "span": int(span[0]) if span else 1})
        if cells:
            rows.append(cells)
    return {"type": "table", "rows": rows}


def _iter_block_elements(container):
    """Paragraphs and tables in document order, including those inside content controls."""
    for child in container:
        tag = child.tag.split("}")[-1]
        if tag == "p":
            yield "p", child
        elif tag == "tbl":
            yield "tbl", child
        elif tag in ("sdt", "sdtContent", "customXml", "smartTag"):
            yield from _iter_block_elements(child)


def _story_blocks(container, part) -> list[dict]:
    return [_para_block(el, part) if kind == "p" else _table_block(el, part)
            for kind, el in _iter_block_elements(container)]


def read_docx_layout(src: Path) -> dict:
    """A .docx as plain data for the built-in converters."""
    from docx import Document
    from lxml import etree
    doc = Document(str(src))
    section = doc.sections[0]

    def points(value, default: float) -> float:
        return float(value.pt) if value is not None else default

    def edge(part_proxy) -> list[dict]:
        if part_proxy.is_linked_to_previous:  # no header/footer defined
            return []
        flat: list[dict] = []
        for block in _story_blocks(part_proxy._element, part_proxy.part):
            if block["type"] == "para":
                flat.append(block)
            else:
                for row in block["rows"]:
                    flat.append(_text_block(" | ".join(
                        " ".join(_block_text(b) for b in cell["blocks"]) for cell in row)))
        return [b for b in flat if _block_text(b).strip()]

    footnotes = []
    for rel in doc.part.rels.values():
        if rel.reltype == RT_FOOTNOTES and not rel.is_external:
            root = etree.fromstring(rel.target_part.blob)
            for note in root.findall(f"{{{W_NS}}}footnote"):
                if note.get(f"{{{W_NS}}}type") in ("separator", "continuationSeparator", "continuationNotice"):
                    continue
                text = "".join(t.text or "" for t in note.iter(f"{{{W_NS}}}t")).strip()
                if text:
                    footnotes.append((note.get(f"{{{W_NS}}}id"), text))
    return {
        "blocks": _story_blocks(doc.element.body, doc.part),
        "header": edge(section.header), "footer": edge(section.footer), "footnotes": footnotes,
        "page": (points(section.page_width, 612.0), points(section.page_height, 792.0)),
        "margins": (points(section.left_margin, 72.0), points(section.right_margin, 72.0),
                    points(section.top_margin, 72.0), points(section.bottom_margin, 72.0)),
    }


def _layout_text(layout: dict) -> str:
    parts: list[str] = []

    def walk(blocks: list[dict]) -> None:
        for block in blocks:
            if block["type"] == "para":
                parts.append(_block_text(block))
                for box in block["textboxes"]:
                    walk(box)
            else:
                for row in block["rows"]:
                    for cell in row:
                        walk(cell["blocks"])
    walk(layout["blocks"]); walk(layout["header"]); walk(layout["footer"])
    parts.extend(text for _, text in layout["footnotes"])
    return "\n".join(parts)


def _unicode_font_family() -> str | None:
    """Register DejaVu Sans if present on the machine; returns the family name or None."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    if "DejaVuSans" in pdfmetrics.getRegisteredFontNames():
        return "DejaVuSans"
    dirs = [Path(d) for d in UNICODE_FONT_DIRS]
    try:
        import matplotlib
        dirs.append(Path(matplotlib.get_data_path()) / "fonts" / "ttf")
    except Exception:
        pass
    for folder in dirs:
        regular = folder / "DejaVuSans.ttf"
        if not regular.is_file():
            continue
        faces = {}
        for key, filename in (("normal", "DejaVuSans.ttf"), ("bold", "DejaVuSans-Bold.ttf"),
                              ("italic", "DejaVuSans-Oblique.ttf"), ("boldItalic", "DejaVuSans-BoldOblique.ttf")):
            path = folder / filename
            face = "DejaVuSans" if key == "normal" else f"DejaVuSans-{key}"
            pdfmetrics.registerFont(TTFont(face, str(path if path.is_file() else regular)))
            faces[key] = face
        pdfmetrics.registerFontFamily("DejaVuSans", **faces)
        return "DejaVuSans"
    return None


def render_layout_to_pdf(layout: dict, out: Path, profile: str = "standard") -> dict:
    """Write a layout (paragraphs, tables, pictures, header, footer, notes) as a PDF with
    reportlab. Every text-based source format is first read into this layout."""
    from xml.sax.saxutils import escape
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import (HRFlowable, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
                                    Table, TableStyle)
    from reportlab.platypus import Image as FlowImage
    from reportlab.platypus.doctemplate import LayoutError

    prof = LAYOUT_PROFILES[profile]
    family = prof["font"]
    replaced = 0
    try:
        _layout_text(layout).encode("cp1252")
        unicode_font = False
    except UnicodeEncodeError:
        found = _unicode_font_family()
        unicode_font = found is not None
        family = found or family

    def clean(text: str) -> str:
        nonlocal replaced
        if unicode_font:
            return text
        safe = text.encode("cp1252", "replace").decode("cp1252")
        replaced += sum(1 for a, b in zip(text, safe) if a != b)
        return safe

    page_w, page_h = layout["page"]
    left, right, top_m, bottom = (min(max(m * prof["margin_scale"], 36.0), 126.0) for m in layout["margins"])
    # The page frame pads its content by 6 pt on each side.
    avail_w, avail_h = page_w - left - right - 12, page_h - top_m - bottom - 12
    base = prof["size"]

    def style_for(block: dict, scale: float = 1.0, indent: float = 0.0) -> ParagraphStyle:
        if block["level"] is not None:
            size = HEADING_SIZES.get(block["level"], 11.5)
        else:
            size = min(max(block["size"] or base, 6.0), 36.0) if block["size"] else base
            size = size * (base / 10.5) if block["size"] else size
        size *= scale
        mono = block.get("mono") and not unicode_font
        if mono:
            size = 9.0 * scale
        return ParagraphStyle(
            "p", fontName="Courier" if mono else family, fontSize=size, leading=size * prof["leading"],
            alignment={1: 1, 2: 2, 3: 4}.get(block["align"], 0),
            spaceBefore=size * 0.6 if block["level"] is not None else 0, spaceAfter=size * 0.45,
            leftIndent=indent, bulletIndent=max(indent - 14, 0), splitLongWords=1,
            # Symbol font for the bullet: text readers then return a real bullet character.
            bulletFontName="Symbol" if block["list"] == "bullet" else ("Courier" if mono else family), bulletFontSize=size,
        )

    def esc(text: str) -> str:
        """XML-escape; a bullet character is drawn with the Symbol font, because the bullet of
        the standard text fonts does not read back as a character in PDF text readers."""
        text = escape(text)
        return text if unicode_font else text.replace("\u2022", '<font name="Symbol">\u2022</font>')

    def markup(block: dict) -> str:
        parts = []
        heading = block["level"] is not None
        for run in block["runs"]:
            text = esc(clean(run["text"])).replace("\t", "&nbsp;&nbsp;&nbsp;&nbsp;").replace("\n", "<br/>")
            if block.get("mono"):  # keep runs of spaces: column alignment in plain-text files
                text = re.sub(r"(?<= ) |^ | (?= )", "&nbsp;", text)
            if run["bold"] or heading:
                text = f"<b>{text}</b>"
            if run["italic"]:
                text = f"<i>{text}</i>"
            if run["underline"]:
                text = f"<u>{text}</u>"
            text += "".join(f"<super>[{n}]</super>" for n in run["notes"])
            parts.append(text)
        return "".join(parts)

    counter = {"n": 0}

    def para_flowables(block: dict, scale: float = 1.0, in_cell: bool = False) -> list:
        flow: list = []
        if block["break_before"] and not in_cell:
            flow.append(PageBreak())
        text = markup(block)
        if block["list"] == "number":
            counter["n"] += 1
        else:
            counter["n"] = 0
        if text.strip():
            if block["list"]:
                bullet = f"{counter['n']}." if block["list"] == "number" else "•"
                flow.append(Paragraph(text, style_for(block, scale, indent=18), bulletText=bullet))
            else:
                flow.append(Paragraph(text, style_for(block, scale)))
        elif not block["images"] and not in_cell:
            flow.append(Spacer(1, base * 0.6))
        for png, w, h in block["images"]:
            limit_w, limit_h = (avail_w, avail_h * 0.92) if not in_cell else (avail_w * 0.3, avail_h * 0.3)
            ratio = min(limit_w / w, limit_h / h, 1.0)
            flow.append(FlowImage(io.BytesIO(png), width=w * ratio, height=h * ratio))
        for box in block["textboxes"]:
            inner = [f for b in box for f in para_flowables(b, scale, in_cell=True)]
            if inner:
                frame = Table([[inner]], colWidths=[min(avail_w, 460.0)])
                frame.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.75, colors.grey),
                                           ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
                flow.append(frame)
                flow.append(Spacer(1, base * 0.4))
        if block["break_after"] and not in_cell:
            flow.append(PageBreak())
        return flow

    def table_flowables(block: dict, flatten: bool) -> list:
        rows = block["rows"]
        if not rows:
            return []
        if flatten:
            return [Paragraph(esc(clean(" | ".join(
                " ".join(_block_text(b) for b in cell["blocks"]) for cell in row))), style_for(_text_block("")))
                for row in rows]
        n_cols = max(sum(cell["span"] for cell in row) for row in rows)
        data, spans = [], []
        for r_index, row in enumerate(rows):
            line, col = [], 0
            for cell in row:
                content = [f for b in cell["blocks"] for f in para_flowables(b, 0.93, in_cell=True)]
                line.append(content or "")
                if cell["span"] > 1:
                    spans.append(("SPAN", (col, r_index), (min(col + cell["span"], n_cols) - 1, r_index)))
                    line.extend([""] * (cell["span"] - 1))
                col += cell["span"]
            line = (line + [""] * n_cols)[:n_cols]
            data.append(line)
        table = Table(data, colWidths=[avail_w / n_cols] * n_cols)
        table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                   ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 1)] + spans))
        return [table, Spacer(1, base * 0.5)]

    def build_story(flatten: bool) -> list:
        counter["n"] = 0
        story: list = []
        for block in layout["blocks"]:
            story.extend(para_flowables(block) if block["type"] == "para" else table_flowables(block, flatten))
        if layout["footnotes"]:
            story.append(Spacer(1, base))
            story.append(HRFlowable(width="30%", thickness=0.5, color=colors.grey, hAlign="LEFT"))
            for note_id, text in layout["footnotes"]:
                story.append(Paragraph(f"<super>[{note_id}]</super> {esc(clean(text))}",
                                       style_for(_text_block(""), 0.88)))
        return story or [Spacer(1, 1)]

    edge_style = ParagraphStyle("edge", fontName=family, fontSize=8.5, leading=10.5)
    edge_markup = {"header": [markup(b) for b in layout["header"]], "footer": [markup(b) for b in layout["footer"]]}
    clipped = {"flag": False}

    def draw_edges(canvas, _doc) -> None:
        y = page_h - max(top_m * 0.3, 14.0)
        for text in edge_markup["header"]:
            para = Paragraph(text, edge_style)
            _, height = para.wrap(avail_w, top_m)
            y -= height
            if y < page_h - top_m + 2:
                clipped["flag"] = True
                break
            para.drawOn(canvas, left + 6, y)
        paras = [Paragraph(text, edge_style) for text in edge_markup["footer"]]
        heights = [p.wrap(avail_w, bottom)[1] for p in paras]
        y = min(max(bottom * 0.3, 14.0) + sum(heights), bottom - 2)
        for para, height in zip(paras, heights):
            y -= height
            if y < 6:
                clipped["flag"] = True
                break
            para.drawOn(canvas, left + 6, y)

    def build(flatten: bool) -> int:
        doc = SimpleDocTemplate(str(out), pagesize=(page_w, page_h), leftMargin=left, rightMargin=right,
                                topMargin=top_m, bottomMargin=bottom, invariant=1)
        doc.build(build_story(flatten), onFirstPage=draw_edges, onLaterPages=draw_edges)
        return doc.page

    info: dict = {"layout_profile": profile, "font": family}
    try:
        info["pages"] = build(flatten=False)
    except LayoutError:
        replaced = 0
        info["pages"] = build(flatten=True)
        info["tables_flattened"] = True
    if replaced:
        info["chars_replaced"] = replaced
    if clipped["flag"]:
        info["header_footer_clipped"] = True
    return info


def docx_all_text(src: Path) -> str:
    """Every text run stored in the package (body, headers, footers, footnotes), read
    straight from the XML. Independent of the built-in renderer, so it can check it."""
    import zipfile
    from lxml import etree
    lines = []
    with zipfile.ZipFile(src) as package:
        for name in package.namelist():
            if re.fullmatch(r"word/(document|header\d*|footer\d*|footnotes)\.xml", name):
                root = etree.fromstring(package.read(name))
                for p in root.iter(f"{{{W_NS}}}p"):
                    lines.append("".join(t.text or "" for t in p.iter(f"{{{W_NS}}}t")))
    return "\n".join(lines)

# --------------------------------------------------------------------------- #
# Page pictures, text layers, and readers for the text-based formats
# --------------------------------------------------------------------------- #

def pdf_words(pdf_path: Path) -> list[list[dict]]:
    """Word boxes per page in points, origin at the top-left corner."""
    import pdfplumber
    pages = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages:
            pages.append([
                {"text": w["text"], "x0": w["x0"], "x1": w["x1"], "top": w["top"], "bottom": w["bottom"]}
                for w in page.extract_words()
            ])
    return pages


def _group_lines(words: list[dict]) -> list[list[dict]]:
    """Cluster word boxes into text lines, left to right."""
    lines: list[list[dict]] = []
    for w in sorted(words, key=lambda w: (w["top"], w["x0"])):
        height = max(w["bottom"] - w["top"], 1.0)
        if lines and abs(lines[-1][0]["top"] - w["top"]) <= 0.5 * height:
            lines[-1].append(w)
        else:
            lines.append([w])
    return [sorted(line, key=lambda w: w["x0"]) for line in lines]


def _draw_invisible_words(c, words: list[dict], page_height: float) -> None:
    """Write words in text render mode 3 (invisible), scaled to their original boxes,
    one text object per line with real space characters between words. This is the
    structure of a searchable scanned PDF."""
    from reportlab.pdfbase.pdfmetrics import stringWidth
    for line in _group_lines(words):
        bottom = max(w["bottom"] for w in line)
        height = max(max(w["bottom"] - w["top"] for w in line), 1.0)
        size = max(height * 0.8, 3.0)
        baseline = page_height - bottom + height * 0.2
        t = c.beginText()
        t.setTextRenderMode(3)
        t.setFont("Helvetica", size)
        for index, w in enumerate(line):
            font, text = drawable_text(w["text"])
            if not text.strip():
                continue
            t.setFont(font, size)
            width = stringWidth(text, font, size)
            t.setHorizScale(100.0 * max(w["x1"] - w["x0"], 1.0) / width if width > 0 else 100.0)
            t.setTextOrigin(w["x0"], baseline)
            t.textOut(text + (" " if index < len(line) - 1 else ""))
        c.drawText(t)


def build_raster_pdf(pages: list[Image.Image], sizes: list[tuple[float, float]], out: Path,
                     words: list[list[dict]] | None = None) -> None:
    """Image-only PDF (lossless page images). With `words`, adds an invisible text layer."""
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas
    c = canvas.Canvas(str(out), invariant=1)  # invariant: identical bytes on every rerun
    for index, (img, (w, h)) in enumerate(zip(pages, sizes)):
        c.setPageSize((w, h))
        c.drawImage(ImageReader(img), 0, 0, width=w, height=h)
        if words is not None and index < len(words):
            _draw_invisible_words(c, words[index], h)
        c.showPage()
    c.save()


def find_soffice() -> str | None:
    return shutil.which("soffice") or shutil.which("libreoffice")


def plain_layout(blocks: list[dict], landscape: bool = False) -> dict:
    """Layout for sources without page settings of their own: US Letter, 0.75 inch margins."""
    return {"blocks": blocks, "header": [], "footer": [], "footnotes": [],
            "page": (792.0, 612.0) if landscape else (612.0, 792.0), "margins": (54.0, 54.0, 54.0, 54.0)}


def heading_block(text: str, level: int = 1) -> dict:
    block = _text_block(text)
    block["level"] = level
    return block

OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"

HEIF_BRANDS = {b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"hevm", b"hevs", b"mif1", b"msf1"}


def decode_text(data: bytes) -> str | None:
    """Text from bytes, or None for binary data."""
    if data[:3] == b"\xef\xbb\xbf":
        return data[3:].decode("utf-8", "replace")
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16", "replace")
    if b"\x00" in data[:4096]:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("cp1252", "replace")
        control = sum(1 for ch in text[:4096] if ord(ch) < 32 and ch not in "\r\n\t\f")
        return None if control > 8 else text


def _looks_like_email(text: str) -> bool:
    head = text[:4000].split("\n\n")[0].split("\r\n\r\n")[0]
    names = {line.split(":", 1)[0].strip().lower() for line in head.splitlines() if ":" in line and line[:1] not in " \t"}
    return len(names & {"from", "to", "subject", "date", "mime-version", "received", "message-id"}) >= 3


def _detect_ole(path: Path, ext: str) -> str:
    try:
        import olefile
    except ImportError:   # without olefile the extension decides
        if ext in (".docx", ".docm", ".xlsx", ".xlsm", ".pptx"):
            return "encrypted_office"   # a modern Office file in this container is a protected one
        return {".doc": "doc", ".dot": "doc", ".xls": "xls", ".msg": "msg", ".ppt": "ppt"}.get(ext, "ole_unknown")
    try:
        with olefile.OleFileIO(str(path)) as ole:
            names = {"/".join(entry) for entry in ole.listdir()}
    except Exception:
        return "unknown"
    if "EncryptedPackage" in names:
        return "encrypted_office"
    if "WordDocument" in names:
        return "doc"
    if "Workbook" in names or "Book" in names:
        return "xls"
    if "__properties_version1.0" in names:
        return "msg"
    if "PowerPoint Document" in names:
        return "ppt"
    return "ole_unknown"


def _detect_zip(path: Path) -> str:
    try:
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
            if "word/document.xml" in names:
                return "docx"
            if "xl/workbook.xml" in names:
                return "xlsx"
            if "ppt/presentation.xml" in names:
                return "pptx"
            if "mimetype" in names and "content.xml" in names:
                kind = archive.read("mimetype").decode("ascii", "replace")
                for marker, fmt in (("opendocument.text", "odt"), ("opendocument.spreadsheet", "ods"),
                                    ("opendocument.presentation", "odp")):
                    if marker in kind:
                        return fmt
            return "zip"
    except zipfile.BadZipFile:
        return "unknown"


def text_blocks(text: str, mono: bool = False) -> list[dict]:
    """One block per line; a form feed starts a new page."""
    blocks = []
    for page_index, page in enumerate(text.replace("\r\n", "\n").replace("\r", "\n").split("\f")):
        lines = page.split("\n")
        for line_index, line in enumerate(lines):
            block = _text_block("".join(ch for ch in line if ch == "\t" or ord(ch) >= 32))
            block["mono"] = mono
            if page_index > 0 and line_index == 0:
                block["break_before"] = True
            blocks.append(block)
    return blocks


def rtf_to_text(data: bytes) -> str:
    """Plain text from RTF: control words interpreted, formatting and pictures dropped."""
    skip_destinations = frozenset((
        "fonttbl", "colortbl", "stylesheet", "info", "pict", "object", "objdata", "themedata",
        "colorschememapping", "datastore", "latentstyles", "generator", "xmlnstbl", "listtable",
        "listoverridetable", "rsidtbl", "mmathpr", "pgdsctbl", "filetbl", "revtbl", "fldinst", "formfield",
        "bkmkstart", "bkmkend", "nonshppict", "blipuid", "panose", "falt", "datafield", "template", "operator",
        "author", "title", "subject", "keywords", "comment", "doccomm", "company", "category", "manager",
        "hlinkbase", "userprops", "ftnsep", "ftnsepc", "ftncn", "aftnsep", "aftnsepc", "aftncn", "tc", "tcn",
        "xe", "rxe", "txe", "sp", "sn", "sv", "wgrffmtfilter", "pnseclvl",
    ))
    keep_destinations = frozenset((   # text-bearing groups, kept even behind the optional marker \*
        "shpinst", "shptxt", "footnote", "header", "headerl", "headerr", "headerf", "footer", "footerl",
        "footerr", "footerf",
    ))
    specials = {
        "par": "\n", "sect": "\n", "page": "\f", "line": "\n", "tab": "\t", "emdash": "\u2014", "endash": "\u2013",
        "emspace": " ", "enspace": " ", "qmspace": " ", "bullet": "\u2022", "lquote": "\u2018", "rquote": "\u2019",
        "ldblquote": "\u201c", "rdblquote": "\u201d", "cell": " | ", "nestcell": " | ", "row": "\n", "nestrow": "\n",
    }
    pattern = re.compile(r"\\([a-zA-Z]{1,32})(-?\d{1,10})?[ ]?|\\'([0-9a-fA-F]{2})|\\([^a-zA-Z])|([{}])|[\r\n]+|(.)", re.S)
    stack: list[tuple[int, bool]] = []
    ignorable, uc_skip, to_skip, codepage = False, 1, 0, "cp1252"
    out: list[str] = []
    for match in pattern.finditer(data.decode("latin-1")):
        word, arg, hex_byte, symbol, brace, char = match.groups()
        if brace:
            to_skip = 0
            if brace == "{":
                stack.append((uc_skip, ignorable))
            elif stack:
                uc_skip, ignorable = stack.pop()
        elif symbol:
            to_skip = 0
            if symbol == "*":
                ignorable = True
            elif not ignorable:
                if symbol == "~":
                    out.append("\u00a0")
                elif symbol in "{}\\":
                    out.append(symbol)
                elif symbol in "\r\n":
                    out.append("\n")
                elif symbol == "_":
                    out.append("-")
        elif word:
            to_skip = 0
            key = word.lower()
            if key in keep_destinations:
                ignorable = False
                if key in ("footnote", "shptxt") or key.startswith(("header", "footer")):
                    out.append("\n")
            elif key in skip_destinations:
                ignorable = True
            elif ignorable:
                continue
            elif key in specials:
                out.append(specials[key])
            elif key == "uc" and arg:
                uc_skip = int(arg)
            elif key == "u" and arg:
                code = int(arg)
                out.append(chr(code + 0x10000 if code < 0 else code))
                to_skip = uc_skip
            elif key == "ansicpg" and arg:
                codepage = f"cp{arg}"
        elif hex_byte:
            if to_skip > 0:
                to_skip -= 1
            elif not ignorable:
                try:
                    out.append(bytes([int(hex_byte, 16)]).decode(codepage, "replace"))
                except LookupError:
                    out.append(bytes([int(hex_byte, 16)]).decode("cp1252", "replace"))
        elif char is not None:
            if to_skip > 0:
                to_skip -= 1
            elif not ignorable:
                out.append(char)
    text = "".join(out).encode("utf-16", "surrogatepass").decode("utf-16", "replace")  # join surrogate pairs
    # Symbol-font characters arrive in the private-use range: bullets become a bullet, the rest is dropped.
    return "".join("\u2022" if ch in "\uf0b7\uf0a7\uf0d8\uf076" else ("" if "\ue000" <= ch <= "\uf8ff" else ch)
                   for ch in text)


def doc_to_text(src: Path) -> dict:
    """Text of a Word 97-2003 .doc file, read from its piece table.
    Returns the text ranges main, footnotes, headers, comments, endnotes, textboxes; formatting,
    pictures, and table grids are not read."""
    import struct
    import olefile
    with olefile.OleFileIO(str(src)) as ole:
        word = ole.openstream("WordDocument").read()
        ident, n_fib = struct.unpack_from("<HH", word, 0)
        flags = struct.unpack_from("<H", word, 0x0A)[0]
        if ident != 0xA5EC or n_fib < 0x00C1:
            raise ValueError("Word 6/95 or unknown .doc version")
        if flags & 0x0100:
            raise PermissionError("encrypted .doc")
        table_name = "1Table" if flags & 0x0200 else "0Table"
        table = ole.openstream(table_name).read()
    lengths = struct.unpack_from("<8i", word, 0x4C)   # text, footnotes, headers, macros, comments, endnotes, text boxes, header text boxes
    fc_clx, lcb_clx = struct.unpack_from("<II", word, 0x01A2)
    clx = table[fc_clx:fc_clx + lcb_clx]
    pos = 0
    while pos < len(clx) and clx[pos] == 0x01:           # property modifiers before the piece table
        pos += 3 + struct.unpack_from("<H", clx, pos + 1)[0]
    if pos >= len(clx) or clx[pos] != 0x02:
        raise ValueError("piece table not found")
    lcb = struct.unpack_from("<I", clx, pos + 1)[0]
    plc = clx[pos + 5:pos + 5 + lcb]
    count = (lcb - 4) // 12
    cps = struct.unpack_from(f"<{count + 1}I", plc, 0)
    chunks = []
    for i in range(count):
        fc = struct.unpack_from("<I", plc, 4 * (count + 1) + 8 * i + 2)[0]
        length = cps[i + 1] - cps[i]
        if fc & 0x40000000:                               # 8-bit text, stored at fc / 2
            start = (fc & 0x3FFFFFFF) // 2
            chunks.append(word[start:start + length].decode("cp1252", "replace"))
        else:                                             # 16-bit text
            chunks.append(word[fc:fc + 2 * length].decode("utf-16-le", "replace"))
    text = "".join(chunks)

    def tidy(part: str) -> str:
        part = re.sub(r"\x13[^\x14\x15]*\x14", "", part)   # field code: keep the result only
        part = re.sub(r"\x13[^\x14\x15]*\x15", "", part)   # field with no result
        part = part.replace("\x15", "")
        part = part.replace("\x07\x07", "\n").replace("\x07", " | ")   # table cell and row marks
        part = part.replace("\r", "\n").replace("\x0b", "\n").replace("\x0c", "\f")
        part = part.replace("\x1e", "-").replace("\x1f", "").replace("\xa0", " ")
        return "".join(ch for ch in part if ch in "\n\t\f" or ord(ch) >= 32)

    parts, start = {}, 0
    for key, length in zip(("main", "footnotes", "headers", "macros", "comments", "endnotes", "textboxes",
                            "header_textboxes"), lengths):
        parts[key] = tidy(text[start:start + max(length, 0)])
        start += max(length, 0)
    parts["textboxes"] = (parts["textboxes"] + "\n" + parts.pop("header_textboxes")).strip("\n")
    parts.pop("macros")
    seen: list[str] = []   # the header range holds one copy per page type (first, odd, even)
    for line in parts["headers"].split("\n"):
        if line.strip() and line.strip() not in seen:
            seen.append(line.strip())
    parts["headers"] = "\n".join(seen)
    return parts


def html_to_blocks(html: str) -> list[dict]:
    """Readable text of an HTML document as paragraph and heading blocks."""
    from html.parser import HTMLParser
    block_tags = {"p", "div", "br", "li", "tr", "table", "section", "article", "ul", "ol", "blockquote", "pre",
                  "hr", "header", "footer", "h1", "h2", "h3", "h4", "h5", "h6", "dt", "dd", "caption"}

    class Reader(HTMLParser):
        def __init__(self) -> None:
            super().__init__(convert_charrefs=True)
            self.blocks: list[dict] = []
            self.buffer: list[str] = []
            self.skip = 0
            self.level = None
            self.bullet = False

        def flush(self) -> None:
            text = " ".join("".join(self.buffer).split())
            self.buffer = []
            if text.strip(" |"):
                block = _text_block(text.strip())
                block["level"], block["list"] = self.level, ("bullet" if self.bullet else None)
                self.blocks.append(block)

        def handle_starttag(self, tag, attrs) -> None:
            if tag in ("script", "style", "head", "noscript", "template"):
                self.skip += 1
            if tag in block_tags:
                self.flush()
            if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
                self.level = min(int(tag[1]), 3)
            if tag == "li":
                self.bullet = True
            if tag in ("td", "th") and "".join(self.buffer).strip():
                self.buffer.append(" | ")

        def handle_endtag(self, tag) -> None:
            if tag in ("script", "style", "head", "noscript", "template"):
                self.skip = max(self.skip - 1, 0)
            if tag in block_tags:
                self.flush()
            if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
                self.level = None
            if tag == "li":
                self.bullet = False

        def handle_data(self, data) -> None:
            if not self.skip:
                self.buffer.append(data)

    reader = Reader()
    reader.feed(html)
    reader.flush()
    return reader.blocks


# --------------------------------------------------------------------------- #
# Fillable PDF forms
# --------------------------------------------------------------------------- #
FORM_FONTS = {   # (family, bold, italic) -> standard font; form fields accept these fonts only
    ("sans", False, False): "Helvetica", ("sans", True, False): "Helvetica-Bold",
    ("sans", False, True): "Helvetica-Oblique", ("sans", True, True): "Helvetica-BoldOblique",
    ("serif", False, False): "Times-Roman", ("serif", True, False): "Times-Bold",
    ("serif", False, True): "Times-Italic", ("serif", True, True): "Times-BoldItalic",
    ("mono", False, False): "Courier", ("mono", True, False): "Courier-Bold",
    ("mono", False, True): "Courier-Oblique", ("mono", True, True): "Courier-BoldOblique",
}
FORM_VALUE_MAX_CHARS = 80      # longer text after a label is prose, not a field value
FORM_LABEL_MAX_WORDS = 8


def _standard_font(fontname: str) -> tuple[str, bool]:
    """Standard PDF font closest to a font name, and whether it is that same font."""
    name = (fontname or "").split("+")[-1]
    low = name.lower()
    if any(key in low for key in ("courier", "mono", "consol")):
        family = "mono"
    elif any(key in low for key in ("times", "serif", "georgia", "garamond", "roman")) and "sans" not in low:
        family = "serif"
    else:
        family = "sans"
    bold = any(key in low for key in ("bold", "black", "heavy", "demi"))
    italic = "italic" in low or "oblique" in low
    font = FORM_FONTS[(family, bold, italic)]
    return font, name == font


def drawable_text(text: str, font: str = "Helvetica") -> tuple[str, str]:
    """Font and text for drawing a word: the standard font, or DejaVu Sans (if installed) for
    characters outside it; without that font the characters are replaced."""
    try:
        text.encode("cp1252")
        return font, text
    except UnicodeEncodeError:
        family = _unicode_font_family()
        return (family, text) if family else (font, text.encode("cp1252", "replace").decode("cp1252"))


def sideways_text_pages(pdf_path: Path) -> int:
    """Number of pages on which most of the text runs sideways as displayed."""
    import pdfplumber
    count = 0
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages:
            chars = page.chars
            if chars and sum(1 for ch in chars if ch.get("upright", True)) < 0.5 * len(chars):
                count += 1
    return count


def _fill_colour(value):
    """Text colour as stored in the PDF (gray, RGB, or CMYK) for redrawing; black if unreadable."""
    from reportlab.lib import colors
    try:
        parts = [min(max(float(v), 0.0), 1.0) for v in ((value,) if isinstance(value, (int, float)) else value)]
        if len(parts) == 1:
            return colors.Color(parts[0], parts[0], parts[0])
        if len(parts) == 3:
            return colors.Color(*parts)
        if len(parts) == 4:
            return colors.CMYKColor(*parts)
    except (TypeError, ValueError):
        pass
    return colors.black


def pdf_words_styled(pdf_path: Path) -> list[list[dict]]:
    """Word boxes per page (points, origin top-left) with font name, font size, text colour, and
    "descent": the distance from the bottom of the box up to the baseline, as a share of the font
    size (negative; None if unknown). The baseline is  page height - bottom - descent * size."""
    import pdfplumber
    pages = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages:
            seen: dict[str, dict[float, int]] = {}
            for ch in page.chars:        # glyph origin (matrix) against the box bottom, per font
                matrix, size = ch.get("matrix"), ch.get("size")
                if matrix and size and ch.get("upright", True):
                    ratio = round((ch["y0"] - matrix[5]) / size, 3)
                    if -0.5 <= ratio <= 0.0:
                        counts = seen.setdefault(ch.get("fontname") or "", {})
                        counts[ratio] = counts.get(ratio, 0) + 1
            descent = {font: max(counts, key=counts.get) for font, counts in seen.items()}
            words = []
            for w in page.extract_words(extra_attrs=["fontname", "size", "non_stroking_color"]):
                text = clean_pdf_text(w["text"])
                if text.strip():
                    font = w.get("fontname") or ""
                    words.append({"text": text, "x0": w["x0"], "x1": w["x1"], "top": w["top"], "bottom": w["bottom"],
                                  "font": font, "color": w.get("non_stroking_color"), "descent": descent.get(font),
                                  "size": float(w.get("size") or (w["bottom"] - w["top"]) or 10.0)})
            pages.append(words)
    return pages


def word_baseline(w: dict, page_height: float, fallback: float = -0.207) -> float:
    """Baseline of a word in PDF coordinates (origin bottom-left)."""
    size = w.get("size") or (w["bottom"] - w["top"])
    descent = w.get("descent")
    return page_height - w["bottom"] - (fallback if descent is None else descent) * size


def _line_segments(line: list[dict]) -> list[list[dict]]:
    """Split a text line at gaps wider than one font size (table columns, tab stops)."""
    segments = [[line[0]]]
    for prev, word in zip(line, line[1:]):
        if word["x0"] - prev["x1"] > max(prev["size"], word["size"]):
            segments.append([word])
        else:
            segments[-1].append(word)
    return segments


def _usable_value(words: list[dict], body_size: float) -> list[dict] | None:
    """The words of a value that fits one single-line text field, or None."""
    words = list(words)
    while len(words) > 1 and words[-1]["size"] < 0.8 * words[0]["size"]:      # trailing footnote mark
        words.pop()
    text = " ".join(w["text"] for w in words)
    if not 0 < len(text) <= FORM_VALUE_MAX_CHARS or not any(ch.isalnum() for ch in text):
        return None
    if words[0]["size"] > 1.25 * body_size or any(abs(w["size"] - words[0]["size"]) > 0.5 for w in words):
        return None                                                         # heading, or mixed sizes
    try:
        text.encode("cp1252")                                               # form fonts cover this set only
    except UnicodeEncodeError:
        return None
    return words


def find_form_values(words: list[dict]) -> list[dict]:
    """Label and value pairs on one page, in reading order, found by three rules:
        colon rule   'Label: value' on one line; the value is the rest of that line segment
        table rule   label and value in two columns, aligned on two or more lines
        pipe rule    'Label | value' rows of a table written as text, on two or more lines
    Each pair is {"label": [words], "value": [words], "rule": "colon" | "table" | "pipe"}."""
    if not words:
        return []
    sizes = sorted(w["size"] for w in words)
    body_size = sizes[len(sizes) // 2]
    pairs, candidates, piped = [], [], []
    for line in _group_lines(words):
        segments = _line_segments(line)
        index, found = 0, False
        while index < len(segments):
            seg = segments[index]
            colon = next((k for k, w in enumerate(seg) if w["text"].endswith(":") and len(w["text"]) > 1), None)
            label = value = None
            if colon is not None and colon < FORM_LABEL_MAX_WORDS:
                if colon < len(seg) - 1:
                    label, value = seg[:colon + 1], _usable_value(seg[colon + 1:], body_size)
                elif index + 1 < len(segments):                             # label, then a tab stop or a table cell
                    label, value = seg, _usable_value(segments[index + 1], body_size)
                    index += 1 if value else 0
            if label and value:
                pairs.append({"label": label, "value": value, "rule": "colon"})
                found = True
            index += 1
        if found:
            continue
        bars = [k for k, w in enumerate(line) if w["text"] == "|"]
        if bars:
            label, cell = line[:bars[0]], line[bars[0] + 1:(bars[1] if len(bars) > 1 else len(line))]
            value = _usable_value(cell, body_size) if cell else None
            if value and 0 < len(label) <= 6 and any(ch.isalpha() for w in label for ch in w["text"]):
                piped.append({"label": label, "value": value, "rule": "pipe"})
        elif len(segments) >= 2 and len(segments[0]) <= 6 and any(ch.isalpha() for w in segments[0] for ch in w["text"]):
            value = _usable_value(segments[1], body_size)
            if value:
                candidates.append({"label": segments[0], "value": value, "rule": "table"})
    for cand in candidates:      # a table has two or more rows with the same two column starts
        if any(other is not cand and abs(other["label"][0]["x0"] - cand["label"][0]["x0"]) <= 2.0
               and abs(other["value"][0]["x0"] - cand["value"][0]["x0"]) <= 2.0 for other in candidates):
            pairs.append(cand)
    if len(piped) >= 2:
        pairs.extend(piped)
    return sorted(pairs, key=lambda pair: (round(pair["value"][0]["top"]), pair["value"][0]["x0"]))


def build_fillable_pdf(base: Path, out: Path, work: Path) -> dict | None:
    """Fillable twin of a PDF that has real text. The values found by find_form_values leave the
    page content and become the values of text fields at the same place. All other text is
    redrawn word by word in place; lines and pictures of the page are kept underneath.
    Returns a summary, or None when the page text holds no label and value pair."""
    from pypdf import PdfReader, PdfWriter
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfgen import canvas

    pages = pdf_words_styled(base)
    page_sizes = pdf_page_sizes(base)
    found = [find_form_values(words) for words in pages]
    if not any(found):
        return None
    all_words = [w for words in pages for w in words]
    needs_unicode = any("dejavu" in w["font"].lower() for w in all_words)
    try:
        "".join(w["text"] for w in all_words).encode("cp1252")
    except UnicodeEncodeError:
        needs_unicode = True
    unicode_family = _unicode_font_family() if needs_unicode else None
    info = {"form_fields": 0, "fields": [], "rules": {}, "chars_replaced": 0}
    substituted: set[str] = set()       # fonts of the page text replaced by a standard font
    field_fonts: set[str] = set()       # fonts of values replaced by the standard font of their field

    def word_font(w: dict) -> tuple[str, str]:
        """Drawing font and drawable text for a word."""
        text = w["text"]
        if text == "•":
            return "Symbol", text                       # the bullet of the text fonts does not read back
        font, same = _standard_font(w["font"])
        encodable = True
        try:
            text.encode("cp1252")
        except UnicodeEncodeError:
            encodable = False
        if unicode_family and ("dejavu" in w["font"].lower() or not encodable):
            style = {(False, False): "", (True, False): "-bold", (False, True): "-italic", (True, True): "-boldItalic"}
            face = unicode_family + style[("Bold" in font, "Oblique" in font or "Italic" in font)]
            if "dejavu" not in w["font"].lower():
                substituted.add(w["font"].split("+")[-1])
            return face, text
        if not same and w["font"].split("+")[-1] != "Symbol":
            substituted.add(w["font"].split("+")[-1])
        if not encodable:
            safe = text.encode("cp1252", "replace").decode("cp1252")
            info["chars_replaced"] += sum(1 for a, b in zip(text, safe) if a != b)
            text = safe
        return font, text

    overlay = work / "form_overlay.pdf"
    c = canvas.Canvas(str(overlay), invariant=1)
    names: set[str] = set()
    for words, pairs, (page_w, page_h) in zip(pages, found, page_sizes):
        c.setPageSize((page_w, page_h))
        in_field = {id(w) for pair in pairs for w in pair["value"]}
        for line in _group_lines(words):
            kept = [w for w in line if id(w) not in in_field]
            if not kept:
                continue
            t = c.beginText()
            for index, w in enumerate(kept):
                font, text = word_font(w)
                size = w["size"]
                width = pdfmetrics.stringWidth(text, font, size)
                scale = (w["x1"] - w["x0"]) / width if width > 0 else 1.0
                t.setFont(font, size)
                t.setFillColor(_fill_colour(w["color"]))
                t.setHorizScale(100.0 * min(max(scale, 0.5), 2.0))
                t.setTextOrigin(w["x0"], word_baseline(w, page_h, pdfmetrics.getDescent(font, 1.0)))
                gap = kept[index + 1]["x0"] - w["x1"] if index < len(kept) - 1 else 0.0
                t.textOut(text + (" " if gap > 0.1 * size else ""))
            c.drawText(t)
        for pair in pairs:
            first, last = pair["value"][0], pair["value"][-1]
            value = " ".join(w["text"] for w in pair["value"])
            label = " ".join(w["text"] for w in pair["label"]).rstrip(":").strip()
            font, same = _standard_font(first["font"])
            if not same:
                field_fonts.add(first["font"].split("+")[-1])
            size = first["size"]
            # A field cannot stretch its text. Where the page text is wider or narrower than the
            # field font at that size (another font, stretched text), the size follows the width.
            natural = sum(pdfmetrics.stringWidth(w["text"], font, size) for w in pair["value"])
            fit = sum(w["x1"] - w["x0"] for w in pair["value"]) / natural if natural > 0 else 1.0
            if abs(fit - 1.0) > 0.03:
                size *= min(max(fit, 0.6), 1.8)
            # The field draws its value from the left edge, with the baseline one font size
            # below its top edge; the box is placed so that the value keeps its position.
            baseline = word_baseline(first, page_h, pdfmetrics.getDescent(font, 1.0))
            width = max(last["x1"] - first["x0"], pdfmetrics.stringWidth(value, font, size)) + 2.0
            stem = f"f{info['form_fields'] + 1:03d}_{slug(label)[:40] or 'value'}"
            name, suffix = stem, 1
            while name in names:
                suffix += 1
                name = f"{stem}_{suffix}"
            names.add(name)
            c.acroForm.textfield(
                name=name, tooltip=label or name, value=value, x=first["x0"], y=baseline - 0.25 * size,
                width=width, height=1.25 * size, borderWidth=0, borderColor=None, fillColor=None,   # no box, no fill
                textColor=_fill_colour(first["color"]), fontName=font, fontSize=size, maxlen=max(100, len(value)),
            )
            info["form_fields"] += 1
            info["rules"][pair["rule"]] = info["rules"].get(pair["rule"], 0) + 1
            if len(info["fields"]) < 200:
                info["fields"].append([label, value])
        c.showPage()
    c.save()

    # Lines and pictures of the source pages go underneath; their text is removed first.
    reader = PdfReader(str(base))
    invisible = False
    for page in reader.pages:
        try:
            content = page.get_contents().get_data() if page.get_contents() is not None else b""
        except Exception:
            content = b""
        invisible = invisible or re.search(rb"(?<![\d.])3\s+Tr\b", content) is not None
    writer = PdfWriter(clone_from=str(overlay))
    background = PdfWriter(clone_from=reader)
    for page in background.pages:
        if int(page.rotation or 0) % 360:
            page.transfer_rotation_to_content()        # the overlay is drawn in the page as displayed
    background.remove_text()
    buffer = io.BytesIO()
    background.write(buffer)
    buffer.seek(0)
    under_pages = PdfReader(buffer).pages
    plain_pages = len(under_pages) == len(page_sizes) and all(
        all(abs(float(v)) < 0.01 for v in (page.mediabox.left, page.mediabox.bottom, page.cropbox.left, page.cropbox.bottom))
        and abs(float(page.mediabox.width) - size[0]) < 1.0 and abs(float(page.mediabox.height) - size[1]) < 1.0
        for page, size in zip(under_pages, page_sizes)
    )
    if plain_pages:
        for page, under in zip(writer.pages, under_pages):
            page.merge_page(under, over=False)
    with open(out, "wb") as fh:
        writer.write(fh)
    info["graphics_kept"] = plain_pages
    info["fonts_substituted"] = sorted(substituted)
    info["field_fonts_substituted"] = sorted(field_fonts - substituted)
    info["invisible_text_made_visible"] = invisible
    if not info["chars_replaced"]:
        del info["chars_replaced"]
    return info


def form_field_count(pdf_path: Path) -> int:
    """Number of form fields; group nodes of a field hierarchy are not counted."""
    from pypdf import PdfReader
    try:
        fields = (PdfReader(str(pdf_path)).get_fields() or {}).values()
    except Exception:
        return 0
    return sum(1 for field in fields if field.get("/FT")) or len(fields)


def form_text_values(pdf_path: Path) -> list[str]:
    """Non-empty values of the text and choice fields of a PDF form."""
    from pypdf import PdfReader
    values = []
    try:
        fields = PdfReader(str(pdf_path)).get_fields() or {}
    except Exception:
        return values
    for field in fields.values():
        value = field.get("/V")
        if field.get("/FT") in ("/Tx", "/Ch") and isinstance(value, str) and value.strip():
            values.append(value.strip())
    return values


# --------------------------------------------------------------------------- #
# Formats
# --------------------------------------------------------------------------- #
DOCX_MAIN = "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"
DOCM_MAIN = "application/vnd.ms-word.document.macroEnabled.main+xml"

# Output targets, in manifest order. Each listed extension gets its own file.
TARGETS = ["pdf_native", "pdf_searchable", "pdf_scanned", "pdf_fillable", "docx", "docm", "doc", "rtf",
           "txt", "log", "md", "html", "jpg", "jpeg", "png", "tif", "tiff", "heic", "heif"]
TARGET_SUFFIX = {"pdf_native": ".native.pdf", "pdf_searchable": ".searchable.pdf", "pdf_scanned": ".scanned.pdf",
                 "pdf_fillable": ".fillable.pdf", **{t: f".{t}" for t in TARGETS if not t.startswith("pdf_")}}
# Detected source formats that are in scope, with the targets that are the same format.
SAME_FORMAT = {
    "pdf_native": {"pdf_native"}, "pdf_searchable": {"pdf_searchable"}, "pdf_scanned": {"pdf_scanned"},
    "pdf_fillable": {"pdf_fillable"},
    "docx": {"docx"}, "docm": {"docm"}, "doc": {"doc"}, "rtf": {"rtf"}, "html": {"html"},
    "txt": {"txt", "log", "md"}, "log": {"txt", "log", "md"},   # plain text is valid Markdown as it is
    "md": {"md"},                                              # Markdown to .txt / .log: markup removed
    "jpeg": {"jpg", "jpeg"}, "png": {"png"}, "tiff": {"tif", "tiff"}, "heic": {"heic", "heif"},
}
# Kinds of content with readable text. A fillable PDF is handled by the kind of its pages.
TEXT_SOURCES = {"pdf_native", "pdf_searchable", "docx", "docm", "doc", "rtf", "txt", "log", "md", "html"}
SIDEWAYS_TEXT = "the page text runs sideways as displayed; word positions cannot be used to place text"
NO_FORM_VALUES = ("no label and value pair found in the text (rules: 'Label: value' on one line, label and value in "
                  "two aligned columns, or 'Label | value' rows); a form needs at least one field")
COPY_CONTENT = ("same file", "same pages", "same pages, field values as page text")
NEEDS_OCR = ("the source is a picture with no text in it; reading its text needs an OCR engine, "
             "and none is available in pure Python")
OUT_OF_SCOPE = {
    "eml": "e-mail", "msg": "Outlook message", "zip": "ZIP archive", "xlsx": "Excel workbook", "xls": "Excel workbook",
    "pptx": "PowerPoint file", "ppt": "PowerPoint file", "odt": "OpenDocument text", "ods": "OpenDocument spreadsheet",
    "odp": "OpenDocument presentation", "encrypted_office": "password-protected Office file",
    "ole_unknown": "unrecognized legacy Office file", "unknown": "binary file of unknown type",
}


def detect_format(path: Path, name: str) -> str:
    """Format of a file from its content; the extension only separates .txt / .log / .md."""
    ext = Path(name).suffix.lower()
    if path.stat().st_size == 0:
        return "empty"
    with open(path, "rb") as fh:
        head = fh.read(8192)
    if b"%PDF-" in head[:1024]:
        return "pdf"
    if head[:8] == OLE_MAGIC:
        return _detect_ole(path, ext)
    if head[:4] in (b"PK\x03\x04", b"PK\x05\x06"):
        kind = _detect_zip(path)
        if kind == "docx":
            with zipfile.ZipFile(path) as package:
                if DOCM_MAIN.encode() in package.read("[Content_Types].xml"):
                    return "docm"
        return kind
    if head[:5] == b"{\\rtf":
        return "rtf"
    if head[4:8] == b"ftyp" and head[8:12] in HEIF_BRANDS:
        return "heic"
    try:
        with Image.open(path) as im:
            fmt = (im.format or "").lower()
        return {"jpeg": "jpeg", "mpo": "jpeg", "png": "png", "tiff": "tiff"}.get(fmt, f"image:{fmt}")
    except Exception:
        pass
    text = decode_text(head)
    if text is None:
        return "unknown"
    low = text.lower().lstrip()
    if ext == ".eml" or _looks_like_email(text):
        return "eml"
    if low.startswith("<!doctype html") or "<html" in low[:2000] or ext in (".html", ".htm"):
        return "html"
    return {".md": "md", ".markdown": "md", ".log": "log"}.get(ext, "txt")


def retype_word_package(src: Path, out: Path, macro: bool, drop_check: bool = False) -> None:
    """Copy a .docx / .docm package with its main content type switched. A package that
    holds macros is not turned into a .docx unless drop_check is set (used for reading only)."""
    with zipfile.ZipFile(src) as zin:
        if not macro and not drop_check and any(n.lower().endswith("vbaproject.bin") for n in zin.namelist()):
            raise ValueError("the file holds macros")
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename == "[Content_Types].xml":
                    text = data.decode("utf-8")
                    text = text.replace(DOCX_MAIN, DOCM_MAIN) if macro else text.replace(DOCM_MAIN, DOCX_MAIN)
                    data = text.encode("utf-8")
                zout.writestr(item, data)


# --------------------------------------------------------------------------- #
# Markdown in and out
# --------------------------------------------------------------------------- #
def _inline_runs(text: str) -> list[dict]:
    runs = []
    for piece in re.split(r"(\*\*[^*\n]+\*\*|__[^_\n]+__|\*[^*\n]+\*)", text):
        if not piece:
            continue
        bold = (piece.startswith("**") and piece.endswith("**")) or (piece.startswith("__") and piece.endswith("__"))
        italic = not bold and piece.startswith("*") and piece.endswith("*") and len(piece) > 2
        core = piece[2:-2] if bold else (piece[1:-1] if italic else piece)
        runs.append({"text": core, "bold": bold, "italic": italic, "underline": False, "notes": []})
    return runs


def markdown_blocks(text: str) -> list[dict]:
    """Basic Markdown as layout blocks: headings, bullet and numbered lists, pipe tables,
    bold and italic. Anything else stays as written."""
    blocks: list[dict] = []
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    i = 0
    in_code = False
    while i < len(lines):
        line = lines[i]
        if line.lstrip().startswith(("```", "~~~")):            # code fence: lines inside stay as written
            in_code = not in_code
            i += 1
            continue
        if in_code:
            blocks.extend(text_blocks(line, mono=True) or [_text_block("")])
            i += 1
            continue
        if re.fullmatch(r"\s{0,3}([-*_])(\s*\1){2,}\s*", line):   # horizontal rule
            i += 1
            continue
        line = re.sub(r"^\s{0,3}(>\s?)+", "", line)               # block quote marker
        line = re.sub(r"^\[\^([^\]]+)\]:\s*", r"[\1] ", line)       # footnote text
        line = re.sub(r"\[\^([^\]]+)\]", r"[\1]", line)             # footnote mark
        heading = re.match(r"\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$", line)
        is_table = (line.lstrip().startswith("|") and i + 1 < len(lines)
                    and re.fullmatch(r"\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*", lines[i + 1]) is not None)
        bullet = re.match(r"\s*[-*+]\s+(.*)", line)
        number = re.match(r"\s*\d+[.)]\s+(.*)", line)
        if heading:
            block = _text_block(heading.group(2))
            block["level"] = min(len(heading.group(1)), 3)
        elif is_table:
            rows = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                cells = [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", lines[i].strip().strip("|"))]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append([{"blocks": [{**_text_block(""), "runs": _inline_runs(c.replace("<br>", "\n"))}] if c else [],
                                  "span": 1} for c in cells])
                i += 1
            blocks.append({"type": "table", "rows": rows})
            continue
        elif bullet or number:
            block = _text_block("")
            block["runs"] = _inline_runs((bullet or number).group(1))
            block["list"] = "bullet" if bullet else "number"
        else:
            block = _text_block("")
            block["runs"] = _inline_runs(line)
        blocks.append(block)
        i += 1
    return blocks


def _table_rows_text(block: dict) -> list[list[str]]:
    return [[" ".join(_block_text(b) for b in cell["blocks"]).strip() for cell in row] for row in block["rows"]]


def layout_to_text(layout: dict) -> str:
    """Plain text of a layout: one line per paragraph, table rows joined with ' | '."""
    lines: list[str] = [_block_text(b) for b in layout["header"]]

    def walk(blocks: list[dict]) -> None:
        for block in blocks:
            if block["type"] == "table":
                lines.extend(" | ".join(row) for row in _table_rows_text(block))
                continue
            if block.get("break_before") and lines:
                lines.append("\f")
            prefix = {"bullet": "- ", "number": "- "}.get(block["list"], "")
            lines.append(prefix + _block_text(block) + "".join(f"[{n}]" for r in block["runs"] for n in r["notes"]))
            for box in block["textboxes"]:
                walk(box)
            if block.get("break_after"):
                lines.append("\f")
    walk(layout["blocks"])
    lines.extend(f"[{note_id}] {text}" for note_id, text in layout["footnotes"])
    lines.extend(_block_text(b) for b in layout["footer"])
    return "\n".join(lines).replace("\n\f\n", "\n\f") + "\n"


def layout_to_markdown(layout: dict) -> str:
    out: list[str] = [_block_text(b) for b in layout["header"]]

    def inline(block: dict) -> str:
        parts = []
        for run in block["runs"]:
            text = run["text"].replace("\n", "  \n")
            core = text.strip()
            if core and run["bold"]:
                core = f"**{core}**"
            elif core and run["italic"]:
                core = f"*{core}*"
            lead, tail = text[:len(text) - len(text.lstrip())], text[len(text.rstrip()):]
            parts.append(lead + core + tail + "".join(f"[^{n}]" for n in run["notes"]))
        return "".join(parts)

    def walk(blocks: list[dict]) -> None:
        number = 0
        for block in blocks:
            if block["type"] == "table":
                rows = _table_rows_text(block)
                width = max((len(r) for r in rows), default=0)
                if not width:
                    continue
                rows = [[c.replace("|", "\\|").replace("\n", "<br>") for c in r] + [""] * (width - len(r)) for r in rows]
                out.append("")
                out.append("| " + " | ".join(rows[0]) + " |")
                out.append("| " + " | ".join("---" for _ in range(width)) + " |")
                out.extend("| " + " | ".join(r) + " |" for r in rows[1:])
                out.append("")
                number = 0
                continue
            text = inline(block)
            if block["level"] is not None:
                out.extend(["", "#" * max(1, min(block["level"] or 1, 6)) + " " + _block_text(block).strip(), ""])
            elif block["list"] == "bullet":
                out.append("- " + text)
            elif block["list"] == "number":
                number += 1
                out.append(f"{number}. " + text)
            else:
                out.extend([text, ""] if text.strip() else [""])
            if block["list"] != "number":
                number = 0
            for box in block["textboxes"]:
                out.extend("> " + _block_text(b) for b in box)
                out.append("")
    walk(layout["blocks"])
    out.extend(f"[^{note_id}]: {text}" for note_id, text in layout["footnotes"])
    out.extend(_block_text(b) for b in layout["footer"])
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip("\n") + "\n"


# --------------------------------------------------------------------------- #
# Writers: layout -> HTML, RTF, Word
# --------------------------------------------------------------------------- #
def _picture_kind(data: bytes) -> str:
    return "png" if data[:4] == b"\x89PNG" else "jpeg"


def layout_to_html(layout: dict, title: str) -> str:
    import base64
    from html import escape
    out = ["<!DOCTYPE html>", '<html lang="en">', "<head>", '<meta charset="utf-8">',
           f"<title>{escape(title)}</title>", "</head>", "<body>"]

    def inline(block: dict) -> str:
        parts = []
        for run in block["runs"]:
            text = escape(run["text"]).replace("\n", "<br>").replace("\t", "&emsp;")
            for tag, on in (("b", run["bold"]), ("i", run["italic"]), ("u", run["underline"])):
                if on and text.strip():
                    text = f"<{tag}>{text}</{tag}>"
            parts.append(text + "".join(f"<sup>[{n}]</sup>" for n in run["notes"]))
        return "".join(parts)

    def walk(blocks: list[dict]) -> None:
        open_list = None
        for block in blocks:
            kind = block.get("list") if block["type"] == "para" else None
            wanted = {"bullet": "ul", "number": "ol"}.get(kind)
            if open_list and wanted != open_list:
                out.append(f"</{open_list}>")
                open_list = None
            if block["type"] == "table":
                out.append('<table border="1" cellpadding="4" style="border-collapse:collapse">')
                for row in block["rows"]:
                    out.append("<tr>")
                    for cell in row:
                        span = f' colspan="{cell["span"]}"' if cell["span"] > 1 else ""
                        out.append(f"<td{span}>" + "<br>".join(inline(b) for b in cell["blocks"]) + "</td>")
                    out.append("</tr>")
                out.append("</table>")
                continue
            text = inline(block)
            if wanted:
                if not open_list:
                    out.append(f"<{wanted}>")
                    open_list = wanted
                out.append(f"<li>{text}</li>")
            elif block["level"] is not None:
                tag = f"h{max(1, min(block['level'] or 1, 6))}"
                out.append(f"<{tag}>{text}</{tag}>")
            elif text.strip():
                style = ' style="font-family:monospace;white-space:pre-wrap;margin:0"' if block.get("mono") else ""
                align = {1: "center", 2: "right", 3: "justify"}.get(block["align"])
                style = style or (f' style="text-align:{align}"' if align else "")
                out.append(f"<p{style}>{text}</p>")
            for data, width, _height in block["images"]:
                encoded = base64.b64encode(data).decode("ascii")
                out.append(f'<p><img alt="page picture" width="{int(width / 0.75)}" '
                           f'src="data:image/{_picture_kind(data)};base64,{encoded}"></p>')
            for box in block["textboxes"]:
                out.append('<div style="border:1px solid #888;padding:4px;margin:6px 0">')
                walk(box)
                out.append("</div>")
        if open_list:
            out.append(f"</{open_list}>")

    if layout["header"]:
        out.append("<header>")
        walk(layout["header"])
        out.append("</header>")
    walk(layout["blocks"])
    if layout["footnotes"]:
        out.append("<hr>")
        out.extend(f"<p><sup>[{note_id}]</sup> {escape(text)}</p>" for note_id, text in layout["footnotes"])
    if layout["footer"]:
        out.append("<footer>")
        walk(layout["footer"])
        out.append("</footer>")
    out.extend(["</body>", "</html>"])
    return "\n".join(out) + "\n"


def write_rtf(layout: dict, out: Path) -> None:
    """RTF from a layout: paragraphs, basic formatting, tables, and pictures."""
    def esc(text: str) -> str:
        chunks = []
        for ch in text:
            code = ord(ch)
            if ch in "\\{}":
                chunks.append("\\" + ch)
            elif ch == "\n":
                chunks.append("\\line ")
            elif ch == "\t":
                chunks.append("\\tab ")
            elif 32 <= code < 127:
                chunks.append(ch)
            elif code >= 127:
                data = ch.encode("utf-16-le")
                for i in range(0, len(data), 2):
                    unit = int.from_bytes(data[i:i + 2], "little")
                    chunks.append(f"\\u{unit - 65536 if unit > 32767 else unit}?")
        return "".join(chunks)

    def runs_rtf(block: dict) -> str:
        parts = []
        for run in block["runs"]:
            flags = (("\\b" if run["bold"] or block["level"] is not None else "") + ("\\i" if run["italic"] else "")
                     + ("\\ul" if run["underline"] else ""))
            text = esc(run["text"]) + "".join(f"{{\\super [{n}]}}" for n in run["notes"])
            parts.append(f"{{{flags} {text}}}" if flags else text)
        return "".join(parts)

    def picture(data: bytes, width: float, height: float) -> str:
        with Image.open(io.BytesIO(data)) as im:
            px_w, px_h = im.size
        blip = "\\pngblip" if _picture_kind(data) == "png" else "\\jpegblip"
        return (f"{{\\pict{blip}\\picw{px_w}\\pich{px_h}\\picwgoal{int(width * 20)}\\pichgoal{int(height * 20)} "
                f"{data.hex()}}}")

    page_w, page_h = layout["page"]
    left, right, top, bottom = layout["margins"]
    avail_w, avail_h = page_w - left - right, page_h - top - bottom

    def para_rtf(block: dict, in_table: bool = False) -> list[str]:
        lines = []
        if block.get("break_before") and not in_table:
            lines.append("\\page")
        size = int(round(2 * HEADING_SIZES.get(block["level"], 11.5))) if block["level"] is not None else 22
        align = {1: "\\qc", 2: "\\qr", 3: "\\qj"}.get(block["align"], "\\ql")
        bullet = "\\bullet\\tab " if block["list"] else ""
        font = "\\f1" if block.get("mono") else "\\f0"
        body = runs_rtf(block)
        for data, w, h in block["images"]:
            ratio = min(avail_w / w, avail_h / h, 1.0)
            body += picture(data, w * ratio, h * ratio)
        intbl = "\\intbl" if in_table else ""
        lines.append(f"\\pard{intbl}{align}\\sa120{font}\\fs{size} {bullet}{body}" + ("" if in_table else "\\par"))
        for box in block["textboxes"]:
            for inner in box:
                lines.extend(para_rtf(inner, in_table))
        if block.get("break_after") and not in_table:
            lines.append("\\page")
        return lines

    body: list[str] = []
    for block in layout["blocks"]:
        if block["type"] == "para":
            body.extend(para_rtf(block))
            continue
        n_cols = max((sum(cell["span"] for cell in row) for row in block["rows"]), default=0)
        for row in block["rows"]:
            edges, col = [], 0
            for cell in row:
                col += cell["span"]
                border = "".join(f"\\clbrdr{side}\\brdrs\\brdrw10" for side in "tlbr")
                edges.append(f"{border}\\cellx{int(avail_w * 20 * min(col, n_cols) / n_cols)}")
            body.append("\\trowd\\trgaph100" + "".join(edges))
            for cell in row:
                texts = [r for b in cell["blocks"] for r in para_rtf(b, in_table=True)]
                body.append("\\line ".join(texts) if texts else "\\pard\\intbl")
                body.append("\\cell")
            body.append("\\row")
        body.append("\\pard\\par")
    for note_id, text in layout["footnotes"]:
        body.append(f"\\pard\\f0\\fs18 {{\\super [{note_id}]}} {esc(text)}\\par")

    def edge(name: str) -> str:
        blocks = layout[name]
        return f"{{\\{name} " + "".join("".join(para_rtf(b)) for b in blocks) + "}" if blocks else ""

    setup = (f"\\paperw{int(page_w * 20)}\\paperh{int(page_h * 20)}\\margl{int(left * 20)}\\margr{int(right * 20)}"
             f"\\margt{int(top * 20)}\\margb{int(bottom * 20)}")
    rtf = ("{\\rtf1\\ansi\\ansicpg1252\\deff0{\\fonttbl{\\f0\\fswiss Helvetica;}{\\f1\\fmodern Courier New;}}"
           + setup + "\\f0\\fs22\n" + edge("header") + edge("footer") + "\n" + "\n".join(body) + "\n}")
    out.write_text(rtf, encoding="ascii")


def _xml_safe(text: str) -> str:
    return "".join(ch for ch in text if ch in "\n\t" or (ord(ch) >= 32 and ch not in "\ufffe\uffff"))


def write_docx(layout: dict, out: Path) -> None:
    """Word file from a layout: headings, formatting, lists, tables, pictures, page breaks,
    header and footer text. Footnotes are placed at the end of the document."""
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
    from docx.shared import Pt
    doc = Document()
    section = doc.sections[0]
    page_w, page_h = layout["page"]
    left, right, top, bottom = layout["margins"]
    section.page_width, section.page_height = Pt(page_w), Pt(page_h)
    section.left_margin, section.right_margin = Pt(left), Pt(right)
    section.top_margin, section.bottom_margin = Pt(top), Pt(bottom)
    avail_w, avail_h = page_w - left - right, page_h - top - bottom - 12
    style_names = {style.name for style in doc.styles}

    def add_para(container, block: dict, in_cell: bool = False):
        level = block["level"]
        style = None
        if level is not None:
            style = "Title" if level == 0 else f"Heading {min(level, 9)}"
        elif block["list"] == "bullet":
            style = "List Bullet"
        elif block["list"] == "number":
            style = "List Number"
        para = container.add_paragraph(style=style if style in style_names else None)
        align = {1: WD_ALIGN_PARAGRAPH.CENTER, 2: WD_ALIGN_PARAGRAPH.RIGHT, 3: WD_ALIGN_PARAGRAPH.JUSTIFY}.get(block["align"])
        if align is not None:
            para.alignment = align
        if block.get("break_before") and not in_cell:
            para.paragraph_format.page_break_before = True
        for run_data in block["runs"]:
            run = para.add_run(_xml_safe(run_data["text"]))
            run.bold = True if run_data["bold"] and level is None else None
            run.italic = True if run_data["italic"] else None
            run.underline = True if run_data["underline"] else None
            if block.get("mono"):
                run.font.name, run.font.size = "Courier New", Pt(9)
            for note in run_data["notes"]:
                para.add_run(f"[{note}]").font.superscript = True
        if block.get("mono"):
            para.paragraph_format.space_after = Pt(0)
        for data, w, h in block["images"]:
            limit_w, limit_h = (avail_w, avail_h) if not in_cell else (avail_w * 0.3, avail_h * 0.3)
            ratio = min(limit_w / w, limit_h / h, 1.0)
            para.add_run().add_picture(io.BytesIO(data), width=Pt(w * ratio), height=Pt(h * ratio))
        for box in block["textboxes"]:
            if in_cell:
                for inner in box:
                    add_para(container, inner, in_cell=True)
            else:
                add_table({"rows": [[{"blocks": box, "span": 1}]]})
        if block.get("break_after") and not in_cell:
            para.add_run().add_break(WD_BREAK.PAGE)
        return para

    def add_table(block: dict) -> None:
        rows = block["rows"]
        n_cols = max((sum(cell["span"] for cell in row) for row in rows), default=0)
        if not n_cols:
            return
        table = doc.add_table(rows=len(rows), cols=n_cols)
        if "Table Grid" in style_names:
            table.style = "Table Grid"
        for r_index, row in enumerate(rows):
            col = 0
            for cell_data in row:
                if col >= n_cols:
                    break
                cell = table.cell(r_index, col)
                last = min(col + cell_data["span"], n_cols) - 1
                if last > col:
                    cell = cell.merge(table.cell(r_index, last))
                placeholder = cell.paragraphs[0]
                for inner in cell_data["blocks"]:
                    add_para(cell, inner, in_cell=True)
                if cell_data["blocks"]:
                    cell._tc.remove(placeholder._p)
                col = last + 1

    for name in ("header", "footer"):
        blocks = layout[name]
        if blocks:
            part = getattr(section, name)
            part.is_linked_to_previous = False
            part.paragraphs[0].text = _xml_safe(_block_text(blocks[0]))
            for extra in blocks[1:]:
                part.add_paragraph(_xml_safe(_block_text(extra)))
    for block in layout["blocks"]:
        if block["type"] == "para":
            add_para(doc, block)
        else:
            add_table(block)
    for note_id, text in layout["footnotes"]:
        para = doc.add_paragraph()
        para.add_run(f"[{note_id}] ").font.superscript = True
        para.add_run(_xml_safe(text))
    doc.save(str(out))


def clean_pdf_text(text: str) -> str:
    """Glyphs with no character mapping come out of PDF text readers as '(cid:N)' tokens, control
    characters, or private-use characters. Code 127 is the bullet of the standard PDF fonts and
    the private-use range holds the bullets of symbol fonts; the rest carry no text."""
    text = text.replace("(cid:127)", "\u2022").replace("\x7f", "\u2022")
    text = re.sub(r"[\uf000-\uf0ff]", "\u2022", text)      # symbol-font characters (list bullets) in the private-use range
    return re.sub(r"\(cid:\d+\)", "", text)


def build_text_pdf(words: list[list[dict]], sizes: list[tuple[float, float]], out: Path) -> None:
    """Native PDF from positioned words: each word is drawn as real text in its original place.
    The font size of a line follows the width of its words, so that the letters keep their
    natural proportions whatever font the source used for its text layer."""
    from reportlab.pdfbase.pdfmetrics import stringWidth
    from reportlab.pdfgen import canvas
    c = canvas.Canvas(str(out), invariant=1)
    for page_words, (page_w, page_h) in zip(words, sizes):
        c.setPageSize((page_w, page_h))
        for line in _group_lines(page_words):
            drawable = [(w, *drawable_text(w["text"])) for w in line]
            drawable = [(w, font, text) for w, font, text in drawable if text.strip()]
            if not drawable:
                continue
            height = max(max(w["bottom"] - w["top"] for w, _, _ in drawable), 1.0)
            fits = sorted((w["x1"] - w["x0"]) / stringWidth(text, font, 1.0) for w, font, text in drawable)
            size = min(max(fits[len(fits) // 2], 0.5 * height, 3.0), 2.0 * height)
            t = c.beginText()
            for index, (w, font, text) in enumerate(drawable):
                t.setFont(font, size)
                width = stringWidth(text, font, size)
                t.setHorizScale(100.0 * max(w["x1"] - w["x0"], 1.0) / width if width > 0 else 100.0)
                t.setTextOrigin(w["x0"], word_baseline(w, page_h))
                t.textOut(text + (" " if index < len(drawable) - 1 else ""))
            c.drawText(t)
        c.showPage()
    c.save()


# --------------------------------------------------------------------------- #
# One source file and everything derived from it
# --------------------------------------------------------------------------- #
class SourceError(Exception):
    """The source cannot be converted at all; carries the manifest status and reason."""
    def __init__(self, status: str, reason: str) -> None:
        super().__init__(reason)
        self.status, self.reason = status, reason


def _image_page_size(width: int, height: int, dpi) -> tuple[float, float]:
    """Page size in points: the stored resolution if it gives a plausible page, else an 11 inch long side."""
    try:
        d = float(dpi[0]) if dpi else 0.0
    except (TypeError, ValueError, ZeroDivisionError, IndexError):
        d = 0.0
    if 50 <= d <= 1200:
        w, h = width * 72.0 / d, height * 72.0 / d
        if 144 <= max(w, h) <= 17 * 72:
            return w, h
    scale = 792.0 / max(width, height)
    return width * scale, height * scale


def classify_pdf(pdf: Path) -> str:
    """native: real text; searchable: page pictures with an invisible text layer; scanned: pictures only."""
    from pypdf import PdfReader

    def has_page_picture(page) -> bool:
        def scan(resources, depth: int = 0) -> bool:
            try:
                xobjects = resources.get("/XObject")
                if xobjects is None:
                    return False
                for ref in xobjects.get_object().values():
                    obj = ref.get_object()
                    subtype = obj.get("/Subtype")
                    if subtype == "/Image" and int(obj.get("/Width", 0)) * int(obj.get("/Height", 0)) >= 250_000:
                        return True
                    if subtype == "/Form" and depth < 2 and scan(obj.get("/Resources", {}), depth + 1):
                        return True
            except Exception:
                return False
            return False
        return scan(page.get("/Resources", {}))

    text_pages = picture_text_pages = 0
    for page in PdfReader(str(pdf)).pages:
        if not (page.extract_text() or "").strip():
            continue
        text_pages += 1
        try:
            content = page.get_contents().get_data() if page.get_contents() is not None else b""
        except Exception:
            content = b""
        if has_page_picture(page) and re.search(rb"(?<![\d.])3\s+Tr\b", content):
            picture_text_pages += 1
    if text_pages == 0:
        return "pdf_scanned"
    return "pdf_searchable" if picture_text_pages >= 0.8 * text_pages else "pdf_native"


class Source:
    """A source file with lazily built, cached intermediates: layout, native PDF, page pictures."""

    def __init__(self, path: Path, name: str, work: Path, opts) -> None:
        self.path, self.name, self.work, self.opts = path, name, work, opts
        self.notes: list[str] = []
        self.details: dict = {}
        self._cache: dict = {}
        self.pdf: Path | None = None          # PDF sources: the file all outputs are derived from (forms: flattened)
        self.pdf_is_original = True
        self.pdf_fields: Path | None = None   # PDF forms: the file with its fields intact
        self.form_fields = 0
        self.caveat = ""                      # limit that applies to every text-based output of this source
        self.sideways = 0                     # PDF pages on which the text runs sideways as displayed
        fmt = detect_format(path, name)
        kind = None
        if fmt == "empty":
            raise SourceError("failed", "empty file (0 bytes)")
        if fmt == "pdf":
            fmt, kind = self._open_pdf()
        if fmt not in SAME_FORMAT:
            label = OUT_OF_SCOPE.get(fmt, fmt.replace("image:", "image format "))
            raise SourceError("unsupported", f"input format out of scope: {label}")
        if fmt == "heic":
            try:
                import pillow_heif
                pillow_heif.register_heif_opener()
            except ImportError:
                raise SourceError("unsupported", "HEIC input needs the pillow-heif library, which is not installed")
        if fmt == "doc":
            try:
                import olefile  # noqa: F401
            except ImportError:
                raise SourceError("unsupported", "legacy .doc input needs the olefile library, which is not installed")
        self.fmt = fmt                        # format reported in the manifest
        self.kind = kind or fmt               # kind of content that decides the conversion route
        self.has_text = self.kind in TEXT_SOURCES

    def _open_pdf(self) -> tuple[str, str]:
        """Returns (format, kind). A PDF with form fields has the format pdf_fillable; its kind is
        the kind of its pages once the field values are drawn into them."""
        from pypdf import PdfReader, PdfWriter
        try:
            reader = PdfReader(str(self.path))
            current = self.path
            if reader.is_encrypted:
                opened = False
                for password in ("", *self.opts.passwords):
                    try:
                        if reader.decrypt(password):
                            opened = True
                            break
                    except Exception as exc:
                        if type(exc).__name__ == "DependencyError":
                            raise SourceError("unsupported", "AES-protected PDF needs the cryptography library")
                if not opened:
                    raise SourceError("unsupported", "password-protected PDF: the password is needed (option passwords)")
                current = self.work / "unprotected.pdf"
                with open(current, "wb") as fh:
                    PdfWriter(clone_from=reader).write(fh)
                reader = PdfReader(str(current))
                self.notes.append("password protection removed")
            pages = len(reader.pages)
            acro = reader.trailer["/Root"].get("/AcroForm")
            has_xfa = acro is not None and "/XFA" in acro.get_object()
        except SourceError:
            raise
        except Exception as exc:
            if type(exc).__name__ == "DependencyError":
                raise SourceError("unsupported", "AES-protected PDF needs the cryptography library")
            raise SourceError("failed", f"damaged or unreadable PDF ({type(exc).__name__})")
        if pages == 0:
            raise SourceError("failed", "PDF has no pages")
        fields = count_form_fields(current)
        if has_xfa and fields == 0:
            raise SourceError("unsupported", "dynamic XFA form: the content is drawn by Adobe software only")
        self.pdf_fields, self.form_fields = current, form_field_count(current)
        if fields:
            fields = self.form_fields
            # Every output except the fillable copy is made from the flattened pages, so that the
            # field values are part of the page pictures and of the text.
            flat = self.work / "flattened.pdf"
            try:
                page_kind = classify_pdf(current)
                flatten_pdf_forms(current, flat)
                flat_text = " ".join(" ".join((page.extract_text() or "") for page in PdfReader(str(flat)).pages).split())
            except Exception as exc:
                raise SourceError("failed", f"form flattening failed ({type(exc).__name__})")
            self.notes.append(f"{fields} form field(s) flattened into the page")
            missing = [v for v in form_text_values(current) if " ".join(v.split()) not in flat_text]
            if missing:
                self.details["field_values_not_in_page_text"] = len(missing)
                self.caveat = f"{len(missing)} field value(s) did not reach the page text after flattening"
            elif page_kind == "pdf_scanned":
                self.caveat = "the form page is a picture: the text holds the field values only, not the labels"
            current = flat
        try:
            pdf_page_sizes(current)
            kind = classify_pdf(current)
        except Exception as exc:
            raise SourceError("failed", f"damaged PDF: pages cannot be read ({type(exc).__name__})")
        if kind != "pdf_scanned":
            try:
                self.sideways = sideways_text_pages(current)
            except Exception:
                self.sideways = 0
            if self.sideways:
                self.caveat = "; ".join(n for n in (self.caveat, f"the text runs sideways on {self.sideways} page(s): "
                                                    "its reading order is unreliable") if n)
        self.pdf, self.pdf_is_original = current, current == self.path
        return ("pdf_fillable" if fields else kind), kind

    def _cached(self, key: str, compute: Callable[[], object]):
        if key not in self._cache:
            self._cache[key] = compute()
        return self._cache[key]

    # ---- intermediates ----
    def frames(self) -> list[tuple[Image.Image, object]]:
        """Image sources: upright, flattened frames with their stored resolution."""
        def compute():
            out = []
            with Image.open(self.path) as im:
                for frame in ImageSequence.Iterator(im):
                    orientation = frame.getexif().get(0x0112, 1) if hasattr(frame, "getexif") else 1
                    upright = ImageOps.exif_transpose(frame) if orientation not in (None, 1) else frame.copy()
                    if orientation not in (None, 1):
                        self.details["rotation_applied"] = True
                    if max(upright.size) > self.opts.max_image_side:
                        ratio = self.opts.max_image_side / max(upright.size)
                        upright = upright.resize((int(upright.width * ratio), int(upright.height * ratio)), Image.LANCZOS)
                    flat = upright.convert("L") if upright.mode in ("1", "L", "I;16", "I") else to_rgb(upright)
                    out.append((flat, frame.info.get("dpi") or im.info.get("dpi")))
            return out
        return self._cached("frames", compute)

    def layout(self) -> dict:
        """Text sources: the content as layout blocks. Picture sources: one picture per page."""
        def compute() -> dict:
            fmt = self.kind
            if fmt == "docx":
                return read_docx_layout(self.path)
            if fmt == "docm":
                plain = self.work / "docm_as_docx.docx"
                retype_word_package(self.path, plain, macro=False, drop_check=True)
                return read_docx_layout(plain)
            if fmt == "doc":
                try:
                    parts = doc_to_text(self.path)
                except PermissionError:
                    raise SourceError("unsupported", "encrypted legacy .doc")
                except ValueError as exc:
                    raise SourceError("unsupported", f"legacy .doc not readable here: {exc}")
                blocks = []
                if parts["headers"].strip():
                    blocks += [heading_block("Headers and footers", 3)] + text_blocks(parts["headers"].strip())
                    blocks += [heading_block("Document text", 3)]
                blocks += text_blocks(parts["main"])
                for key, title in (("textboxes", "Text boxes"), ("footnotes", "Footnotes"), ("endnotes", "Endnotes"),
                                   ("comments", "Comments")):
                    if parts[key].strip():
                        blocks += [heading_block(title, 3)] + text_blocks(parts[key].strip())
                return plain_layout(blocks)
            if fmt == "rtf":
                return plain_layout(text_blocks(rtf_to_text(self.path.read_bytes())))
            if fmt in ("txt", "log", "md"):
                text = decode_text(self.path.read_bytes())
                if text is None:
                    raise SourceError("failed", "text cannot be decoded")
                return plain_layout(markdown_blocks(text) if fmt == "md" else text_blocks(text, mono=True))
            if fmt == "html":
                text = decode_text(self.path.read_bytes())
                if text is None:
                    raise SourceError("failed", "HTML cannot be decoded as text")
                return plain_layout(html_to_blocks(text))
            if fmt in ("pdf_native", "pdf_searchable"):
                import pdfplumber
                blocks: list[dict] = []
                with pdfplumber.open(str(self.pdf)) as pdf:
                    for index, page in enumerate(pdf.pages):
                        page_blocks = text_blocks(clean_pdf_text(page.extract_text() or ""))
                        if index > 0 and page_blocks:
                            page_blocks[0]["break_before"] = True
                        blocks.extend(page_blocks)
                return plain_layout(blocks)
            # picture sources: one page picture per page
            pages, sizes = self.pages(), self.page_sizes()
            blocks = []
            for index, (img, (w, h)) in enumerate(zip(pages, sizes)):
                buf = io.BytesIO()
                if self.fmt == "jpeg":
                    img.convert("RGB" if img.mode != "L" else "L").save(buf, format="JPEG", quality=self.opts.jpeg_quality)
                else:
                    img.copy().save(buf, format="PNG")
                block = _text_block("")
                block.update(runs=[], images=[(buf.getvalue(), w, h)], break_after=index < len(pages) - 1)
                blocks.append(block)
            layout = plain_layout(blocks)
            if sizes:   # a small margin keeps the picture on one page in Word
                w, h = sizes[0]
                layout.update(page=(w + 36, h + 48), margins=(18.0, 18.0, 18.0, 18.0))
            return layout
        return self._cached("layout", compute)

    def source_text(self) -> str:
        return layout_to_text(self.layout()) if self.has_text else ""

    def native_pdf(self) -> Path:
        """A PDF with real text for this source (text sources only)."""
        def compute() -> Path:
            if self.kind == "pdf_native":
                return self.pdf
            out = self.work / "native.pdf"
            if self.kind == "pdf_searchable":
                build_text_pdf(self.words(), pdf_page_sizes(self.pdf), out)
            else:
                info = render_layout_to_pdf(self.layout(), out)
                self.details.update({k: v for k, v in info.items() if k in ("font", "chars_replaced", "tables_flattened")})
            return out
        return self._cached("native_pdf", compute)

    def _render_base(self) -> Path:
        return self.pdf if self.pdf is not None else self.native_pdf()

    def pages(self) -> list[Image.Image]:
        if self.fmt in ("jpeg", "png", "tiff", "heic"):
            return [frame for frame, _ in self.frames()]
        return self._cached("pages", lambda: render_pdf(self._render_base(), self.opts.dpi))

    def page_sizes(self) -> list[tuple[float, float]]:
        if self.fmt in ("jpeg", "png", "tiff", "heic"):
            return [_image_page_size(f.width, f.height, dpi) for f, dpi in self.frames()]
        return self._cached("page_sizes", lambda: pdf_page_sizes(self._render_base()))

    def words(self) -> list[list[dict]]:
        base = self.pdf if self.kind == "pdf_searchable" else self.native_pdf()
        def compute() -> list[list[dict]]:
            pages = pdf_words_styled(base)
            for page in pages:
                for word in page:
                    # The standard PDF fonts used for drawing have no bullet that reads back cleanly.
                    word["text"] = clean_pdf_text(word["text"]).replace("\u2022", "-")
            return [[word for word in page if word["text"].strip()] for page in pages]
        return self._cached("words", compute)


# --------------------------------------------------------------------------- #
# Builders: one per output target
# --------------------------------------------------------------------------- #
@dataclass
class Outcome:
    status: str                                    # ok | partial | unsupported | failed
    method: str = ""
    content: str = ""                              # what the output carries
    note: str = ""
    files: list = field(default_factory=list)
    details: dict = field(default_factory=dict)


def unsupported(reason: str) -> Outcome:
    return Outcome("unsupported", note=reason)


LAYOUT_CONTENT = {   # what a text-based output carries, by source format
    "docx": "text, tables, pictures; layout simplified", "docm": "text, tables, pictures; layout simplified",
    "md": "text, headings, lists, tables", "html": "text, headings, lists",
    "txt": "full text", "log": "full text", "doc": "text only", "rtf": "text only",
    "pdf_native": "text only", "pdf_searchable": "text only",
}


def _copy(src: Path, out: Path, method: str = "copy of the input") -> Outcome:
    shutil.copyfile(src, out)
    return Outcome("ok", method, "same file", files=[out])


def _pdf_copy(s: Source, out: Path) -> Outcome:
    """The PDF that the outputs are derived from, as it is."""
    shutil.copyfile(s.pdf, out)
    if s.pdf_is_original:
        return Outcome("ok", "copy of the input", "same file", files=[out])
    if s.fmt == "pdf_fillable":
        return Outcome("ok", "form fields flattened into the page", "same pages, field values as page text",
                       "; ".join(s.notes), [out])
    return Outcome("ok", "copy of the input after preparation", "same pages", "; ".join(s.notes), files=[out])


def build_pdf_native(s: Source, out: Path) -> Outcome:
    if s.kind == "pdf_native":                 # a native PDF, or a form on native pages (flattened)
        return _pdf_copy(s, out)
    if not s.has_text:
        return unsupported(NEEDS_OCR)
    if s.kind == "pdf_searchable" and s.sideways:
        return unsupported(SIDEWAYS_TEXT)
    shutil.copyfile(s.native_pdf(), out)
    if s.kind == "pdf_searchable":
        return Outcome("partial", "text layer redrawn as real text", "text at its original position",
                       "page pictures, lines, and fonts are not carried over", [out])
    return Outcome("ok", "built-in page layout engine", LAYOUT_CONTENT[s.kind], files=[out])


def build_pdf_fillable(s: Source, out: Path) -> Outcome:
    if s.fmt == "pdf_fillable":
        shutil.copyfile(s.pdf_fields, out)
        details = {"form_fields": s.form_fields}
        if s.pdf_fields == s.path:
            return Outcome("ok", "copy of the input", "same file", files=[out], details=details)
        return Outcome("ok", "copy of the input after preparation", "same pages", "password protection removed",
                       [out], details)
    if not s.has_text:
        return unsupported(NEEDS_OCR)
    if s.sideways:
        return unsupported(SIDEWAYS_TEXT)
    info = build_fillable_pdf(s.native_pdf(), out, s.work)
    if info is None:
        return unsupported(NO_FORM_VALUES)
    limits = []
    if s.kind == "pdf_searchable":
        limits.append("page pictures are not carried over")
    if info["fonts_substituted"]:
        limits.append("text is redrawn in standard fonts")
    if info["field_fonts_substituted"]:
        limits.append("field values use a standard font (form fields accept no other font)")
    if not info["graphics_kept"]:
        limits.append("lines and pictures are dropped (page boxes with a shifted origin)")
    if info["invisible_text_made_visible"]:
        limits.append("invisible text of the source is drawn as visible text")
    if info.get("chars_replaced"):
        limits.append(f"{info['chars_replaced']} character(s) outside the standard fonts replaced")
    return Outcome("partial" if limits else "ok", "values moved from the page content into form fields",
                   f"{info['form_fields']} form fields; other text redrawn in place", "; ".join(limits), [out], info)


def build_pdf_searchable(s: Source, out: Path) -> Outcome:
    if s.fmt == "pdf_searchable":
        return _pdf_copy(s, out)
    if not s.has_text:
        return unsupported(NEEDS_OCR)
    if s.sideways:
        return unsupported(SIDEWAYS_TEXT)
    build_raster_pdf(s.pages(), s.page_sizes(), out, s.words())
    return Outcome("ok", f"page pictures at {s.opts.dpi} DPI with an invisible text layer", "page pictures and text layer",
                   files=[out], details={"dpi": s.opts.dpi})


def build_pdf_scanned(s: Source, out: Path) -> Outcome:
    if s.fmt == "pdf_scanned":
        return _pdf_copy(s, out)
    build_raster_pdf(s.pages(), s.page_sizes(), out)
    if s.fmt in ("jpeg", "png", "tiff", "heic"):
        return Outcome("ok", "image placed on PDF pages", "page pictures", files=[out])
    return Outcome("ok", f"page pictures at {s.opts.dpi} DPI", "page pictures", files=[out], details={"dpi": s.opts.dpi})


def _word_from_layout(s: Source, out: Path, macro: bool) -> Outcome:
    plain = out if not macro else s.work / "built_for_docm.docx"
    write_docx(s.layout(), plain)
    if macro:
        retype_word_package(plain, out, macro=True)
    if not s.has_text:
        return Outcome("ok", "page pictures placed in a Word file", "page pictures", files=[out])
    return Outcome("ok", "built-in Word writer", LAYOUT_CONTENT[s.kind], files=[out])


def build_docx(s: Source, out: Path) -> Outcome:
    if s.fmt == "docx":
        return _copy(s.path, out)
    if s.fmt == "docm":
        try:
            retype_word_package(s.path, out, macro=False)
            return Outcome("ok", "copy of the input with the file type switched to .docx", "same content", files=[out])
        except ValueError:
            outcome = _word_from_layout(s, out, macro=False)
            outcome.status, outcome.note = "partial", "the input holds macros; they are not carried into a .docx"
            return outcome
    return _word_from_layout(s, out, macro=False)


def build_docm(s: Source, out: Path) -> Outcome:
    if s.fmt == "docm":
        return _copy(s.path, out)
    if s.fmt == "docx":
        retype_word_package(s.path, out, macro=True)
        return Outcome("ok", "copy of the input with the file type switched to .docm", "same content",
                       "macro-enabled file type, no macros inside", [out])
    outcome = _word_from_layout(s, out, macro=True)
    outcome.note = "macro-enabled file type, no macros inside"
    return outcome


def build_doc(s: Source, out: Path) -> Outcome:
    if s.fmt == "doc":
        return _copy(s.path, out)
    exe = find_soffice()
    if not exe:
        return unsupported("a legacy .doc file cannot be written in pure Python; it needs LibreOffice or Microsoft "
                           "Word, and neither is installed")
    import subprocess
    docx = s.path if s.fmt == "docx" else s.work / "for_doc.docx"
    if s.fmt != "docx":
        write_docx(s.layout(), docx)
    out_dir, profile = Path(tempfile.mkdtemp(dir=s.work)), Path(tempfile.mkdtemp(dir=s.work))
    staged = out_dir / "source.docx"
    shutil.copyfile(docx, staged)
    subprocess.run([exe, f"-env:UserInstallation={profile.as_uri()}", "--headless", "--norestore", "--convert-to",
                    "doc:MS Word 97", "--outdir", str(out_dir), str(staged)], capture_output=True, timeout=240)
    produced = out_dir / "source.doc"
    if not produced.exists():
        return Outcome("failed", note="LibreOffice produced no .doc file")
    shutil.move(str(produced), out)
    return Outcome("ok", "LibreOffice", LAYOUT_CONTENT.get(s.kind, "page pictures"), files=[out])


def build_rtf(s: Source, out: Path) -> Outcome:
    if s.fmt == "rtf":
        return _copy(s.path, out)
    write_rtf(s.layout(), out)
    if not s.has_text:
        return Outcome("ok", "page pictures placed in an RTF file", "page pictures", files=[out])
    return Outcome("ok", "built-in RTF writer", LAYOUT_CONTENT[s.kind], files=[out])


def _build_plain(s: Source, out: Path, markdown: bool) -> Outcome:
    if (markdown and s.fmt == "md") or s.fmt in ("txt", "log"):
        return _copy(s.path, out, "copy of the input" if out.suffix == Path(s.name).suffix.lower() else "copy of the input text")
    if not s.has_text:
        return unsupported(NEEDS_OCR)
    layout = s.layout()
    out.write_text(layout_to_markdown(layout) if markdown else layout_to_text(layout), encoding="utf-8")
    if s.fmt == "md":
        return Outcome("ok", "Markdown markup removed", "text only", files=[out])
    # Markdown structure exists only for sources that carry structure; the rest give plain lines.
    structured = {"docx": "text with headings, lists, and tables", "docm": "text with headings, lists, and tables",
                  "html": "text with headings and lists"}
    content = structured.get(s.kind, "text only") if markdown else "text only"
    return Outcome("ok", "built-in Markdown writer" if markdown else "text written as UTF-8", content, files=[out])


def build_txt(s: Source, out: Path) -> Outcome:
    return _build_plain(s, out, markdown=False)


def build_md(s: Source, out: Path) -> Outcome:
    return _build_plain(s, out, markdown=True)


def build_html(s: Source, out: Path) -> Outcome:
    if s.fmt == "html":
        return _copy(s.path, out)
    out.write_text(layout_to_html(s.layout(), Path(s.name).stem), encoding="utf-8")
    if not s.has_text:
        return Outcome("ok", "page pictures placed in an HTML file", "page pictures", files=[out])
    return Outcome("ok", "built-in HTML writer", LAYOUT_CONTENT[s.kind], files=[out])


def _build_image(s: Source, out: Path, target: str) -> Outcome:
    if target in SAME_FORMAT[s.fmt]:
        return _copy(s.path, out)
    family = {"jpg": "jpeg", "jpeg": "jpeg", "png": "png", "tif": "tiff", "tiff": "tiff", "heic": "heic", "heif": "heic"}[target]
    if family == "heic":
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
        except ImportError:
            return unsupported("HEIC output needs the pillow-heif library, which is not installed")
    # Pages are saved from copies: saving leaves encoder settings on an image object, and the
    # cached pages are reused for the other formats.
    pages = s.pages()
    dpi = (s.opts.dpi, s.opts.dpi)
    from_picture = s.fmt in ("jpeg", "png", "tiff", "heic")
    method = "pixels re-saved" if from_picture else f"pages rendered at {s.opts.dpi} DPI"
    if family == "tiff":
        copies = [page.copy() for page in pages]
        copies[0].save(out, format="TIFF", save_all=True, append_images=copies[1:], compression="tiff_lzw", dpi=dpi)
        return Outcome("ok", method, "page pictures, lossless", files=[out])
    files = [out] if len(pages) == 1 else [out.with_name(f"{out.name[:-len(TARGET_SUFFIX[target])]}_p{i:03d}{TARGET_SUFFIX[target]}")
                                           for i in range(1, len(pages) + 1)]
    for page, path in zip(pages, files):
        if family == "png":
            page.copy().save(path, format="PNG", dpi=dpi)
        elif family == "jpeg":
            page.convert("RGB" if page.mode != "L" else "L").save(path, format="JPEG", quality=s.opts.jpeg_quality, dpi=dpi)
        else:
            page.convert("RGB").save(path, format="HEIF", quality=s.opts.heic_quality)
    lossless = family == "png"
    note = "" if len(files) == 1 else f"one file per page ({len(files)} pages)"
    quality = "" if lossless else f", quality {s.opts.jpeg_quality if family == 'jpeg' else s.opts.heic_quality}"
    return Outcome("ok", method, "page pictures, " + ("lossless" if lossless else "lossy" + quality), note, files)


BUILDERS: dict[str, Callable[[Source, Path], Outcome]] = {
    "pdf_native": build_pdf_native, "pdf_searchable": build_pdf_searchable, "pdf_scanned": build_pdf_scanned,
    "pdf_fillable": build_pdf_fillable, "docx": build_docx, "docm": build_docm, "doc": build_doc, "rtf": build_rtf,
    "txt": build_txt, "log": build_txt, "md": build_md, "html": build_html,
    **{t: (lambda s, out, t=t: _build_image(s, out, t)) for t in ("jpg", "jpeg", "png", "tif", "tiff", "heic", "heif")},
}


def output_text(target: str, path: Path) -> str | None:
    """Text extractable from an output file, for the word-coverage check (None: not a text output)."""
    if target == "pdf_fillable":             # page text plus field values: read from a flattened copy
        from pypdf import PdfReader
        with tempfile.TemporaryDirectory(prefix="flat_") as tmp:
            flat = Path(tmp) / "flat.pdf"
            flatten_pdf_forms(path, flat)
            return "\n".join((page.extract_text() or "") for page in PdfReader(str(flat)).pages)
    if target in ("pdf_native", "pdf_searchable"):
        from pypdf import PdfReader
        return "\n".join((page.extract_text() or "") for page in PdfReader(str(path)).pages)
    if target in ("docx", "docm"):
        return docx_all_text(path)
    if target == "rtf":
        return rtf_to_text(path.read_bytes())
    if target in ("txt", "log", "md"):
        return path.read_text(encoding="utf-8", errors="replace")
    if target == "html":
        return "\n".join(_block_text(b) for b in html_to_blocks(path.read_text(encoding="utf-8", errors="replace")))
    return None


def _words(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]{2,}", text.lower()))


# --------------------------------------------------------------------------- #
# Conversion of one file into every target
# --------------------------------------------------------------------------- #
MANIFEST_COLUMNS = [
    "source_file", "source_format", "target", "status", "method", "content", "output_file", "output_files",
    "pages", "note", "details", "source_sha256", "output_sha256",
]


def convert_file(src: Path, name: str, out_root: Path, work: Path, opts,
                 rel_path: str) -> tuple[list[dict], list[tuple[str, Path]]]:
    """Convert one local file into every selected target.
    Returns (manifest rows, [(relative output path, local path)])."""
    work.mkdir(parents=True, exist_ok=True)
    key = source_key(rel_path)
    source_hash = sha256(src)

    def row(target: str, source_format: str, outcome: Outcome, files: list[str], pages: int, out_hash: str) -> dict:
        return {"source_file": rel_path, "source_format": source_format, "target": target, "status": outcome.status,
                "method": outcome.method, "content": outcome.content, "output_file": files[0] if files else "",
                "output_files": json.dumps(files), "pages": pages, "note": outcome.note,
                "details": json.dumps(outcome.details, sort_keys=True, ensure_ascii=False),
                "source_sha256": source_hash, "output_sha256": out_hash}

    try:
        source = Source(src, name, work, opts)
        if source.has_text:
            wanted_words = _words(source.source_text())
        page_count = len(source.page_sizes())
    except SourceError as exc:
        return [row("", detect_format(src, name), Outcome(exc.status, note=exc.reason), [], 0, "")], []
    except Exception as exc:
        return [row("", detect_format(src, name), Outcome("failed", note=f"{type(exc).__name__}: {exc}"), [], 0, "")], []

    rows: list[dict] = []
    outputs: list[tuple[str, Path]] = []
    folder = out_root / key
    folder.mkdir(parents=True, exist_ok=True)
    for target in opts.targets:
        out = folder / f"{key}{TARGET_SUFFIX[target]}"
        try:
            outcome = BUILDERS[target](source, out)
        except SourceError as exc:
            outcome = Outcome(exc.status, note=exc.reason)
        except ImportError as exc:
            outcome = unsupported(f"library not installed: {exc.name or exc}")
        except Exception as exc:
            outcome = Outcome("failed", note=f"{type(exc).__name__}: {exc}")
        if outcome.status in ("ok", "partial") and source.has_text and outcome.content not in COPY_CONTENT:
            try:
                text = output_text(target, outcome.files[0])
                if text is not None and source.caveat:
                    outcome.status = "partial"
                    outcome.note = "; ".join(n for n in (outcome.note, source.caveat) if n)
                if text is not None:
                    missing = sorted(wanted_words - _words(text))
                    outcome.details["text_coverage"] = round(1 - len(missing) / max(len(wanted_words), 1), 3)
                    if missing:
                        outcome.details["words_missing"] = missing[:10]
                        outcome.status = "partial"
                        outcome.note = "; ".join(n for n in (outcome.note, "some words of the source are missing (see details)") if n)
            except Exception as exc:
                outcome.details["coverage_check_error"] = type(exc).__name__
        if target == "pdf_native" and outcome.status in ("ok", "partial"):
            outcome.details.update(source.details)
        if outcome.status not in ("ok", "partial"):
            for leftover in folder.glob(f"{key}{TARGET_SUFFIX[target]}"):
                leftover.unlink()
            rows.append(row(target, source.fmt, outcome, [], 0, ""))
            continue
        rels = [path.relative_to(out_root).as_posix() for path in outcome.files]
        outputs.extend(zip(rels, outcome.files))
        rows.append(row(target, source.fmt, outcome, rels, page_count, sha256(outcome.files[0])))
    return rows, outputs


# --------------------------------------------------------------------------- #
# Library API
# --------------------------------------------------------------------------- #
DEFAULT_OPTIONS = {
    "targets": tuple(TARGETS),      # output formats to produce; default: every supported format
    "dpi": 200,                     # resolution of page pictures made from PDF, Word, and text sources
    "jpeg_quality": 95,             # .jpg / .jpeg outputs
    "heic_quality": 90,             # .heic / .heif outputs
    "passwords": (),                # passwords to try on protected PDFs
    "max_image_side": 10000,        # pixels; larger source images are downscaled
}


def make_options(**overrides) -> argparse.Namespace:
    unknown = sorted(set(overrides) - set(DEFAULT_OPTIONS))
    if unknown:
        raise ValueError(f"unknown option(s): {', '.join(unknown)}")
    values = {**DEFAULT_OPTIONS, **overrides}
    targets = values["targets"]
    targets = targets.split(",") if isinstance(targets, str) else list(targets)
    values["targets"] = [str(t).strip().lower().lstrip(".") for t in targets if str(t).strip()]
    bad = [t for t in values["targets"] if t not in TARGET_SUFFIX]
    if bad:
        raise ValueError(f"unknown target(s): {', '.join(bad)}; choose from {', '.join(TARGETS)}")
    passwords = values["passwords"]
    values["passwords"] = tuple([passwords] if isinstance(passwords, str) else passwords)
    return argparse.Namespace(**values)


def run_batch(sources: Iterable[tuple[str, Callable[[], BinaryIO]]],
              write_output: Callable[[str, Path], None],
              options: argparse.Namespace | None = None,
              log: Callable[[str], None] = print) -> list[dict]:
    """Storage-agnostic driver.

    sources       iterable of (relative path, opener); opener() returns a binary read stream.
                  Streams need not support seek: each source is copied to local disk first.
    write_output  called as write_output(relative_output_path, local_path) for every output file.
    Returns the manifest rows (MANIFEST_COLUMNS): one row per source and target.
    """
    opts = options or make_options()
    rows: list[dict] = []
    for rel_path, opener in sources:
        rel_path = str(rel_path)
        name = PurePosixPath(rel_path.replace("\\", "/")).name
        with tempfile.TemporaryDirectory(prefix="convert_") as tmp:
            tmp_dir = Path(tmp)
            for sub in ("in", "out", "work"):
                (tmp_dir / sub).mkdir()
            local = tmp_dir / "in" / (name or "source")
            stream = opener()
            try:
                with open(local, "wb") as dst:
                    shutil.copyfileobj(stream, dst)
            finally:
                close = getattr(stream, "close", None)
                if close:
                    close()
            file_rows, outputs = convert_file(local, name, tmp_dir / "out", tmp_dir / "work", opts, rel_path)
            for rel_out, local_out in outputs:
                write_output(rel_out, local_out)
            rows.extend(file_rows)
            counts: dict[str, int] = {}
            for r in file_rows:
                counts[r["status"]] = counts.get(r["status"], 0) + 1
            log(f"{rel_path} [{file_rows[0]['source_format']}]: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    return rows


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    d = DEFAULT_OPTIONS
    ap = argparse.ArgumentParser(description="Convert each input file into every supported format.")
    ap.add_argument("--input", required=True, help="a file, or a folder of files (searched recursively)")
    ap.add_argument("--output", required=True, help="folder for output files and manifest.csv")
    ap.add_argument("--targets", default=",".join(d["targets"]), help="comma-separated targets (default: all): " + ", ".join(TARGETS))
    ap.add_argument("--dpi", type=int, default=d["dpi"], help="resolution of page pictures")
    ap.add_argument("--password", action="append", default=[], help="password to try on protected PDFs (repeatable)")
    args = ap.parse_args(argv)
    try:
        opts = make_options(targets=args.targets, dpi=args.dpi, passwords=tuple(args.password))
    except ValueError as exc:
        ap.error(str(exc))
    in_path, out_root = Path(args.input), Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in in_path.rglob("*") if p.is_file()) if in_path.is_dir() else [in_path]
    base = in_path if in_path.is_dir() else in_path.parent

    def write_output(rel_path: str, local_path: Path) -> None:
        target = out_root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local_path, target)

    rows = run_batch(((p.relative_to(base).as_posix(), lambda p=p: open(p, "rb")) for p in files), write_output, opts)
    manifest = out_root / "manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print(f"manifest: {manifest}  " + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
