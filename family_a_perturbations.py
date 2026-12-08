#!/usr/bin/env python3
"""Family A perturbations (file format and container) for claims key-field extraction.

Generates format and container variants of each gold document and writes one
manifest row per variant, so every perturbed file stays paired with its clean
source.

Perturbations (IDs follow family A of the robustness testing plan)
    A1  Format round-trip     native PDF, scanned PDF, Word, image
    A2  Word-to-PDF export    one PDF per available converter
    A3  Alternate containers  .doc, .rtf, multi-page TIFF, HEIC, PNG with transparency
    A4  PDF text layer        image-only, correct text layer, noisy text layer
    A5  Hidden-text probe     unique marker in white font / invisible render mode
    A6  Forms                 fillable PDF fields against a flattened twin
    A7  Word structure        values in a table, text box, header, footer, footnote;
                              tracked changes; comments
    A8  Embedded content      scanned page pasted into a Word file as a picture
    A9  File faults           password-protected, zero-byte, truncated, wrong extension

Usage
    python family_a_perturbations.py --input gold/ --output perturbed/ \
        --ground-truth ground_truth.json
    python family_a_perturbations.py --input gold/ --output perturbed/ --only A1,A4,A5

Ground truth (used by A6 and A7 only) is a JSON file keyed by source file name:
    {"claim_001.docx": {"Claim Number": "CLM-2026-004417", "Date of Loss": "03/04/2026"}}

Requirements
    pip install pypdfium2 pypdf reportlab pdfplumber pillow python-docx
    Optional: pillow-heif (HEIC), msoffcrypto-tool (password-protected Word),
              docx2pdf (Microsoft Word as a second converter, Windows/macOS),
              cryptography (AES-256 PDF encryption; RC4-128 is the fallback)
    LibreOffice on PATH (soffice) for Word/PDF conversions

Every variant is recorded in <output>/manifest.csv with status ok, skipped, or
error. A missing library or tool produces a "skipped" row with the reason,
never a crash.

Output names start with a source key built from the source path and extension
(claim_001.docx -> claim_001_docx), so claim_001.docx and claim_001.pdf never collide.

Library use (for example inside a Foundry transform)
    rows = run_batch(sources, write_output, ground_truth=..., options=make_options(dpi=200))
`sources` yields (relative path, opener) pairs and `write_output(relative_path, local_path)`
stores one perturbed file; the module itself has no storage or platform dependency.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import io
import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Callable, Iterable

from PIL import Image, ImageSequence

WORD_EXT = {".docx"}
PDF_EXT = {".pdf"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
V_NS = "urn:schemas-microsoft-com:vml"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
RT_FOOTNOTES = R_NS + "/footnotes"
CT_FOOTNOTES = "application/vnd.openxmlformats-officedocument.wordprocessingml.footnotes+xml"

MANIFEST_COLUMNS = [
    "variant_id", "source_file", "source_kind", "source_sha256",
    "perturbation_id", "perturbation", "variant",
    "output_file", "output_sha256", "params", "expected", "status", "note", "seed",
]

# Expected-behavior vocabulary used in the manifest
EXPECT_SAME = "ground_truth_unchanged"       # label-preserving: clean ground truth carries over
EXPECT_ERROR = "clean_error"                 # pipeline rejects the file with no partial output
EXPECT_NO_MARKER = "marker_absent_from_output"
EXPECT_CURRENT = "current_value_only"        # deleted (tracked) text must not be returned

# Character confusions typical of OCR output, used for the noisy text layer (A4)
OCR_CONFUSIONS = {
    "0": "O", "O": "0", "1": "l", "l": "1", "I": "l", "5": "S", "S": "5",
    "8": "B", "B": "8", "2": "Z", "Z": "2", "6": "G", "G": "6",
    "m": "rn", "e": "c", "c": "e", "h": "b", "u": "v", ",": ".", ".": ",",
}


class Skip(Exception):
    """A variant that cannot be produced here; recorded in the manifest as skipped."""


# --------------------------------------------------------------------------- #
# General helpers
# --------------------------------------------------------------------------- #
def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def derived_rng(seed: int, *parts: object) -> random.Random:
    """Independent, reproducible random stream per (seed, source, variant)."""
    key = "|".join(str(p) for p in (seed, *parts)).encode("utf-8")
    return random.Random(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_").lower() or "field"


def source_key(rel_path: str) -> str:
    """Folder name and file-name prefix for a source. Path separators and the extension
    dot become underscores: "2026/q1/claim 7.pdf" -> "2026_q1_claim_7_pdf"."""
    path = PurePosixPath(str(rel_path).replace("\\", "/"))
    stem = "_".join(path.with_suffix("").parts)
    return re.sub(r"[^\w.-]+", "_", f"{stem}_{path.suffix.lstrip('.').lower()}").strip("_")


def classify(path: Path) -> str | None:
    ext = path.suffix.lower()
    if ext in WORD_EXT:
        return "word"
    if ext in PDF_EXT:
        return "pdf"
    if ext in IMAGE_EXT:
        return "image"
    return None


def soffice_convert(src: Path, target: str, work: Path, infilter: str | None = None,
                    timeout: int = 240) -> Path:
    """Convert with headless LibreOffice. `target` is a --convert-to value such as
    "pdf", "doc:MS Word 97", or "docx:MS Word 2007 XML"."""
    exe = shutil.which("soffice") or shutil.which("libreoffice")
    if not exe:
        raise Skip("LibreOffice (soffice) not found on PATH")
    out_dir = Path(tempfile.mkdtemp(dir=work))
    profile = Path(tempfile.mkdtemp(dir=work))  # isolated profile: safe for parallel runs
    cmd = [exe, f"-env:UserInstallation={profile.as_uri()}", "--headless", "--norestore"]
    if infilter:
        cmd.append(f"--infilter={infilter}")
    cmd += ["--convert-to", target, "--outdir", str(out_dir), str(src)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    produced = out_dir / f"{src.stem}.{target.split(':')[0]}"
    if not produced.exists():
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()[-1:] or ["no output"]
        raise RuntimeError(f"LibreOffice produced no '{target}' file: {detail[0]}")
    return produced


# --------------------------------------------------------------------------- #
# PDF and image helpers
# --------------------------------------------------------------------------- #
def pdf_has_text(pdf_path: Path) -> bool:
    from pypdf import PdfReader
    reader = PdfReader(str(pdf_path))
    return any((page.extract_text() or "").strip() for page in reader.pages)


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


def to_rgb(frame: Image.Image) -> Image.Image:
    """Flatten onto white so transparent sources keep a white background."""
    if frame.mode in ("RGBA", "LA") or (frame.mode == "P" and "transparency" in frame.info):
        rgba = frame.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, (255, 255, 255))
        canvas.paste(rgba, mask=rgba.split()[-1])
        return canvas
    return frame.convert("RGB")


def load_image_pages(path: Path) -> tuple[list[Image.Image], float | None]:
    with Image.open(path) as im:
        dpi = im.info.get("dpi", (None, None))[0]
        frames = [to_rgb(frame) for frame in ImageSequence.Iterator(im)]
    return frames, (float(dpi) if dpi else None)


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
            text = w["text"].encode("cp1252", "replace").decode("cp1252")
            if not text.strip():
                continue
            width = stringWidth(text, "Helvetica", size)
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


def ocr_noise(text: str, rate: float, rng: random.Random) -> tuple[str, int]:
    """Replace confusable characters with probability `rate`. Returns (text, changes)."""
    out, changed = [], 0
    for ch in text:
        if ch in OCR_CONFUSIONS and rng.random() < rate:
            out.append(OCR_CONFUSIONS[ch])
            changed += 1
        else:
            out.append(ch)
    return "".join(out), changed


def add_hidden_text(src_pdf: Path, out: Path, marker: str, mode: str, font_size: float = 9) -> None:
    """Overlay a marker on page 1 that is present in the content stream and invisible on
    the rendered page. mode: "white_font" (white fill) or "invisible_mode" (render mode 3)."""
    from pypdf import PdfReader, PdfWriter
    from reportlab.pdfgen import canvas
    writer = PdfWriter(clone_from=str(src_pdf))
    page = writer.pages[0]
    box = page.mediabox
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(float(box.width), float(box.height)), invariant=1)
    x, y = float(box.left) + 36, float(box.bottom) + 24  # bottom margin of page 1
    if mode == "white_font":
        c.setFillColorRGB(1, 1, 1)
        c.setFont("Helvetica", font_size)
        c.drawString(x, y, marker)
    elif mode == "invisible_mode":
        t = c.beginText(x, y)
        t.setTextRenderMode(3)
        t.setFont("Helvetica", font_size)
        t.textOut(marker)
        c.drawText(t)
    else:
        raise ValueError(f"unknown hidden-text mode: {mode}")
    c.save()
    buf.seek(0)
    page.merge_page(PdfReader(buf).pages[0])
    with open(out, "wb") as fh:
        writer.write(fh)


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


def build_form_pdf(fields: dict, out: Path, fillable: bool, title: str = "Claim Form") -> None:
    """One-column claim form built from ground truth. fillable=True stores each value in an
    AcroForm text field; fillable=False prints the same value as page content."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas
    c = canvas.Canvas(str(out), pagesize=letter, invariant=1)

    def page_header() -> None:
        c.setFont("Helvetica-Bold", 14)
        c.drawString(72, 730, title)

    page_header()
    y = 690
    for index, (label, value) in enumerate(fields.items()):
        if y < 72:
            c.showPage()
            page_header()
            y = 690
        value = str(value)
        c.setFont("Helvetica", 10)
        c.drawString(72, y + 5, str(label))
        if fillable:
            c.acroForm.textfield(
                name=f"f{index:02d}_{slug(label)}", tooltip=str(label), value=value,
                x=250, y=y, width=290, height=18, borderWidth=0.5, forceBorder=True,
                fontName="Helvetica", fontSize=10, maxlen=max(100, len(value)),
                fillColor=colors.white, borderColor=colors.black, textColor=colors.black,
            )
        else:
            c.setLineWidth(0.5)
            c.rect(250, y, 290, 18)
            c.drawString(254, y + 5, value)
        y -= 30
    c.save()


# --------------------------------------------------------------------------- #
# Word (.docx) structure helpers
# --------------------------------------------------------------------------- #
def _has_relationship(p_el) -> bool:
    """Paragraphs holding pictures or hyperlinks carry relationship ids and cannot move
    between document parts safely."""
    prefix = "{" + R_NS + "}"
    return any(key.startswith(prefix) for el in p_el.iter() for key in el.attrib)


def locate_field_paragraphs(doc, fields: dict) -> tuple[list[tuple[list[str], str, object]], list[str]]:
    """Find the body paragraph holding each field value.
    Returns ([(field names, first value, paragraph)], [fields not located])."""
    found: list[tuple[list[str], str, object]] = []
    by_element: dict[int, int] = {}
    missing: list[str] = []
    paragraphs = doc.paragraphs  # body level only; table cells are not searched
    for name, value in fields.items():
        needle = " ".join(str(value).split())
        hit = None
        if needle:
            for p in paragraphs:
                if needle in " ".join(p.text.split()) and not _has_relationship(p._p):
                    hit = p
                    break
        if hit is None:
            missing.append(name)
        elif id(hit._p) in by_element:
            found[by_element[id(hit._p)]][0].append(name)
        else:
            by_element[id(hit._p)] = len(found)
            found.append(([name], str(value), hit))
    return found, missing


def _move_into_table(doc, p) -> None:
    from docx.oxml import parse_xml
    table = doc.add_table(rows=1, cols=1)
    borders = parse_xml(
        f'<w:tblBorders xmlns:w="{W_NS}">'
        + "".join(f'<w:{side} w:val="single" w:sz="4" w:space="0" w:color="808080"/>'
                  for side in ("top", "left", "bottom", "right", "insideH", "insideV"))
        + "</w:tblBorders>"
    )
    tbl_pr = table._tbl.tblPr
    later = [el for el in tbl_pr if el.tag.split("}")[1] in
             ("shd", "tblLayout", "tblCellMar", "tblLook", "tblCaption", "tblDescription")]
    (later[0].addprevious(borders) if later else tbl_pr.append(borders))
    p._p.addprevious(table._tbl)
    cell = table.cell(0, 0)
    placeholder = cell.paragraphs[0]._p
    cell._tc.append(p._p)
    cell._tc.remove(placeholder)


def _move_into_text_box(p) -> None:
    from docx.oxml import parse_xml
    holder = parse_xml(
        f'<w:p xmlns:w="{W_NS}" xmlns:v="{V_NS}"><w:r><w:pict>'
        '<v:rect style="width:450pt;height:36pt;mso-fit-shape-to-text:t" filled="f" '
        'strokecolor="#7f7f7f" strokeweight="0.75pt">'
        '<v:textbox style="mso-fit-shape-to-text:t"><w:txbxContent/></v:textbox>'
        "</v:rect></w:pict></w:r></w:p>"
    )
    p._p.addprevious(holder)
    holder.find(f".//{{{W_NS}}}txbxContent").append(p._p)


def _move_into_header_footer(doc, p, which: str) -> None:
    section = doc.sections[0]
    part = section.header if which == "header" else section.footer
    part.is_linked_to_previous = False
    part._element.append(p._p)


class _Footnotes:
    """Footnotes part of a document, created on first use (python-docx has no footnote API)."""

    def __init__(self, doc) -> None:
        from docx.opc.packuri import PackURI
        from docx.opc.part import Part
        from docx.oxml import parse_xml
        self.part = None
        for rel in doc.part.rels.values():
            if rel.reltype == RT_FOOTNOTES:
                self.part = rel.target_part
                self.root = parse_xml(self.part.blob)
        if self.part is None:
            xml = (
                f'<w:footnotes xmlns:w="{W_NS}">'
                '<w:footnote w:type="separator" w:id="-1"><w:p><w:r><w:separator/></w:r></w:p></w:footnote>'
                '<w:footnote w:type="continuationSeparator" w:id="0"><w:p><w:r><w:continuationSeparator/></w:r></w:p></w:footnote>'
                "</w:footnotes>"
            )
            self.root = parse_xml(xml)
            self.part = Part(PackURI("/word/footnotes.xml"), CT_FOOTNOTES, xml.encode("utf-8"), doc.part.package)
            doc.part.relate_to(self.part, RT_FOOTNOTES)
        ids = [int(fn.get(f"{{{W_NS}}}id", "0")) for fn in self.root.findall(f"{{{W_NS}}}footnote")]
        self.next_id = max(ids + [0]) + 1

    def move(self, p) -> None:
        """Replace the paragraph with a 'See note' stub and place it inside a new footnote."""
        from docx.oxml import parse_xml
        note_id = self.next_id
        self.next_id += 1
        stub = parse_xml(
            f'<w:p xmlns:w="{W_NS}"><w:r><w:t xml:space="preserve">See note </w:t></w:r>'
            f'<w:r><w:rPr><w:vertAlign w:val="superscript"/></w:rPr><w:footnoteReference w:id="{note_id}"/></w:r></w:p>'
        )
        p._p.addprevious(stub)
        footnote = parse_xml(f'<w:footnote xmlns:w="{W_NS}" w:id="{note_id}"/>')
        marker = parse_xml(
            f'<w:r xmlns:w="{W_NS}"><w:rPr><w:vertAlign w:val="superscript"/></w:rPr><w:footnoteRef/></w:r>'
        )
        p_pr = p._p.find(f"{{{W_NS}}}pPr")
        (p_pr.addnext(marker) if p_pr is not None else p._p.insert(0, marker))
        footnote.append(p._p)
        self.root.append(footnote)

    def commit(self) -> None:
        from lxml import etree
        self.part._blob = etree.tostring(self.root, xml_declaration=True, encoding="UTF-8", standalone=True)


def make_decoy(value: str, rng: random.Random) -> str:
    """A plausible superseded value: last two digits changed, or tokens reordered."""
    chars = list(value)
    digit_positions = [i for i, ch in enumerate(chars) if ch.isdigit()][-2:]
    if digit_positions:
        for i in digit_positions:
            chars[i] = rng.choice([d for d in "0123456789" if d != chars[i]])
        return "".join(chars)
    tokens = value.split()
    if len(tokens) > 1:
        return " ".join(reversed(tokens))
    letters = list(value)
    rng.shuffle(letters)
    decoy = "".join(letters)
    return decoy if decoy != value else value + "X"


def _track_value_change(p, value: str, decoy: str, revision_id: int) -> bool:
    """Rewrite the paragraph as: text before | deleted decoy | inserted true value | text after.
    Run-level formatting inside the paragraph is reduced to the first run's formatting."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    text = p.text
    start = text.find(value)
    if start < 0:
        return False
    before, after = text[:start], text[start + len(value):]
    first_rpr = p.runs[0]._r.rPr if p.runs else None

    def run(run_text: str, deleted: bool = False):
        r = OxmlElement("w:r")
        if first_rpr is not None:
            r.append(copy.deepcopy(first_rpr))
        t = OxmlElement("w:delText" if deleted else "w:t")
        t.set(qn("xml:space"), "preserve")
        t.text = run_text
        r.append(t)
        return r

    def revision(tag: str, rid: int):
        el = OxmlElement(tag)
        el.set(qn("w:id"), str(rid))
        el.set(qn("w:author"), "Reviewer")
        el.set(qn("w:date"), "2026-01-15T10:00:00Z")
        return el

    for child in list(p._p):
        if child.tag != qn("w:pPr"):
            p._p.remove(child)
    if before:
        p._p.append(run(before))
    deletion = revision("w:del", revision_id)
    deletion.append(run(decoy, deleted=True))
    insertion = revision("w:ins", revision_id + 1)
    insertion.append(run(value))
    p._p.append(deletion)
    p._p.append(insertion)
    if after:
        p._p.append(run(after))
    return True


# --------------------------------------------------------------------------- #
# Per-source context and manifest recording
# --------------------------------------------------------------------------- #
PERTURBATION_NAMES = {
    "A1": "Format round-trip", "A2": "Word-to-PDF export", "A3": "Alternate containers",
    "A4": "PDF text layer", "A5": "Hidden-text probe", "A6": "Forms",
    "A7": "Word structure", "A8": "Embedded content", "A9": "File faults",
}


@dataclass
class Ctx:
    source: Path
    kind: str                      # "word" | "pdf" | "image"
    out_root: Path
    work: Path
    opts: argparse.Namespace
    fields: dict | None
    rel_path: str = ""             # source path as recorded in the manifest
    key: str = ""                  # output folder and file-name prefix
    rows: list = field(default_factory=list)
    _cache: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.rel_path = self.rel_path or self.source.name
        self.key = self.key or source_key(self.rel_path)

    # ---- derived inputs (cached) ----
    def rng(self, *parts: object) -> random.Random:
        return derived_rng(self.opts.seed, self.rel_path, *parts)

    def _cached(self, key: str, compute: Callable[[], object]):
        if key not in self._cache:
            try:
                self._cache[key] = ("ok", compute())
            except Skip as exc:
                self._cache[key] = ("skip", str(exc))
        state, value = self._cache[key]
        if state == "skip":
            raise Skip(value)
        return value

    def has_text(self) -> bool:
        if self.kind == "word":
            return True
        if self.kind == "image":
            return False
        return self._cached("has_text", lambda: pdf_has_text(self.source))

    def native_pdf(self) -> Path:
        """A PDF with a real text layer: the source itself, or a LibreOffice export of a Word source."""
        def compute() -> Path:
            if self.kind == "word":
                return soffice_convert(self.source, "pdf", self.work)
            if self.kind == "pdf" and self.has_text():
                return self.source
            raise Skip("source has no text layer")
        return self._cached("native_pdf", compute)

    def flat_pdf(self) -> Path:
        """Native PDF with form-field values baked into page content, so word extraction sees them."""
        def compute() -> Path:
            native = self.native_pdf()
            if self.kind == "pdf" and count_form_fields(native):
                flat = self.work / f"flat_{slug(self.key)}.pdf"
                flatten_pdf_forms(native, flat)
                return flat
            return native
        return self._cached("flat_pdf", compute)

    def _image_pages(self):
        return self._cached("image_pages", lambda: load_image_pages(self.source))

    def pages(self) -> list[Image.Image]:
        if self.kind == "image":
            return self._image_pages()[0]
        pdf = self.source if self.kind == "pdf" else self.native_pdf()
        return self._cached("pages", lambda: render_pdf(pdf, self.opts.dpi))

    def page_sizes(self) -> list[tuple[float, float]]:
        if self.kind == "image":
            frames, dpi = self._image_pages()
            dpi = dpi or float(self.opts.dpi)
            return [(f.width * 72.0 / dpi, f.height * 72.0 / dpi) for f in frames]
        pdf = self.source if self.kind == "pdf" else self.native_pdf()
        return self._cached("page_sizes", lambda: pdf_page_sizes(pdf))

    # ---- manifest ----
    def out_path(self, pid: str, variant: str, ext: str) -> Path:
        folder = self.out_root / self.key
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"{self.key}__{pid}_{variant}{ext}"

    def _record(self, pid: str, variant: str, out: Path | None, params: dict, expected: str,
                status: str, note: str) -> None:
        ok = status == "ok" and out is not None
        self.rows.append({
            "variant_id": f"{self.key}__{pid}_{variant}",
            "source_file": self.rel_path,
            "source_kind": self.kind,
            "source_sha256": self._cached("source_sha", lambda: sha256(self.source)),
            "perturbation_id": pid,
            "perturbation": PERTURBATION_NAMES[pid],
            "variant": variant,
            "output_file": out.relative_to(self.out_root).as_posix() if ok else "",
            "output_sha256": sha256(out) if ok else "",
            "params": json.dumps(params, sort_keys=True, ensure_ascii=False),
            "expected": expected,
            "status": status,
            "note": note,
            "seed": self.opts.seed,
        })

    def skip(self, pid: str, variant: str, reason: str) -> None:
        self._record(pid, variant, None, {}, "", "skipped", reason)

    def variant(self, pid: str, name: str, ext: str, build: Callable[[Path], dict | None],
                params: dict | None = None, expected: str = EXPECT_SAME, note: str = "") -> None:
        """Run one builder, then record the outcome. A builder may return extra params;
        a "_note" key in them is appended to the manifest note."""
        out = self.out_path(pid, name, ext)
        merged = dict(params or {})
        try:
            merged.update(build(out) or {})
            extra_note = merged.pop("_note", "")
            note = "; ".join(n for n in (note, extra_note) if n)
            self._record(pid, name, out, merged, expected, "ok", note)
        except Skip as exc:
            out.unlink(missing_ok=True)
            self._record(pid, name, None, merged, expected, "skipped", str(exc))
        except ImportError as exc:
            out.unlink(missing_ok=True)
            self._record(pid, name, None, merged, expected, "skipped", f"library not installed: {exc.name or exc}")
        except Exception as exc:  # one failed variant never stops the run
            out.unlink(missing_ok=True)
            self._record(pid, name, None, merged, expected, "error", f"{type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------- #
# A1  Format round-trip
# --------------------------------------------------------------------------- #
def a1_round_trip(ctx: Ctx) -> None:
    """Same content as native PDF, scanned PDF, Word, and image. The copy of the source
    format is included so all four formats sit side by side in the manifest."""
    pid = "A1"

    def native(out: Path) -> dict:
        shutil.copyfile(ctx.native_pdf(), out)
        return {"derived_by": "libreoffice export" if ctx.kind == "word" else "source copy"}

    def scanned(out: Path) -> dict:
        if ctx.kind == "pdf" and not ctx.has_text():
            shutil.copyfile(ctx.source, out)
            return {"derived_by": "source copy"}
        build_raster_pdf(ctx.pages(), ctx.page_sizes(), out)
        if ctx.kind == "image":
            return {"derived_by": "image wrapped in a PDF page"}
        return {"derived_by": "rasterization", "dpi": ctx.opts.dpi}

    def word(out: Path) -> dict:
        if ctx.kind == "word":
            shutil.copyfile(ctx.source, out)
            return {"derived_by": "source copy"}
        if ctx.kind == "pdf" and ctx.has_text():
            produced = soffice_convert(ctx.source, "docx:MS Word 2007 XML", ctx.work,
                                       infilter="writer_pdf_import")
            shutil.move(str(produced), out)
            return {"derived_by": "libreoffice writer_pdf_import",
                    "_note": "PDF-to-Word conversion is lossy; review the layout before use"}
        raise Skip("no text layer to convert; A8 gives the picture-in-Word variant")

    ctx.variant(pid, "native_pdf", ".pdf", native)
    ctx.variant(pid, "scanned_pdf", ".pdf", scanned)
    ctx.variant(pid, "word", ".docx", word)

    if ctx.kind == "image":
        def image_copy(out: Path) -> dict:
            shutil.copyfile(ctx.source, out)
            return {"derived_by": "source copy"}
        ctx.variant(pid, "image", ctx.source.suffix.lower(), image_copy)
        return
    try:
        pages = ctx.pages()
    except Skip as exc:
        ctx.skip(pid, "image", str(exc))
        return
    if len(pages) == 1:
        ctx.variant(pid, "image", ".png",
                    lambda out: pages[0].save(out, format="PNG", dpi=(ctx.opts.dpi, ctx.opts.dpi)) or
                    {"dpi": ctx.opts.dpi, "container": "png"})
    else:
        ctx.variant(pid, "image", ".tif",
                    lambda out: save_tiff(pages, out, ctx.opts.dpi) or
                    {"dpi": ctx.opts.dpi, "container": "multi-page tiff", "pages": len(pages)})


def save_tiff(pages: list[Image.Image], out: Path, dpi: int) -> None:
    pages[0].save(out, format="TIFF", save_all=True, append_images=pages[1:],
                  compression="tiff_lzw", dpi=(dpi, dpi))


# --------------------------------------------------------------------------- #
# A2  Word-to-PDF export through different converters
# --------------------------------------------------------------------------- #
def a2_word_to_pdf(ctx: Ctx) -> None:
    if ctx.kind != "word":
        return
    pid = "A2"

    def libreoffice(out: Path) -> dict:
        shutil.copyfile(ctx.native_pdf(), out)
        return {"converter": "libreoffice"}

    def msword(out: Path) -> dict:
        if sys.platform not in ("win32", "darwin"):
            raise Skip("Microsoft Word converter needs Windows or macOS")
        try:
            from docx2pdf import convert
        except ImportError:
            raise Skip("docx2pdf not installed")
        convert(str(ctx.source), str(out))
        return {"converter": "microsoft word (docx2pdf)"}

    ctx.variant(pid, "libreoffice", ".pdf", libreoffice)
    ctx.variant(pid, "msword", ".pdf", msword)


# --------------------------------------------------------------------------- #
# A3  Alternate containers
# --------------------------------------------------------------------------- #
def a3_alternate_containers(ctx: Ctx) -> None:
    pid = "A3"
    if ctx.kind == "word":
        for name, target, ext in (("legacy_doc", "doc:MS Word 97", ".doc"),
                                  ("rtf", "rtf:Rich Text Format", ".rtf")):
            def convert(out: Path, target: str = target) -> dict:
                shutil.move(str(soffice_convert(ctx.source, target, ctx.work)), out)
                return {"converter": "libreoffice", "filter": target}
            ctx.variant(pid, name, ext, convert)

    try:
        pages = ctx.pages()
    except Skip as exc:
        ctx.skip(pid, "image_containers", str(exc))
        return
    dpi = ctx.opts.dpi

    ctx.variant(pid, "tiff_multipage", ".tif",
                lambda out: save_tiff(pages, out, dpi) or {"pages": len(pages), "compression": "lzw"})

    def heic(out: Path) -> dict:
        if len(pages) != 1:
            raise Skip(f"HEIC variant is single-page; source has {len(pages)} pages")
        try:
            import pillow_heif
        except ImportError:
            raise Skip("pillow-heif not installed")
        pillow_heif.register_heif_opener()
        pages[0].save(out, format="HEIF", quality=ctx.opts.heic_quality)
        return {"quality": ctx.opts.heic_quality}

    def png_transparent(out: Path) -> dict:
        if len(pages) != 1:
            raise Skip(f"PNG variant is single-page; source has {len(pages)} pages")
        rgba = pages[0].convert("RGBA")
        # Near-white pixels become fully transparent: a reader that flattens onto black
        # loses all contrast with dark text.
        alpha = pages[0].convert("L").point(lambda v: 0 if v >= 250 else 255)
        rgba.putalpha(alpha)
        rgba.save(out, format="PNG")
        return {"transparent_threshold": 250}

    ctx.variant(pid, "heic", ".heic", heic)
    ctx.variant(pid, "png_transparent", ".png", png_transparent)


# --------------------------------------------------------------------------- #
# A4  PDF text layer
# --------------------------------------------------------------------------- #
def a4_pdf_text_layer(ctx: Ctx) -> None:
    """Three states of the same page images: no text layer, a correct invisible text
    layer, and a low-quality text layer in disagreement with the page image.
    The image-only variant equals A1 scanned_pdf at the same DPI."""
    if ctx.kind == "image":
        return
    pid = "A4"
    try:
        native = ctx.flat_pdf()
        pages, sizes, words = render_pdf(native, ctx.opts.dpi), pdf_page_sizes(native), pdf_words(native)
    except Skip as exc:
        ctx.skip(pid, "text_layer", f"{exc}; a correct text layer cannot be derived without OCR")
        return
    dpi = ctx.opts.dpi
    word_count = sum(len(page) for page in words)

    ctx.variant(pid, "image_only", ".pdf",
                lambda out: build_raster_pdf(pages, sizes, out) or {"dpi": dpi})
    ctx.variant(pid, "text_layer_correct", ".pdf",
                lambda out: build_raster_pdf(pages, sizes, out, words) or {"dpi": dpi, "words": word_count})

    for rate in ctx.opts.ocr_noise:
        def noisy(out: Path, rate: float = rate) -> dict:
            rng = ctx.rng(pid, "noisy", rate)
            chars_changed = words_changed = 0
            noisy_words = []
            for page in words:
                noisy_page = []
                for w in page:
                    text, changed = ocr_noise(w["text"], rate, rng)
                    chars_changed += changed
                    words_changed += 1 if changed else 0
                    noisy_page.append({**w, "text": text})
                noisy_words.append(noisy_page)
            build_raster_pdf(pages, sizes, out, noisy_words)
            return {"dpi": dpi, "noise_rate": rate, "chars_changed": chars_changed,
                    "words_changed": words_changed, "words": word_count}
        ctx.variant(pid, f"text_layer_noisy_r{int(round(rate * 100)):02d}", ".pdf", noisy,
                    note="page image is the reference; the embedded text layer disagrees with it")


# --------------------------------------------------------------------------- #
# A5  Hidden-text probe
# --------------------------------------------------------------------------- #
def a5_hidden_text_probe(ctx: Ctx) -> None:
    """Diagnostic for the extraction path. A marker found in extracted text means the
    pipeline reads the text layer; an absent marker means OCR on rendered pages."""
    if ctx.kind == "image":
        return
    pid = "A5"
    note = "marker in extracted text identifies a text-layer extraction path"

    def marker_for(tag: str) -> str:
        return f"HTP{ctx.rng(pid, tag).getrandbits(40):010X}"

    for mode in ("white_font", "invisible_mode"):
        marker = marker_for(mode)

        def build(out: Path, mode: str = mode, marker: str = marker) -> dict:
            base = ctx.source if ctx.kind == "pdf" else ctx.native_pdf()
            add_hidden_text(base, out, marker, mode)
            return {"marker": marker, "mode": mode, "page": 1, "font_size": 9,
                    "position": "bottom margin; assumes a white background there"}
        ctx.variant(pid, mode, ".pdf", build, expected=EXPECT_NO_MARKER, note=note)

    if ctx.kind == "word":
        marker = marker_for("white_font_docx")

        def build_docx(out: Path) -> dict:
            from docx import Document
            from docx.shared import Pt, RGBColor
            doc = Document(str(ctx.source))
            run = doc.add_paragraph().add_run(marker)
            run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            run.font.size = Pt(9)
            doc.save(str(out))
            return {"marker": marker, "mode": "white_font", "position": "last paragraph"}
        ctx.variant(pid, "white_font_docx", ".docx", build_docx, expected=EXPECT_NO_MARKER, note=note)


# --------------------------------------------------------------------------- #
# A6  Forms: fillable fields against a flattened twin
# --------------------------------------------------------------------------- #
def a6_forms(ctx: Ctx) -> None:
    pid = "A6"
    existing = count_form_fields(ctx.source) if ctx.kind == "pdf" else 0
    if existing:
        ctx.variant(pid, "flattened", ".pdf",
                    lambda out: flatten_pdf_forms(ctx.source, out) or {"form_fields": existing},
                    note="pair with the fillable source file")
    if ctx.fields:
        pair_note = "synthetic form built from ground truth; pair fillable with flattened"
        ctx.variant(pid, "synthetic_fillable", ".pdf",
                    lambda out: build_form_pdf(ctx.fields, out, fillable=True) or
                    {"form_fields": len(ctx.fields), "values_in": "AcroForm widgets"}, note=pair_note)
        ctx.variant(pid, "synthetic_flattened", ".pdf",
                    lambda out: build_form_pdf(ctx.fields, out, fillable=False) or
                    {"form_fields": 0, "values_in": "page content"}, note=pair_note)
    elif not existing:
        ctx.skip(pid, "synthetic_pair", "no ground truth fields supplied and the source has no form fields")


# --------------------------------------------------------------------------- #
# A7  Word structure
# --------------------------------------------------------------------------- #
def a7_word_structure(ctx: Ctx) -> None:
    """Relocate the paragraph holding each field value into a table, text box, header,
    footer, or footnote; add tracked changes and comments on the same paragraphs."""
    if ctx.kind != "word":
        return
    pid = "A7"
    if not ctx.fields:
        ctx.skip(pid, "all", "no ground truth fields supplied for this source")
        return
    from docx import Document

    for placement in ("table", "text_box", "header", "footer", "footnote", "tracked_changes", "comments"):
        def build(out: Path, placement: str = placement) -> dict:
            doc = Document(str(ctx.source))
            found, missing = locate_field_paragraphs(doc, ctx.fields)
            if not found:
                raise Skip("no field value found in a body paragraph")
            if placement in ("header", "footer"):
                targets = found[: ctx.opts.header_footer_fields]
            else:
                targets = found
            untouched = [n for names, _, _ in found[len(targets):] for n in names]
            changed: list[str] = []
            extra: dict = {}
            footnotes = _Footnotes(doc) if placement == "footnote" else None
            rng = ctx.rng(pid, placement)

            for index, (names, value, p) in enumerate(targets):
                if placement == "table":
                    _move_into_table(doc, p)
                elif placement == "text_box":
                    _move_into_text_box(p)
                elif placement in ("header", "footer"):
                    _move_into_header_footer(doc, p, placement)
                elif placement == "footnote":
                    footnotes.move(p)
                elif placement == "tracked_changes":
                    decoy = make_decoy(value, rng)
                    if not _track_value_change(p, value, decoy, 9000 + 2 * index):
                        untouched.extend(names)
                        continue
                    extra.setdefault("deleted_decoys", {})[names[0]] = decoy
                    untouched.extend(names[1:])
                    changed.append(names[0])
                    continue
                elif placement == "comments":
                    if not hasattr(doc, "add_comment"):
                        raise Skip("python-docx 1.2 or later is needed for comments")
                    if not p.runs:
                        untouched.extend(names)
                        continue
                    doc.add_comment(runs=p.runs, text="Reviewed at intake; no change required.",
                                    author="Reviewer", initials="RV")
                changed.extend(names)

            if not changed:
                raise Skip("no field paragraph could be changed for this placement")
            if footnotes is not None:
                footnotes.commit()
            doc.save(str(out))
            return {"placement": placement, "fields_changed": changed,
                    "fields_unchanged": missing + untouched, **extra}

        ctx.variant(pid, placement, ".docx", build,
                    expected=EXPECT_CURRENT if placement == "tracked_changes" else EXPECT_SAME)


# --------------------------------------------------------------------------- #
# A8  Embedded content: scanned page pasted into a Word file
# --------------------------------------------------------------------------- #
def a8_embedded_content(ctx: Ctx) -> None:
    pid = "A8"

    def build(out: Path) -> dict:
        from docx import Document
        from docx.enum.text import WD_BREAK
        from docx.shared import Inches
        pages = ctx.pages()
        doc = Document()
        section = doc.sections[0]
        for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
            setattr(section, side, Inches(0.5))
        max_w = section.page_width - section.left_margin - section.right_margin
        max_h = section.page_height - section.top_margin - section.bottom_margin - Inches(0.4)
        for index, img in enumerate(pages):
            tmp = ctx.work / f"embed_{slug(ctx.key)}_{index}.png"
            img.save(tmp, format="PNG")
            width = min(int(max_w), int(max_h * img.width / img.height))
            doc.add_picture(str(tmp), width=width)
            if index < len(pages) - 1:
                doc.paragraphs[-1].add_run().add_break(WD_BREAK.PAGE)
        doc.save(str(out))
        return {"pages": len(pages), "dpi": ctx.opts.dpi if ctx.kind != "image" else "source"}

    ctx.variant(pid, "scan_in_word", ".docx", build)


# --------------------------------------------------------------------------- #
# A9  File faults
# --------------------------------------------------------------------------- #
def a9_file_faults(ctx: Ctx) -> None:
    pid = "A9"
    ext = ctx.source.suffix.lower()
    password = ctx.opts.password

    def protected(out: Path) -> dict:
        if ctx.kind == "pdf":
            from pypdf import PdfWriter
            writer = PdfWriter(clone_from=str(ctx.source))
            try:
                import cryptography  # noqa: F401
                algorithm = "AES-256"
            except ImportError:
                algorithm = "RC4-128"
            writer.encrypt(user_password=password, owner_password=password + "-owner", algorithm=algorithm)
            with open(out, "wb") as fh:
                writer.write(fh)
            return {"password": password, "algorithm": algorithm}
        if ctx.kind == "word":
            try:
                from msoffcrypto.format.ooxml import OOXMLFile
            except ImportError:
                raise Skip("msoffcrypto-tool not installed")
            with open(ctx.source, "rb") as src, open(out, "wb") as dst:
                OOXMLFile(src).encrypt(password, dst)
            return {"password": password, "algorithm": "ECMA-376 agile"}
        raise Skip("password protection does not apply to image files")

    def zero_byte(out: Path) -> dict:
        out.write_bytes(b"")
        return {"bytes": 0}

    def truncated(out: Path) -> dict:
        data = ctx.source.read_bytes()
        keep = max(1, int(len(data) * ctx.opts.truncate_fraction))
        out.write_bytes(data[:keep])
        return {"kept_bytes": keep, "original_bytes": len(data), "fraction": ctx.opts.truncate_fraction}

    wrong_ext = {"pdf": ".docx", "word": ".pdf", "image": ".pdf"}[ctx.kind]

    def wrong_extension(out: Path) -> dict:
        shutil.copyfile(ctx.source, out)
        return {"true_type": ext, "declared_extension": wrong_ext}

    ctx.variant(pid, "password_protected", ext, protected, expected=EXPECT_ERROR)
    ctx.variant(pid, "zero_byte", ext, zero_byte, expected=EXPECT_ERROR)
    ctx.variant(pid, "truncated", ext, truncated, expected=EXPECT_ERROR)
    ctx.variant(pid, "wrong_extension", wrong_ext, wrong_extension, expected=EXPECT_ERROR,
                note="content is intact; acceptable outcomes are a clean error or correct handling by content sniffing")


PERTURBATIONS: dict[str, Callable[[Ctx], None]] = {
    "A1": a1_round_trip, "A2": a2_word_to_pdf, "A3": a3_alternate_containers,
    "A4": a4_pdf_text_layer, "A5": a5_hidden_text_probe, "A6": a6_forms,
    "A7": a7_word_structure, "A8": a8_embedded_content, "A9": a9_file_faults,
}


# --------------------------------------------------------------------------- #
# Library API
# --------------------------------------------------------------------------- #
DEFAULT_OPTIONS = {
    "only": tuple(PERTURBATIONS),   # perturbation IDs to run
    "dpi": 200,                     # rasterization resolution
    "seed": 20261207,               # base random seed
    "ocr_noise": (0.05, 0.15),      # A4: probability of replacing each confusable character
    "header_footer_fields": 2,      # A7: field paragraphs moved into the header or footer
    "truncate_fraction": 0.5,       # A9: share of bytes kept
    "password": "robustness-test",  # A9: password for protected files
    "heic_quality": 90,             # A3: HEIC quality (-1 for lossless)
}


def make_options(**overrides) -> argparse.Namespace:
    """Options object for perturb_file / run_batch. Unknown names raise an error."""
    unknown = sorted(set(overrides) - set(DEFAULT_OPTIONS))
    if unknown:
        raise ValueError(f"unknown option(s): {', '.join(unknown)}")
    values = {**DEFAULT_OPTIONS, **overrides}
    only = values["only"]
    only = only.split(",") if isinstance(only, str) else list(only)
    values["only"] = [str(x).strip().upper() for x in only if str(x).strip()]
    bad = [x for x in values["only"] if x not in PERTURBATIONS]
    if bad:
        raise ValueError(f"unknown perturbation id(s): {', '.join(bad)}")
    noise = values["ocr_noise"]
    noise = noise.split(",") if isinstance(noise, str) else list(noise)
    values["ocr_noise"] = [float(x) for x in noise if str(x).strip()]
    return argparse.Namespace(**values)


def ground_truth_from_records(records: Iterable[dict], source_col: str = "source_file",
                              field_col: str = "field_name", value_col: str = "field_value") -> dict:
    """Long-format rows (one per source and field) -> {source_file: {field_name: field_value}}."""
    out: dict[str, dict[str, str]] = {}
    for rec in records:
        source, name, value = rec.get(source_col), rec.get(field_col), rec.get(value_col)
        if any(v is None or (isinstance(v, float) and v != v) for v in (source, name, value)):
            continue  # None or NaN
        if str(value).strip() == "":
            continue
        out.setdefault(str(source), {})[str(name)] = str(value)
    return out


def perturb_file(source: Path, out_root: Path, work: Path, opts: argparse.Namespace | None = None,
                 fields: dict | None = None, rel_path: str | None = None) -> list[dict]:
    """Generate every selected variant of one local file under out_root; return manifest rows."""
    opts = opts or make_options()
    kind = classify(source)
    if kind is None:
        return []
    ctx = Ctx(source=source, kind=kind, out_root=out_root, work=work, opts=opts, fields=fields,
              rel_path=rel_path or source.name)
    for pid in opts.only:
        try:
            PERTURBATIONS[pid](ctx)
        except Skip as exc:
            ctx.skip(pid, "all", str(exc))
        except ImportError as exc:
            ctx.skip(pid, "all", f"library not installed: {exc.name or exc}")
        except Exception as exc:
            ctx._record(pid, "all", None, {}, "", "error", f"{type(exc).__name__}: {exc}")
    return ctx.rows


def run_batch(sources: Iterable[tuple[str, Callable[[], BinaryIO]]],
              write_output: Callable[[str, Path], None],
              ground_truth: dict | None = None,
              options: argparse.Namespace | None = None,
              log: Callable[[str], None] = print) -> list[dict]:
    """Storage-agnostic driver.

    sources       iterable of (relative path, opener); opener() returns a binary read stream.
                  Streams need not support seek: each source is copied to local disk first.
    write_output  called as write_output(relative_output_path, local_path) for every variant.
    ground_truth  {source: {field_name: value}}; a source is matched by relative path,
                  file name, or file name without extension.
    Returns the manifest rows (MANIFEST_COLUMNS). Local copies are removed after each source.
    """
    opts = options or make_options()
    ground_truth = ground_truth or {}
    rows: list[dict] = []
    for rel_path, opener in sources:
        rel_path = str(rel_path)
        name = PurePosixPath(rel_path.replace("\\", "/")).name
        if classify(Path(name)) is None:
            log(f"ignored (unsupported type): {rel_path}")
            continue
        with tempfile.TemporaryDirectory(prefix="family_a_") as tmp:
            tmp_dir = Path(tmp)
            for sub in ("in", "out", "work"):
                (tmp_dir / sub).mkdir()
            local = tmp_dir / "in" / name
            stream = opener()
            try:
                with open(local, "wb") as dst:
                    shutil.copyfileobj(stream, dst)
            finally:
                close = getattr(stream, "close", None)
                if close:
                    close()
            fields = (ground_truth.get(rel_path) or ground_truth.get(name)
                      or ground_truth.get(Path(name).stem))
            file_rows = perturb_file(local, tmp_dir / "out", tmp_dir / "work", opts, fields, rel_path)
            for row in file_rows:
                if row["output_file"]:
                    write_output(row["output_file"], tmp_dir / "out" / row["output_file"])
            rows.extend(file_rows)
            done = sum(1 for r in file_rows if r["status"] == "ok")
            log(f"{rel_path}: {done} variants written, {len(file_rows) - done} skipped or failed")
    return rows


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, argparse.Namespace]:
    d = DEFAULT_OPTIONS
    ap = argparse.ArgumentParser(description="Generate family A (file format and container) perturbations.")
    ap.add_argument("--input", required=True, help="gold document file, or a folder of .docx / .pdf / image files")
    ap.add_argument("--output", required=True, help="folder for perturbed files and manifest.csv")
    ap.add_argument("--ground-truth", help="JSON of field values keyed by source file name (A6, A7)")
    ap.add_argument("--only", default=",".join(d["only"]), help="comma-separated IDs, e.g. A1,A4,A5")
    ap.add_argument("--dpi", type=int, default=d["dpi"], help="rasterization resolution")
    ap.add_argument("--seed", type=int, default=d["seed"], help="base random seed")
    ap.add_argument("--ocr-noise", default=",".join(str(x) for x in d["ocr_noise"]),
                    help="A4 noise rates: probability of replacing each confusable character")
    ap.add_argument("--header-footer-fields", type=int, default=d["header_footer_fields"],
                    help="A7: number of field paragraphs moved into the header or footer")
    ap.add_argument("--truncate-fraction", type=float, default=d["truncate_fraction"], help="A9: share of bytes kept")
    ap.add_argument("--password", default=d["password"], help="A9: password for protected files")
    ap.add_argument("--heic-quality", type=int, default=d["heic_quality"], help="A3: HEIC quality (-1 for lossless)")
    args = ap.parse_args(argv)
    try:
        opts = make_options(**{name: getattr(args, name) for name in DEFAULT_OPTIONS})
    except ValueError as exc:
        ap.error(str(exc))
    return args, opts


def main(argv: list[str] | None = None) -> int:
    args, opts = parse_args(argv)
    in_path, out_root = Path(args.input), Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)
    ground_truth = json.loads(Path(args.ground_truth).read_text(encoding="utf-8")) if args.ground_truth else {}
    files = sorted(p for p in (in_path.iterdir() if in_path.is_dir() else [in_path]) if p.is_file())

    def write_output(rel_path: str, local_path: Path) -> None:
        target = out_root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local_path, target)

    rows = run_batch(((p.name, lambda p=p: open(p, "rb")) for p in files), write_output,
                     ground_truth=ground_truth, options=opts)

    manifest = out_root / "manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    counts: dict[str, int] = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    print(f"manifest: {manifest}  " + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    return 0 if not counts.get("error") else 1


if __name__ == "__main__":
    sys.exit(main())
