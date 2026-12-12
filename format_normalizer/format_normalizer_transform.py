"""Foundry transform: convert each file of a dataset into every supported format.

Reads raw files from a dataset, converts each one with format_normalizer, writes the
converted files to an output dataset of raw files, and writes the manifest as a table.

Formats (each one is an input format and an output format)
    PDF               native, searchable, scanned, fillable form
    Word, rich text   .docx, .docm, .doc, .rtf
    Text, markup      .txt, .log, .md, .html
    Images            .jpg, .jpeg, .png, .tif, .tiff, .heic, .heif

One input gives 19 manifest rows, one per output format. A format that cannot be produced
has status "unsupported" and the reason; it never fails the build:
    .doc output from another format           needs LibreOffice or Microsoft Word
    native PDF, searchable PDF, fillable PDF, .txt, .log, .md from an image or a scanned PDF
                                              needs an OCR engine
    fillable PDF from a text with no label and value pair
                                              a form needs at least one field
Inputs in any other format give one "unsupported" row.

Fillable PDF forms
    As an input: the fillable output is a copy with its fields intact; every other output is
    made from the flattened pages, so the field values are part of the pictures and the text.
    As an output from another format: the values found by rule ('Label: value' lines, label and
    value in two aligned columns, 'Label | value' rows) leave the page content and become the
    values of text fields at the same place. The manifest column details lists every label and
    value moved into a field (key "fields"), for comparison with the ground truth.

Setup in the code repository
    1. Place format_normalizer.py at  transforms-python/src/myproject/
       and this file at               transforms-python/src/myproject/datasets/
       (adjust the import below if the package is not named "myproject").
    2. Add the libraries from the Libraries panel:
           pypdfium2, pypdf, pdfplumber, reportlab, pillow, python-docx
           optional: pillow-heif (.heic / .heif in and out), olefile (.doc input),
                     cryptography (AES-protected PDFs)
       A missing optional library gives "unsupported" manifest rows naming the library.
    3. Set the three dataset paths below, then build. Both outputs are created by the build.

No external program is used: the conversions are pure Python and run on the Linux
transform image as it is. @transform.using is the single-node (lightweight) API; a
repository on an older transforms version uses @lightweight stacked on @transform(...).

Output layout: one folder per source file, named from the source path and extension:
    claims/claim_001.docx -> claims_claim_001_docx/claims_claim_001_docx.native.pdf
                             claims_claim_001_docx/claims_claim_001_docx.searchable.pdf
                             claims_claim_001_docx/claims_claim_001_docx.scanned.pdf
                             claims_claim_001_docx/claims_claim_001_docx.fillable.pdf
                             claims_claim_001_docx/claims_claim_001_docx.docx   (and so on)
Single-page image formats (.jpg, .jpeg, .png, .heic, .heif) give one file per page for a
multi-page source (..._p001.jpg); the manifest column output_files lists all of them.

Sizing: page pictures are held in memory, about 11 MB per letter-size page at 200 DPI,
twice that while a multi-page TIFF is written. Output volume is roughly 19 files per input.
"""
import shutil

import pandas as pd
from transforms.api import Input, Output, transform

from myproject import format_normalizer as fn

SOURCE_FILES = "/Claims/intake/raw_documents"                 # input: dataset of raw files
CONVERTED_FILES = "/Claims/intake/converted_documents"        # output: dataset of raw files
MANIFEST = "/Claims/intake/conversion_manifest"               # output: table

# Default: every format. Any option of fn.DEFAULT_OPTIONS can be set here, for example:
#   targets=("pdf_native", "pdf_searchable", "pdf_scanned", "pdf_fillable", "png")   a subset of formats
#   dpi=300                                                                  sharper page pictures
# Keep real passwords out of the repository; pass them from a restricted source if needed.
OPTIONS = fn.make_options()


def manifest_frame(rows: list) -> pd.DataFrame:
    """Manifest rows as a typed table; an empty run still yields the full schema."""
    frame = pd.DataFrame(rows, columns=fn.MANIFEST_COLUMNS)
    frame = frame.astype({c: "string" for c in fn.MANIFEST_COLUMNS if c != "pages"})
    frame["pages"] = frame["pages"].astype("int64")
    return frame


@transform.using(
    source=Input(SOURCE_FILES),
    converted=Output(CONVERTED_FILES),
    manifest=Output(MANIFEST),
).with_resources(cpu_cores=4, memory_gb=16)
def convert_documents(source, converted, manifest):
    in_fs = source.filesystem()
    out_fs = converted.filesystem()

    def sources():
        # Dataset streams have no seek; run_batch copies each file to local disk first.
        for status in in_fs.ls():
            yield status.path, (lambda path=status.path: in_fs.open(path, "rb"))

    def write_output(rel_path, local_path):
        with open(local_path, "rb") as src, out_fs.open(rel_path, "wb") as dst:
            shutil.copyfileobj(src, dst)

    rows = fn.run_batch(sources(), write_output, options=OPTIONS)
    manifest.write_table(manifest_frame(rows))
