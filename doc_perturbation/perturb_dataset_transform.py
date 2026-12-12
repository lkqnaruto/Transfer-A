"""Foundry transform: perturb every PDF and image held as raw files in a dataset.

Input  : SOURCE     dataset of raw files (no schema needed): the original documents
Outputs: PERTURBED  dataset of raw files: one per document x perturbation x level x variant
         MANIFEST   table, one row per case: join it to ground truth by source_path when scoring

Setup
  1. Put this file and doc_perturb.py in the same package of the code repository.
  2. Add the libraries: opencv (the headless build is enough), pillow, numpy, pandas, pypdfium2.
  3. Set the three dataset paths below.

Single-node transform: the work is image processing on one machine, so Spark adds nothing.
"""
import logging

import pandas as pd
from transforms.api import Input, Output, transform

from . import doc_perturb as dp

log = logging.getLogger(__name__)

SOURCE = "/Project/folder/source_documents"
PERTURBED = "/Project/folder/perturbed_documents"
MANIFEST = "/Project/folder/perturbation_manifest"

CFG = dp.Config(seed=20261211)       # out_format="auto": PDF in -> PDF out, image in -> PNG out
PERTURBATIONS = None                 # None = every row of the table, or e.g. ["skew_rotation", "watermark"]
LEVELS = (1, 2, 3)
EXTENSIONS = (".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")


def manifest_frame(rows):
    df = pd.DataFrame(rows, columns=dp.MANIFEST_COLUMNS)
    types = {c: "string" for c in dp.MANIFEST_COLUMNS}
    types.update({"level": "int64", "pages": "int64", "seed": "int64",
                  "source_dpi": "float64", "output_dpi": "float64"})
    return df.astype(types)


@transform.using(
    source=Input(SOURCE),
    perturbed=Output(PERTURBED),
    manifest=Output(MANIFEST),
)
def perturb_documents(source, perturbed, manifest):
    in_fs, out_fs = source.filesystem(), perturbed.filesystem()
    rows, written, failed = [], 0, 0
    for item in in_fs.ls():
        if not item.path.lower().endswith(EXTENSIONS):
            continue
        try:
            with in_fs.open(item.path, "rb") as fh:
                data = fh.read()
            for res in dp.perturb_document(data, item.path, CFG, PERTURBATIONS, LEVELS):
                if res.data is not None:
                    with out_fs.open(res.output_path, "wb") as oh:
                        oh.write(res.data)
                    written += 1
                rows.append(res.meta)
        except Exception as err:                 # an unreadable file is recorded, and the build carries on
            log.exception("could not process %s", item.path)
            rows.append(dp.failure_row(item.path, CFG, err))
            failed += 1
    log.info("wrote %d perturbed files; %d source files failed", written, failed)
    manifest.write_table(manifest_frame(rows))
