"""Foundry transform: family A perturbations over a dataset of gold claim files.

Reads raw files (.docx, .pdf, images) from a dataset, writes every perturbed variant
to an output dataset of raw files, and writes the manifest as a table.

Setup in the code repository
    1. Place family_a_perturbations.py at  transforms-python/src/myproject/
       and this file at                    transforms-python/src/myproject/datasets/
       (adjust the import below if the package is not named "myproject").
    2. Add the libraries from the Libraries panel:
           pypdfium2, pypdf, reportlab, pdfplumber, pillow, python-docx
           optional: pillow-heif, msoffcrypto-tool, cryptography
       A library missing from the environment gives "skipped" manifest rows, not a failed build.
    3. Set the four dataset paths below, then build. Both outputs are created by the build.

Decorator
    @transform.using is the single-node (lightweight) API. A repository on an older
    transforms version uses  @lightweight  stacked on  @transform(...)  with the same arguments.

LibreOffice
    Word-to-PDF, PDF-to-Word, .doc, and .rtf conversions call LibreOffice (soffice). Without
    it on PATH, the conversion-dependent variants of Word sources (most of A1-A5, and A8) are
    recorded as "skipped"; A6, A7, and A9 still run, and PDF and image sources lose only the
    PDF-to-Word variant. To enable the conversions, run the transform in a container
    image that includes LibreOffice (bring-your-own-container), replacing .with_resources(...):

        @transform.using(...).with_container(container_image="family-a-libreoffice", container_tag="0.0.1")

    Dockerfile sketch (not built or tested here; image requirements: linux/amd64, user id 5001):

        FROM ubuntu:jammy
        RUN apt-get update && apt-get install -y --no-install-recommends \
                libreoffice-writer libreoffice-pdfimport fonts-liberation \
            && rm -rf /var/lib/apt/lists/*
        RUN useradd --uid 5001 --create-home user
        USER 5001

Ground truth input (used by A6 and A7): a table with one row per source and field,
    columns  source_file | field_name | field_value
    where source_file is the file path inside the gold dataset (or the bare file name).
    Without such a table, delete the ground_truth input, its function argument, and pass
    ground_truth=None to run_batch.
"""
import shutil

import pandas as pd
from transforms.api import Input, Output, transform

from myproject import family_a_perturbations as fa

GOLD_FILES = "/Claims/robustness/gold_documents"                # input: dataset of raw files
GROUND_TRUTH = "/Claims/robustness/gold_ground_truth"           # input: table (see docstring)
PERTURBED_FILES = "/Claims/robustness/family_a_perturbed_files"  # output: dataset of raw files
MANIFEST = "/Claims/robustness/family_a_manifest"               # output: table

# Any option of fa.DEFAULT_OPTIONS can be set here, e.g. only=("A1", "A4", "A5").
OPTIONS = fa.make_options(dpi=200, seed=20261207)


def manifest_frame(rows: list) -> pd.DataFrame:
    """Manifest rows as a typed table; an empty run still yields the full schema."""
    frame = pd.DataFrame(rows, columns=fa.MANIFEST_COLUMNS)
    frame = frame.astype({col: "string" for col in fa.MANIFEST_COLUMNS if col != "seed"})
    frame["seed"] = frame["seed"].astype("int64")
    return frame


@transform.using(
    gold=Input(GOLD_FILES),
    ground_truth=Input(GROUND_TRUTH),
    perturbed=Output(PERTURBED_FILES),
    manifest=Output(MANIFEST),
).with_resources(cpu_cores=4, memory_gb=16)
def family_a(gold, ground_truth, perturbed, manifest):
    in_fs = gold.filesystem()
    out_fs = perturbed.filesystem()

    def sources():
        # Dataset streams have no seek; run_batch copies each file to local disk first.
        for status in in_fs.ls():
            yield status.path, (lambda path=status.path: in_fs.open(path, "rb"))

    def write_output(rel_path, local_path):
        with open(local_path, "rb") as src, out_fs.open(rel_path, "wb") as dst:
            shutil.copyfileobj(src, dst)

    truth = fa.ground_truth_from_records(ground_truth.pandas().to_dict("records"))
    rows = fa.run_batch(sources(), write_output, ground_truth=truth, options=OPTIONS)
    manifest.write_table(manifest_frame(rows))
