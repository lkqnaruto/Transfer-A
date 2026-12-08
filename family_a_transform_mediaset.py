"""Foundry transform: family A perturbations over a media set of gold claim documents.

Use this file instead of family_a_transform.py when the gold documents live in a media
set. Only the input side differs: items are listed and read through the media set API.
Perturbed files go to a dataset of raw files, not a media set, because the variants mix
formats (PDF, Word, TIFF, HEIC) and include deliberately broken files.

Setup in the code repository
    1. Same placement and libraries as family_a_transform.py, plus the transforms-media library.
    2. Set the four paths below, then build.

This is a Spark transform (the media set read calls are documented for the Spark API). All
work runs on the driver, one document at a time. LibreOffice is not available here, so the
conversion-dependent variants are recorded as "skipped" (see family_a_transform.py).
"""
import shutil

from pyspark.sql import types as T
from transforms.api import Input, Output, transform
from transforms.mediasets import MediaSetInput

from myproject import family_a_perturbations as fa

GOLD_MEDIA_SET = "/Claims/robustness/gold_documents_media_set"   # input: media set
GROUND_TRUTH = "/Claims/robustness/gold_ground_truth"            # input: table source_file | field_name | field_value
PERTURBED_FILES = "/Claims/robustness/family_a_perturbed_files"  # output: dataset of raw files
MANIFEST = "/Claims/robustness/family_a_manifest"                # output: table

OPTIONS = fa.make_options(dpi=200, seed=20261207)

MANIFEST_SCHEMA = T.StructType([
    T.StructField(col, T.LongType() if col == "seed" else T.StringType(), False)
    for col in fa.MANIFEST_COLUMNS
])


@transform.spark.using(
    gold=MediaSetInput(GOLD_MEDIA_SET),
    ground_truth=Input(GROUND_TRUTH),
    perturbed=Output(PERTURBED_FILES),
    manifest=Output(MANIFEST),
)
def family_a_from_media_set(ctx, gold, ground_truth, perturbed, manifest):
    listing = gold.list_media_items_by_path_with_media_reference(ctx)
    paths = sorted(row["path"] for row in listing.select("path").collect())
    out_fs = perturbed.filesystem()

    def sources():
        # The item path is the source name; its extension decides the file type.
        for path in paths:
            yield path, (lambda item=path: gold.get_media_item_by_path(item))

    def write_output(rel_path, local_path):
        with open(local_path, "rb") as src, out_fs.open(rel_path, "wb") as dst:
            shutil.copyfileobj(src, dst)

    truth = fa.ground_truth_from_records(row.asDict() for row in ground_truth.dataframe().collect())
    rows = fa.run_batch(sources(), write_output, ground_truth=truth, options=OPTIONS)
    data = [tuple(row[col] for col in fa.MANIFEST_COLUMNS) for row in rows]
    manifest.write_dataframe(ctx.spark_session.createDataFrame(data, MANIFEST_SCHEMA))
