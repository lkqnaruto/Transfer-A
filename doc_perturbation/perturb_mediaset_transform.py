"""Foundry transform: perturb every item of a media set.

Use this variant when the documents live in a media set instead of a dataset of raw files.

Input  : SOURCE     media set of PDFs or of images
Outputs: PERTURBED  media set: one item per document x perturbation x level x variant
         MANIFEST   table, one row per case: join it to ground truth by source_path when scoring

Setup
  1. Put this file and doc_perturb.py in the same package of the code repository.
  2. Add the libraries: transforms-media, opencv (headless is enough), pillow, numpy, pypdfium2.
  3. Set the three paths below. The output media set needs a schema matching the files written:
     a document set for PDF sources (PDF in -> PDF out), an image set for image sources (PNG out).
     Set out_format="same" in CFG when the image set only admits the source format.

The loop runs on the Spark driver. Give the driver enough memory for one document at 300 DPI
(about 25 MB per Letter page, twice while a page is being written).
"""
import io
import logging

from pyspark.sql import types as T
from transforms.api import Output, transform
from transforms.mediasets import MediaSetInput, MediaSetOutput

from . import doc_perturb as dp

log = logging.getLogger(__name__)

SOURCE = "/Project/folder/source_media_set"
PERTURBED = "/Project/folder/perturbed_media_set"
MANIFEST = "/Project/folder/perturbation_manifest"

CFG = dp.Config(seed=20261211)
PERTURBATIONS = None                 # None = every row of the table
LEVELS = (1, 2, 3)

_NUMERIC = {"level": T.IntegerType(), "pages": T.IntegerType(), "seed": T.LongType(),
            "source_dpi": T.DoubleType(), "output_dpi": T.DoubleType()}
MANIFEST_SCHEMA = T.StructType([T.StructField(c, _NUMERIC.get(c, T.StringType()), True)
                                for c in dp.MANIFEST_COLUMNS])


@transform.spark.using(
    source=MediaSetInput(SOURCE),
    perturbed=MediaSetOutput(PERTURBED),
    manifest=Output(MANIFEST),
)
def perturb_media(ctx, source, perturbed, manifest):
    listing = source.list_media_items_by_path_with_media_reference(ctx).select("path").collect()
    rows, written, failed = [], 0, 0
    for row in listing:
        path = row["path"]
        try:
            data = source.get_media_item_by_path(path).read()
            for res in dp.perturb_document(data, path, CFG, PERTURBATIONS, LEVELS):
                if res.data is not None:
                    perturbed.put_media_item(io.BytesIO(res.data), res.output_path)
                    written += 1
                rows.append(res.meta)
        except Exception as err:                 # an unreadable item is recorded, and the build carries on
            log.exception("could not process %s", path)
            rows.append(dp.failure_row(path, CFG, err))
            failed += 1
    log.info("wrote %d perturbed items; %d source items failed", written, failed)
    records = [tuple(r[c] for c in dp.MANIFEST_COLUMNS) for r in rows]
    manifest.write_dataframe(ctx.spark_session.createDataFrame(records, MANIFEST_SCHEMA))
