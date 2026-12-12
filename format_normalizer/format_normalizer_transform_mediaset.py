"""Foundry transform: convert each item of a media set into every supported format.

Use this file instead of format_normalizer_transform.py when the source documents live
in a media set. Only the input side differs. The converted files go to a dataset of raw
files; the manifest goes to a table. Formats, output layout, and call-outs are described
in format_normalizer_transform.py.

Setup: same placement and libraries as format_normalizer_transform.py, plus the
transforms-media library. This is a Spark transform (the media set read calls are
documented for the Spark API); all work runs on the driver, one document at a time.
"""
import shutil

from pyspark.sql import types as T
from transforms.api import Output, transform
from transforms.mediasets import MediaSetInput

from myproject import format_normalizer as fn

SOURCE_MEDIA_SET = "/Claims/intake/raw_documents_media_set"   # input: media set
CONVERTED_FILES = "/Claims/intake/converted_documents"        # output: dataset of raw files
MANIFEST = "/Claims/intake/conversion_manifest"               # output: table

OPTIONS = fn.make_options()                                   # default: every format

MANIFEST_SCHEMA = T.StructType([
    T.StructField(col, T.LongType() if col == "pages" else T.StringType(), False) for col in fn.MANIFEST_COLUMNS
])


@transform.spark.using(
    source=MediaSetInput(SOURCE_MEDIA_SET),
    converted=Output(CONVERTED_FILES),
    manifest=Output(MANIFEST),
)
def convert_media_items(ctx, source, converted, manifest):
    listing = source.list_media_items_by_path_with_media_reference(ctx)
    paths = sorted(row["path"] for row in listing.select("path").collect())
    out_fs = converted.filesystem()

    def sources():
        # The item path is the source name; the real format is detected from the content.
        for path in paths:
            yield path, (lambda item=path: source.get_media_item_by_path(item))

    def write_output(rel_path, local_path):
        with open(local_path, "rb") as src, out_fs.open(rel_path, "wb") as dst:
            shutil.copyfileobj(src, dst)

    rows = fn.run_batch(sources(), write_output, options=OPTIONS)
    data = [tuple(int(row[col]) if col == "pages" else str(row[col]) for col in fn.MANIFEST_COLUMNS) for row in rows]
    manifest.write_dataframe(ctx.spark_session.createDataFrame(data, MANIFEST_SCHEMA))
