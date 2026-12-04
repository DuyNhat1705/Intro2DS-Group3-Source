"""Course dataset export schemas and checked Parquet writes."""

from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

if __package__:
    from .m2.storage import PUBLISHED, SCHEMAS as PARSER_SCHEMAS
else:
    from m2.storage import PUBLISHED, SCHEMAS as PARSER_SCHEMAS

STRING = pa.string()
STRINGS = pa.list_(STRING)
PARTITIONS = ("train", "valid", "test")
SCHEMAS = {
    "papers": pa.schema([
        pa.field("arxiv_id", STRING, nullable=False),
        ("title", STRING),
        ("authors", STRINGS),
        ("submission_date", STRING),
        ("revised_dates", STRINGS),
        ("venue", STRING),
    ]),
    "references": pa.schema([
        pa.field("arxiv_id", STRING, nullable=False),
        pa.field("ref_arxiv_id", STRING, nullable=False),
        ("ref_title", STRING),
        ("ref_authors", STRINGS),
        ("ref_submission_date", STRING),
        ("ref_s2_id", STRING),
    ]),
    **{name: PARSER_SCHEMAS[name] for name in PUBLISHED},
    "predictions": pa.schema([
        pa.field("arxiv_id", STRING, nullable=False),
        ("partition", pa.dictionary(pa.int8(), STRING)),
        pa.field("citation_key", STRING, nullable=False),
        ("groundtruth_arxiv_id", STRING),
        *((f"cand_{rank}", STRING) for rank in range(1, 6)),
    ]),
}

REFERENCE_ID_INDEX = SCHEMAS["references"].get_field_index("ref_arxiv_id")
REFERENCES_ALL_SCHEMA = SCHEMAS["references"].set(
    REFERENCE_ID_INDEX, SCHEMAS["references"].field("ref_arxiv_id").with_nullable(True),
)


def dataset_table(name: str, frame: pd.DataFrame) -> pa.Table:
    """Apply the course schema before pandas can infer Parquet field types."""
    schema = REFERENCES_ALL_SCHEMA if name == "references_all" else SCHEMAS[name]
    if name == "predictions":
        observed = set(frame["partition"].unique())
        invalid = observed - set(PARTITIONS)
        if invalid:
            raise ValueError(f"Expected train, valid or test in partition, found {invalid!r}")
        categories = [partition for partition in PARTITIONS if partition in observed]
        frame = frame.assign(partition=pd.Categorical(frame["partition"], categories=categories))
        table = pa.Table.from_pandas(frame, schema=schema, preserve_index=False)

        # Published predictions have pandas string metadata for their Arrow fields.
        string_frame = pd.DataFrame(columns=schema.names, dtype="str")
        metadata = pa.Table.from_pandas(string_frame, schema=schema, preserve_index=False).schema.metadata
        return table.replace_schema_metadata(metadata)

    return pa.Table.from_pandas(frame, schema=schema, preserve_index=False).replace_schema_metadata(None)


def write_checked_parquet(table: pa.Table, path: Path, *, compression: str = "zstd") -> None:
    """Check the stored Arrow schema and row count before replacing the output."""
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as output:
        temporary = Path(output.name)
    try:
        pq.write_table(table, temporary, compression=compression, use_dictionary=True)
        with pq.ParquetFile(temporary) as parquet:
            stored_schema = parquet.schema_arrow
            if (
                not stored_schema.equals(table.schema)
                or stored_schema.metadata != table.schema.metadata
                or parquet.metadata.num_rows != table.num_rows
            ):
                raise ValueError(f"Parquet output has the wrong schema or row count: {path}")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_dataset_parquet(name: str, frame: pd.DataFrame, path: Path) -> None:
    write_checked_parquet(dataset_table(name, frame), path)
