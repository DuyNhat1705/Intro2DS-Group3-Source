"""Validate matched predictions and export them in the LambdaMART layout."""

from __future__ import annotations

import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .evaluate import GROUNDTRUTH, PAIR_KEYS, QUERY_KEYS
from .inputs import RANGES, range_of


PARTITIONS = ("train", "valid", "test")
CANDIDATES = [f"cand_{i}" for i in range(1, 6)]
PREDICTION_COLUMNS = ["arxiv_id", "partition", "citation_key", GROUNDTRUTH, *CANDIDATES]
RANKING_PREDICTION_SCHEMA = pa.schema([(name, pa.large_string()) for name in PREDICTION_COLUMNS])


def check_predictions(predictions, entries, pairs):
    expected = entries[[*QUERY_KEYS, "partition", GROUNDTRUTH]].set_index(QUERY_KEYS).sort_index()
    actual = predictions.set_index(QUERY_KEYS).sort_index()
    if not expected.index.equals(actual.index):
        raise ValueError("Predictions must contain each shared matched BibTeX key exactly once.")
    for field in ("partition", GROUNDTRUTH):
        if not actual[field].astype("string").equals(expected[field].astype("string")):
            raise ValueError(f"Predictions disagree with entries on {field}.")

    candidates = actual[CANDIDATES]
    present = candidates.notna()
    if not present.eq(present.cummin(axis=1)).all().all():
        raise ValueError("Candidate slots must be consecutive, starting at cand_1.")
    papers = actual.index.get_level_values("arxiv_id")
    expected_counts = pairs.groupby(QUERY_KEYS).size().reindex(actual.index, fill_value=0).clip(upper=5)
    if not present.sum(axis=1).eq(expected_counts).all():
        raise ValueError("Each entry must receive min(5, number of available references) candidates.")

    proposed = candidates.reset_index().melt(id_vars=QUERY_KEYS, value_name="ref_arxiv_id")
    proposed = proposed.dropna(subset=["ref_arxiv_id"])
    if proposed.duplicated([*QUERY_KEYS, "ref_arxiv_id"]).any():
        raise ValueError("Duplicate candidate reference in an entry.")
    if not pd.MultiIndex.from_frame(proposed[PAIR_KEYS]).isin(pd.MultiIndex.from_frame(pairs[PAIR_KEYS])).all():
        raise ValueError("A predicted reference is outside the query's shared candidate list.")
    return {
        "rows": len(predictions),
        "publications": int(papers.nunique()),
        "with_candidate": int(present["cand_1"].sum()),
        "null_ground_truth": int(actual[GROUNDTRUTH].isna().sum()),
        "candidate_slots_filled": len(proposed),
    }


def export_predictions(dataset, entries, predictions, out):
    pairs = pd.concat([pd.read_parquet(dataset / f"{part}.parquet", columns=PAIR_KEYS)
                       for part in PARTITIONS], ignore_index=True)
    audit = check_predictions(predictions, entries, pairs)
    by_publication = {paper: range_of(paper) for paper in entries["arxiv_id"].unique()}
    if any(number is None for number in by_publication.values()):
        raise ValueError("A publication in split.json is outside the five assigned ranges.")
    ranges = predictions["arxiv_id"].map(by_publication)
    table = pa.Table.from_pandas(predictions, schema=RANKING_PREDICTION_SCHEMA, preserve_index=False)
    audit["scope"] = "matched-only"
    audit["ranges"] = {}
    for number in RANGES:
        name = f"R{number}"
        shard = table.filter(ranges.eq(number).to_numpy())
        range_dir = out / name
        range_dir.mkdir()
        pq.write_table(shard, range_dir / "predictions.parquet", compression="snappy")
        counts = shard["partition"].to_pandas().value_counts().reindex(PARTITIONS, fill_value=0)
        audit["ranges"][name] = {
            "rows": shard.num_rows,
            "publications": len(shard["arxiv_id"].unique()),
            "by_partition": {part: int(count) for part, count in counts.items()},
        }
    (out / "prediction_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit
