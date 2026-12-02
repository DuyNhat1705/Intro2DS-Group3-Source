"""Regression tests for classification on the shared matched candidate tables."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.m3 import classification
from src.m3.classification_submission import PREDICTION_COLUMNS, check_predictions
from src.m3.evaluate import PAIR_KEYS, rank_candidates, reciprocal_ranks, summarize


def test_ranking_is_stable_and_mrr_counts_only_matched_queries():
    truth = pd.DataFrame([
        ("p1", "tie", "manual", "matched", "b"),
        ("p1", "empty", "manual", "no_match", None),
        ("p1", "unlabeled", "manual", None, None),
        ("p2", "sixth", "auto", "matched", "f"),
    ], columns=["arxiv_id", "citation_key", "label_source", "label_status", "groundtruth_arxiv_id"])
    pairs = pd.DataFrame([
        ("p1", "tie", "b"), ("p1", "tie", "a"), ("p1", "unlabeled", "x"),
        *[("p2", "sixth", letter) for letter in "abcdef"],
    ], columns=PAIR_KEYS)
    ranked = rank_candidates(pairs, [1.0] * len(pairs))
    assert ranked.loc[ranked["citation_key"].eq("tie"), "ref_arxiv_id"].tolist() == ["b", "a"]
    per_query = reciprocal_ranks(ranked, truth)
    assert per_query.set_index("citation_key")["rr"].to_dict() == {"tie": 1.0, "sixth": 0.0}
    assert summarize(per_query)["overall"]["mrr@5"] == 0.5


def test_train_statistics_preserve_a_feature_first_present_in_later_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(classification, "BATCH_ROWS", 2)
    path = tmp_path / "train.parquet"
    pd.DataFrame({"x": [None, None, 2.0, 4.0], "constant": [1.0] * 4, "label": [0, 1, 0, 1],
                  "arxiv_id": ["p1"] * 4, "partition": ["train"] * 4}).to_parquet(path)
    x, y, features, dropped, mean, scale = classification.train_input(path, ["x", "constant"], {"p1": "train"})
    assert features == ["x"] and dropped == ["constant"]
    np.testing.assert_array_equal(x[:, 0], [0, 0, -1, 1])
    np.testing.assert_array_equal(y, [0, 1, 0, 1])
    np.testing.assert_array_equal(mean, [3])
    np.testing.assert_array_equal(scale, [1])


def test_fit_and_export_directly_from_shared_pairs(tmp_path, monkeypatch):
    monkeypatch.setattr(classification, "BATCH_ROWS", 3)
    dataset = tmp_path / "M3"
    dataset.mkdir()
    rows = []
    split = {}
    for number, part in enumerate(classification.PARTITIONS):
        for i, source in enumerate(("manual", "auto")):
            aid = f"2608.{4007 + 2 * number + i:05d}"
            split[aid] = part
            for ref, label, score in [("2401.04001", 0, 0.0), ("2401.04000", 1, 1.0)]:
                rows.append({"arxiv_id": aid, "citation_key": "known", "qid": f"{aid}::known",
                             "ref_arxiv_id": ref, "label": label, "partition": part,
                             "label_source": source, "title_token_set": score})
    pairs = pd.DataFrame(rows)
    for part in classification.PARTITIONS:
        pairs.loc[pairs["partition"].eq(part)].to_parquet(dataset / f"{part}.parquet", index=False)
    (dataset / "split.json").write_text(json.dumps(split), encoding="utf-8")
    assert not (dataset / "entries.parquet").exists()
    (dataset / "inference_pairs.parquet").write_bytes(b"unused")

    out = tmp_path / "results"
    classification.run(SimpleNamespace(
        dataset=dataset, out=out, k=1, full_validation_history=True,
        features=None, c=[0.1], class_weight=["none"], max_iter=100, train_oof_folds=2,
    ))
    assert not (out / "predictions_logreg.parquet").exists()
    frame = pq.ParquetFile(out / "R4" / "predictions.parquet").read().to_pandas()
    assert len(frame) == len(split) and frame["cand_3"].isna().all()
    truth = classification.load_matched_entries(dataset, split, 1)
    assert check_predictions(frame, truth, pairs)["with_candidate"] == len(split)
    invalid = frame.copy()
    invalid.loc[invalid.index[0], "cand_1"] = "2000.00001"
    with pytest.raises(ValueError, match="outside the query"):
        check_predictions(invalid, truth, pairs)

    ranking_schema = pa.schema([(name, pa.large_string()) for name in PREDICTION_COLUMNS])
    for number in range(1, 6):
        shard = pq.ParquetFile(out / f"R{number}" / "predictions.parquet")
        assert shard.schema_arrow.remove_metadata() == ranking_schema
        assert shard.metadata.num_rows == (len(split) if number == 4 else 0)
    audit = json.loads((out / "prediction_audit.json").read_text())
    assert audit["ranges"]["R5"]["by_partition"] == {"train": 0, "valid": 0, "test": 0}

    metrics = json.loads((out / "classification_metrics.json").read_text())
    assert metrics["scope"] == "matched-only"
    assert metrics["train_prediction_folds"] == 2
    assert metrics["selected"]["valid_queries"] == 2
    assert metrics["test"]["logistic_regression"]["overall"]["queries"] == 2
    history = pd.read_csv(out / "classification_validation_history.csv")
    assert history["iteration"].tolist() == list(range(metrics["selected"]["iterations"] + 1))
    assert history.iloc[0]["mrr@5"] == 0.5
    assert history.iloc[-1]["mrr@5"] == metrics["selected"]["valid_mrr@5"]
    for chart in ["logreg_test_accuracy.png", "logreg_validation_convergence.png"]:
        assert (out / chart).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    all_negative = pairs.loc[pairs["partition"].eq("test")].copy()
    all_negative["label"] = 0
    with pytest.raises(ValueError, match="exactly one positive"):
        classification.matched_entries(all_negative, split, "test")


def test_validation_checkpoints_keep_start_end_and_early_iterations():
    assert classification.validation_checkpoints(11) == [0, 1, 2, 4, 8, 11]
    assert classification.validation_checkpoints(0) == [0]


def test_output_is_published_after_success(tmp_path):
    target = tmp_path / "data" / "result"
    with classification.stage_output(target) as staged:
        assert staged.parent == target.parent.resolve()
        (staged / "metrics.json").write_text("{}", encoding="utf-8")
        assert not target.exists()

    assert (target / "metrics.json").read_text(encoding="utf-8") == "{}"
    assert list(target.parent.iterdir()) == [target]


def test_failed_run_does_not_publish_partial_results(tmp_path):
    target = tmp_path / "result"
    with pytest.raises(RuntimeError, match="failed run"):
        with classification.stage_output(target) as staged:
            (staged / "partial.txt").write_text("partial", encoding="utf-8")
            raise RuntimeError("failed run")

    assert list(tmp_path.iterdir()) == []
