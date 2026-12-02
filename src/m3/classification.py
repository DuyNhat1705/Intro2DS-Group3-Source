"""Train, tune and evaluate Logistic Regression for M3 reference matching."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from copy import deepcopy
import json
from pathlib import Path
import pickle
from shutil import rmtree
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4
import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import sklearn
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from .classification_charts import plot_test_accuracy, plot_validation_convergence
from .classification_submission import CANDIDATES, PARTITIONS, export_predictions
from .evaluate import (
    GROUNDTRUTH, PAIR_KEYS, QUERY_KEYS,
    rank_candidates, reciprocal_ranks, summarize, top_candidates,
)

PAIR_FIELDS = ["qid", *PAIR_KEYS, "label", "partition", "label_source"]
BASELINE = "title_token_set"
BATCH_ROWS = 65_536


@contextmanager
def stage_output(target):
    """Publish a complete run from a sibling directory with inherited permissions."""
    target.parent.mkdir(parents=True, exist_ok=True)
    parent = target.parent.resolve()
    target = parent / target.name
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Output already exists: {target}")
    staged = parent / f".{target.name}-{uuid4().hex}.tmp"
    staged.mkdir()
    try:
        yield staged
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Output already exists: {target}")
        staged.rename(target)
    finally:
        if staged.is_dir() and not staged.is_symlink() and staged.resolve() == staged:
            rmtree(staged)


def matched_entries(frame, split, part):
    """Recover labels from the single positive candidate of each shared M3 query."""
    if (not frame["partition"].eq(part).all() or not frame["label"].isin([0, 1]).all()
            or frame[PAIR_KEYS].isna().any().any() or frame[PAIR_KEYS].eq("").any().any()
            or frame.duplicated(PAIR_KEYS).any()
            or not frame["arxiv_id"].map(split).eq(part).all()
            or not frame["qid"].eq(frame["arxiv_id"] + "::" + frame["citation_key"]).all()
            or not frame["label_source"].isin(["manual", "auto"]).all()
            or frame.groupby("arxiv_id")["label_source"].nunique().gt(1).any()):
        raise ValueError(f"Invalid candidate keys, labels or split in {part}.")
    positives = frame.loc[frame["label"].eq(1), [*PAIR_KEYS, "partition", "label_source"]]
    if positives.empty or positives.duplicated(QUERY_KEYS).any() or len(positives) != frame["qid"].nunique():
        raise ValueError(f"Every {part} query must have exactly one positive candidate. Use the matched M3 tables.")
    return positives.rename(columns={"ref_arxiv_id": GROUNDTRUTH}).assign(label_status="matched")


def load_matched_entries(dataset, split, k):
    if not isinstance(split, dict) or any(part not in PARTITIONS for part in split.values()):
        raise ValueError("split.json must map publication IDs to train, valid or test.")
    entries = pd.concat([
        matched_entries(pd.read_parquet(dataset / f"{part}.parquet", columns=PAIR_FIELDS), split, part)
        for part in PARTITIONS
    ], ignore_index=True)
    if set(entries["arxiv_id"]) != set(split):
        raise ValueError("M3 candidate tables and split.json contain different publications.")
    counts = entries.groupby(["partition", "label_source"], observed=True)["arxiv_id"].nunique()
    if any(counts.get((part, source), 0) != k
           for part in ("valid", "test") for source in ("manual", "auto")):
        raise ValueError(f"Expected {k} manual and {k} auto publications in each evaluation split.")
    return entries


def parquet_features(path, feature_file):
    schema = pq.read_schema(path)
    if missing := set(PAIR_FIELDS + [BASELINE]).difference(schema.names):
        raise ValueError(f"Missing pair columns in {path}: {sorted(missing)}")
    features = [field.name for field in schema if field.name not in PAIR_FIELDS
                and (pa.types.is_floating(field.type) or pa.types.is_integer(field.type))]
    if feature_file:
        selected = json.loads(feature_file.read_text(encoding="utf-8"))
        if (not isinstance(selected, list) or not all(isinstance(col, str) for col in selected)
                or len(selected) != len(set(selected)) or not set(selected).issubset(features)):
            raise ValueError("--features must contain a JSON array of unique numeric feature names.")
        features = selected
    if not features:
        raise ValueError("No numeric classification features available.")
    return features


def train_input(path, feature_names, split):
    """Read in batches to keep the training matrix in float32 and avoid large copies."""
    columns = [*feature_names, "label", "arxiv_id", "partition"]
    count = np.zeros(len(feature_names), dtype=np.int64)
    mean = np.zeros(len(feature_names), dtype=np.float64)
    sum_squared_deviation = np.zeros(len(feature_names), dtype=np.float64)
    minimum = np.full(len(feature_names), np.inf)
    maximum = np.full(len(feature_names), -np.inf)
    with pq.ParquetFile(path) as parquet:
        rows = parquet.metadata.num_rows
        if rows == 0:
            raise ValueError("Training data has no candidate pairs.")
        y = np.empty(rows, dtype=np.uint8)
        start = 0
        for batch in parquet.iter_batches(columns=columns, batch_size=BATCH_ROWS):
            frame = batch.to_pandas()
            if not frame["label"].isin([0, 1]).all() or frame["partition"].ne("train").any():
                raise ValueError("Training pairs require binary labels and partition=train.")
            if any(split.get(aid) != "train" for aid in frame["arxiv_id"].unique()):
                raise ValueError("Evaluation publication found in training pairs.")
            values = frame[feature_names].to_numpy(dtype=np.float64, copy=True)
            if np.isinf(values).any():
                raise ValueError("Infinite value in training features.")
            # Merge batch moments independently for each feature, ignoring missing values.
            minimum = np.minimum(minimum, np.nanmin(values, axis=0, initial=np.inf))
            maximum = np.maximum(maximum, np.nanmax(values, axis=0, initial=-np.inf))
            batch_count = np.isfinite(values).sum(axis=0)
            batch_mean = np.nansum(values, axis=0) / np.maximum(batch_count, 1)
            values -= batch_mean
            batch_squared_deviation = np.nansum(np.square(values, out=values), axis=0)
            delta = batch_mean - mean
            total = np.maximum(count + batch_count, 1)
            sum_squared_deviation += batch_squared_deviation + delta ** 2 * count * batch_count / total
            mean += delta * batch_count / total
            count += batch_count
            y[start:start + len(frame)] = frame["label"].to_numpy(dtype=np.uint8)
            start += len(frame)
        if not y.any() or y.all():
            raise ValueError("Training requires both negative and positive pairs.")
        variance = sum_squared_deviation / np.maximum(count, 1)
        keep = (minimum < maximum) & (variance > 0)
        features = [column for column, active in zip(feature_names, keep) if active]
        dropped = [column for column, active in zip(feature_names, keep) if not active]
        if not features:
            raise ValueError("Every feature is constant or missing on train.")
        mean = mean[keep].astype(np.float32)
        scale = np.sqrt(variance[keep]).astype(np.float32)
        x = np.empty((rows, len(features)), dtype=np.float32)
        start = 0
        for batch in parquet.iter_batches(columns=features, batch_size=BATCH_ROWS):
            end = start + batch.num_rows
            x[start:end] = normalized(batch.to_pandas(), features, mean, scale)
            start = end
    return x, y, features, dropped, mean, scale


def normalized(frame, features, mean, scale):
    values = frame[features].to_numpy(dtype=np.float32, copy=True)
    values -= mean
    values /= scale
    if np.isinf(values).any():
        raise ValueError("Infinite value in model features.")
    # Centered zero represents the training mean for a missing value.
    np.nan_to_num(values, copy=False, nan=0.0)
    return values


def evaluation_data(path, split, part, features):
    frame = pd.read_parquet(path, columns=[*PAIR_FIELDS, *dict.fromkeys([*features, BASELINE])])
    return frame, matched_entries(frame, split, part)


def choose_model(x, y, valid_x, valid, truth, args):
    reports, best = [], None
    for weight in args.class_weight:
        model = LogisticRegression(
            solver="newton-cg", tol=1e-5, max_iter=args.max_iter,
            class_weight=None if weight == "none" else weight, warm_start=True,
        )
        for c in sorted(set(args.c)):
            model.set_params(C=c)
            initial = deepcopy(model)
            started = perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(x, y)
            converged = not any(issubclass(item.category, ConvergenceWarning) for item in caught)
            ranked = rank_candidates(valid, model.decision_function(valid_x))
            stats = summarize(reciprocal_ranks(ranked, truth))["overall"]
            report = {"C": c, "regularization": "L2", "class_weight": weight,
                      "valid_mrr@5": stats["mrr@5"], "valid_queries": stats["queries"],
                      "iterations": int(model.n_iter_[0]), "converged": converged,
                      "seconds": round(perf_counter() - started, 3)}
            reports.append(report)
            key = (converged, stats["mrr@5"], -c, weight == "none")
            if best is None or key > best[0]:
                best = key, deepcopy(model), initial, report
            print(f"C={c:g}, weight={weight}, MRR@5={stats['mrr@5']:.6f}, "
                  f"iterations={report['iterations']}, converged={converged}, {report['seconds']}s", flush=True)
    _, model, initial, selected = best
    if not selected["converged"]:
        raise RuntimeError("No LR configuration converged. Increase --max-iter.")
    return model, initial, selected, pd.DataFrame(reports)


def validation_checkpoints(last_iteration, *, full=False):
    if full:
        return list(range(last_iteration + 1))
    # Measure early steps densely, then double the checkpoint spacing.
    return sorted({0, last_iteration, *(2 ** i for i in range(last_iteration.bit_length()))})


def validation_history(initial, model, x, y, valid_x, valid, truth, *, full=False):
    """Measure the chosen model path from its original cold or warm start."""
    last_iteration = int(model.n_iter_[0])
    rows = []
    for iteration in validation_checkpoints(last_iteration, full=full):
        if iteration == last_iteration:
            scores = model.decision_function(valid_x)
        elif iteration == 0:
            scores = (initial.decision_function(valid_x) if hasattr(initial, "coef_")
                      else np.zeros(len(valid)))
        else:
            # Replaying with a smaller limit preserves the Newton-CG start and line search.
            checkpoint = deepcopy(initial).set_params(max_iter=iteration)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                checkpoint.fit(x, y)
            if int(checkpoint.n_iter_[0]) != iteration:
                raise RuntimeError(f"Newton-CG replay stopped before validation checkpoint {iteration}.")
            scores = checkpoint.decision_function(valid_x)
        ranked = rank_candidates(valid, scores)
        value = reciprocal_ranks(ranked, truth)["rr"].mean()
        rows.append({"iteration": iteration, "mrr@5": float(value)})
    return pd.DataFrame(rows)


def batch_rankings(path, model, features, mean, scale):
    columns = [*PAIR_KEYS, *features]
    with pq.ParquetFile(path) as parquet:
        for batch in parquet.iter_batches(columns=columns, batch_size=BATCH_ROWS):
            frame = batch.to_pandas()
            ranked = rank_candidates(frame, model.decision_function(normalized(frame, features, mean, scale)))
            yield ranked.loc[ranked["rank"].le(5)]


def merge_top_candidates(rankings):
    parts = list(rankings)
    if not parts:
        return pd.DataFrame(columns=[*QUERY_KEYS, *CANDIDATES], dtype="string")
    partial = pd.concat(parts, ignore_index=True).drop_duplicates(PAIR_KEYS)
    return top_candidates(rank_candidates(partial, partial["score"]))


def write_publication_folds(train_file, features, fold_by_publication, paths):
    columns = [*PAIR_FIELDS, *features]
    with pq.ParquetFile(train_file) as reader, ExitStack() as stack:
        schema = pa.schema([reader.schema_arrow.field(name) for name in columns])
        writers = [stack.enter_context(pq.ParquetWriter(path, schema, compression="zstd")) for path in paths]
        for batch in reader.iter_batches(columns=columns, batch_size=BATCH_ROWS):
            assigned = batch["arxiv_id"].to_pandas().map(fold_by_publication)
            if assigned.isna().any():
                raise ValueError("Train contains a publication with no assigned fold.")
            for fold, writer in enumerate(writers):
                rows = batch.filter(pa.array(assigned.eq(fold)))
                if rows.num_rows:
                    writer.write_batch(rows)


def train_oof_predictions(train_file, entries, split, features, template, folds, directory):
    train_entries = entries.loc[entries["partition"].eq("train")]
    publications = train_entries["arxiv_id"]
    if not 2 <= folds <= publications.nunique():
        raise ValueError("OOF prediction needs at least two folds with train publications.")
    groups = GroupKFold(n_splits=folds).split(train_entries, groups=publications)
    fold_by_publication = {paper: fold for fold, (_, heldout) in enumerate(groups)
                           for paper in publications.iloc[heldout].unique()}
    top = []
    with TemporaryDirectory(prefix="train-oof-", dir=directory) as scratch:
        scratch = Path(scratch)
        paths = [scratch / f"fold-{fold}.parquet" for fold in range(folds)]
        write_publication_folds(train_file, features, fold_by_publication, paths)
        fit_path = scratch / "fit.parquet"
        schema = pq.read_schema(paths[0])
        for fold, heldout in enumerate(paths):
            with pq.ParquetWriter(fit_path, schema, compression="zstd") as writer:
                for path in paths:
                    if path != heldout:
                        with pq.ParquetFile(path) as reader:
                            for batch in reader.iter_batches(batch_size=BATCH_ROWS):
                                writer.write_batch(batch)
            x, y, active, _, mean, scale = train_input(fit_path, features, split)
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                model = clone(template).fit(x, y)
            del x, y
            top.append(merge_top_candidates(batch_rankings(heldout, model, active, mean, scale)))
            print(f"Scored train publications from fold {fold + 1}/{folds}", flush=True)
    return pd.concat(top, ignore_index=True)


def run(args):
    dataset = args.dataset
    split = json.loads((dataset / "split.json").read_text(encoding="utf-8-sig"))
    entries = load_matched_entries(dataset, split, args.k)
    feature_names = parquet_features(dataset / "train.parquet", args.features)
    x, y, features, dropped, mean, scale = train_input(dataset / "train.parquet", feature_names, split)
    if args.features and dropped:
        raise ValueError(f"Shared feature list includes constant or missing train columns: {dropped}")
    print(f"Train: {len(y):,} pairs, {len(features)} features. Constant or missing: {dropped}", flush=True)
    valid, valid_truth = evaluation_data(dataset / "valid.parquet", split, "valid", features)
    valid_x = normalized(valid, features, mean, scale)
    model, initial, selected, tuning = choose_model(x, y, valid_x, valid, valid_truth, args)
    print(f"Measuring validation MRR@5 through iteration {selected['iterations']}...", flush=True)
    history = validation_history(initial, model, x, y, valid_x, valid, valid_truth, full=args.full_validation_history)
    train_rows, positives = len(y), int(y.sum())
    del x, y

    metrics = {"scope": "matched-only",
               "dataset": str(dataset), "scikit_learn": sklearn.__version__,
               "train_pairs": train_rows, "train_positive_pairs": positives,
               "features": features, "dropped_features": dropped, "selected": selected}
    test, test_truth = evaluation_data(dataset / "test.parquet", split, "test", features)
    heldout_top = []
    for part, frame, truth, matrix in (
        ("valid", valid, valid_truth, valid_x),
        ("test", test, test_truth, normalized(test, features, mean, scale)),
    ):
        scored = rank_candidates(frame, model.decision_function(matrix))
        baseline = rank_candidates(frame, frame[BASELINE].fillna(0).to_numpy())
        logistic_results = reciprocal_ranks(scored, truth)
        top = top_candidates(scored)
        heldout_top.append(top)
        metrics[part] = {"logistic_regression": summarize(logistic_results),
                         f"baseline_{BASELINE}": summarize(reciprocal_ranks(baseline, truth))}
        if part == "test":
            details = logistic_results.merge(top, on=QUERY_KEYS, how="left", validate="one_to_one")
    with stage_output(args.out) as directory:
        oof_folds = getattr(args, "train_oof_folds", None)
        train_file = dataset / "train.parquet"
        if oof_folds is not None:
            train_top = train_oof_predictions(train_file, entries, split, features, model, oof_folds, directory)
        else:
            train_top = merge_top_candidates(batch_rankings(train_file, model, features, mean, scale))
        top = pd.concat([train_top, *heldout_top], ignore_index=True)
        predictions = entries[QUERY_KEYS + ["partition", GROUNDTRUTH]].merge(
            top, on=QUERY_KEYS, how="outer", validate="one_to_one",
        ).sort_values(QUERY_KEYS)
        audit = export_predictions(dataset, entries, predictions, directory)
        metrics["predictions"] = {name: audit[name] for name in ("rows", "with_candidate")}
        metrics["train_prediction_folds"] = oof_folds
        tuning.to_csv(directory / "classification_tuning.csv", index=False)
        history.to_csv(directory / "classification_validation_history.csv", index=False)
        details.to_csv(directory / "classification_test_queries.csv", index=False)
        plot_test_accuracy(
            details, metrics["test"]["logistic_regression"]["overall"],
            metrics["test"][f"baseline_{BASELINE}"]["overall"],
        ).savefig(directory / "logreg_test_accuracy.png", dpi=160)
        plot_validation_convergence(
            history, selected=selected, n_queries=len(valid_truth),
        ).savefig(directory / "logreg_validation_convergence.png", dpi=160)
        pd.DataFrame({"feature": features, "coefficient_scaled": model.coef_[0],
                      "train_mean": mean, "train_scale": scale,
                      "coefficient_raw": model.coef_[0] / scale}).to_csv(directory / "classification_coef.csv", index=False)
        (directory / "classification_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        with (directory / "logreg.pkl").open("wb") as handle:
            pickle.dump({"model": model, "features": features, "mean": mean, "scale": scale}, handle)
    print(json.dumps(metrics["test"], indent=2), flush=True)
    print(f"Results: {args.out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--k", type=int, default=5, help="Publications per label source in valid and test")
    parser.add_argument("--features", type=Path, help="JSON array of agreed numeric feature names")
    parser.add_argument("--train-oof-folds", type=int,
                        help="Export train predictions out of fold, grouping by publication")
    parser.add_argument("--c", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0])
    parser.add_argument("--class-weight", nargs="+", choices=["none", "balanced"], default=["none"])
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--full-validation-history", action="store_true",
                        help="Measure validation MRR@5 at every Newton-CG iteration")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    if min(args.k, args.max_iter, args.threads) < 1 or any(c <= 0 or not np.isfinite(c) for c in args.c):
        parser.error("k, max-iter, threads and every C must be positive")
    if args.train_oof_folds is not None and args.train_oof_folds < 2:
        parser.error("--train-oof-folds must be at least 2")
    with threadpool_limits(limits=args.threads):
        run(args)


if __name__ == "__main__":
    main()
