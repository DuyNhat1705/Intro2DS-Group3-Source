"""Rank candidates and evaluate both Milestone 3 approaches by BibTeX entry."""

import numpy as np
import pandas as pd

QUERY_KEYS = ["arxiv_id", "citation_key"]
GROUNDTRUTH = "groundtruth_arxiv_id"
PAIR_KEYS = [*QUERY_KEYS, "ref_arxiv_id"]


def rank_candidates(pairs: pd.DataFrame, scores) -> pd.DataFrame:
    """Rank by decreasing score and retain input order on ties, as in LambdaMART."""
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(pairs),) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per candidate pair.")
    ranked = pairs[PAIR_KEYS].assign(score=scores).sort_values("score", ascending=False, kind="stable")
    return ranked.assign(rank=ranked.groupby(QUERY_KEYS, sort=False).cumcount() + 1)


def reciprocal_ranks(ranked: pd.DataFrame, truth: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """Score only queries with a known matching reference."""
    if k < 1:
        raise ValueError("k must be positive.")
    matched = truth.loc[truth["label_status"].eq("matched"),
                        [*QUERY_KEYS, "label_source", "label_status", GROUNDTRUTH]]
    hits = ranked.merge(matched[[*QUERY_KEYS, GROUNDTRUTH]], on=QUERY_KEYS, validate="many_to_one")
    hits = hits.loc[hits["ref_arxiv_id"].eq(hits[GROUNDTRUTH]), [*QUERY_KEYS, "rank"]]
    result = matched.merge(hits, on=QUERY_KEYS, how="left", validate="one_to_one")
    return result.assign(rr=(1 / result["rank"]).where(result["rank"].le(k), 0.0))


def summarize(results: pd.DataFrame, k: int = 5) -> dict:
    """Summarize entry-level ranking metrics overall and by source of labels."""
    def metrics(group):
        return {
            "queries": len(group),
            "publications": int(group["arxiv_id"].nunique()),
            f"mrr@{k}": float(group["rr"].mean()) if len(group) else None,
            "hit@1": float(group["rank"].eq(1).mean()) if len(group) else None,
            f"hit@{k}": float(group["rank"].le(k).mean()) if len(group) else None,
        }

    return {"overall": metrics(results), "by_source": {
        source: metrics(group) for source, group in results.groupby("label_source", sort=True)
    }}


def top_candidates(ranked: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """Pivot top-k ranks to one row per query, padding short rankings with nulls."""
    wide = ranked.loc[ranked["rank"].le(k)].pivot(
        index=QUERY_KEYS, columns="rank", values="ref_arxiv_id"
    ).reindex(columns=range(1, k + 1))
    wide.columns = [f"cand_{i}" for i in range(1, k + 1)]
    return wide.reset_index()
