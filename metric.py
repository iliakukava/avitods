"""NDCG@10 по правилам задания.

Линейный gain (target), дисконт 1 / log2(i + 1) для позиций i = 1..10.
Усредняется только по выдачам с хотя бы одним target > 0.
При равном score выше стоит лексикографически меньший item_id.
"""

import numpy as np
import pandas as pd


def dcg_at_10(frame, sort_col):
    ranked = frame.sort_values(
        ["search_id", sort_col, "item_id"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    position = ranked.groupby("search_id", sort=False).cumcount()
    top = position < 10
    contrib = ranked.loc[top, "target"].to_numpy(dtype=np.float64) / np.log2(
        position.loc[top].to_numpy(dtype=np.float64) + 2
    )
    out = ranked.loc[top, ["search_id"]].copy()
    out["contrib"] = contrib
    return out.groupby("search_id", sort=False)["contrib"].sum()


def mean_ndcg_at_10(frame, score_col):
    data = frame.loc[:, ["search_id", "item_id", "target", score_col]]
    dcg = dcg_at_10(data, score_col)
    ideal = dcg_at_10(data, "target")
    scored = ideal > 0
    ndcg = dcg.loc[scored] / ideal.loc[scored]
    return float(ndcg.mean()), int(scored.sum())


def check_metric():
    demo = pd.DataFrame(
        {
            "search_id": ["s", "s", "s"],
            "item_id": ["a", "b", "c"],
            "target": [1, 3, 0],
            "score": [0.2, 0.2, 0.9],
        }
    )
    expected = (1 / np.log2(3) + 3 / np.log2(4)) / (3 + 1 / np.log2(3))
    value, n_searches = mean_ndcg_at_10(demo, "score")
    assert n_searches == 1
    assert abs(value - expected) < 1e-12

    tie = pd.DataFrame(
        {
            "search_id": ["s", "s"],
            "item_id": ["z", "a"],
            "target": [3, 1],
            "score": [1.0, 1.0],
        }
    )
    tie_expected = (1 + 3 / np.log2(3)) / (3 + 1 / np.log2(3))
    tie_value, _ = mean_ndcg_at_10(tie, "score")
    assert abs(tie_value - tie_expected) < 1e-12

    perfect = demo.copy()
    perfect["score"] = perfect["target"]
    perfect_value, _ = mean_ndcg_at_10(perfect, "score")
    assert abs(perfect_value - 1) < 1e-12

    zeros = demo.copy()
    zeros["target"] = 0
    _, n_zeros = mean_ndcg_at_10(zeros, "score")
    assert n_zeros == 0

    short = pd.DataFrame(
        {
            "search_id": ["s"],
            "item_id": ["a"],
            "target": [3],
            "score": [0.1],
        }
    )
    short_value, n_short = mean_ndcg_at_10(short, "score")
    assert n_short == 1 and abs(short_value - 1) < 1e-12
