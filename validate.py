"""Временная валидация: обучение на днях 0–3, оценка на дне 4."""

from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

import features
import metric

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "data" / "train.csv"
VAL_DAY = 4


def main():
    if not TRAIN_PATH.exists():
        raise SystemExit(f"Нет файла {TRAIN_PATH}. Распакуйте train.csv в папку data/.")

    metric.check_metric()

    train = pd.read_csv(TRAIN_PATH, usecols=features.INPUT_COLUMNS + ["target"])
    fit_mask = train["day"] < VAL_DAY
    vectorizer = features.fit_tfidf(train.loc[fit_mask])
    train = features.build_features(train, vectorizer)

    val = train.loc[~fit_mask].copy()
    fit = train.loc[fit_mask].sort_values("search_id", kind="mergesort")
    if val["search_id"].isin(pd.unique(fit["search_id"])).any():
        raise RuntimeError("Выдача попала и в обучение, и в валидацию.")
    del train

    group_id = pd.factorize(fit["search_id"], sort=False)[0].astype(np.int32)
    model = CatBoostRanker(
        loss_function="YetiRank",
        iterations=400,
        learning_rate=0.1,
        depth=6,
        random_seed=42,
        thread_count=-1,
        verbose=100,
        allow_writing_files=False,
    )
    model.fit(
        Pool(
            fit[features.ALL_FEATURES],
            fit["target"],
            cat_features=features.CAT_FEATURES,
            group_id=group_id,
        )
    )

    val["score"] = model.predict(val[features.ALL_FEATURES])
    ndcg, n_searches = metric.mean_ndcg_at_10(val, "score")
    print(f"Day {VAL_DAY} NDCG@10 = {ndcg:.6f} ({n_searches:,} searches)")


if __name__ == "__main__":
    main()
