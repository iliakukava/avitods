"""Обучение финальной модели, прогнозирование и упаковка ответа."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

import features

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "data" / "train.csv"
TEST_PATH = ROOT / "data" / "test.csv"
CANDIDATES_PATH = ROOT / "test.csv.gz"
MODEL_PATH = ROOT / "models" / "catboost_ranker_v2.cbm"
CSV_PATH = ROOT / "submission.csv"
PACKED_PATH = ROOT / "submission-top10.txt"


def main():
    for path in (TRAIN_PATH, TEST_PATH, CANDIDATES_PATH):
        if not path.exists():
            raise SystemExit(f"Нет файла {path}")
    if CSV_PATH.exists() or PACKED_PATH.exists():
        raise SystemExit("submission.csv или submission-top10.txt уже существуют. Удалите их перед запуском.")

    train = pd.read_csv(TRAIN_PATH, usecols=features.INPUT_COLUMNS + ["target"])
    vectorizer = features.fit_tfidf(train)
    train = features.build_features(train, vectorizer)

    test = pd.read_csv(TEST_PATH, usecols=features.INPUT_COLUMNS)
    test = features.build_features(test, vectorizer)
    del vectorizer

    # Сортировка по search_id обязательна для группового лосса YetiRank.
    train = train.sort_values("search_id", kind="mergesort")
    group_id = pd.factorize(train["search_id"], sort=False)[0].astype(np.int32)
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
            train[features.ALL_FEATURES],
            train["target"],
            cat_features=features.CAT_FEATURES,
            group_id=group_id,
        )
    )
    MODEL_PATH.parent.mkdir(exist_ok=True)
    model.save_model(MODEL_PATH)
    del train

    test["score"] = model.predict(test[features.ALL_FEATURES])
    test[["search_id", "item_id", "score"]].to_csv(CSV_PATH, index=False)

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "pack_submission.py"),
            str(CSV_PATH),
            "--candidates",
            str(CANDIDATES_PATH),
            "--output",
            str(PACKED_PATH),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
