"""Признаки, доступные в момент ранжирования."""

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

INPUT_COLUMNS = [
    "search_id",
    "item_id",
    "day",
    "pctr",
    "price",
    "item_age_days",
    "category",
    "location_id",
    "query",
    "title",
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]

CAT_FEATURES = ["category", "location_id"]

ALL_FEATURES = [
    "pctr",
    "log_price",
    "item_age_days",
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
    "group_size",
    "pctr_rank",
    "price_rank",
    "price_vs_group_median",
    "query_hit_rate",
    "query_in_title",
    "common_tokens",
    "query_hit_rank",
    "category",
    "location_id",
    "prefix_hit_rate",
    "prefix_hit_rank",
    "number_hit_rate",
    "number_hit_rank",
    "tfidf_cosine",
    "tfidf_rank",
]

_TOKEN_RE = re.compile(r"[^0-9a-zа-яё]+")


def _normalize(series, replace_yo=False):
    text = series.fillna("").str.lower()
    if replace_yo:
        text = text.str.replace("ё", "е", regex=False)
    text = text.str.replace(_TOKEN_RE, " ", regex=True)
    return text.str.replace(r"\s+", " ", regex=True).str.strip()


def fit_tfidf(df):
    query = _normalize(df["query"], replace_yo=True)
    title = _normalize(df["title"], replace_yo=True)
    vectorizer = TfidfVectorizer(
        token_pattern=r"\w+",
        min_df=3,
        max_features=20000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    return vectorizer.fit(pd.concat([query, title], ignore_index=True))


def _add_search_features(df):
    grouped = df.groupby("search_id", sort=False)
    df["group_size"] = grouped["pctr"].transform("size")
    df["pctr_rank"] = grouped["pctr"].rank(ascending=False, method="average")
    df["price_rank"] = grouped["price"].rank(ascending=False, method="average")
    df["log_price"] = np.log1p(df["price"].astype("float64"))
    median_price = grouped["price"].transform("median")
    df["price_vs_group_median"] = df["log_price"] - np.log1p(median_price.astype("float64"))


def _add_exact_text_features(df):
    # Точное совпадение слов считается без замены «ё» на «е», как в финальной модели.
    query = _normalize(df["query"], replace_yo=False).tolist()
    title = _normalize(df["title"], replace_yo=False).tolist()
    n = len(df)
    hit_rate = np.zeros(n, dtype=np.float32)
    common = np.zeros(n, dtype=np.float32)
    contained = np.zeros(n, dtype=np.float32)

    for i, (q, t) in enumerate(zip(query, title)):
        if not q:
            continue
        q_tokens = set(q.split())
        t_tokens = set(t.split())
        hit = len(q_tokens & t_tokens)
        hit_rate[i] = hit / len(q_tokens)
        common[i] = hit
        contained[i] = 1.0 if q in t else 0.0

    df["query_hit_rate"] = hit_rate
    df["common_tokens"] = common
    df["query_in_title"] = contained
    df["query_hit_rank"] = df.groupby("search_id", sort=False)["query_hit_rate"].rank(
        ascending=False, method="average"
    )


def _add_extended_text_features(df, vectorizer):
    query = _normalize(df["query"], replace_yo=True)
    title = _normalize(df["title"], replace_yo=True)
    n = len(df)
    prefix_rate = np.zeros(n, dtype=np.float32)
    number_rate = np.full(n, np.nan, dtype=np.float32)

    for i, (q, t) in enumerate(zip(query.tolist(), title.tolist())):
        if not q:
            continue
        q_tokens = set(q.split())
        t_exact = set(t.split())
        t_prefix = {tok[:4] for tok in t_exact if len(tok) >= 4}
        hit = sum(tok in t_exact or (len(tok) >= 4 and tok[:4] in t_prefix) for tok in q_tokens)
        prefix_rate[i] = hit / len(q_tokens)

        q_numbers = [tok for tok in q_tokens if any(ch.isdigit() for ch in tok)]
        if q_numbers:
            number_rate[i] = sum(tok in t_exact for tok in q_numbers) / len(q_numbers)

    query_matrix = normalize(vectorizer.transform(query))
    title_matrix = normalize(vectorizer.transform(title))
    similarity = np.asarray(query_matrix.multiply(title_matrix).sum(axis=1)).reshape(-1)

    df["prefix_hit_rate"] = prefix_rate
    df["number_hit_rate"] = number_rate
    df["tfidf_cosine"] = similarity.astype(np.float32)

    grouped = df.groupby("search_id", sort=False)
    df["prefix_hit_rank"] = grouped["prefix_hit_rate"].rank(ascending=False, method="average")
    df["number_hit_rank"] = grouped["number_hit_rate"].rank(ascending=False, method="average")
    df["tfidf_rank"] = grouped["tfidf_cosine"].rank(ascending=False, method="average")


def build_features(df, vectorizer):
    out = df.copy()
    _add_search_features(out)
    _add_exact_text_features(out)
    _add_extended_text_features(out, vectorizer)
    return out
