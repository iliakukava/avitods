# Ранжирование объявлений в поиске

Решение тестового задания Avito Data Science Bootcamp.

## Подход

Модель — `CatBoostRanker` с функцией потерь `YetiRank` (`iterations=400`, `depth=6`, `learning_rate=0.1`, `random_seed=42`).

Признаки:
- исходные числовые, категориальные (`category`, `location_id`) и признаки истории просмотров;
- внутри выдачи (`search_id`): размер выдачи, ранги `pctr` и цены, `log1p(price)` и разность `log1p(price)` с `log1p` медианы цены выдачи;
- текстовое совпадение `query` и `title`: доля точных совпадений слов, число общих слов, вхождение запроса, совпадение 4-символьных префиксов, совпадение числовых токенов, косинусное сходство TF-IDF и ранги этих метрик внутри выдачи.

Локальная валидация — временное разбиение: обучение на днях 0–3, оценка NDCG@10 на дне 4. Словарь TF-IDF обучается только на обучающей части (в финальной модели — на всех днях `train`, без `test`).

## Результаты

| Решение | NDCG@10 (Stepik) |
|---|---:|
| Baseline (`pctr`) | 0.26170417 |
| `CatBoostRanker` (финальное решение) | **0.29277931** |

Локальный NDCG@10 на дне 4 — `0.297606`.

## Зависимости и данные

Требуется Python 3.12 и пакеты из `requirements.txt`.

Распакуйте `train.csv.gz` и `test.csv.gz` в `data/`, а исходный `test.csv.gz` поместите в корень проекта:

```text
data/
  train.csv
  test.csv
test.csv.gz
```

## Запуск

```bash
python -m pip install -r requirements.txt
python train_predict.py
```

`train_predict.py` обучает финальную модель, сохраняет её в `models/catboost_ranker_v2.cbm`, записывает `submission.csv` и упаковывает ответ в `submission-top10.txt` с помощью официального `pack_submission.py`. Для повторного запуска удалите `submission.csv` и `submission-top10.txt`.

Локальная валидация:

```bash
python validate.py
```

## Файлы

- `features.py` — генерация признаков и обучение TF-IDF
- `metric.py` — расчёт NDCG@10 по условию задания
- `validate.py` — временная валидация на дне 4
- `train_predict.py` — финальное обучение, предсказание и упаковка
- `pack_submission.py` — официальный скрипт упаковки (без изменений)
