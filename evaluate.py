## 1.4 метрики(рекомендации) / задание 6
import json
import time

import numpy as np
import pandas as pd

import config as C
import models

POSITIVE_RATING = 4.0
USERS_TO_CHECK = 200
K_VALUES = [5, 10, 20]


def prepare():
    ratings = models.load_ratings()
    train, val, test = models.split_three_way(ratings)

    loaded = models.load_ncf()
    item_ids = np.load(C.CACHE_DIR / "ncf_items.npy")

    # что пользователь уже оценил в train — это нельзя рекомендовать
    seen = {}
    for user_id, movie_id in zip(train["userId"].to_numpy(), train["movieId"].to_numpy()):
        seen.setdefault(int(user_id), set()).add(int(movie_id))

    # что понравилось на валидации — это «правильные ответы»
    positives = {}
    liked = val[val["rating"] >= POSITIVE_RATING]
    for user_id, movie_id in zip(liked["userId"].to_numpy(), liked["movieId"].to_numpy()):
        positives.setdefault(int(user_id), set()).add(int(movie_id))

    return loaded, item_ids, seen, positives


def popularity_by_movie():
    # голоса по фильмам для baseline
    index = pd.read_csv(C.MOVIES_INDEX, usecols=["id", "vote_count_real"])
    votes = {}
    ids = pd.to_numeric(index["id"], errors="coerce")
    counts = pd.to_numeric(index["vote_count_real"], errors="coerce").fillna(0.0)

    for position in range(len(index)):
        movie_id = ids.iloc[position]
        if pd.notna(movie_id):
            votes[int(movie_id)] = float(counts.iloc[position])

    return votes


def ranking_from_scores(movie_ids, scores, seen, k_max):
    # топ-k фильмов по скору, кроме тех, что пользователь уже видел
    order = np.argsort(-scores)
    ranking = []

    for position in order:
        movie_id = int(movie_ids[position])
        if movie_id in seen:
            continue
        ranking.append(movie_id)
        if len(ranking) >= k_max:
            break

    return ranking


def ranking_by_popularity(movie_ids, votes, seen, k_max):
    # топ-k по популярности
    scores = np.zeros(len(movie_ids), dtype=np.float32)
    for position in range(len(movie_ids)):
        scores[position] = votes.get(int(movie_ids[position]), 0.0)
    return ranking_from_scores(movie_ids, scores, seen, k_max)


def ndcg(ranking, positives, k):
    # считает NDCG@k
    dcg = 0.0
    for position in range(min(k, len(ranking))):
        if ranking[position] in positives:
            dcg = dcg + 1.0 / np.log2(position + 2.0)

    ideal_hits = min(k, len(positives))
    idcg = 0.0
    for position in range(ideal_hits):
        idcg = idcg + 1.0 / np.log2(position + 2.0)

    if idcg <= 0:
        return 0.0
    return dcg / idcg


def metrics_for_user(ranking, positives):
    # считает Precision, Recall и NDCG для одного пользователя
    result = {}

    for k in K_VALUES:
        top = ranking[:k]
        hits = 0
        for movie_id in top:
            if movie_id in positives:
                hits = hits + 1

        result["precision@%d" % k] = hits / float(k)
        result["recall@%d" % k] = hits / float(len(positives)) if len(positives) > 0 else 0.0
        result["ndcg@%d" % k] = ndcg(ranking, positives, k)

    return result


def evaluate(loaded, item_ids, seen, positives, votes, limit=USERS_TO_CHECK):
    # средние метрики по 200 пользователям
    k_max = max(K_VALUES)
    votes_by_id = votes

    candidates = []
    for user_id in positives:
        if user_id in loaded["user_to_index"] and len(positives[user_id]) > 0:
            candidates.append(user_id)

    rng = np.random.default_rng(C.RANDOM_STATE)
    if len(candidates) > limit:
        picked = rng.choice(len(candidates), size=limit, replace=False)
        candidates = [candidates[index] for index in picked]

    print("пользователей в оценке:", len(candidates))

    rows_ncf = []
    rows_popularity = []
    unique_recommended = set()

    for user_id in candidates:
        user_seen = seen.get(user_id, set())

        scores = models.ncf_scores_for_user(user_id, loaded)
        if scores is None:
            continue
        scores = scores.astype(np.float64)

        ranking = ranking_from_scores(item_ids, scores, user_seen, k_max)
        rows_ncf.append(metrics_for_user(ranking, positives[user_id]))
        unique_recommended.update(ranking)

        popular = ranking_by_popularity(item_ids, votes_by_id, user_seen, k_max)
        rows_popularity.append(metrics_for_user(popular, positives[user_id]))

    return pd.DataFrame(rows_ncf), pd.DataFrame(rows_popularity), len(unique_recommended)


def main():
    started = time.perf_counter()

    loaded, item_ids, seen, positives = prepare()
    votes = popularity_by_movie()

    table_ncf, table_popularity, unique_count = evaluate(
        loaded, item_ids, seen, positives, votes
    )

    metrics = list(table_ncf.columns)

    print()
    print("%-14s %10s %12s %10s" % ("метрика", "NCF", "популярность", "разница"))
    print("-" * 50)

    summary = {}
    for metric in metrics:
        ncf_value = float(table_ncf[metric].mean())
        popularity_value = float(table_popularity[metric].mean())
        summary[metric] = {
            "ncf": round(ncf_value, 4),
            "popularity": round(popularity_value, 4),
        }
        print("%-14s %10.4f %12.4f %+10.4f" % (
            metric, ncf_value, popularity_value, ncf_value - popularity_value))

    users = len(table_ncf)
    print()
    print("пользователей в оценке:", users)
    print("уникальных фильмов в рекомендациях NCF: %d из %d" % (
        unique_count, len(np.load(C.CACHE_DIR / "ncf_items.npy"))))
    print("время: %.1f сек" % (time.perf_counter() - started))

    result = {
        "users": users,
        "k_values": K_VALUES,
        "positive_rating": POSITIVE_RATING,
        "metrics": summary,
        "unique_recommended": unique_count,
        "catalog_size": int(len(item_ids)),
    }

    path = C.CACHE_DIR / "ranking_metrics.json"
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)

    print("сохранено в cache/ranking_metrics.json")


if __name__ == "__main__":
    main()
