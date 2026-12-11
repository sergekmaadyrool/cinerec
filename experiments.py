# Задание 5
import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score

import config as C
import content
import filters
import hybrid
import models

SVD_COMPONENTS = [2, 5, 10, 20, 50]
TREE_COUNTS = [50, 100, 200, 400]
USERS_FOR_SIGNAL = 100
FIXED_THRESHOLD = 0.25      
TOP_K = 10


def print_header(number, hypothesis, factor):
    print()
    print("=" * 74)
    print("ЭКСПЕРИМЕНТ %s" % number)
    print("=" * 74)
    print("гипотеза (до запуска): %s" % hypothesis)
    print("меняется один фактор:  %s" % factor)
    print()


def experiment_svd():
    print_header(
        "H1",
        "с ростом числа компонент SVD ошибка на валидации падает, "
        "но после 20–50 компонент прирост становится малым",
        "n_components = 2, 5, 10, 20, 50",
    )

    ratings = models.load_ratings()
    info = models.build_sparse_matrix(ratings)
    train, val, _ = models.split_three_way(ratings)

    result = models.train_svd(train, val, info, SVD_COMPONENTS)
    table = result["results"].sort_values("n_components")

    print()
    print("%-14s %10s %12s" % ("компонент", "RMSE (val)", "дисперсия, %"))
    print("-" * 40)
    for position in range(len(table)):
        row = table.iloc[position]
        print("%-14d %10.4f %12.2f" % (
            int(row["n_components"]), float(row["rmse"]),
            float(row["explained_variance_%"])))

    best = result["best_components"]
    best_rmse = result["best_rmse"]
    worst_rmse = float(table.iloc[0]["rmse"])
    gain = (worst_rmse - best_rmse) / worst_rmse * 100

    conclusion = (
        "лучшее n = %d, RMSE %.4f; переход с 2 на %d компонент дал %.1f%%"
        % (best, best_rmse, best, gain)
    )
    print()
    print("вывод:", conclusion)

    rows = []
    for position in range(len(table)):
        row = table.iloc[position]
        rows.append({
            "n_components": int(row["n_components"]),
            "rmse_val": float(row["rmse"]),
            "explained_variance": float(row["explained_variance_%"]),
        })

    return {
        "hypothesis": "больше компонент -> меньше RMSE, прирост затухает",
        "factor": "n_components",
        "metric": "RMSE на val",
        "rows": rows,
        "conclusion": conclusion,
    }


def experiment_forest_trees():
    print_header(
        "H2",
        "увеличение числа деревьев повышает F1 на валидации, "
        "но после 200 деревьев прирост почти прекращается",
        "n_estimators = 50, 100, 200, 400",
    )

    movies, matrix, target, columns = filters.load_training_data()
    (x_train, y_train), (x_val, y_val), _ = filters.split_matrix(matrix, target)

    rows = []
    print("%-14s %10s %10s %12s" % ("деревьев", "F1 (val)", "ROC-AUC", "секунд"))
    print("-" * 50)

    for count in TREE_COUNTS:
        started = time.perf_counter()
        model = RandomForestClassifier(
            n_estimators=count,
            random_state=C.RANDOM_STATE,
            n_jobs=-1,
        )
        model.fit(x_train, y_train)
        elapsed = time.perf_counter() - started

        probabilities = model.predict_proba(x_val)[:, 1]
        predictions = (probabilities >= FIXED_THRESHOLD).astype(int)

        value_f1 = float(f1_score(y_val, predictions, zero_division=0))
        value_auc = float(roc_auc_score(y_val, probabilities))

        rows.append({
            "n_estimators": count,
            "f1_val": round(value_f1, 4),
            "roc_auc_val": round(value_auc, 4),
            "seconds": round(elapsed, 1),
        })
        print("%-14d %10.4f %10.4f %12.1f" % (count, value_f1, value_auc, elapsed))

    best = max(rows, key=lambda item: item["f1_val"])
    first = rows[0]["f1_val"]
    gain = (best["f1_val"] - first) / first * 100

    conclusion = (
        "лучший F1 %.4f при %d деревьях; переход с 50 к %d дал %.1f%% при "
        "росте времени в %.1f раза"
        % (best["f1_val"], best["n_estimators"], best["n_estimators"], gain,
           best["seconds"] / max(0.1, rows[0]["seconds"]))
    )
    print()
    print("вывод:", conclusion)

    return {
        "hypothesis": "больше деревьев -> выше F1, после 200 прирост мал",
        "factor": "n_estimators",
        "metric": "F1 на val (порог 0.25)",
        "rows": rows,
        "conclusion": conclusion,
    }


def experiment_signal():
    print_header(
        "H3",
        "для пользователей с историей оценок персонализированная сеть даёт "
        "лучший Precision@10, чем контентная похожесть",
        "источник сигнала: content против NCF",
    )

    ratings = models.load_ratings()
    train, val, _ = models.split_three_way(ratings)

    loaded = models.load_ncf()
    item_ids = np.load(C.CACHE_DIR / "ncf_items.npy")
    bridge = hybrid.load_bridge_mapping()
    vectors = content.get_vectors()["features"]
    index = content.load_index()

    liked_train = train[train["rating"] >= 4.0]
    positives = val[val["rating"] >= 4.0]

    likes_by_user = {}
    for user_id, movie_id in zip(liked_train["userId"].to_numpy(),
                                 liked_train["movieId"].to_numpy()):
        likes_by_user.setdefault(int(user_id), []).append(int(movie_id))

    answers = {}
    for user_id, movie_id in zip(positives["userId"].to_numpy(),
                                 positives["movieId"].to_numpy()):
        answers.setdefault(int(user_id), set()).add(int(movie_id))

    seen = {}
    for user_id, movie_id in zip(train["userId"].to_numpy(), train["movieId"].to_numpy()):
        seen.setdefault(int(user_id), set()).add(int(movie_id))

    candidates = []
    for user_id in answers:
        if user_id in likes_by_user and user_id in loaded["user_to_index"]:
            candidates.append(user_id)

    rng = np.random.default_rng(C.RANDOM_STATE)
    if len(candidates) > USERS_FOR_SIGNAL:
        picked = rng.choice(len(candidates), size=USERS_FOR_SIGNAL, replace=False)
        candidates = [candidates[index] for index in picked]

    content_hits = []
    network_hits = []

    for user_id in candidates:
        user_seen = seen.get(user_id, set())
        user_answers = answers[user_id]

        # --- контентный профиль: средний вектор любимых фильмов ---
        rows_features = []
        for movie_id in likes_by_user[user_id][:10]:
            position = bridge.get(movie_id)
            if position is not None:
                rows_features.append(vectors[position])

        if len(rows_features) > 0:
            profile = np.mean(np.array(rows_features), axis=0)
            norm = np.linalg.norm(profile)
            if norm > 0:
                profile = profile / norm

            scores = vectors @ profile
            order = np.argsort(-scores)
            top = []
            for position in order:
                movie_id = int(index.iloc[position]["id"])
                if movie_id in user_seen:
                    continue
                top.append(movie_id)
                if len(top) >= TOP_K:
                    break
            content_hits.append(len(set(top) & user_answers) / TOP_K)

        # --- нейросеть ---
        network_scores = models.ncf_scores_for_user(user_id, loaded)
        if network_scores is not None:
            order = np.argsort(-network_scores)
            top = []
            for position in order:
                movie_id = int(item_ids[position])
                if movie_id in user_seen:
                    continue
                top.append(movie_id)
                if len(top) >= TOP_K:
                    break
            network_hits.append(len(set(top) & user_answers) / TOP_K)

    content_mean = float(np.mean(content_hits)) if len(content_hits) > 0 else 0.0
    network_mean = float(np.mean(network_hits)) if len(network_hits) > 0 else 0.0

 
    random_level = 10.0 * 60.0 / max(1.0, float(len(item_ids)))

    print("%-26s %12s" % ("источник сигнала", "Precision@10"))
    print("-" * 40)
    print("%-26s %12.4f" % ("контент (признаки)", content_mean))
    print("%-26s %12.4f" % ("нейросеть NCF", network_mean))
    print("%-26s %12.4f" % ("случайный выбор", random_level))
    print()
    print("пользователей:", len(candidates))

    if network_mean > content_mean and content_mean > 0:
        ratio = network_mean / content_mean
        conclusion = ("сеть лучше контента в %.0f раз (%.4f против %.4f); "
                      "случайный уровень %.4f" % (ratio, network_mean,
                                                   content_mean, random_level))
    else:
        conclusion = ("контент не хуже сети: %.4f против %.4f"
                      % (content_mean, network_mean))

    print("вывод:", conclusion)

    return {
        "hypothesis": "NCF лучше контента для пользователей с историей",
        "factor": "источник сигнала",
        "metric": "Precision@10",
        "rows": [
            {"signal": "content", "precision@10": round(content_mean, 4),
             "users": len(content_hits)},
            {"signal": "ncf", "precision@10": round(network_mean, 4),
             "users": len(network_hits)},
        ],
        "conclusion": conclusion,
    }


def main():
    started = time.perf_counter()

    results = {}
    results["H1"] = experiment_svd()
    results["H2"] = experiment_forest_trees()
    results["H3"] = experiment_signal()

    path = C.CACHE_DIR / "experiments.json"
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, ensure_ascii=False, indent=2)

    print()
    print("=" * 74)
    print("ИТОГ ТРЁХ ЭКСПЕРИМЕНТОВ")
    print("=" * 74)
    for name in ["H1", "H2", "H3"]:
        print("%s | %s" % (name, results[name]["conclusion"]))

    print()
    print("сохранено в cache/experiments.json")
    print("время: %.1f сек" % (time.perf_counter() - started))


if __name__ == "__main__":
    main()
