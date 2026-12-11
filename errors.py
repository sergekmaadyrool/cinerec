## Задание 7 - сложные случаи
import json

import numpy as np
import pandas as pd

import config as C
import content
import filters
import hybrid
import models

TOP_K = 10


def case_typo():
    #Случай 1: опечатка в запросе
    wrong = content.search("matrx", top_n=5)
    right = content.search("matrix", top_n=5)

    predicted = wrong["title"].tolist()[:3] if len(wrong) > 0 else []
    expected = right["title"].tolist()[:1] if len(right) > 0 else []

    vectorizers = content.get_vectors()["vectorizers"]
    known = "matrx" in vectorizers["plot"].vocabulary_

    return {
        "case": "опечатка в запросе",
        "input": "matrx",
        "predicted": ", ".join(str(title) for title in predicted),
        "expected": ", ".join(str(title) for title in expected),
        "cause": ("слова «matrx» нет в словаре TF-IDF, вектор запроса нулевой, "
                  "поэтому остаётся только бонус популярности — %s"
                  % ("подтверждено" if not known else "слово есть в словаре")),
        "check": "тест «неизвестное слово -> пустая выдача»; ввести порог по чистому совпадению",
    }


def case_short_plot():
    ##Случай 2: странный фильм среди похожих.
    ids, _ = content.find_movie_ids_by_titles(["Inception"])
    table = hybrid.similar_combined(ids[0], top_n=12)

    found = None
    for position in range(len(table)):
        title = str(table.iloc[position]["title"])
        if "Pitch Perfect" in title:
            found = table.iloc[position]

    index = content.load_index()
    target = index[index["title"] == "Pitch Perfect 2"]

    overview_words = 0
    shared_words = []
    if len(target) > 0:
        overview_words = len(str(target.iloc[0]["overview"]).split())

        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

        source = index[index["id"] == ids[0]]
        source_words = set()
        target_words = set()
        if len(source) > 0:
            source_words = set(str(source.iloc[0]["overview"]).lower().split())
        target_words = set(str(target.iloc[0]["overview"]).lower().split())

        common = source_words & target_words
        for word in common:
            if word in ENGLISH_STOP_WORDS or len(word) < 4:
                continue
            shared_words.append(word)
        shared_words.sort()

    predicted = "«Pitch Perfect 2» среди 12 похожих" if found is not None else "не попал"
    reason = str(found["reason"]) if found is not None else "—"

    return {
        "case": "странный фильм среди похожих на Inception",
        "input": "Inception",
        "predicted": "%s (причина: %s)" % (predicted, reason),
        "expected": "фантастика или триллер с похожим сюжетом",
        "cause": ("описание из %d слов, общих значимых слов с Inception: %s — "
                  "одного совпадения хватает, чтобы пройти порог"
                  % (overview_words, ", ".join(shared_words[:4]) or "нет")),
        "check": "поднять порог для сюжета до 1000 голосов и требовать 2+ общих слова",
    }


def case_fuzzy_popularity():
    ##Случай 3: нечёткая оценка по устаревшей популярности.
    old_input = 0.0001
    new_input = hybrid.popularity_for_fuzzy(3500)

    old_score = filters.fuzzy_score(old_input, 7.1)
    new_score = filters.fuzzy_score(new_input, 7.1)

    return {
        "case": "нечёткая оценка «Матрицы: Перезагрузка»",
        "input": "popularity = 0.0001 (срез 2017 года)",
        "predicted": "старый вход -> %.2f из 10 (неизвестный фильм)" % old_score,
        "expected": "8+ из 10: у фильма 3500 голосов и рейтинг 7.1",
        "cause": ("поле popularity в датасете обнулилось; заменил вход на "
                  "логарифм числа голосов, теперь %.2f" % new_score),
        "check": "сравнить fuzzy на старом и новом входе (%.2f против %.2f)"
                 % (old_score, new_score),
    }


def case_cold_film():
    #Случай 4: фильм вне обучения — холодный старт.
    index = content.load_index()

    # берём фильм, у которого нет ни оценок в TMDB, ни истории в MovieLens
    without = index[(index["vote_count_real"] == 0) & (index["in_ratings"] == 0)]
    movie_id = int(without.iloc[0]["id"])

    card = content.movie_card(movie_id)
    similar = hybrid.similar_combined(movie_id, top_n=5)

    item_ids = np.load(C.CACHE_DIR / "ncf_items.npy") if (C.CACHE_DIR / "ncf_items.npy").exists() else np.array([])
    in_network = bool(movie_id in set(int(value) for value in item_ids))

    return {
        "case": "фильм вне обучения (холодный старт)",
        "input": "%s (id %d)" % (card["title"][:34], movie_id),
        "predicted": "карточка есть, похожих %d, в сети NCF: %s"
                     % (len(similar), "да" if in_network else "нет"),
        "expected": "рекомендации только через контентную похожесть",
        "cause": ("у фильма in_ratings = %d и он %s вошёл в обучение сети, "
                  "поэтому сигнал NCF для него нулевой"
                  % (int(card["has_ratings"]), "" if in_network else "не")),
        "check": "проверить отсутствие id в cache/ncf_items.npy",
    }


def case_catalog_coverage():
    #Случай 5: низкий охват каталога.
    metrics_file = C.CACHE_DIR / "ranking_metrics.json"
    if metrics_file.exists():
        with open(metrics_file, "r", encoding="utf-8") as handle:
            metrics = json.load(handle)
        unique = metrics.get("unique_recommended", 0)
        catalog = metrics.get("catalog_size", 1)
    else:
        unique = 0
        catalog = 12534

    share = unique / catalog * 100 if catalog > 0 else 0.0

    return {
        "case": "низкий охват каталога",
        "input": "200 пользователей, топ-10 каждому",
        "predicted": "в рекомендациях только %d фильмов из %d (%.0f%%)"
                     % (unique, catalog, share),
        "expected": "шире охват: разные пользователи должны получать разные фильмы",
        "cause": "сеть тянется к популярным фильмам, редкие почти не выигрывают",
        "check": "добавить штраф за популярность или diversity-фильтр в ранжирование",
    }


def case_svd_vs_baseline():
    #Случай 6: SVD не лучше простого baseline.
    table = pd.read_csv(C.SVD_RESULTS if hasattr(C, "SVD_RESULTS")
                        else C.CACHE_DIR / "svd_results.csv")
    best_rmse = float(table["rmse"].min())
    best_components = int(table.sort_values("rmse").iloc[0]["n_components"])

    ratings = models.load_ratings()
    train, val, _ = models.split_three_way(ratings)
    baseline = models.baseline_rmse(train, val)

    return {
        "case": "SVD проигрывает baseline",
        "input": "SVD n=%d против «среднее фильма + поправка»" % best_components,
        "predicted": "SVD RMSE %.4f" % best_rmse,
        "expected": "RMSE должен быть ниже baseline %.4f" % baseline,
        "cause": ("SVD минимизирует ошибку восстановления матрицы, а не прогноза; "
                  "при разреженности 93% и train 60% данных ему не хватает"),
        "check": "сравнить с FunkSVD, который вычитает смещения до разложения",
    }


def main():
    cases = [
        case_typo(),
        case_short_plot(),
        case_fuzzy_popularity(),
        case_cold_film(),
        case_catalog_coverage(),
        case_svd_vs_baseline(),
    ]

    print()
    print("=" * 74)
    print("АНАЛИЗ СЛОЖНЫХ СЛУЧАЕВ")
    print("=" * 74)

    for number in range(len(cases)):
        case = cases[number]
        print()
        print("%d. %s" % (number + 1, case["case"].upper()))
        print("   вход:       %s" % case["input"])
        print("   выдано:     %s" % case["predicted"])
        print("   ожидалось:  %s" % case["expected"])
        print("   причина:    %s" % case["cause"])
        print("   как проверить: %s" % case["check"])

    path = C.CACHE_DIR / "errors.json"
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(cases, handle, ensure_ascii=False, indent=2)

    print()
    print("=" * 74)
    print("случаев разобрано: %d, сохранено в cache/errors.json" % len(cases))
    print("=" * 74)


if __name__ == "__main__":
    main()
