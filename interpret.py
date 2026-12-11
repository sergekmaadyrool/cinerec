# Задание 8 интерпретация модели

import json

import matplotlib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score

import config as C
import filters

FIGURES = C.BASE_DIR / "figures"
TOP_FEATURES = 10
N_REPEATS = 3


def make_split(count):
    # делит фильмы на train/val/test
    rng = np.random.default_rng(C.RANDOM_STATE)
    indices = np.arange(count)
    rng.shuffle(indices)

    n_test = int(count * 0.2)
    n_val = int(count * 0.2)

    test = indices[:n_test]
    val = indices[n_test:n_test + n_val]
    train = indices[n_test + n_val:]

    return train, val, test


def train_probe(matrix, target, train):
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=C.RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(matrix[train], target[train])
    return model


def build_importance(model, matrix, target, val, columns):
    # permutation importance для валидации
    result = permutation_importance(
        model,
        matrix[val],
        target[val],
        n_repeats=N_REPEATS,
        random_state=C.RANDOM_STATE,
        scoring="f1",
        n_jobs=-1,
    )

    pairs = []
    for position in range(len(columns)):
        pairs.append((float(result.importances_mean[position]),
                      float(result.importances_std[position]),
                      columns[position]))
    pairs.sort(reverse=True)

    return pairs[:TOP_FEATURES]


def draw_importance(pairs):
    # график топ 10 признаков
    names = [pair[2].replace("_", " ") for pair in reversed(pairs)]
    values = [pair[0] for pair in reversed(pairs)]

    figure, axes = plt.subplots(figsize=(8, 4.5))
    axes.barh(names, values, color="#3b6ea5", edgecolor="white", linewidth=0.4)
    axes.set_title("Permutation importance (валидация, снижение F1)")
    axes.set_xlabel("Насколько падает F1 при перемешивании признака")
    axes.set_ylabel("Признак")
    axes.grid(alpha=0.25, linestyle="--")

    path = FIGURES / "fig_importance.png"
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)

    return path


def explain_row(row, columns, importance, train_matrix, name):
    # объяснение одного фильма через отклонения в сигмах
    means = train_matrix.mean(axis=0)
    deviations = train_matrix.std(axis=0)
    deviations[deviations == 0] = 1.0

    lookup = {}
    for position in range(len(columns)):
        lookup[columns[position]] = position

    reasons = []
    for weight, spread, column in importance:
        position = lookup[column]
        z = (row[position] - means[position]) / deviations[position]
        contribution = abs(z) * weight
        direction = "выше среднего"
        if z < 0:
            direction = "ниже среднего"
        reasons.append({
            "feature": column,
            "z_score": round(float(z), 2),
            "importance": round(weight, 4),
            "contribution": round(float(contribution), 4),
            "text": "%s %s на %.1f сигм" % (column, direction, abs(z)),
        })

    reasons.sort(key=lambda item: item["contribution"], reverse=True)
    return reasons[:4]


def find_cases(model, matrix, target, val, columns, movies):
    # выбор верного и ошибочного предсказания
    probabilities = model.predict_proba(matrix[val])[:, 1]
    truth = target[val]
    predicted = (probabilities >= 0.5).astype(int)
    titles = movies["title"].to_numpy()[val]

    good = None
    bad = None

    for position in range(len(truth)):
        if predicted[position] == truth[position] and probabilities[position] > 0.9:
            if good is None:
                good = position
        if predicted[position] != truth[position] and abs(probabilities[position] - 0.5) > 0.35:
            if bad is None:
                bad = position
        if good is not None and bad is not None:
            break

    return good, bad, probabilities, truth, predicted, titles


def main():
    movies, matrix, target, columns = filters.load_training_data()
    train, val, test = make_split(len(matrix))

    model = train_probe(matrix, target, train)

    value_f1 = f1_score(target[val], model.predict(matrix[val]), zero_division=0)
    print("F1 модели на валидации: %.4f" % value_f1)

    print()
    print("считаю permutation importance (%d повтора, %d признаков) ..."
          % (N_REPEATS, len(columns)))
    importance = build_importance(model, matrix, target, val, columns)

    print()
    print("%-30s %12s %10s" % ("признак", "падение F1", "разброс"))
    print("-" * 56)
    for weight, spread, column in importance:
        print("%-30s %12.4f %10.4f" % (column, weight, spread))

    path = draw_importance(importance)
    print()
    print("график:", path.name)

    good, bad, probabilities, truth, predicted, titles = find_cases(
        model, matrix, target, val, columns, movies
    )

    print()
    print("=" * 74)
    print("РАЗБОР ДВУХ ПРЕДСКАЗАНИЙ")
    print("=" * 74)

    cases = []

    if good is not None:
        row = matrix[val][good]
        reasons = explain_row(row, columns, importance, matrix[train], "верное")

        print()
        print("Случай 1 (верное предсказание)")
        print("  фильм:      %s" % titles[good])
        print("  предсказано: хороший фильм, вероятность %.2f" % probabilities[good])
        print("  ожидалось:   хороший фильм (так и есть)")
        print("  почему:")
        for reason in reasons:
            print("    - %s (вклад %.3f)" % (reason["text"], reason["contribution"]))

        cases.append({
            "kind": "верное",
            "title": str(titles[good]),
            "probability": round(float(probabilities[good]), 3),
            "truth": int(truth[good]),
            "reasons": reasons,
        })

    if bad is not None:
        row = matrix[val][bad]
        reasons = explain_row(row, columns, importance, matrix[train], "ошибочное")

        expected = "хороший" if truth[bad] == 1 else "слабый"
        printed = "хороший" if predicted[bad] == 1 else "слабый"

        print()
        print("Случай 2 (ошибка)")
        print("  фильм:      %s" % titles[bad])
        print("  предсказано: %s фильм, вероятность %.2f" % (printed, probabilities[bad]))
        print("  ожидалось:   %s фильм" % expected)
        print("  почему:")
        for reason in reasons:
            print("    - %s (вклад %.3f)" % (reason["text"], reason["contribution"]))

        cases.append({
            "kind": "ошибочное",
            "title": str(titles[bad]),
            "probability": round(float(probabilities[bad]), 3),
            "predicted": int(predicted[bad]),
            "truth": int(truth[bad]),
            "reasons": reasons,
        })

    print()
    print("=" * 74)
    print("ВАЖНО: permutation importance показывает корреляционную связь.")
    print("Признак, важный для модели, не обязательно является причиной:")
    print("он лишь снижает качество при перемешивании на этой выборке.")
    print("=" * 74)

    data = {
        "f1_val": round(float(value_f1), 4),
        "top_features": [
            {"feature": column, "importance": round(weight, 4), "spread": round(spread, 4)}
            for weight, spread, column in importance
        ],
        "cases": cases,
    }

    with open(C.CACHE_DIR / "interpret.json", "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)

    print()
    print("сохранено в cache/interpret.json")


if __name__ == "__main__":
    main()
