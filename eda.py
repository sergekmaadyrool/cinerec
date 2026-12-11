## Задание 2 Л18
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import config as C

FIGURES = C.BASE_DIR / "figures"
FIGURES.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
})


def load_index():
    # читает индекс фильмов
    index = pd.read_csv(C.MOVIES_INDEX, low_memory=False)

    index["vote_average_real"] = pd.to_numeric(
        index["vote_average_real"], errors="coerce").fillna(0.0)
    index["vote_count_real"] = pd.to_numeric(
        index["vote_count_real"], errors="coerce").fillna(0.0)
    index["year"] = pd.to_numeric(index["year"], errors="coerce").fillna(0).astype(int)
    index["genres_text"] = index["genres_text"].fillna("").astype(str)

    return index


def figure_ratings(index):
    # гистограмма рейтингов + возращает медиану
    rated = index[index["vote_count_real"] > 0]
    ratings = rated["vote_average_real"]

    figure, axes = plt.subplots(figsize=(8, 4.5))
    axes.hist(ratings, bins=50, color="#3b6ea5", edgecolor="white", linewidth=0.4)
    axes.set_title("Распределение рейтингов фильмов (без фильмов без оценок)")
    axes.set_xlabel("Средняя оценка зрителей (0–10)")
    axes.set_ylabel("Число фильмов")

    median = float(ratings.median())
    axes.axvline(median, color="#c9a227", linewidth=2, linestyle="--",
                 label="медиана %.2f" % median)
    axes.legend(loc="upper left")

    path = FIGURES / "fig_ratings.png"
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)

    return median


def figure_votes(index):
    # гистограама числа оценок в логарифмической шкале
    import numpy as np

    votes = index["vote_count_real"]
    values = np.log10(votes + 1.0)

    figure, axes = plt.subplots(figsize=(8, 4.5))
    axes.hist(values, bins=50, color="#2f7d46", edgecolor="white", linewidth=0.4)
    axes.set_title("Распределение числа оценок (логарифмическая шкала)")
    axes.set_xlabel("log10(1 + число оценок)")
    axes.set_ylabel("Число фильмов")

    for threshold in [50, 1000, 5000]:
        axes.axvline(np.log10(threshold + 1.0), color="#a8322c",
                     linewidth=1.2, linestyle=":", alpha=0.8)
        axes.text(np.log10(threshold + 1.0), axes.get_ylim()[1] * 0.92,
                  " %d" % threshold, color="#a8322c", fontsize=9)

    path = FIGURES / "fig_votes.png"
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def figure_genres(index):
    #Топ-15 жанров по числу фильмов
    counts = {}
    for text in index["genres_text"].tolist():
        for genre in text.split():
            name = genre.replace("_", " ")
            counts[name] = counts.get(name, 0) + 1

    pairs = []
    for name in counts:
        pairs.append((counts[name], name))
    pairs.sort(reverse=True)
    top = pairs[:15]

    names = [pair[1] for pair in reversed(top)]
    values = [pair[0] for pair in reversed(top)]

    figure, axes = plt.subplots(figsize=(8, 5))
    axes.barh(names, values, color="#5c6f8c", edgecolor="white", linewidth=0.4)
    axes.set_title("Топ-15 жанров по числу фильмов")
    axes.set_xlabel("Число фильмов")
    axes.set_ylabel("Жанр")

    for number in range(len(values)):
        axes.text(values[number] + max(values) * 0.01, number,
                  str(values[number]), va="center", fontsize=9)

    path = FIGURES / "fig_genres.png"
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)

    return top[:5]


def figure_years(index):
    #Распределение по годам выпуска
    years = index[index["year"] >= 1900]["year"]

    figure, axes = plt.subplots(figsize=(8, 4.5))
    axes.hist(years, bins=60, color="#8a6f4b", edgecolor="white", linewidth=0.3)
    axes.set_title("Распределение фильмов по годам выпуска")
    axes.set_xlabel("Год выпуска")
    axes.set_ylabel("Число фильмов")

    path = FIGURES / "fig_years.png"
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def print_summary(index, median_rating, top_genres):
    total = len(index)
    rated = int(index["in_ratings"].sum()) if "in_ratings" in index.columns else 0
    votes = index["vote_count_real"]

    print()
    print("ЧИСЛА ДЛЯ ОТЧЁТА")
    print("=" * 60)
    print("фильмов всего:                 %d" % total)
    print("фильмов с оценками:            %d (%.1f%%)" % (rated, rated / total * 100))
    print("медиана рейтинга:              %.2f" % median_rating)
    print("средний рейтинг:               %.2f" % float(index["vote_average_real"].mean()))
    print("фильмов с рейтингом 8.0+:      %d (%.1f%%)" % (
        int((index["vote_average_real"] >= 8.0).sum()),
        (index["vote_average_real"] >= 8.0).mean() * 100))
    print("фильмов с 1000+ оценок:        %d (%.1f%%)" % (
        int((votes >= 1000).sum()), (votes >= 1000).mean() * 100))
    print("фильмов с 5000+ оценок:        %d (%.1f%%)" % (
        int((votes >= 5000).sum()), (votes >= 5000).mean() * 100))
    print("медиана числа оценок:          %d" % int(votes.median()))
    print("максимум оценок у фильма:      %d" % int(votes.max()))
    print("фильмов после 2000 года:       %d (%.1f%%)" % (
        int((index["year"] >= 2000).sum()), (index["year"] >= 2000).mean() * 100))

    print()
    print("топ-5 жанров:")
    for count, name in top_genres:
        print("  %-22s %d фильмов" % (name, count))

    empty_genres = int((index["genres_text"].str.len() == 0).sum())
    print()
    print("фильмов без жанра:             %d" % empty_genres)
    print("фильмов с пустым описанием:    %d" % int((index["overview"].fillna("").str.len() == 0).sum()))
    print("=" * 60)


def main():
    index = load_index()

    median_rating = figure_ratings(index)
    figure_votes(index)
    top_genres = figure_genres(index)
    figure_years(index)

    print_summary(index, median_rating, top_genres)

    print()
    print("графики сохранены в figures/")
    for path in sorted(FIGURES.glob("fig_*.png")):
        size_kb = path.stat().st_size / 1024
        print("  %-20s %.0f КБ" % (path.name, size_kb))


if __name__ == "__main__":
    main()
