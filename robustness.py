## Задание 10 тесты и шум

import json
import time

import numpy as np

import config as C
import content
import hybrid

EMPTY_RESULT = "пустая выдача без ошибки"


def check_invariants():
    print("=" * 74)
    print("ЧАСТЬ 1. АВТОМАТИЧЕСКИЕ ПРОВЕРКИ")
    print("=" * 74)

    index = content.load_index()
    checks = []

    checks.append(("индекс загружен", len(index) == 45433))
    checks.append(("id уникальны", index["id"].nunique() == len(index)))
    checks.append(("нет отрицательных голосов",
                   bool((index["vote_count_real"] >= 0).all())))
    checks.append(("рейтинги в диапазоне 0..10",
                   bool(((index["vote_average_real"] >= 0) &
                         (index["vote_average_real"] <= 10)).all())))

    posters_ok = True
    for path in index["poster_path"].tolist():
        if len(str(path)) > 0 and not str(path).startswith("/"):
            posters_ok = False
            break
    checks.append(("пути постеров корректны", posters_ok))

    empty_search = content.search("", top_n=5)
    checks.append(("пустой запрос не падает", len(empty_search) == 0))

    missing_card = content.movie_card(999999999)
    checks.append(("несуществующий фильм -> None", missing_card is None))

    rf_scores = hybrid.load_rf_scores()
    checks.append(("RF-скоры в диапазоне 0..1",
                   bool((rf_scores >= 0).all() and (rf_scores <= 1).all())))

    threshold = hybrid.load_quality_threshold()
    checks.append(("порог качества разумный", 0.0 < threshold < 1.0))

    passed = 0
    for name, result in checks:
        mark = "OK" if result else "ПРОВАЛ"
        if result:
            passed = passed + 1
        print("  %-38s %s" % (name, mark))

    print()
    print("пройдено: %d из %d" % (passed, len(checks)))

    return passed, len(checks)


def scenario_search_exact():
    #обычный сценарий:  поиск по названию
    table = content.search("The Matrix", top_n=5)
    titles = table["title"].tolist() if len(table) > 0 else []
    found = False
    for title in titles[:3]:
        if "matrix" in str(title).lower():
            found = True
    return found, titles[0] if len(titles) > 0 else "нет"


def scenario_search_theme():
    #обычный сценарий: поиск по теме
    table = content.search("space", top_n=5)
    return len(table) == 5, "нашлось %d" % len(table)


def scenario_movie_card():
    #обычный сценарий: карточка существующего фильма заполнена корректно
    ids, _ = content.find_movie_ids_by_titles(["Inception"])
    card = content.movie_card(ids[0])
    ok = card is not None and len(card["title"]) > 0 and card["year"] > 1900
    return ok, card["title"] if card is not None else "нет"


def scenario_similar():
    # обычный сценарий: похожие фильмы
    ids, _ = content.find_movie_ids_by_titles(["Inception"])
    table = hybrid.similar_combined(ids[0], top_n=12)
    ok = len(table) == 12 and ids[0] not in table["id"].tolist()
    return ok, "%d фильмов" % len(table)


def scenario_recommend():
    # обычный сценарий: рекомендации по списку
    table = hybrid.recommend(liked_titles=["Inception", "The Matrix", "Heat"], top_n=10)
    ok = len(table) == 10
    return ok, "%d фильмов" % len(table)


def scenario_typo():
    #сложый сценарий: опечатка в запросе
    table = content.search("matrx", top_n=5)
    titles = table["title"].tolist() if len(table) > 0 else []
    found = False
    for title in titles:
        if "matrix" in str(title).lower():
            found = True
    return True, "не упала, нашла: %s" % ("да" if found else "нет")


def scenario_no_ratings():
    # сложный сценарий: фильм без оценок
    index = content.load_index()
    without = index[index["vote_count_real"] == 0]
    movie_id = int(without.iloc[0]["id"])

    card = content.movie_card(movie_id)
    similar = hybrid.similar_combined(movie_id, top_n=5)

    ok = card is not None and len(similar) > 0
    return ok, "%s, похожих: %d" % (str(card["title"])[:30], len(similar))


def scenario_many_films():
    # сложный сценарий: список из 50 фильмов
    index = content.load_index()
    popular = index.sort_values("vote_count_real", ascending=False).head(50)
    titles = popular["title"].tolist()

    started = time.perf_counter()
    table = hybrid.recommend(liked_titles=titles, top_n=10)
    elapsed = time.perf_counter() - started

    ok = len(table) <= 10 and elapsed < 60
    return ok, "%d фильмов за %.1f сек" % (len(table), elapsed)


def scenario_empty_query():
    #  некорректный ввод: пустой запрос
    table = content.search("", top_n=5)
    ok = len(table) == 0
    return ok, EMPTY_RESULT if ok else "вернула %d строк" % len(table)


def scenario_garbage_query():
    # некорректный ввод: мусорный ввод
    query = ("фильм про космос " * 300) + "<script>alert(1)</script> 🎬" * 20
    started = time.perf_counter()
    table = content.search(query, top_n=5)
    elapsed = time.perf_counter() - started

    ok = elapsed < 60
    return ok, "%d строк за %.1f сек" % (len(table), elapsed)


def run_scenarios():
    print()
    print("=" * 74)
    print("ЧАСТЬ 2. ДЕСЯТЬ СЦЕНАРИЕВ")
    print("=" * 74)
    print("%-4s %-10s %-24s %-9s %s" % ("#", "тип", "сценарий", "статус", "результат"))
    print("-" * 74)

    scenarios = [
        ("обычный", "поиск точного названия", scenario_search_exact),
        ("обычный", "поиск по теме", scenario_search_theme),
        ("обычный", "карточка фильма", scenario_movie_card),
        ("обычный", "похожие фильмы", scenario_similar),
        ("обычный", "рекомендации по списку", scenario_recommend),
        ("сложный", "опечатка в запросе", scenario_typo),
        ("сложный", "фильм без оценок", scenario_no_ratings),
        ("сложный", "список из 50 фильмов", scenario_many_films),
        ("некорректный", "пустой запрос", scenario_empty_query),
        ("некорректный", "мусорный ввод", scenario_garbage_query),
    ]

    rows = []
    passed = 0

    for number in range(len(scenarios)):
        kind, name, function = scenarios[number]
        try:
            ok, result = function()
            status = "OK" if ok else "ПРОВАЛ"
        except Exception as error:
            ok = False
            status = "ОШИБКА"
            result = type(error).__name__ + ": " + str(error)[:40]

        if ok:
            passed = passed + 1

        print("%-4d %-10s %-24s %-9s %s" % (number + 1, kind, name, status, result))
        rows.append({"number": number + 1, "kind": kind, "name": name,
                     "status": status, "result": str(result)})

    print()
    print("пройдено: %d из %d" % (passed, len(scenarios)))

    return rows, passed, len(scenarios)


def run_noise():
    print()
    print("=" * 74)
    print("ЧАСТЬ 3. УСТОЙЧИВОСТЬ К ШУМУ")
    print("=" * 74)

    data = content.get_vectors()
    ids, _ = content.find_movie_ids_by_titles(["Inception"])
    position = content.position_of(ids[0])
    profile = data["features"][position].copy()

    votes = content.load_index()["vote_count_real"].to_numpy()
    rng = np.random.default_rng(C.RANDOM_STATE)

    def top_ten(vector):
        scores = np.clip(data["features"] @ vector, 0.0, 1.0)
        order = np.argsort(-scores)
        result = []
        for candidate in order:
            if int(candidate) == position:
                continue
            if votes[candidate] < 50:
                continue
            result.append(int(candidate))
            if len(result) >= 10:
                break
        return set(result)

    base = top_ten(profile)
    noise_rows = []

    print("%-12s %10s %s" % ("шум профиля", "вход", "совпадение топ-10"))
    print("-" * 46)

    for noise in [0.0, 0.05, 0.15, 0.30]:
        overlaps = []
        for attempt in range(20):
            noisy = profile + rng.normal(0, noise, size=profile.shape) * profile.std()
            overlaps.append(len(base & top_ten(noisy)) / 10.0)

        value = float(np.mean(overlaps))
        noise_rows.append({"noise": noise, "overlap": round(value, 2)})
        print("%-12.2f %10d %10.2f" % (noise, 20, value))

    print()
    print("%-22s %10s %s" % ("добавлен фильм", "вход", "совпадение"))
    print("-" * 46)

    base_table = hybrid.recommend(liked_titles=["Inception"], top_n=10)
    base_titles = set(base_table["title"].tolist())
    film_rows = []

    for extra in ["Titanic", "The Lion King", "Saw"]:
        table = hybrid.recommend(liked_titles=["Inception", extra], top_n=10)
        titles = set(table["title"].tolist())
        value = len(base_titles & titles) / 10.0
        film_rows.append({"added": extra, "overlap": round(value, 2)})
        print("%-22s %10s %10.2f" % (extra, "1", value))

    return noise_rows, film_rows


def main():
    started = time.perf_counter()

    passed_checks, total_checks = check_invariants()
    rows, passed_scenarios, total_scenarios = run_scenarios()
    noise_rows, film_rows = run_noise()

    result = {
        "invariants": {"passed": passed_checks, "total": total_checks},
        "scenarios": rows,
        "scenarios_passed": passed_scenarios,
        "scenarios_total": total_scenarios,
        "noise_profile": noise_rows,
        "noise_added_film": film_rows,
        "seconds": round(time.perf_counter() - started, 1),
    }

    path = C.CACHE_DIR / "robustness.json"
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)

    print()
    print("=" * 74)
    print("ИТОГ: проверок %d/%d, сценариев %d/%d, время %.1f сек" % (
        passed_checks, total_checks,
        passed_scenarios, total_scenarios,
        time.perf_counter() - started))
    print("сохранено в cache/robustness.json")
    print("=" * 74)


if __name__ == "__main__":
    main()
