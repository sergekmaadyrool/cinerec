import argparse
import json
import time

import pandas as pd
import requests
from requests.adapters import HTTPAdapter

import config as C

STATIC_DIR = C.BASE_DIR / "static" / "posters"
PATHS_CACHE = C.CACHE_DIR / "tmdb_poster_paths.json"

API_MOVIE = "https://api.themoviedb.org/3/movie/%d"
IMAGE_BASE = "https://image.tmdb.org/t/p/w342"


def make_session():
    session = requests.Session()
    session.headers.update({"User-Agent": "CineRec/1.0 (student project)"})
    adapter = HTTPAdapter(pool_connections=4, pool_maxsize=4)
    session.mount("https://", adapter)
    return session


def load_paths():
    if PATHS_CACHE.exists():
        with open(PATHS_CACHE, "r", encoding="utf-8") as handle:
            return json.load(handle)
    return {}


def save_paths(mapping):
    with open(PATHS_CACHE, "w", encoding="utf-8") as handle:
        json.dump(mapping, handle)


def api_poster_path(session, tmdb_id, api_key, retries=3):
    url = API_MOVIE % int(tmdb_id)
    parameters = {"api_key": api_key, "language": "en-US"}

    for attempt in range(retries):
        try:
            response = session.get(url, params=parameters, timeout=(5, 15))
            if response.status_code == 404:
                return ""
            if response.status_code == 401:
                raise SystemExit("Ключ API неверный (401). Проверьте ключ.")
            if response.status_code == 429:
                time.sleep(2 + attempt)
                continue
            if response.status_code != 200:
                time.sleep(1 + attempt)
                continue

            payload = response.json()
            path = payload.get("poster_path")
            if isinstance(path, str):
                return path
            return ""
        except requests.exceptions.RequestException:
            time.sleep(1 + attempt)

    return ""


def download(session, poster_path, retries=3):
    name = poster_path.strip("/")
    target = STATIC_DIR / name
    if target.exists() and target.stat().st_size > 500:
        return "cached"

    url = IMAGE_BASE + poster_path
    for attempt in range(retries):
        try:
            response = session.get(url, timeout=(5, 20))
            if response.status_code == 200 and len(response.content) > 500:
                target.write_bytes(response.content)
                return "ok"
            if response.status_code == 404:
                return "404"
            time.sleep(1 + attempt)
        except requests.exceptions.RequestException:
            time.sleep(1 + attempt)
    return "failed"


def run(api_key, limit, delay, refresh):
    STATIC_DIR.mkdir(parents=True, exist_ok=True)

    index = pd.read_csv(
        C.MOVIES_INDEX,
        usecols=["id", "title", "vote_count_real"],
    )
    index = index.sort_values("vote_count_real", ascending=False)
    if limit > 0:
        index = index.head(limit)

    paths = load_paths()
    total = len(index)

    print("Фильмов: %d | известно путей в кэше: %d" % (total, len(paths)))
    print("Папка постеров:", STATIC_DIR)
    print()

    session = make_session()
    counters = {"ok": 0, "cached": 0, "404": 0, "failed": 0, "api_empty": 0}
    started = time.perf_counter()

    for position in range(total):
        row = index.iloc[position]
        tmdb_id = int(row["id"])
        key = str(tmdb_id)

        if refresh or key not in paths:
            path = api_poster_path(session, tmdb_id, api_key)
            paths[key] = path
            time.sleep(delay)
        else:
            path = paths[key]

        if not path:
            counters["api_empty"] = counters["api_empty"] + 1
        else:
            status = download(session, path)
            counters[status] = counters[status] + 1

        if (position + 1) % 100 == 0:
            done = counters["ok"] + counters["cached"]
            elapsed = time.perf_counter() - started
            speed = (position + 1) / elapsed * 60 if elapsed > 0 else 0
            print("%6d / %d | файлов %d | API без постера %d | %.1f мин | %d/мин"
                  % (position + 1, total, done, counters["api_empty"],
                     elapsed / 60, speed))
            save_paths(paths)

    save_paths(paths)

    elapsed = time.perf_counter() - started
    print()
    print("Готово за %.1f мин" % (elapsed / 60))
    print("Скачано:", counters["ok"], "| уже было:", counters["cached"])
    print("API не дал постера:", counters["api_empty"])
    print("Файл исчез (404):", counters["404"], "| ошибок:", counters["failed"])
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--key", default="", help="API-ключ TMDB (v3)")
    parser.add_argument("--limit", type=int, default=4000, help="0 = все")
    parser.add_argument("--delay", type=float, default=0.03, help="пауза между запросами API")
    parser.add_argument("--refresh", action="store_true", help="заново спросить API")
    args = parser.parse_args()

    api_key = args.key
    if len(api_key) == 0:
        import os
        api_key = os.environ.get("TMDB_API_KEY", "")

    if len(api_key) < 10:
        print("Не задан API-ключ.")
        print("Запуск: .\\.venv\\Scripts\\python.exe fetch_posters_tmdb.py --key ВАШ_КЛЮЧ")
        print("Ключ: https://www.themoviedb.org/settings/api (Developer)")
        return

    run(api_key, args.limit, args.delay, args.refresh)


if __name__ == "__main__":
    main()