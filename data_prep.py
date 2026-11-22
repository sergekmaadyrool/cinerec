import ast
import sys
from collections import Counter

import pandas as pd

import config as C


def parse_list(value):
    #жанры, темы, актеры хранятся строками, поэтому превращаем в список
    if not isinstance(value, str) or len(value.strip()) == 0:
        return []
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []
    return parsed if isinstance(parsed, list) else []


def load_features():
    movies = pd.read_csv(C.MOVIES_FEATURES, low_memory=False)
    movies["id"] = pd.to_numeric(movies["id"], errors="coerce")
    movies = movies.dropna(subset=["id"]).copy()
    movies["id"] = movies["id"].astype(int)
    return movies.drop_duplicates(subset=["id"]).reset_index(drop=True)


def load_metadata():
    # для интерфейса
    columns = [
        "id", "title", "original_title", "original_language",
        "release_date", "runtime", "vote_average", "vote_count",
        "overview", "genres", "popularity", "poster_path", "tagline",
    ]
    meta = pd.read_csv(C.MOVIES_META, usecols=columns, low_memory=False)

    meta["id"] = pd.to_numeric(meta["id"], errors="coerce")
    meta = meta.dropna(subset=["id"]).copy()
    meta["id"] = meta["id"].astype(int)
    meta = meta.drop_duplicates(subset=["id"]).reset_index(drop=True)

    meta["year"] = pd.to_datetime(meta["release_date"], errors="coerce").dt.year
    meta["overview"] = meta["overview"].fillna("")

    genres = []
    for position in range(len(meta)):
        names = []
        for item in parse_list(meta["genres"].iloc[position]):
            if isinstance(item, dict) and "name" in item:
                names.append(str(item["name"]).replace(" ", "_"))
        genres.append(" ".join(names))
    meta["genres_text"] = genres

    return meta


def build_bridge(meta):
    # movieId в id по links.csv
    links = pd.read_csv(C.LINKS)
    links["movieId"] = pd.to_numeric(links["movieId"], errors="coerce")
    links["tmdbId"] = pd.to_numeric(links["tmdbId"], errors="coerce")
    links = links.dropna(subset=["movieId", "tmdbId"]).copy()

    bridge = links[["movieId", "tmdbId"]].rename(columns={"tmdbId": "id"}).copy()
    bridge["movieId"] = bridge["movieId"].astype(int)
    bridge["id"] = bridge["id"].astype(int)
    bridge = bridge.drop_duplicates(subset=["movieId"]).reset_index(drop=True)

    bridge = bridge.merge(meta[["id", "title", "year"]], on="id", how="left")
    bridge.to_csv(C.BRIDGE_FILE, index=False)
    return bridge


def count_movie_ratings():
    # 1 проход
    counts = pd.Series(dtype="int64")
    for chunk in pd.read_csv(C.RATINGS, usecols=["movieId"], chunksize=C.CHUNK_SIZE):
        counts = counts.add(chunk["movieId"].value_counts(), fill_value=0)
    return counts.astype("int64")


def pick_users(good_movies):
    # 2 проход,берем 10к самых активных
    counts = pd.Series(dtype="int64")
    for chunk in pd.read_csv(
        C.RATINGS, usecols=["userId", "movieId"], chunksize=C.CHUNK_SIZE
    ):
        part = chunk[chunk["movieId"].isin(good_movies)]
        if len(part) > 0:
            counts = counts.add(part["userId"].value_counts(), fill_value=0)

    counts = counts.astype("int64")
    active = counts[counts >= C.MIN_USER_RATINGS]
    return active.sort_values(ascending=False).head(C.TOP_USERS).index


def cache_ratings(good_movies, users):
    # проход 3, отфильрованные оценки
    parts = []
    for chunk in pd.read_csv(
        C.RATINGS, usecols=["userId", "movieId", "rating"], chunksize=C.CHUNK_SIZE
    ):
        keep = chunk["movieId"].isin(good_movies) & chunk["userId"].isin(users)
        part = chunk[keep]
        if len(part) > 0:
            parts.append(part)

    ratings = pd.concat(parts, ignore_index=True)
    del parts

    ratings["rating"] = ratings["rating"].astype("float32")
    ratings["userId"] = ratings["userId"].astype("int32")
    ratings["movieId"] = ratings["movieId"].astype("int32")

    ratings.to_csv(C.RATINGS_FILTERED, index=False)
    return ratings


def load_ratings():
    if C.RATINGS_FILTERED.exists():
        return pd.read_csv(C.RATINGS_FILTERED)

    movie_counts = count_movie_ratings()
    good_movies = movie_counts[movie_counts >= C.MIN_MOVIE_RATINGS].index
    users = pick_users(good_movies)
    return cache_ratings(good_movies, users)


def build_index(movies, meta, bridge, ratings):
    # собирает в единую таблицу
    index = movies[["id", "popularity", "runtime", "vote_count", "vote_average"]].copy()
    index = index.rename(columns={"vote_average": "vote_average_scaled"})

    extra = meta[[
        "id", "title", "year", "overview", "genres_text",
        "vote_average", "vote_count", "runtime", "popularity",
        "poster_path", "tagline",
    ]].rename(columns={
        "vote_average": "vote_average_real",
        "vote_count": "vote_count_real",
        "runtime": "runtime_real",
        "popularity": "popularity_real",
    })
    index = index.merge(extra, on="id", how="left")

    index["title"] = index["title"].fillna("(без названия)").astype(str)
    index["overview"] = index["overview"].fillna("").astype(str)
    index["genres_text"] = index["genres_text"].fillna("").astype(str)
    index["poster_path"] = index["poster_path"].fillna("").astype(str)
    index["tagline"] = index["tagline"].fillna("").astype(str)
    index["year"] = pd.to_numeric(index["year"], errors="coerce").fillna(0).astype(int)

    for column in ["vote_average_real", "vote_count_real", "runtime_real", "popularity_real"]:
        index[column] = pd.to_numeric(index[column], errors="coerce").fillna(0.0)

    rated = set(ratings["movieId"].tolist())
    rated_tmdb = set()
    for position in range(len(bridge)):
        if bridge["movieId"].iloc[position] in rated:
            rated_tmdb.add(bridge["id"].iloc[position])

    index["in_ratings"] = [1 if movie_id in rated_tmdb else 0 for movie_id in index["id"].tolist()]

    index.to_csv(C.MOVIES_INDEX, index=False)
    return index


def parse_keywords():
    # топ 8000 ключевых слов
    table = pd.read_csv(C.KEYWORDS)
    table["id"] = pd.to_numeric(table["id"], errors="coerce")
    table = table.dropna(subset=["id"]).copy()

    counter = Counter()
    words_by_movie = {}

    for position in range(len(table)):
        movie_id = int(table["id"].iloc[position])
        words = []
        for item in parse_list(table["keywords"].iloc[position]):
            if isinstance(item, dict) and "name" in item:
                word = str(item["name"]).lower().replace(" ", "_")
                words.append(word)
                counter[word] = counter[word] + 1
        words_by_movie[movie_id] = words

    popular_words = set()
    for word, count in counter.most_common(C.TOP_KEYWORDS):
        popular_words.add(word)

    rows = []
    for movie_id in words_by_movie:
        kept = []
        for word in words_by_movie[movie_id]:
            if word in popular_words:
                kept.append(word)
        rows.append({"id": movie_id, "keywords_text": " ".join(kept)})

    result = pd.DataFrame(rows, columns=["id", "keywords_text"])
    result.to_csv(C.MOVIE_KEYWORDS, index=False)


def parse_credits():
    # топ 5000 людей(актеры и режиссёры)
    actors_count = Counter()
    directors_count = Counter()
    actors_by_movie = {}
    directors_by_movie = {}

    for chunk in pd.read_csv(
        C.CREDITS, usecols=["id", "cast", "crew"],
        chunksize=C.CREDITS_CHUNK_SIZE, low_memory=False,
    ):
        chunk = chunk[["id", "cast", "crew"]]

        for row in chunk.itertuples(index=False, name=None):
            movie_id = pd.to_numeric(row[0], errors="coerce")
            if pd.isna(movie_id):
                continue
            movie_id = int(movie_id)

            actors = []
            for item in parse_list(row[1])[:15]:
                if isinstance(item, dict) and "name" in item:
                    name = str(item["name"]).lower().replace(" ", "_")
                    actors.append(name)
                    actors_count[name] = actors_count[name] + 1
            actors_by_movie[movie_id] = actors

            directors = []
            for item in parse_list(row[2]):
                if isinstance(item, dict) and item.get("job") == "Director" and "name" in item:
                    name = str(item["name"]).lower().replace(" ", "_")
                    directors.append(name)
                    directors_count[name] = directors_count[name] + 1
            directors_by_movie[movie_id] = directors

    top_actors = set()
    for name, count in actors_count.most_common(C.TOP_ACTORS):
        top_actors.add(name)

    top_directors = set()
    for name, count in directors_count.most_common(C.TOP_DIRECTORS):
        top_directors.add(name)

    all_ids = set(actors_by_movie) | set(directors_by_movie)
    rows = []

    for movie_id in all_ids:
        parts = []
        for name in directors_by_movie.get(movie_id, []):
            if name in top_directors:
                parts.append("dir_" + name)

        kept = 0
        for name in actors_by_movie.get(movie_id, []):
            if name in top_actors:
                parts.append("act_" + name)
                kept = kept + 1
                if kept >= 10:
                    break

        rows.append({"id": movie_id, "people_text": " ".join(parts)})

    result = pd.DataFrame(rows, columns=["id", "people_text"])
    result.to_csv(C.MOVIE_PEOPLE, index=False)


def main():
    rebuild = "--rebuild" in sys.argv

    movies = load_features()
    meta = load_metadata()
    bridge = build_bridge(meta)

    ratings = load_ratings()
    build_index(movies, meta, bridge, ratings)

    if rebuild or not C.MOVIE_KEYWORDS.exists():
        parse_keywords()
    if rebuild or not C.MOVIE_PEOPLE.exists():
        parse_credits()


if __name__ == "__main__":
    main()
