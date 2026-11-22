# Сходство и поиск
import json
import pickle
import re
import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

import config as C

CACHE_VERSION = 2

SYNONYMS = {
    "space": "space astronauts galaxy cosmos",
    "spaceship": "space astronauts",
    "blue people": "avatar pandora na'vi alien space",
    "time travel": "time travel future paradox",
    "dream": "dream subconscious",
    "heist": "heist robbery bank thieves",
    "bank robbery": "heist robbery bank",
    "zombie": "zombie undead",
    "zombies": "zombie undead",
    "world war": "war soldier battle",
    "love story": "love romance",
    "high school": "high_school teenager",
    "serial killer": "serial_killer murder",
    "artificial intelligence": "artificial_intelligence robot",
    "martial arts": "martial_arts kung_fu",
    "post apocalyptic": "post-apocalyptic apocalypse",
}

WEIGHT_KEYWORDS = 6.0
WEIGHT_PLOT = 3.0
WEIGHT_GENRE = 0.5
WEIGHT_POPULARITY = 2.0
MIN_SCORE = 0.06


SEARCH_MIN_VOTES = 300
SEARCH_MIN_AVERAGE = 6.0
SIMILAR_MIN_VOTES = 50

_data_cache = {}

def load_index():
    if "index" in _data_cache:
        return _data_cache["index"]

    index = pd.read_csv(C.MOVIES_INDEX, low_memory=False)

    index["id"] = index["id"].astype(int)
    index["title"] = index["title"].fillna("(без названия)").astype(str)
    index["overview"] = index["overview"].fillna("").astype(str)
    index["genres_text"] = index["genres_text"].fillna("").astype(str)
    index["year"] = pd.to_numeric(index["year"], errors="coerce").fillna(0).astype(int)

    if "poster_path" not in index.columns:
        index["poster_path"] = ""
    if "tagline" not in index.columns:
        index["tagline"] = ""

    index["poster_path"] = index["poster_path"].fillna("").astype(str)
    index["tagline"] = index["tagline"].fillna("").astype(str)

    for column in ["vote_count_real", "vote_average_real", "runtime_real", "popularity_real"]:
        index[column] = pd.to_numeric(index[column], errors="coerce").fillna(0.0)

    paths_file = C.CACHE_DIR / "tmdb_poster_paths.json"
    if paths_file.exists():
        with open(paths_file, "r", encoding="utf-8") as handle:
            fresh = json.load(handle)
        old = index["poster_path"].tolist()
        ids = index["id"].tolist()
        updated = []
        for position in range(len(ids)):
            found = fresh.get(str(int(ids[position])))
            if isinstance(found, str) and len(found) > 4:
                updated.append(found)
            else:
                updated.append(old[position])
        index["poster_path"] = updated

    index["title_lower"] = index["title"].str.lower().str.strip()
    index["genres_lower"] = index["genres_text"].str.lower()


    votes = np.log1p(np.clip(index["vote_count_real"].to_numpy(dtype=np.float64), 0.0, None))
    top = float(votes.max()) if len(votes) > 0 else 1.0
    if top > 0:
        index["popularity_prior"] = votes / top
    else:
        index["popularity_prior"] = 0.0

    positions = {}
    ids = index["id"].tolist()
    for position in range(len(ids)):
        positions[ids[position]] = position

    _data_cache["index"] = index
    _data_cache["positions"] = positions
    return index

def position_of(movie_id):
    # Номер строки фильма в индексе
    load_index()
    return _data_cache["positions"].get(int(movie_id))

def movie_card(movie_id):
    # данные для страницы фильма
    index = load_index()
    position = position_of(movie_id)
    if position is None:
        return None

    row = index.iloc[position]
    return {
        "id": int(row["id"]),
        "title": row["title"],
        "year": int(row["year"]),
        "genres": row["genres_text"].replace("_", " "),
        "vote_average": round(float(row["vote_average_real"]), 2),
        "vote_count": int(row["vote_count_real"]),
        "popularity": round(float(row["popularity_real"]), 1),
        "runtime": int(row["runtime_real"]),
        "overview": row["overview"],
        "poster_path": row["poster_path"],
        "tagline": row["tagline"],
        "has_ratings": int(row["in_ratings"]),
    }

def tokenize(text):
    cleaned = re.sub(r"[^a-z0-9_ ]", " ", str(text).lower())
    return cleaned.split()

def align_texts(path, column, ids):
    # делает талицу(ключевые слова/люди) в порядке индекса
    if not path.exists():
        return [""] * len(ids)

    table = pd.read_csv(path, low_memory=False)
    if "id" not in table.columns or column not in table.columns:
        return [""] * len(ids)

    table["id"] = pd.to_numeric(table["id"], errors="coerce")
    table = table.dropna(subset=["id"]).copy()

    mapping = {}
    table_ids = table["id"].astype(int).tolist()
    texts = table[column].fillna("").astype(str).tolist()
    for position in range(len(table_ids)):
        if table_ids[position] not in mapping:
            mapping[table_ids[position]] = texts[position]

    result = []
    for movie_id in ids:
        result.append(mapping.get(movie_id, ""))
    return result

def people_jaccard(matrix, position):
    # сходство по людям, жаккард
    row = matrix[position]
    shared = (matrix @ row.T).toarray().ravel()
    sizes = np.asarray(matrix.sum(axis=1)).ravel()
    own = float(sizes[position])

    scores = np.zeros(len(sizes), dtype=np.float32)
    for number in range(len(sizes)):
        union = sizes[number] + own - shared[number]
        if union > 0:
            scores[number] = shared[number] / union
    return scores

def cache_files():
    return {
        "features": C.CACHE_DIR / "content_features.npy",
        "plot": C.CACHE_DIR / "content_plot.npz",
        "keywords": C.CACHE_DIR / "content_keywords.npz",
        "people": C.CACHE_DIR / "content_people.npz",
        "vectorizers": C.CACHE_DIR / "content_vectorizers.pkl",
        "meta": C.CACHE_DIR / "content_meta.json",
    }

def build_vectors(force=False):
    #Строит матрицы или читает готовые из cache
    files = cache_files()
    index = load_index()
    ids = index["id"].tolist()

    expected = {
        "version": CACHE_VERSION,
        "max_features_plot": C.TFIDF_MAX_FEATURES_PLOT,
        "max_df_plot": C.TFIDF_MAX_DF_PLOT,
        "max_features_keywords": C.TFIDF_MAX_FEATURES_KEYWORDS,
        "min_df_keywords": C.TFIDF_MIN_DF_KEYWORDS,
        "n_movies": len(index),
    }

    if not force and all(files[key].exists() for key in files):
        with open(files["meta"], "r", encoding="utf-8") as handle:
            saved = json.load(handle)
        if saved == expected:
            data = {
                "features": np.load(files["features"]),
                "plot": sparse.load_npz(files["plot"]),
                "keywords": sparse.load_npz(files["keywords"]),
                "people": sparse.load_npz(files["people"]),
            }
            with open(files["vectorizers"], "rb") as handle:
                data["vectorizers"] = pickle.load(handle)
            _data_cache["vectors"] = data
            return data

    started = time.perf_counter()

    # 1. числовые признаки
    movies = pd.read_csv(C.MOVIES_FEATURES, low_memory=False)
    movies["id"] = pd.to_numeric(movies["id"], errors="coerce")
    movies = movies.dropna(subset=["id"]).copy()
    movies["id"] = movies["id"].astype(int)
    movies = movies.drop_duplicates(subset=["id"]).set_index("id")

    skip = ["id", "title", "budget", "revenue"]
    columns = []
    for column in movies.columns:
        if column in skip:
            continue
        if pd.api.types.is_numeric_dtype(movies[column]):
            columns.append(column)

    movies = movies.reindex(ids)
    features = movies[columns].to_numpy(dtype=np.float32, copy=True)
    features = np.nan_to_num(features, nan=0.0)
    features = normalize(features, axis=1, norm="l2")

    # 2. описания
    plot_vectorizer = TfidfVectorizer(
        max_features=C.TFIDF_MAX_FEATURES_PLOT,
        stop_words="english",
        min_df=C.TFIDF_MIN_DF_PLOT,
        max_df=C.TFIDF_MAX_DF_PLOT,
        sublinear_tf=True,
    )
    plot = plot_vectorizer.fit_transform(index["overview"].tolist())

    # 3. ключевые слова
    keyword_texts = align_texts(C.MOVIE_KEYWORDS, "keywords_text", ids)
    keyword_vectorizer = TfidfVectorizer(
        max_features=C.TFIDF_MAX_FEATURES_KEYWORDS,
        min_df=C.TFIDF_MIN_DF_KEYWORDS,
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w+\b",
    )
    keywords = keyword_vectorizer.fit_transform(keyword_texts)

    # 4. люди
    people_texts = align_texts(C.MOVIE_PEOPLE, "people_text", ids)
    people_vectorizer = CountVectorizer(binary=True, min_df=1, token_pattern=r"(?u)\b\w+\b")
    people = people_vectorizer.fit_transform(people_texts).astype(np.float32)

    np.save(files["features"], features)
    sparse.save_npz(files["plot"], plot)
    sparse.save_npz(files["keywords"], keywords)
    sparse.save_npz(files["people"], people)

    vectorizers = {
        "plot": plot_vectorizer,
        "keywords": keyword_vectorizer,
        "people": people_vectorizer,
    }
    with open(files["vectorizers"], "wb") as handle:
        pickle.dump(vectorizers, handle)
    with open(files["meta"], "w", encoding="utf-8") as handle:
        json.dump(expected, handle)

    data = {
        "features": features,
        "plot": plot,
        "keywords": keywords,
        "people": people,
        "vectorizers": vectorizers,
    }
    _data_cache["vectors"] = data
    return data

def get_vectors():
    if "vectors" not in _data_cache:
        return build_vectors()
    return _data_cache["vectors"]

def expand_query(query):
    # добавляет синонимы
    words = tokenize(query)
    result = []

    phrase = " ".join(words)
    for key in SYNONYMS:
        if key in phrase:
            result.extend(SYNONYMS[key].split())

    for word in words:
        if word in SYNONYMS:
            result.extend(SYNONYMS[word].split())

    seen = set()
    unique = []
    for word in result:
        if word not in seen:
            seen.add(word)
            unique.append(word)
    return unique

def make_table(positions, index, scores):
    # Список позиций -> таблица для карточек
    rows = []
    for position in positions:
        row = index.iloc[position]
        rows.append({
            "id": int(row["id"]),
            "title": row["title"],
            "year": int(row["year"]),
            "genres": row["genres_text"].replace("_", " "),
            "vote_average": round(float(row["vote_average_real"]), 1),
            "vote_count": int(row["vote_count_real"]),
            "poster_path": row["poster_path"],
            "score": round(float(scores[position]), 3),
        })
    return pd.DataFrame(rows)

def search_by_title(query, top_n=5):
    index = load_index()
    query = str(query).strip().lower()
    if len(query) < 2:
        return []

    titles = index["title_lower"].to_numpy()
    prior = index["popularity_prior"].to_numpy()
    words = tokenize(query)

    exact, contains, partial = [], [], []

    for position in range(len(titles)):
        title = titles[position]
        if title == query:
            exact.append(position)
        elif query in title:
            contains.append(position)
        elif len(words) > 1:
            hits = 0
            for word in words:
                if word in title:
                    hits = hits + 1
            if hits == len(words):
                partial.append(position)

    ordered = []
    for group in (exact, contains, partial):
        pairs = []
        for position in group:
            pairs.append((prior[position], position))
        pairs.sort(reverse=True)
        for pair in pairs:
            ordered.append(pair[1])
        if len(ordered) >= top_n:
            break

    return ordered[:top_n]

def theme_scores(query):
    #Насколько каждый фильм подходит под запрос
    index = load_index()
    data = get_vectors()
    vectorizers = data["vectorizers"]

    query = str(query).strip().lower()
    words = tokenize(query)
    extras = expand_query(query)

    weighted = []
    for word in words:
        weighted.append((word, 1.0))

    seen = set(words)
    for word in extras:
        if word in seen:
            continue
        seen.add(word)
        weighted.append((word, 0.4))

    total = len(index)
    scores = np.zeros(total, dtype=np.float32)
    if len(weighted) == 0:
        return scores

    keyword_part = np.zeros(total, dtype=np.float32)
    plot_part = np.zeros(total, dtype=np.float32)
    weight_sum = 0.0

    for word, weight in weighted:
        weight_sum = weight_sum + weight

        keyword_vector = vectorizers["keywords"].transform([word])
        keyword_part = keyword_part + weight * (
            (data["keywords"] @ keyword_vector.T).toarray().ravel().astype(np.float32)
        )

        plot_vector = vectorizers["plot"].transform([word])
        plot_part = plot_part + weight * (
            (data["plot"] @ plot_vector.T).toarray().ravel().astype(np.float32)
        )

    scores = scores + WEIGHT_KEYWORDS * (keyword_part / weight_sum)
    scores = scores + WEIGHT_PLOT * (plot_part / weight_sum)

    genres = index["genres_lower"].to_numpy()
    for word in words:
        for position in range(total):
            if word in genres[position]:
                scores[position] = scores[position] + WEIGHT_GENRE

    titles = []
    for title in index["title_lower"].to_numpy():
        titles.append(" " + title + " ")

    for word in extras:
        if len(word) < 4:
            continue
        needle = " " + word + " "
        for position in range(total):
            if needle in titles[position]:
                scores[position] = scores[position] + 1.5

    scores = scores + WEIGHT_POPULARITY * index["popularity_prior"].to_numpy(dtype=np.float32)
    return scores

def search(query, top_n=20):
    index = load_index()
    if len(str(query).strip()) < 2:
        return pd.DataFrame()

    positions = []
    seen = set()
    scores = np.zeros(len(index), dtype=np.float32)

    for position in search_by_title(query, top_n=5):
        seen.add(int(index.iloc[position]["id"]))
        positions.append(position)
        scores[position] = 10.0 + float(index.iloc[position]["popularity_prior"])

    by_theme = theme_scores(query)
    votes = index["vote_count_real"].to_numpy()
    averages = index["vote_average_real"].to_numpy()

    for position in np.argsort(-by_theme):
        if len(positions) >= top_n:
            break
        if by_theme[position] <= MIN_SCORE:
            break
        if int(index.iloc[position]["id"]) in seen:
            continue
        if index.iloc[position]["title"] == "(без названия)":
            continue
        if votes[position] < SEARCH_MIN_VOTES:
            continue
        if averages[position] < SEARCH_MIN_AVERAGE:
            continue

        seen.add(int(index.iloc[position]["id"]))
        positions.append(position)
        scores[position] = float(by_theme[position])

    return make_table(positions, index, scores)

def find_movie_ids_by_titles(titles):
    ## найти id по названию
    index = load_index()
    title_list = index["title_lower"].to_numpy()
    ids = index["id"].to_numpy()
    prior = index["popularity_prior"].to_numpy()

    found = []
    missing = []

    for title in titles:
        query = str(title).strip().lower()
        if len(query) == 0:
            continue

        candidates = []
        for position in range(len(title_list)):
            if title_list[position] == query:
                candidates.append(position)

        if len(candidates) == 0:
            for position in range(len(title_list)):
                if query in title_list[position]:
                    candidates.append(position)

        if len(candidates) == 0:
            missing.append(title)
            continue

        best = candidates[0]
        for position in candidates:
            if prior[position] > prior[best]:
                best = position
        found.append(int(ids[best]))

    return found, missing

def profile_vectors(movie_ids):
    data = get_vectors()

    features = []
    plots = []

    for movie_id in movie_ids:
        position = position_of(movie_id)
        if position is None:
            continue
        features.append(data["features"][position])
        plots.append(data["plot"][position])

    if len(features) == 0:
        return None

    mean_features = np.mean(np.array(features), axis=0)
    norm = np.linalg.norm(mean_features)
    if norm > 0:
        mean_features = mean_features / norm

    dense_plots = np.mean(np.array([row.toarray().ravel() for row in plots]), axis=0)
    plot_norm = np.linalg.norm(dense_plots)
    if plot_norm > 0:
        dense_plots = dense_plots / plot_norm

    return {
        "features": mean_features.astype(np.float32),
        "plot": sparse.csr_matrix(dense_plots),
    }

# старое имя — его использует hybrid.py
_people_jaccard = people_jaccard
