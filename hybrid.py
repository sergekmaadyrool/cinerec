import json

import numpy as np
import pandas as pd
from scipy import sparse

import config as C
import content
import filters
import models

WEIGHTS_DEFAULT = {
    "content": C.WEIGHT_CONTENT,
    "plot": C.WEIGHT_PLOT,
    "keywords": C.WEIGHT_KEYWORDS,
    "credits": C.WEIGHT_CREDITS,
    "ncf": C.WEIGHT_NCF,
}

QUALITY_THRESHOLD = 0.42

CANDIDATES_FOR_FUZZY = 200

_data_cache = {}


def load_quality_threshold():
    # порог фильтра качества из метрик валидации
    if "threshold" in _data_cache:
        return _data_cache["threshold"]

    threshold = QUALITY_THRESHOLD
    metrics_file = C.CACHE_DIR / "rf_metrics.json"

    if metrics_file.exists():
        try:
            with open(metrics_file, "r", encoding="utf-8") as handle:
                metrics = json.load(handle)
            saved = metrics.get("threshold")
            if isinstance(saved, (int, float)) and 0.0 < float(saved) < 1.0:
                threshold = float(saved)
        except Exception:
            threshold = QUALITY_THRESHOLD

    _data_cache["threshold"] = threshold
    return threshold


def scale(array):
    # приводит числа в диапозон 0-1
    array = np.asarray(array, dtype=np.float32)
    low = float(array.min())
    high = float(array.max())
    if high - low < 1e-12:
        return np.zeros(len(array), dtype=np.float32)
    return (array - low) / (high - low)


def popularity_for_fuzzy(vote_count):
    # число голосов в логарифм 0-200
    value = float(vote_count)
    if value < 0:
        value = 0.0
    scaled = 20.0 * np.log1p(value)
    if scaled > 200.0:
        scaled = 200.0
    return scaled


def load_bridge_mapping():
    # movieId -> позиция фимльа в индексе
    if "bridge" in _data_cache:
        return _data_cache["bridge"]

    bridge = pd.read_csv(C.BRIDGE_FILE)
    bridge["movieId"] = pd.to_numeric(bridge["movieId"], errors="coerce")
    bridge["id"] = pd.to_numeric(bridge["id"], errors="coerce")
    bridge = bridge.dropna(subset=["movieId", "id"])

    mapping = {}
    for position in range(len(bridge)):
        movie_id = int(bridge["movieId"].iloc[position])
        index_position = content.position_of(int(bridge["id"].iloc[position]))
        if index_position is not None:
            mapping[movie_id] = index_position

    _data_cache["bridge"] = mapping
    return mapping


def load_rf_scores():
    # вероятность "фильм хороший"
    if "rf_scores" in _data_cache:
        return _data_cache["rf_scores"]

    cache_file = C.CACHE_DIR / "rf_scores.npy"
    if cache_file.exists():
        scores = np.load(cache_file)
        _data_cache["rf_scores"] = scores
        return scores

    index = content.load_index()
    movies = pd.read_csv(C.MOVIES_FEATURES, low_memory=False)
    movies["id"] = pd.to_numeric(movies["id"], errors="coerce")
    movies = movies.dropna(subset=["id"]).copy()
    movies["id"] = movies["id"].astype(int)
    movies = movies.drop_duplicates(subset=["id"]).set_index("id")

    skip = ["id", "title", "budget", "revenue", "vote_average", "high_rating"]
    columns = []
    for column in movies.columns:
        if column in skip:
            continue
        if pd.api.types.is_numeric_dtype(movies[column]):
            columns.append(column)

    movies = movies.reindex(index["id"].tolist())
    matrix = movies[columns].to_numpy(dtype=np.float32, copy=True)
    matrix = np.nan_to_num(matrix, nan=0.0)

    scores = filters.quality_probability(matrix).astype(np.float32)
    np.save(cache_file, scores)

    _data_cache["rf_scores"] = scores
    return scores


def load_ncf_indexed():
    # загружает обученную сеть и таблицу
    if "ncf" in _data_cache:
        return _data_cache["ncf"]

    loaded = models.load_ncf()
    bridge = load_bridge_mapping()

    position_to_item = {}
    item_ids = loaded["item_ids"]
    for item_index in range(len(item_ids)):
        index_position = bridge.get(int(item_ids[item_index]))
        if index_position is not None:
            position_to_item[index_position] = item_index

    loaded["position_to_item"] = position_to_item
    _data_cache["ncf"] = loaded
    return loaded


def ncf_scores_in_index_space(user_id):
    #раскладывает предсказания сети по позициям индекса
    loaded = load_ncf_indexed()
    if user_id not in loaded["user_to_index"]:
        return None

    probabilities = models.ncf_scores_for_user(user_id, loaded)
    if probabilities is None:
        return None

    scores = np.zeros(len(content.load_index()), dtype=np.float32)
    for position in loaded["position_to_item"]:
        item_index = loaded["position_to_item"][position]
        scores[position] = float(probabilities[item_index])
    return scores


def load_keywords_map():
    # id -> ключевые слова
    if "keywords" in _data_cache:
        return _data_cache["keywords"]

    mapping = {}
    if C.MOVIE_KEYWORDS.exists():
        table = pd.read_csv(C.MOVIE_KEYWORDS)
        table["id"] = pd.to_numeric(table["id"], errors="coerce")
        table = table.dropna(subset=["id"])

        ids = table["id"].astype(int).tolist()
        texts = table["keywords_text"].fillna("").astype(str).tolist()
        for position in range(len(ids)):
            mapping[ids[position]] = set(texts[position].split())

    _data_cache["keywords"] = mapping
    return mapping


def load_people_map():
    # id -> режиссёры и актёеры
    if "people" in _data_cache:
        return _data_cache["people"]

    directors = {}
    actors = {}

    if C.MOVIE_PEOPLE.exists():
        table = pd.read_csv(C.MOVIE_PEOPLE)
        table["id"] = pd.to_numeric(table["id"], errors="coerce")
        table = table.dropna(subset=["id"])

        ids = table["id"].astype(int).tolist()
        texts = table["people_text"].fillna("").astype(str).tolist()

        for position in range(len(ids)):
            director_set = set()
            actor_set = set()
            for token in texts[position].split():
                if token.startswith("dir_"):
                    director_set.add(token[4:].replace("_", " "))
                elif token.startswith("act_"):
                    actor_set.add(token[4:].replace("_", " "))
            directors[ids[position]] = director_set
            actors[ids[position]] = actor_set

    _data_cache["people"] = (directors, actors)
    return directors, actors


def explain_candidate(candidate_id, liked_ids, limit=3):
    #Причины, почему фильм попал в рекомендации.
    keywords_map = load_keywords_map()
    directors, actors = load_people_map()

    candidate = content.movie_card(candidate_id)
    if candidate is None:
        return ["похож по признакам"]

    candidate_genres = set()
    for genre in candidate["genres"].split():
        candidate_genres.add(genre.lower())

    common_keywords = set()
    common_directors = set()
    common_actors = set()
    common_genres = set()

    for liked_id in liked_ids:
        for word in keywords_map.get(candidate_id, set()):
            if word in keywords_map.get(liked_id, set()):
                common_keywords.add(word)

        for name in directors.get(candidate_id, set()):
            if name in directors.get(liked_id, set()):
                common_directors.add(name)

        for name in actors.get(candidate_id, set()):
            if name in actors.get(liked_id, set()):
                common_actors.add(name)

        liked = content.movie_card(liked_id)
        if liked is not None:
            for genre in liked["genres"].split():
                if genre.lower() in candidate_genres:
                    common_genres.add(genre)

    reasons = []
    if len(common_directors) > 0:
        reasons.append("тот же режиссёр: " + ", ".join(sorted(common_directors)[:2]))
    if len(common_actors) > 0:
        reasons.append("общие актёры: " + ", ".join(sorted(common_actors)[:2]))
    if len(common_keywords) > 0:
        reasons.append("общие темы: " + ", ".join(sorted(common_keywords)[:3]))
    if len(common_genres) > 0:
        reasons.append("общие жанры: " + ", ".join(sorted(common_genres)[:3]))

    if len(reasons) == 0:
        reasons.append("похож по признакам и описанию")

    return reasons[:limit]


def diversify(positions, clusters, top_n, per_cluster=2):
    # не больше N из кластера
    result = []
    for limit in range(per_cluster, per_cluster + 6):
        counts = {}
        result = []
        for position in positions:
            cluster = int(clusters[position])
            used = counts.get(cluster, 0)
            if used >= limit:
                continue
            counts[cluster] = used + 1
            result.append(position)
            if len(result) >= top_n:
                return result
    return result


def recommend(user_id=None, liked_titles=None, top_n=None, weights=None,
              quality_threshold=None, max_per_cluster=2):
    # главная сборка рекомендаций
    if top_n is None:
        top_n = C.TOP_N_RECOMMENDATIONS
    if weights is None:
        weights = WEIGHTS_DEFAULT
    if quality_threshold is None:
        quality_threshold = load_quality_threshold()

    index = content.load_index()
    total = len(index)
    data = content.get_vectors()

    liked_ids = []
    if liked_titles is not None and len(liked_titles) > 0:
        liked_ids, _ = content.find_movie_ids_by_titles(liked_titles)
        if len(liked_ids) == 0:
            return pd.DataFrame()

    components = {}
    used = {}

    # по любимым фильмам
    if len(liked_ids) > 0:
        profile = content.profile_vectors(liked_ids)
        if profile is not None:
            features = np.clip(data["features"] @ profile["features"], 0.0, 1.0)
            components["content"] = scale(features)
            used["content"] = weights.get("content", 0.0)

            plot = (data["plot"] @ profile["plot"].T).toarray().ravel()
            components["plot"] = scale(plot)
            used["plot"] = weights.get("plot", 0.0)

            rows = []
            for movie_id in liked_ids:
                position = content.position_of(movie_id)
                if position is not None:
                    rows.append(data["keywords"][position])
            if len(rows) > 0:
                dense = np.mean(np.array([row.toarray().ravel() for row in rows]), axis=0)
                keyword_profile = sparse.csr_matrix(dense)
                keywords = (data["keywords"] @ keyword_profile.T).toarray().ravel()
                components["keywords"] = scale(keywords)
                used["keywords"] = weights.get("keywords", 0.0)

            people = np.zeros(total, dtype=np.float32)
            for movie_id in liked_ids:
                position = content.position_of(movie_id)
                if position is None:
                    continue
                jaccard = content.people_jaccard(data["people"], position)
                for number in range(total):
                    if jaccard[number] > people[number]:
                        people[number] = jaccard[number]
            components["credits"] = scale(people)
            used["credits"] = weights.get("credits", 0.0)

   
    if user_id is not None:
        ncf = ncf_scores_in_index_space(user_id)
        if ncf is not None:
            components["ncf"] = scale(ncf)
            used["ncf"] = weights.get("ncf", 0.0)

    if len(components) == 0:
        return pd.DataFrame()

    weight_sum = 0.0
    for name in used:
        weight_sum = weight_sum + used[name]
    if weight_sum <= 0:
        return pd.DataFrame()

    base = np.zeros(total, dtype=np.float32)
    for name in components:
        base = base + (used[name] / weight_sum) * components[name]


    quality = load_rf_scores()
    mask = quality >= quality_threshold
    for movie_id in liked_ids:
        position = content.position_of(movie_id)
        if position is not None:
            mask[position] = False

    scores = np.where(mask, base, -1.0)
    order = np.argsort(-scores)[:min(CANDIDATES_FOR_FUZZY, total)]

    candidates = []
    for position in order:
        if scores[position] < 0:
            break
        candidates.append(int(position))


    vote_counts = index["vote_count_real"].to_numpy()
    averages = index["vote_average_real"].to_numpy()

    fuzzy = {}
    for position in candidates:
        fuzzy[position] = filters.fuzzy_score(
            popularity_for_fuzzy(vote_counts[position]), averages[position]
        )

    fuzzy_weight = C.WEIGHT_FUZZY
    denominator = weight_sum + fuzzy_weight

    combined = {}
    for position in candidates:
        combined[position] = (
            weight_sum * float(base[position]) + fuzzy_weight * (fuzzy[position] / 10.0)
        ) / denominator

    ordered = sorted(combined, key=combined.get, reverse=True)

    clusters = filters.load_cluster_labels()
    final = diversify(ordered, clusters, top_n, max_per_cluster)

    rows = []
    for position in final:
        row = index.iloc[position]
        movie_id = int(row["id"])

        ncf_value = None
        if "ncf" in components:
            ncf_value = round(float(components["ncf"][position]), 4)

        if len(liked_ids) > 0:
            why = "; ".join(explain_candidate(movie_id, liked_ids))
        else:
            why = "сеть предсказала %.2f" % (ncf_value if ncf_value is not None else 0.0)

        rows.append({
            "id": movie_id,
            "title": row["title"],
            "year": int(row["year"]),
            "genres": row["genres_text"].replace("_", " "),
            "vote_average": round(float(row["vote_average_real"]), 2),
            "vote_count": int(row["vote_count_real"]),
            "hybrid": round(float(combined[position]), 4),
            "quality": round(float(quality[position]), 3),
            "ncf": ncf_value,
            "fuzzy": round(float(fuzzy[position]), 2),
            "cluster": int(clusters[position]),
            "why": why,
        })

    return pd.DataFrame(rows)


REASON_LABELS = {
    "plot": "похож по сюжету",
    "keywords": "общие темы",
    "features": "похож по жанру",
    "people": "те же люди",
}

SIMILAR_QUOTAS = [
    ("plot", 6),
    ("keywords", 5),
    ("features", 3),
    ("people", 3),
]

SIGNAL_MIN_VOTES = {
    "plot": 300,
    "keywords": 150,
    "features": 1000,
    "people": 50,
}


def similar_combined(movie_id, top_n=18):
    # подбирает похожие фильмы по квотам
    position = content.position_of(movie_id)
    if position is None:
        return pd.DataFrame()

    data = content.get_vectors()
    index = content.load_index()
    total = len(index)

    signals = {}
    signals["features"] = np.clip(data["features"] @ data["features"][position], 0.0, 1.0)
    signals["plot"] = (data["plot"] @ data["plot"][position].T).toarray().ravel()
    signals["keywords"] = (data["keywords"] @ data["keywords"][position].T).toarray().ravel()
    signals["people"] = content.people_jaccard(data["people"], position)

    normalized = {}
    for name in signals:
        values = np.asarray(signals[name], dtype=np.float32)
        top = float(values.max())
        if top > 0:
            normalized[name] = values / top
        else:
            normalized[name] = np.zeros(total, dtype=np.float32)

    weights = {
        "features": C.WEIGHT_CONTENT,
        "plot": C.WEIGHT_PLOT,
        "keywords": C.WEIGHT_KEYWORDS,
        "people": C.WEIGHT_CREDITS,
    }
    weight_sum = 0.0
    for name in weights:
        weight_sum = weight_sum + weights[name]

    combined = np.zeros(total, dtype=np.float32)
    for name in weights:
        combined = combined + (weights[name] / weight_sum) * normalized[name]

    votes = index["vote_count_real"].to_numpy()
    titles = index["title"].to_numpy()

    chosen = {}
    for name, quota in SIMILAR_QUOTAS:
        taken = 0
        minimum = SIGNAL_MIN_VOTES.get(name, 50)

        for candidate in np.argsort(-normalized[name]):
            if taken >= quota:
                break
            if int(candidate) == int(position):
                continue
            if votes[candidate] < minimum:
                continue
            if titles[candidate] == "(без названия)":
                continue
            if float(normalized[name][candidate]) <= 0.005:
                break
            if int(candidate) in chosen:
                continue

            chosen[int(candidate)] = REASON_LABELS[name]
            taken = taken + 1

    if len(chosen) < top_n:
        for candidate in np.argsort(-combined):
            if len(chosen) >= top_n:
                break
            if int(candidate) == int(position):
                continue
            if votes[candidate] < 50:
                continue
            if titles[candidate] == "(без названия)":
                continue
            if int(candidate) in chosen:
                continue
            chosen[int(candidate)] = "похож в целом"

    pairs = []
    for candidate in chosen:
        pairs.append((float(combined[candidate]), candidate))
    pairs.sort(reverse=True)

    rows = []
    for pair in pairs[:top_n]:
        row = index.iloc[pair[1]]
        rows.append({
            "id": int(row["id"]),
            "title": row["title"],
            "year": int(row["year"]),
            "genres": row["genres_text"].replace("_", " "),
            "vote_average": round(float(row["vote_average_real"]), 1),
            "vote_count": int(row["vote_count_real"]),
            "poster_path": row["poster_path"],
            "similarity": round(pair[0], 3),
            "reason": chosen[pair[1]],
        })

    return pd.DataFrame(rows)
