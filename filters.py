# Отсечь плохие фильмы и дать оценку 0-10
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

import config as C

RF_MODEL = C.CACHE_DIR / "rf_model.joblib"
RF_METRICS = C.CACHE_DIR / "rf_metrics.json"
KMEANS_MODEL = C.CACHE_DIR / "kmeans.joblib"
CLUSTER_LABELS = C.CACHE_DIR / "cluster_labels.npy"

N_ESTIMATORS = 200



def load_training_data():
    # деление фильмов по медиане рейтинга на хорошие или слабые
    movies = pd.read_csv(C.MOVIES_FEATURES, low_memory=False).copy()
    median = movies["vote_average"].median()
    movies["high_rating"] = (movies["vote_average"] > median).astype(int)

    skip = ["id", "title", "budget", "revenue", "vote_average", "high_rating"]
    columns = [
        column for column in movies.columns
        if column not in skip and pd.api.types.is_numeric_dtype(movies[column])
    ]

    matrix = np.nan_to_num(movies[columns].to_numpy(dtype=np.float32), nan=0.0)
    target = movies["high_rating"].to_numpy(dtype=np.int32)

    return movies, matrix, target, columns


def split_matrix(matrix, target, val_share=0.2, test_share=0.2):
    # делит фильмы на train/val/test
    rng = np.random.default_rng(C.RANDOM_STATE)
    indices = np.arange(len(matrix))
    rng.shuffle(indices)

    n_test = int(len(indices) * test_share)
    n_val = int(len(indices) * val_share)

    test = indices[:n_test]
    val = indices[n_test:n_test + n_val]
    train = indices[n_test + n_val:]

    return (
        (matrix[train], target[train]),
        (matrix[val], target[val]),
        (matrix[test], target[test]),
    )


def choose_threshold(probabilities, target):
    # перебирает пороги и возращает максиальный F1 на валидации
    best_threshold = 0.5
    best_f1 = -1.0

    for step in range(20, 81):
        threshold = step / 100.0
        predictions = (probabilities >= threshold).astype(int)
        score = f1_score(target, predictions, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = threshold

    return best_threshold, best_f1


def train_random_forest(train_part, val_part, test_part):
    x_train, y_train = train_part
    x_val, y_val = val_part
    x_test, y_test = test_part

    probe = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=C.RANDOM_STATE,
        n_jobs=-1,
    )
    probe.fit(x_train, y_train)

    probabilities = probe.predict_proba(x_val)[:, 1]
    threshold, val_f1 = choose_threshold(probabilities, y_val)

    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=C.RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(np.vstack([x_train, x_val]), np.concatenate([y_train, y_val]))

    test_probabilities = model.predict_proba(x_test)[:, 1]
    test_predictions = (test_probabilities >= threshold).astype(int)

    metrics = {
        "threshold": round(float(threshold), 2),
        "val_roc_auc": round(float(roc_auc_score(y_val, probabilities)), 4),
        "val_f1": round(float(val_f1), 4),
        "val_accuracy": round(float(accuracy_score(
            y_val, (probabilities >= threshold).astype(int))), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, test_probabilities)), 4),
        "test_f1": round(float(f1_score(y_test, test_predictions, zero_division=0)), 4),
        "test_accuracy": round(float(accuracy_score(y_test, test_predictions)), 4),
        "n_estimators": N_ESTIMATORS,
    }

    joblib.dump(model, RF_MODEL)
    with open(RF_METRICS, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)

    return model, metrics


def load_rf():
    return joblib.load(RF_MODEL)


def quality_probability(matrix, model=None):
    # считает вероятность "фильм хороший" для набора признаков
    if model is None:
        model = load_rf()

    matrix = np.nan_to_num(np.asarray(matrix, dtype=np.float32), nan=0.0)
    return model.predict_proba(matrix)[:, 1]


def train_clusters():
    # делит фильмы на 6 кластеров: по популярности,длитеьности и числу голосов
    index = pd.read_csv(C.MOVIES_INDEX, low_memory=False)

    features = ["popularity", "runtime", "vote_count"]
    matrix = np.nan_to_num(index[features].to_numpy(dtype=np.float32), nan=0.0)

    scaler = StandardScaler()
    scaled = scaler.fit_transform(matrix)

    model = KMeans(n_clusters=C.N_KMEANS_CLUSTERS, random_state=C.RANDOM_STATE, n_init=10)
    labels = model.fit_predict(scaled)

    joblib.dump({"model": model, "scaler": scaler, "features": features}, KMEANS_MODEL)
    np.save(CLUSTER_LABELS, labels)

    return model, labels


def load_cluster_labels():
    return np.load(CLUSTER_LABELS)


_FUZZY = {}


def build_fuzzy_system():
    if "system" in _FUZZY:
        return _FUZZY["system"]

    import skfuzzy as fuzz
    from skfuzzy import control as ctrl

    popularity = ctrl.Antecedent(np.arange(0, 201, 1), "popularity")
    vote = ctrl.Antecedent(np.arange(0, 10.01, 0.01), "vote_average")
    recommend = ctrl.Consequent(np.arange(0, 10.01, 0.01), "recommend")

    popularity["low"] = fuzz.trapmf(popularity.universe, [0, 0, 10, 40])
    popularity["medium"] = fuzz.trimf(popularity.universe, [20, 70, 120])
    popularity["high"] = fuzz.trapmf(popularity.universe, [90, 150, 200, 200])

    vote["low"] = fuzz.trapmf(vote.universe, [0, 0, 3, 5])
    vote["medium"] = fuzz.trimf(vote.universe, [4, 6, 8])
    vote["high"] = fuzz.trapmf(vote.universe, [7, 8.5, 10, 10])

    recommend["bad"] = fuzz.trapmf(recommend.universe, [0, 0, 2, 4])
    recommend["average"] = fuzz.trimf(recommend.universe, [3, 5, 7])
    recommend["good"] = fuzz.trapmf(recommend.universe, [6, 8, 10, 10])

    rules = [
        ctrl.Rule(popularity["high"] & vote["high"], recommend["good"]),
        ctrl.Rule(popularity["high"] & vote["medium"], recommend["good"]),
        ctrl.Rule(popularity["high"] & vote["low"], recommend["average"]),
        ctrl.Rule(popularity["medium"] & vote["high"], recommend["good"]),
        ctrl.Rule(popularity["medium"] & vote["medium"], recommend["average"]),
        ctrl.Rule(popularity["medium"] & vote["low"], recommend["bad"]),
        ctrl.Rule(popularity["low"] & vote["high"], recommend["average"]),
        ctrl.Rule(popularity["low"] & vote["medium"], recommend["bad"]),
        ctrl.Rule(popularity["low"] & vote["low"], recommend["bad"]),
    ]

    system = ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))
    _FUZZY["system"] = system
    return system


def fuzzy_score(popularity, vote_average):
    popularity = min(max(float(popularity), 0.0), 200.0)
    vote_average = min(max(float(vote_average), 0.0), 10.0)

    system = build_fuzzy_system()
    system.input["popularity"] = popularity
    system.input["vote_average"] = vote_average
    system.compute()
    return round(float(system.output["recommend"]), 2)


def main():
    movies, matrix, target, columns = load_training_data()

    train_part, val_part, test_part = split_matrix(matrix, target)
    _, metrics = train_random_forest(train_part, val_part, test_part)
    train_clusters()

    print("порог %.2f | ROC-AUC тест %.4f | F1 тест %.4f" % (
        metrics["threshold"], metrics["test_roc_auc"], metrics["test_f1"]))


if __name__ == "__main__":
    main()
