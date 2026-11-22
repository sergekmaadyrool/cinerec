import json
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import roc_auc_score

import config as C

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NCF_WEIGHTS = C.DATA_DIR / "model_ncf.pt"
NCF_META = C.CACHE_DIR / "ncf_meta.json"
NCF_USERS = C.CACHE_DIR / "ncf_users.npy"
NCF_ITEMS = C.CACHE_DIR / "ncf_items.npy"
SVD_RESULTS = C.CACHE_DIR / "svd_results.csv"

MIN_RATING = 0.5
MAX_RATING = 5.0

def load_ratings():
    ratings = pd.read_csv(C.RATINGS_FILTERED)
    return ratings

def build_sparse_matrix(ratings):
    user_ids = np.sort(ratings["userId"].unique())
    item_ids = np.sort(ratings["movieId"].unique())

    user_to_index = {}
    for position in range(len(user_ids)):
        user_to_index[int(user_ids[position])] = position

    item_to_index = {}
    for position in range(len(item_ids)):
        item_to_index[int(item_ids[position])] = position

    rows = []
    for value in ratings["userId"].to_numpy():
        rows.append(user_to_index[int(value)])

    cols = []
    for value in ratings["movieId"].to_numpy():
        cols.append(item_to_index[int(value)])

    matrix = sparse.csr_matrix(
        (ratings["rating"].to_numpy(dtype=np.float32),
         (np.array(rows, dtype=np.int32), np.array(cols, dtype=np.int32))),
        shape=(len(user_ids), len(item_ids)),
        dtype=np.float32,
    )

    cells = len(user_ids) * len(item_ids)

    return {
        "matrix": matrix,
        "user_ids": user_ids,
        "item_ids": item_ids,
        "user_to_index": user_to_index,
        "item_to_index": item_to_index,
    }

def split_three_way(ratings, val_share=0.2, test_share=0.2):
    rng = np.random.default_rng(C.RANDOM_STATE)
    indices = np.arange(len(ratings))
    rng.shuffle(indices)

    n_test = int(len(indices) * test_share)
    n_val = int(len(indices) * val_share)

    test = ratings.iloc[indices[:n_test]].reset_index(drop=True)
    val = ratings.iloc[indices[n_test:n_test + n_val]].reset_index(drop=True)
    train = ratings.iloc[indices[n_test + n_val:]].reset_index(drop=True)

    return train, val, test

def rmse(actual, predicted):
    errors = actual - predicted
    return float(np.sqrt(np.mean(errors * errors)))

def baseline_rmse(train, test):
    # предсказания: среднее по всем, по фильму, фильм + поправка пользователя
    global_mean = float(train["rating"].mean())
    movie_means = train.groupby("movieId")["rating"].mean()
    user_means = train.groupby("userId")["rating"].mean()

    actual = test["rating"].to_numpy(dtype=np.float32)

    plain = np.full(len(test), global_mean, dtype=np.float32)

    movie_values = []
    for value in test["movieId"].to_numpy():
        if value in movie_means.index:
            movie_values.append(float(movie_means.loc[value]))
        else:
            movie_values.append(global_mean)
    movie_part = np.array(movie_values, dtype=np.float32)

    mixed = []
    for position in range(len(test)):
        movie_id = test["movieId"].iloc[position]
        user_id = test["userId"].iloc[position]

        if movie_id in movie_means.index:
            value = float(movie_means.loc[movie_id])
        else:
            value = global_mean

        if user_id in user_means.index:
            value = value + (float(user_means.loc[user_id]) - global_mean)

        mixed.append(max(MIN_RATING, min(MAX_RATING, value)))

    mixed_part = np.array(mixed, dtype=np.float32)
    best = rmse(actual, mixed_part)

    return best

def fill_missing(matrix, fallback):
    # заполняет пропуски средним по пользователю
    dense = matrix.toarray()

    sums = np.asarray(matrix.sum(axis=1)).ravel()
    counts = np.asarray((matrix != 0).sum(axis=1)).ravel()

    for number in range(dense.shape[0]):
        mean = fallback
        if counts[number] > 0:
            mean = sums[number] / counts[number]
        row = dense[number]
        row[row == 0] = mean

    return dense

def train_svd(train, test, matrix_info, components_list):
    user_to_index = matrix_info["user_to_index"]
    item_to_index = matrix_info["item_to_index"]
    n_users = len(matrix_info["user_ids"])
    n_items = len(matrix_info["item_ids"])

    rows = []
    for value in train["userId"].to_numpy():
        rows.append(user_to_index[int(value)])

    cols = []
    for value in train["movieId"].to_numpy():
        cols.append(item_to_index[int(value)])

    matrix = sparse.csr_matrix(
        (train["rating"].to_numpy(dtype=np.float32),
         (np.array(rows, dtype=np.int32), np.array(cols, dtype=np.int32))),
        shape=(n_users, n_items),
        dtype=np.float32,
    )

    dense = fill_missing(matrix, float(train["rating"].mean()))


    test_users = []
    test_items = []
    actual = []

    for position in range(len(test)):
        user_id = int(test["userId"].iloc[position])
        movie_id = int(test["movieId"].iloc[position])
        if user_id not in user_to_index or movie_id not in item_to_index:
            continue
        test_users.append(user_to_index[user_id])
        test_items.append(item_to_index[movie_id])
        actual.append(float(test["rating"].iloc[position]))

    test_users = np.array(test_users, dtype=np.int32)
    test_items = np.array(test_items, dtype=np.int32)
    actual = np.array(actual, dtype=np.float32)

    results = []
    factors = {}

    for components in components_list:
        started = time.perf_counter()

        svd = TruncatedSVD(n_components=components, random_state=C.RANDOM_STATE)
        user_factors = svd.fit_transform(dense)
        item_factors = svd.components_

        predicted = user_factors @ item_factors
        values = []
        for position in range(len(actual)):
            value = float(predicted[test_users[position], test_items[position]])
            values.append(max(MIN_RATING, min(MAX_RATING, value)))

        value_rmse = rmse(actual, np.array(values, dtype=np.float32))
        variance = float(svd.explained_variance_ratio_.sum() * 100)

        results.append({
            "n_components": components,
            "rmse": round(value_rmse, 4),
            "explained_variance_%": round(variance, 2),
            "time_sec": round(time.perf_counter() - started, 1),
        })
        factors[components] = (user_factors, item_factors)

    table = pd.DataFrame(results).sort_values("rmse")
    table.to_csv(SVD_RESULTS, index=False)

    best = int(table.iloc[0]["n_components"])

    return {
        "results": table,
        "best_components": best,
        "best_rmse": float(table.iloc[0]["rmse"]),
        "user_factors": factors[best][0],
        "item_factors": factors[best][1],
    }

class NCF(nn.Module):
    # эмбеддинги пользователя и фмльа по 32
    def __init__(self, n_users, n_items, embedding_dim=32, hidden_sizes=None):
        super(NCF, self).__init__()

        if hidden_sizes is None:
            hidden_sizes = [128, 64]

        self.user_embedding = nn.Embedding(n_users, embedding_dim)
        self.item_embedding = nn.Embedding(n_items, embedding_dim)

        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim * 2, hidden_sizes[0]),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_sizes[0], hidden_sizes[1]),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_sizes[1], 1),
        )

        nn.init.normal_(self.user_embedding.weight, std=0.05)
        nn.init.normal_(self.item_embedding.weight, std=0.05)

    def forward(self, user_ids, item_ids):
        combined = torch.cat(
            [self.user_embedding(user_ids), self.item_embedding(item_ids)], dim=1
        )
        return self.mlp(combined).squeeze(1)

def build_ncf_pairs(train, matrix_info, n_pairs=None):
    if n_pairs is None:
        n_pairs = C.NCF_MAX_PAIRS

    user_to_index = matrix_info["user_to_index"]
    item_to_index = matrix_info["item_to_index"]
    n_users = len(matrix_info["user_ids"])
    n_items = len(matrix_info["item_ids"])

    positives = train[train["rating"] >= C.POSITIVE_RATING]
    count = min(n_pairs // (1 + C.NCF_NEGATIVES), len(positives))

    rng = np.random.default_rng(C.RANDOM_STATE)
    picked = rng.choice(len(positives), size=count, replace=False)
    sample = positives.iloc[picked].reset_index(drop=True)


    rows = []
    for value in train["userId"].to_numpy():
        rows.append(user_to_index[int(value)])

    cols = []
    for value in train["movieId"].to_numpy():
        cols.append(item_to_index[int(value)])

    rated = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.int8),
         (np.array(rows, dtype=np.int32), np.array(cols, dtype=np.int32))),
        shape=(n_users, n_items),
        dtype=np.int8,
    )

    users = []
    items = []
    labels = []

    for position in range(len(sample)):
        user_index = user_to_index[int(sample["userId"].iloc[position])]
        item_index = item_to_index[int(sample["movieId"].iloc[position])]

        users.append(user_index)
        items.append(item_index)
        labels.append(1.0)

        known = rated.indices[rated.indptr[user_index]:rated.indptr[user_index + 1]]

        added = 0
        attempts = 0
        while added < C.NCF_NEGATIVES and attempts < 20:
            attempts = attempts + 1
            candidate = int(rng.integers(0, n_items))
            if candidate == item_index:
                continue
            if len(known) > 0 and candidate in known:
                continue
            users.append(user_index)
            items.append(candidate)
            labels.append(0.0)
            added = added + 1

    return (
        torch.tensor(users, dtype=torch.long),
        torch.tensor(items, dtype=torch.long),
        torch.tensor(labels, dtype=torch.float32),
    )

def evaluate(model, test, matrix_info, limit=20000):
    model.eval()

    positives = test[test["rating"] >= C.POSITIVE_RATING]
    rng = np.random.default_rng(C.RANDOM_STATE + 1)

    if len(positives) > limit:
        picked = rng.choice(len(positives), size=limit, replace=False)
        positives = positives.iloc[picked].reset_index(drop=True)

    n_items = len(matrix_info["item_ids"])
    users = []
    items = []
    truth = []

    for position in range(len(positives)):
        user_id = int(positives["userId"].iloc[position])
        movie_id = int(positives["movieId"].iloc[position])
        if user_id not in matrix_info["user_to_index"]:
            continue
        if movie_id not in matrix_info["item_to_index"]:
            continue

        user_index = matrix_info["user_to_index"][user_id]
        users.append(user_index)
        items.append(matrix_info["item_to_index"][movie_id])
        truth.append(1)

        users.append(user_index)
        items.append(int(rng.integers(0, n_items)))
        truth.append(0)

    with torch.no_grad():
        user_batch = torch.tensor(users, dtype=torch.long).to(DEVICE)
        item_batch = torch.tensor(items, dtype=torch.long).to(DEVICE)
        logits = model(user_batch, item_batch)
        probabilities = torch.sigmoid(logits).cpu().numpy()

    truth = np.array(truth)
    auc = float(roc_auc_score(truth, probabilities))
    accuracy = float(np.mean((probabilities >= 0.5).astype(int) == truth))

    return auc, accuracy, len(truth)

def train_ncf(train, test, matrix_info):
    ## 10 эпох батчи 1024
    torch.manual_seed(C.RANDOM_STATE)
    np.random.seed(C.RANDOM_STATE)

    n_users = len(matrix_info["user_ids"])
    n_items = len(matrix_info["item_ids"])

    users, items, labels = build_ncf_pairs(train, matrix_info)

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(users, items, labels),
        batch_size=C.NCF_BATCH_SIZE,
        shuffle=True,
    )

    model = NCF(
        n_users=n_users,
        n_items=n_items,
        embedding_dim=C.NCF_EMBEDDING_DIM,
        hidden_sizes=C.NCF_HIDDEN,
    ).to(DEVICE)

    parameters = 0
    for parameter in model.parameters():
        parameters = parameters + parameter.numel()

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=C.NCF_LR)

    started = time.perf_counter()
    losses = []

    for epoch in range(1, C.NCF_EPOCHS + 1):
        model.train()
        total = 0.0
        batches = 0

        for user_batch, item_batch, label_batch in loader:
            user_batch = user_batch.to(DEVICE)
            item_batch = item_batch.to(DEVICE)
            label_batch = label_batch.to(DEVICE)

            optimizer.zero_grad()
            loss = criterion(model(user_batch, item_batch), label_batch)
            loss.backward()
            optimizer.step()

            total = total + float(loss.item())
            batches = batches + 1

        average = total / max(1, batches)
        losses.append(average)

    elapsed = time.perf_counter() - started
    auc, accuracy, pairs = evaluate(model, test, matrix_info)

    torch.save(model.state_dict(), NCF_WEIGHTS)

    meta = {
        "n_users": n_users,
        "n_items": n_items,
        "embedding_dim": C.NCF_EMBEDDING_DIM,
        "hidden_sizes": C.NCF_HIDDEN,
        "epochs": C.NCF_EPOCHS,
        "batch_size": C.NCF_BATCH_SIZE,
        "lr": C.NCF_LR,
        "negatives_per_positive": C.NCF_NEGATIVES,
        "roc_auc": round(auc, 4),
        "accuracy": round(accuracy, 4),
        "train_seconds": round(elapsed, 1),
        "train_losses": [round(value, 4) for value in losses],
    }
    with open(NCF_META, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, ensure_ascii=False, indent=2)

    np.save(NCF_USERS, matrix_info["user_ids"])
    np.save(NCF_ITEMS, matrix_info["item_ids"])

    return {"model": model, "roc_auc": auc, "accuracy": accuracy, "losses": losses}

def load_ncf():
    # загружает веса
    with open(NCF_META, "r", encoding="utf-8") as handle:
        meta = json.load(handle)

    model = NCF(
        n_users=meta["n_users"],
        n_items=meta["n_items"],
        embedding_dim=meta["embedding_dim"],
        hidden_sizes=meta["hidden_sizes"],
    )
    model.load_state_dict(torch.load(NCF_WEIGHTS, map_location=DEVICE, weights_only=True))
    model.eval()  # без этого dropout испортит предсказания

    user_ids = np.load(NCF_USERS)
    item_ids = np.load(NCF_ITEMS)

    user_to_index = {}
    for position in range(len(user_ids)):
        user_to_index[int(user_ids[position])] = position

    return {
        "model": model,
        "meta": meta,
        "user_ids": user_ids,
        "item_ids": item_ids,
        "user_to_index": user_to_index,
    }

def ncf_scores_for_user(user_id, loaded=None):
    if loaded is None:
        loaded = load_ncf()

    if user_id not in loaded["user_to_index"]:
        return None

    n_items = len(loaded["item_ids"])
    user_index = loaded["user_to_index"][user_id]

    users = torch.full((n_items,), user_index, dtype=torch.long).to(DEVICE)
    items = torch.arange(n_items, dtype=torch.long).to(DEVICE)

    with torch.no_grad():
        logits = loaded["model"](users, items)
        return torch.sigmoid(logits).cpu().numpy()

def main():
    skip_svd = "--skip-svd" in sys.argv
    skip_ncf = "--skip-ncf" in sys.argv

    ratings = load_ratings()
    matrix_info = build_sparse_matrix(ratings)
    train, val, test = split_three_way(ratings)

    baseline = baseline_rmse(train, val)
    if not skip_svd:
        train_svd(train, val, matrix_info, C.N_SVD_COMPONENTS)

    if skip_ncf:
        print("baseline RMSE %.4f" % baseline)
        return

    result = train_ncf(train, val, matrix_info)
    auc, accuracy, pairs = evaluate(result["model"], test, matrix_info)
    print("baseline RMSE %.4f | ROC-AUC тест %.4f | accuracy %.4f | пар %d"
          % (baseline, auc, accuracy, pairs))



if __name__ == "__main__":
    main()
