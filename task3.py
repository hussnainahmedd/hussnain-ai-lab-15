import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler

iris = pd.read_csv("iris.csv")
X = iris.drop(columns="target")
y = iris["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0, stratify=y)
print("iris shape:", iris.shape)
print("train rows:", len(y_train), "test rows:", len(y_test))

classes = np.sort(y_train.unique())
means = {}
variances = {}
priors = {}
for name in classes:
    rows = X_train[y_train == name].to_numpy()
    means[name] = rows.mean(axis=0)
    variances[name] = rows.var(axis=0) + 1e-9
    priors[name] = len(rows) / len(y_train)

def predict_hand(row):
    scores = {}
    for name in classes:
        log_likelihood = -0.5 * np.sum(
            np.log(2 * np.pi * variances[name])
            + ((row - means[name]) ** 2) / variances[name])
        scores[name] = np.log(priors[name]) + log_likelihood
    return max(scores, key=scores.get)

hand_pred = np.array([predict_hand(row) for row in X_test.to_numpy()])
library = GaussianNB().fit(X_train, y_train)
library_pred = library.predict(X_test)
print("hand Naive Bayes accuracy:", round(np.mean(hand_pred == y_test), 3))
print("GaussianNB accuracy:", round(np.mean(library_pred == y_test), 3))
print("same predictions:", int(np.sum(hand_pred == library_pred)), "of", len(y_test))

wine = pd.read_csv("wine.csv")
wine_X = wine.drop(columns="target")
wine_y = wine["target"]
scaled = StandardScaler().fit_transform(wine_X)
print("wine shape:", wine.shape)

def kmeans_once(data, k, seed):
    rng = np.random.default_rng(seed)
    centres = data[rng.choice(len(data), size=k, replace=False)].copy()
    labels = np.zeros(len(data), dtype=int)
    for _ in range(100):
        distances = ((data[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
        new_labels = np.argmin(distances, axis=1)
        new_centres = np.array([
            data[new_labels == j].mean(axis=0) if np.any(new_labels == j)
            else centres[j] for j in range(k)])
        if np.array_equal(new_labels, labels) and np.allclose(new_centres, centres):
            labels = new_labels
            centres = new_centres
            break
        labels = new_labels
        centres = new_centres
    inertia = np.sum((data - centres[labels]) ** 2)
    return labels, centres, inertia

results = [kmeans_once(scaled, 3, seed) for seed in range(20)]
inertias = np.array([result[2] for result in results])
best_index = int(np.argmin(inertias))
best_labels = results[best_index][0]
reached_best = int(np.sum(inertias <= inertias.min() + 1e-6))
print("20 random starts, best inertia:", round(inertias.min(), 2))
print("worst inertia:", round(inertias.max(), 2))
print("starts reaching the best:", reached_best, "of 20")
print("best cluster sizes:", dict(pd.Series(best_labels).value_counts().sort_index()))
print("adjusted Rand index vs true classes:",
      round(adjusted_rand_score(wine_y, best_labels), 3))

library_km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(scaled)
print("sklearn KMeans inertia:", round(library_km.inertia_, 2))
print("sklearn adjusted Rand index:",
      round(adjusted_rand_score(wine_y, library_km.labels_), 3))
