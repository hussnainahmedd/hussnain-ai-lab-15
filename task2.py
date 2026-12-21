import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("cancer.csv")
X = df.drop(columns="target")
y = df["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y)
print("cancer shape:", df.shape)
print("train rows:", len(y_train), "test rows:", len(y_test))
print("classes:", dict(y.value_counts()))

def gini(labels):
    counts = pd.Series(labels).value_counts(normalize=True)
    return 1 - np.sum(counts ** 2)

feature = "worst radius"
values = X_train[feature].to_numpy()
labels = y_train.to_numpy()
thresholds = np.unique(np.quantile(values, np.linspace(0.02, 0.98, 97)))
best = None
for threshold in thresholds:
    left = labels[values <= threshold]
    right = labels[values > threshold]
    if len(left) == 0 or len(right) == 0:
        continue
    weighted = (len(left) * gini(left) + len(right) * gini(right)) / len(labels)
    if best is None or weighted < best[1]:
        best = (threshold, weighted, len(left), len(right))

print("root gini:", round(gini(labels), 3))
print(f"best first split on {feature}: <= {best[0]:.2f}")
print("weighted gini after split:", round(best[1], 3))
print("left rows:", best[2], "right rows:", best[3])

stump = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X_train, y_train)
print("sklearn depth-1 split:", X.columns[stump.tree_.feature[0]],
      "<=", round(stump.tree_.threshold[0], 2))

cv = StratifiedKFold(5, shuffle=True, random_state=0)
print("depth  CV accuracy")
scores = {}
for depth in range(1, 11):
    tree = DecisionTreeClassifier(max_depth=depth, random_state=0)
    score = cross_val_score(tree, X_train, y_train, cv=cv).mean()
    scores[depth] = score
    print(f"{depth:>5}  {score:.3f}")

best_depth = max(scores, key=scores.get)
print("best depth by CV:", best_depth, "CV accuracy:", round(scores[best_depth], 3))

tree = DecisionTreeClassifier(max_depth=best_depth, random_state=0)
tree.fit(X_train, y_train)
tree_pred = tree.predict(X_test)
print("tree test accuracy:", round(accuracy_score(y_test, tree_pred), 3))
print("tree confusion matrix:")
print(confusion_matrix(y_test, tree_pred, labels=["benign", "malignant"]))

forest = RandomForestClassifier(n_estimators=200, random_state=0)
forest_cv = cross_val_score(forest, X_train, y_train, cv=cv).mean()
forest.fit(X_train, y_train)
forest_pred = forest.predict(X_test)
print("forest CV accuracy:", round(forest_cv, 3))
print("forest test accuracy:", round(accuracy_score(y_test, forest_pred), 3))
print("forest confusion matrix:")
print(confusion_matrix(y_test, forest_pred, labels=["benign", "malignant"]))
