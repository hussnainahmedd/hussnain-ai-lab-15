# AI Lab 15 — Machine Learning II

CS344L Artificial Intelligence Lab, Week 15: regression, decision trees,
k-means and Bayesian methods on iris, wine, cancer and diabetes datasets.

## Files

- `first_try.py` — setup check: diabetes shape (442, 11), target summary, Test R2 0.359.
- `task1.py` — regression on diabetes: baseline, normal equation with numpy,
  check against LinearRegression, RMSE/MAE/R2, 30 noise columns, OLS vs RidgeCV.
- `task2.py` — decision tree on cancer: own `gini()` first split, depth chosen
  by cross-validation, test once, random forest comparison.
- `task3.py` — hand-written Gaussian Naive Bayes on iris matched against
  GaussianNB, own k-means on scaled wine with 20 random starts.
- `answers.txt` — written answers with the measured numbers.
- `iris.csv`, `wine.csv`, `cancer.csv`, `diabetes.csv` — datasets. The last
  column, `target`, is the answer; keep the CSVs beside the `.py` files.
- `screenshots/` — PyCharm Run-window output screenshots.

## Run

```bash
pip install numpy pandas scikit-learn
python first_try.py
python task1.py
python task2.py
python task3.py
```

## Results

- Task 1: baseline R2 -0.000, normal equation R2 0.359 (same as
  LinearRegression), noisy OLS test R2 0.350, RidgeCV test R2 0.375.
- Task 2: root gini 0.468 to 0.151 after the best worst-radius split,
  CV chose depth 6, tree test 0.944, forest test 0.958.
- Task 3: hand Naive Bayes 0.978, same 45/45 predictions as GaussianNB;
  k-means best inertia 1277.93 reached by 5 of 20 starts, ARI 0.897.
