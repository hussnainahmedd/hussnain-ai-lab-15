import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("diabetes.csv")
X = df.drop(columns="target")
y = df["target"].to_numpy()
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0)
print("diabetes shape:", df.shape)
print("train rows:", len(y_train), "test rows:", len(y_test))
print("target mean:", round(y.mean(), 1), "std:", round(y.std(), 1))

def report(name, predicted):
    rmse = np.sqrt(mean_squared_error(y_test, predicted))
    mae = mean_absolute_error(y_test, predicted)
    r2 = r2_score(y_test, predicted)
    print(f"{name:<28} RMSE {rmse:7.2f}  MAE {mae:7.2f}  R2 {r2:.3f}")
    return r2

baseline = np.full(len(y_test), y_train.mean())
report("Baseline (train mean)", baseline)

train_matrix = np.column_stack([np.ones(len(X_train)), X_train.to_numpy()])
test_matrix = np.column_stack([np.ones(len(X_test)), X_test.to_numpy()])
weights = np.linalg.pinv(train_matrix.T @ train_matrix) @ train_matrix.T @ y_train
report("Normal equation (numpy)", test_matrix @ weights)

library = LinearRegression().fit(X_train, y_train)
report("LinearRegression", library.predict(X_test))
library_weights = np.concatenate([[library.intercept_], library.coef_])
print("largest weight difference:", f"{np.max(np.abs(weights - library_weights)):.10f}")
print("intercept:", round(weights[0], 2))
for name, value in zip(X.columns, weights[1:]):
    print(f"  {name:<6} {value:9.2f}")

rng = np.random.default_rng(0)
noise_train = rng.normal(size=(len(X_train), 30))
noise_test = rng.normal(size=(len(X_test), 30))
X_train_noisy = np.column_stack([X_train.to_numpy(), noise_train])
X_test_noisy = np.column_stack([X_test.to_numpy(), noise_test])

ols_noisy = LinearRegression().fit(X_train_noisy, y_train)
print("with 30 noise columns:")
print("  OLS train R2:", round(ols_noisy.score(X_train_noisy, y_train), 3))
report("  OLS test", ols_noisy.predict(X_test_noisy))

ridge = make_pipeline(
    StandardScaler(),
    RidgeCV(alphas=np.logspace(-2, 4, 61), cv=5))
ridge.fit(X_train_noisy, y_train)
print("  RidgeCV train R2:", round(ridge.score(X_train_noisy, y_train), 3))
report("  RidgeCV test", ridge.predict(X_test_noisy))
print("  RidgeCV chosen alpha:", ridge[-1].alpha_)
