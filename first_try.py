import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

df = pd.read_csv("diabetes.csv")
print(df.shape)
print(df.head())
print(df["target"].describe())

X = df.drop(columns="target")
y = df["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0)

model = LinearRegression()
model.fit(X_train, y_train)
print("Test R2:", round(model.score(X_test, y_test), 3))
