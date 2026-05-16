import pandas as pd
import numpy as np
import matplotlib.pyplot as plt   
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

file_path = r"C:\Users\KIIT0001\Desktop\Data Analytics 6\APLAB\ap lab 9\economic_freedom_index2019_data.csv"
df = pd.read_csv(file_path, encoding='latin1')

df.fillna(df.mean(numeric_only=True), inplace=True)
df = df.select_dtypes(include=np.number)

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

plt.figure()
plt.scatter(y_test, y_pred)

min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())

plt.plot([min_val, max_val], [min_val, max_val])

plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Actual vs Predicted with Ideal Line")
plt.show()

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
relative_error = np.mean(np.abs(y_test - y_pred) / np.abs(y_test))
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation Metrics:")
print("MSE  :", mse)
print("RMSE :", rmse)
print("MAE  :", mae)
print("MAPE :", mape)
print("Relative Error :", relative_error)
print("R2 Score :", r2)
