import pandas as pd
from sklearn import linear_model



file_path = r"C:\Users\KIIT0001\Desktop\Data Analytics 6\APLAB\ap lab 9\economic_freedom_index2019_data.csv"
df = pd.read_csv(file_path, encoding='latin1')


features = ['Business Freedom', 'Monetary Freedom']
target = '2019 Score'


df_clean = df[features + [target]].dropna()

X = df_clean[features]
y = df_clean[target]


regr = linear_model.LinearRegression()

regr.fit(X, y)


predictedScore = regr.predict([[70.0, 80.0]])
print("Predicted 2019 Score:", predictedScore)


print("Coefficients:", regr.coef_)
