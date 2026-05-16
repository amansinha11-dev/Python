import pandas as pd
path = r"C:\Users\KIIT0001\OneDrive\Desktop\PYTHON\lab9\economic_freedom_index2019_data.csv"

df = pd.read_csv(path, encoding = 'latin-1')
X = df.iloc[:, :-1]
Y = df.iloc[:, -1]
print("All independent variable(X):")
print(X.head())
print("All independent variable (Y)")
print(Y.head())
