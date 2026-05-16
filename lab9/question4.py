import pandas as pd
from sklearn.preprocessing import LabelEncoder

file_path = r"C:\Users\KIIT0001\OneDrive\Desktop\PYTHON\lab9\economic_freedom_index2019_data.csv"
df = pd.read_csv(file_path)

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

le = LabelEncoder()
y = le.fit_transform(y)

X = pd.get_dummies(X, drop_first=True)

print("Encoded Features Shape:", X.shape)
print("Encoded Target Shape:", y.shape)
