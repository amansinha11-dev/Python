import pandas as pd
from sklearn.model_selection import train_test_split

path = r"C:\Users\KIIT0001\OneDrive\Desktop\PYTHON\lab9\economic_freedom_index2019_data.csv"
df = pd.read_csv(path, encoding='latin-1')

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0
)

print(X_train.shape, X_test.shape)
