import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

path = r"C:\Users\KIIT0001\OneDrive\Desktop\PYTHON\lab9\economic_freedom_index2019_data.csv"
df = pd.read_csv(path, encoding='latin-1')

X = df.select_dtypes(include=['number'])

mms = MinMaxScaler()
X_norm = mms.fit_transform(X)

ss = StandardScaler()
X_std = ss.fit_transform(X)

print(X_norm[:5])
print(X_std[:5])
