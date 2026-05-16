import pandas as pd

path = r"C:\Users\KIIT0001\OneDrive\Desktop\PYTHON\lab9\economic_freedom_index2019_data.csv"

try:
    df = pd.read_csv(path, encoding='latin-1')
except Exception as e:
    print("Error loading dataset:", e)
    exit()

print("Missing Values in Each Column:")
print(df.isnull().sum())

numeric_cols = df.select_dtypes(include=['number'])

if not numeric_cols.empty:
    df[numeric_cols.columns] = numeric_cols.fillna(numeric_cols.mean())
else:
    print("\nNo numerical columns found for mean imputation.")

print("\nAfter Mean Imputation:")
print(df.isnull().sum())

df_cleaned = df.dropna()

print("\nAfter Dropping Rows with Null Values:")
print(df_cleaned.isnull().sum())

print("\nNew Dataset Shape:")
print(df_cleaned.shape)
