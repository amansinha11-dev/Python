import pandas as pd
import matplotlib.pyplot as plt

path = r"C:\Users\KIIT0001\OneDrive\Desktop\PYTHON\lab9\economic_freedom_index2019_data.csv"

try:
    df = pd.read_csv(path)
except UnicodeDecodeError:
    try:
        df = pd.read_csv(path, encoding='latin-1')
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding='cp1252')

if 'GDP per Capita (PPP)' in df.columns:
    df['GDP per Capita (PPP)'] = df['GDP per Capita (PPP)'].replace('[\$,]', '', regex=True).astype(float)


plt.figure(figsize=(10, 6))


plt.scatter(df['GDP per Capita (PPP)'], df['2019 Score'], alpha=0.5, color='teal')


plt.title('Relationship between GDP per Capita and Economic Freedom Score (2019)')
plt.xlabel('GDP per Capita (PPP)')
plt.ylabel('Economic Freedom Score')
plt.grid(True, linestyle='--', alpha=0.7)

plt.tight_layout()
plt.show()