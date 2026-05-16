import pandas as pd
import matplotlib.pyplot as plt

file_path = r"C:\Users\KIIT0001\Downloads\company_sales_data_matplotlib.csv"
data = pd.read_csv(file_path)

plt.scatter(data['month_number'], data['toothpaste'])
plt.xlabel('Month Number')
plt.ylabel('Toothpaste Sales')
plt.title('Toothpaste Sales Scatter Plot')
plt.show()
