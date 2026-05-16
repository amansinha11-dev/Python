import pandas as pd
import matplotlib.pyplot as plt

file_path = r"C:\Users\KIIT0001\Downloads\company_sales_data_matplotlib.csv"
data = pd.read_csv(file_path)

plt.plot(data['month_number'], data['total_profit'])
plt.xlabel('Month Number')
plt.ylabel('Total Profit')
plt.title('Total Profit of All Months')
plt.show()
