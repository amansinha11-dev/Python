import pandas as pd
import matplotlib.pyplot as plt

file_path = r"C:\Users\KIIT0001\Downloads\company_sales_data_matplotlib.csv"
data = pd.read_csv(file_path)

plt.plot(data['month_number'], data['facecream'], label='Face Cream')
plt.plot(data['month_number'], data['facewash'], label='Face Wash')
plt.plot(data['month_number'], data['toothpaste'], label='Toothpaste')
plt.plot(data['month_number'], data['bathingsoap'], label='Bathing Soap')
plt.plot(data['month_number'], data['shampoo'], label='Shampoo')
plt.plot(data['month_number'], data['moisturizer'], label='Moisturizer')

plt.xlabel('Month Number')
plt.ylabel('Sales units')
plt.legend()
plt.title('Sales Data of All Products')
plt.show()
