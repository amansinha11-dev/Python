import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

file_path = r"C:\Users\KIIT0001\Downloads\company_sales_data_matplotlib.csv"
data = pd.read_csv(file_path)

months = data['month_number']
width = 0.35

plt.bar(months - width/2, data['facecream'], width=width, label='Face Cream')
plt.bar(months + width/2, data['facewash'], width=width, label='Face Wash')

plt.xlabel('Month Number')
plt.ylabel('Sales units')
plt.legend()
plt.title('Face Cream and Face Wash Sales')
plt.show()
