import pandas as pd
import matplotlib.pyplot as plt

file_path = r"C:\Users\KIIT0001\Downloads\company_sales_data_matplotlib.csv"
data = pd.read_csv(file_path)

plt.plot(data['month_number'],
         data['total_profit'],
         linestyle=':',
         color='yellow',
         marker='o',
         markerfacecolor='red',
         linewidth=3,
         label='Profit Data')

plt.xlabel('Month Number')
plt.ylabel('Sold units number')
plt.legend(loc='lower right')
plt.title('Styled Line Plot')
plt.show()
