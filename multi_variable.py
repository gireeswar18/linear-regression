# import pckgs
import pandas as pd
import math
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# read csv
df = pd.read_csv("homeprices.csv")

# filling missing value
df.bedrooms = df.bedrooms.fillna(3.0)
# print(df)

# model training
reg = LinearRegression()
reg.fit(df[['area', 'bedrooms', 'age']], df.price)

# predict
predicted_value_as_ndarray = reg.predict([(3000, 3.0, 40)])
predicted_value = predicted_value_as_ndarray.tolist()[0]

plt.scatter(df.area, df.price, c="red")
plt.xlabel("Area")
plt.ylabel("Price")
# plt.show()

plt.scatter(df.bedrooms, df.price, c="blue")
plt.xlabel("Bedrooms")
plt.ylabel("Price")
# plt.show()

plt.scatter(df.age, df.price, c="green")
plt.xlabel("Age")
plt.ylabel("Price")
plt.show()

print(math.floor(predicted_value))