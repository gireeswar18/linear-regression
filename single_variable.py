# import packages
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# read our data
df = pd.read_csv('dataset.csv')
print(df.columns.tolist())

# make our plot with x and y
plt.plot(df.Area, df.Price)
plt.title('Area - Price Graph')
plt.xlabel('Area is sqft')
plt.ylabel('Price in USD')
# plt.show()


# train the model
regression = LinearRegression()
regression.fit(
    df[['Area']],
    df['Price']
)

# our model's plot
plt.plot(df.Area, regression.predict(df[['Area']]))
plt.show()

# predict
print(regression.predict([[3300]]))

'''
y = mx + c
price = m * area + c

m -> coefficient
c -> interception

'''