# import pckgs
import pandas as pd
from sklearn.linear_model import LinearRegression
import math
from word2number import w2n

# read csc
df = pd.read_csv("hiring.csv")

# change to int for experience
df.experience = df.experience.fillna("zero")
df.experience = df.experience.apply(w2n.word_to_num)

# fill missing values
# fill test score
test_score = df["test_score(out of 10)"].median()
df["test_score(out of 10)"] = df["test_score(out of 10)"].fillna(test_score)

# fill experience
exp = math.floor(df.experience.median())
df.experience = df.experience.replace(0, exp)

# model training
reg = LinearRegression()
reg.fit(df[['experience', 'test_score(out of 10)', 'interview_score(out of 10)']], df['salary($)'])

# predict
predicted_val_as_ndarray = reg.predict([(3, 7, 10)])
predicted_val = predicted_val_as_ndarray.tolist()[0]

print(math.floor(predicted_val))