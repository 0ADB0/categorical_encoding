import pandas as pd
from sklearn.linear_model import LinearRegression

data = {
    'Age' : [25,32,47,51,28],
    'City': ['Istanbul','Ankara','Izmir','Ankara','Istanbul'],
    'Salary': [50000,65000,80000,85000,52000]
}

df = pd.DataFrame(data)

print("---ORIGINAL DATASET---")
print(df)
print("\n")

#Convert categorical text to numbers
df_encoded = pd.get_dummies(df,columns=['City'],drop_first=True)

print("--- ENCODED DATASET ---")
print(df_encoded)
print("\n")

X = df_encoded.drop('Salary', axis=1)
y = df_encoded['Salary']

model = LinearRegression()
model.fit(X, y)

print("Model successfully trained on text data converted to numbers!")
print("Learned Weights:", model.coef_)