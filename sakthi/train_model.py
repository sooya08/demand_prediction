import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

df = pd.read_csv("supermarket_sales.csv")

# Convert Date
df["Date"] = pd.to_datetime(df["Date"])
df["Month"] = df["Date"].dt.month

# Features & Target
X = df[["Unit price", "Rating", "Month"]]
y = df["Quantity"]

model = LinearRegression()
model.fit(X, y)

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model trained & saved as model.pkl")
