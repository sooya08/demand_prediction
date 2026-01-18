from flask import Flask, render_template
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import os

app = Flask(__name__)

df = pd.read_csv("supermarket_sales.csv")
df["Date"] = pd.to_datetime(df["Date"])
df["Month"] = df["Date"].dt.month

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/")
def index():
    products = df[["Product line", "Invoice ID"]].drop_duplicates()
    return render_template("index.html", products=products)

@app.route("/analyze/<code>")
def analyze(code):
    product_df = df[df["Invoice ID"] == code]

    if product_df.empty:
        return "Invalid Product Code"

    name = product_df["Product line"].iloc[0]
    total_sales = round(product_df["Sales"].sum(), 2)
    total_quantity = int(product_df["Quantity"].sum())
    avg_rating = round(product_df["Rating"].mean(), 2)

    # Monthly sales graph
    monthly_sales = product_df.groupby("Month")["Sales"].sum()

    os.makedirs("static", exist_ok=True)
    plt.figure()
    monthly_sales.plot(kind="bar")
    plt.xlabel("Month")
    plt.ylabel("Sales")
    plt.title("Monthly Sales Trend")
    plt.tight_layout()
    plt.savefig("static/sales_plot.png")
    plt.close()

    # Prediction
    avg_price = product_df["Unit price"].mean()
    common_month = product_df["Month"].mode()[0]
    predicted_qty = int(model.predict([[avg_price, avg_rating, common_month]])[0])

    # Inventory calculations
    avg_monthly_qty = int(product_df.groupby("Month")["Quantity"].sum().mean())
    existing_stock = int(avg_monthly_qty * 1.2)

    stock_needed = predicted_qty - existing_stock
    if stock_needed < 0:
        stock_needed = 0

    if predicted_qty >= 7:
        demand = "HIGH DEMAND"
        decision = "REFILL MORE STOCK"
    elif predicted_qty >= 4:
        demand = "MEDIUM DEMAND"
        decision = "REFILL NORMAL STOCK"
    else:
        demand = "LOW DEMAND"
        decision = "REFILL LESS STOCK"

    return render_template(
        "prediction.html",
        code=code,
        name=name,
        total_sales=total_sales,
        total_quantity=total_quantity,
        rating=avg_rating,
        predicted_qty=predicted_qty,
        existing_stock=existing_stock,
        stock_needed=stock_needed,
        demand=demand,
        decision=decision
    )

if __name__ == "__main__":
    app.run(debug=True)
