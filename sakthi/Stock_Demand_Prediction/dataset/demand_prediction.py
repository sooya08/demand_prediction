import pandas as pd
import joblib

# Load model
model = joblib.load("model_stock_demand.pkl")

# Sample input (example)
sample_data = pd.DataFrame({
    'Product line': [2],   # encoded value
    'Unit price': [50],
    'Day': [10],
    'Month': [6],
    'Year': [2024]
})

# Predict demand
predicted_quantity = model.predict(sample_data)[0]

print("Predicted Demand:", int(predicted_quantity))

# Refill Decision
if predicted_quantity > 70:
    print("Recommendation: REFILL MORE STOCK 🔼")
elif predicted_quantity > 40:
    print("Recommendation: REFILL NORMAL STOCK 🟡")
else:
    print("Recommendation: REFILL LESS STOCK 🔽")
