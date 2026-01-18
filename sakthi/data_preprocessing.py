import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv("dataset/supermarket_sales.csv")

print("Dataset Loaded Successfully")
print(df.head())

# Select required columns
df = df[['Product line', 'Unit price', 'Quantity', 'Date']]

# Convert Date (handles 1/5/2019 format)
df['Date'] = pd.to_datetime(df['Date'], infer_datetime_format=True)

# Extract date features
df['Day'] = df['Date'].dt.day
df['Month'] = df['Date'].dt.month
df['Year'] = df['Date'].dt.year

# Drop original Date
df.drop('Date', axis=1, inplace=True)

# Encode Product line
le = LabelEncoder()
df['Product line'] = le.fit_transform(df['Product line'])

print("\nProcessed Data:")
print(df.head())

# Save cleaned data
df.to_csv("dataset/cleaned_data.csv", index=False)
print("\ncleaned_data.csv saved successfully")
