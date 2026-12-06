# ---------- train.py ----------
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix
import pickle

# Load data
df = pd.read_excel("Online_Retail.xlsx")

# Cleaning
df = df.dropna(subset=['CustomerID'])
df = df[df['Quantity'] > 0]
df['TotalPrice'] = df['Quantity'] * df['UnitPrice']
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

# RFM
reference_date = df['InvoiceDate'].max()
rfm = df.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (reference_date - x.max()).days,
    'InvoiceNo': 'count',
    'TotalPrice': 'sum'
})
rfm.columns = ['Recency', 'Frequency', 'Monetary']

# Labels
rfm['Churn'] = rfm['Recency'].apply(lambda x: 1 if x > 90 else 0)
rfm['VIP'] = rfm['Monetary'].apply(lambda x: 1 if x > rfm['Monetary'].quantile(0.75) else 0)

# Features
X = rfm[['Recency', 'Frequency', 'Monetary']]
y = rfm['Churn']

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Model
model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
model.fit(X_train, y_train)

# Metrics
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("Accuracy:", acc)
print("Confusion Matrix:\n", cm)

# Save artifacts
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))
pickle.dump(acc, open("accuracy.pkl", "wb"))
pickle.dump(cm, open("cm.pkl", "wb"))
rfm.to_csv("rfm_data.csv", index=False)

print("✅ Training complete!")

