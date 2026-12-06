
# ---------- app.py ----------
import streamlit as st
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time

# Load
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
accuracy = pickle.load(open("accuracy.pkl", "rb"))
cm = pickle.load(open("cm.pkl", "rb"))
rfm = pd.read_csv("rfm_data.csv")

st.set_page_config(page_title="AI Retail Dashboard", layout="wide")

# -------- DARK THEME CUSTOMIZATION --------
st.markdown("""
    <style>
    body {background-color: #0e1117; color: white;}
    .stApp {background-color: #0e1117;}
    </style>
""", unsafe_allow_html=True)

st.title("🛒 AI Customer Intelligence Dashboard")

# -------- INPUT --------
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("📥 Input")
    recency = st.slider("Recency", 0, 365, 50)
    frequency = st.slider("Frequency", 1, 200, 10)
    monetary = st.slider("Monetary", 0, 20000, 2000)

# -------- PREDICTION --------
input_data = np.array([[recency, frequency, monetary]])
input_scaled = scaler.transform(input_data)
prediction = model.predict(input_scaled)

with col2:
    st.subheader("🔮 Prediction")
    if prediction[0] == 1:
        st.error("High Churn Risk")
    else:
        st.success("Active Customer")

    if monetary > rfm['Monetary'].quantile(0.75):
        st.info("VIP Customer")

# -------- GAUGE CHART --------
with col3:
    st.subheader("🎯 Churn Meter")
    fig = plt.figure()
    value = recency / 365
    plt.pie([value, 1-value], startangle=90)
    plt.title("Churn Risk Level")
    st.pyplot(fig)

# -------- ACCURACY + CONFUSION MATRIX --------
st.subheader("📊 Model Performance")
st.metric("Accuracy", f"{round(accuracy*100,2)}%")

fig_cm = plt.figure()
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.colorbar()
st.pyplot(fig_cm)

# -------- ANIMATED CHART --------
st.subheader("📈 Animated Spending Trend")
placeholder = st.empty()
for i in range(10):
    fig = plt.figure()
    sample = rfm['Monetary'].sample(100)
    plt.hist(sample)
    placeholder.pyplot(fig)
    time.sleep(0.2)

# -------- WHY THIS PREDICTION --------
st.subheader("🧠 Why this prediction?")
importances = model.feature_importances_
features = ['Recency', 'Frequency', 'Monetary']

for f, imp in zip(features, importances):
    st.write(f"{f}: {round(imp*100,2)}% influence")

# -------- CHATBOT STYLE --------
st.subheader("🤖 AI Assistant")
with st.chat_message("assistant"):
    if prediction[0] == 1:
        st.write("This customer is inactive for a long time. Consider retention strategies.")
    else:
        st.write("Customer is active. Focus on upselling and engagement.")

# -------- WHAT IF --------
st.subheader("🎮 What-if Simulation")
new_recency = st.slider("Change Recency", 0, 365, recency)
new_pred = model.predict(scaler.transform([[new_recency, frequency, monetary]]))

if new_pred[0] == 1:
    st.warning("Customer may churn")
else:
    st.success("Customer stays")

st.success("🚀 Next-Gen AI Project Ready!")