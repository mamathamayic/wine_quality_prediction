import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix
import streamlit as st
import os
import warnings

warnings.filterwarnings("ignore")

# Title
st.title("🍷 Wine Quality Prediction")

# Cache the model training
@st.cache_data
def load_and_train_model():
    # Load dataset
    df = pd.read_csv("Winequality-red.csv")

    # Features and target
    X = df.drop("quality", axis=1)
    y = df["quality"]

    # Convert quality into binary classification (good vs bad wine)
    y = np.where(y >= 6, 1, 0)  # 1 = good, 0 = bad

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train logistic regression
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # Accuracy
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    return model, acc, X.columns.tolist()

# Train model
model, acc, feature_names = load_and_train_model()

st.write(f"✅ Model trained successfully with accuracy: **{acc:.2f}**")

# User input section
st.header("Enter Wine Characteristics")

user_input = []
for feature in feature_names:
    val = st.number_input(f"{feature}", value=0.0)
    user_input.append(val)

# Prediction
if st.button("Predict Wine Quality"):
    input_array = np.array(user_input).reshape(1, -1)
    prediction = model.predict(input_array)[0]

    if prediction == 1:
        st.success("🍷 This wine is predicted to be **Good Quality**!")
    else:
        st.error("⚠️ This wine is predicted to be **Bad Quality**.")
