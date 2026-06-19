import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

#        LOAD MODELS

with open("best_model.pkl", "rb") as f:
    best_model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

#       STREAMLIT UI

st.set_page_config(page_title="Solar Power Prediction App", layout="wide")

st.title("Solar Power Generation Prediction")
st.write("Enter the environmental factors below to predict solar power output.")

#      USER INPUT FORM

st.sidebar.header("Input Features")

def user_input_features():
    df = pd.read_csv("solarpowergeneration.csv")
    numeric_cols = df.drop("power-generated", axis=1).columns

    inputs = {}
    for col in numeric_cols:
        min_val = float(df[col].min())
        max_val = float(df[col].max())
        default = float(df[col].median())

        inputs[col] = st.sidebar.number_input(
            f"{col}",
            min_value=min_val,
            max_value=max_val,
            value=default,
            step=0.1
        )

    return pd.DataFrame([inputs])

input_df = user_input_features()

#       SCALING INPUT

scaled_input = scaler.transform(input_df)

#        PREDICTION

prediction = best_model.predict(scaled_input)[0]

st.subheader("Predicted Solar Power Output (kW)")
st.metric(label="Predicted Power", value=f"{prediction:.2f} kW")

#     OPTIONAL: VIEW INPUTS

st.subheader("Input Provided")
st.write(input_df)

#   GRAPH: FEATURE IMPACT BAR

st.subheader("Feature Contribution (Approx)")

try:
    coef = best_model.coef_
    cols = input_df.columns

    fig, ax = plt.subplots()
    ax.bar(cols, coef)
    plt.xticks(rotation=45)
    plt.title("Model Coefficients (Feature Importance)")
    st.pyplot(fig)
except:
    st.info("Feature importance graph not available for this model.")

#   GRAPH: HISTOGRAM DISPLAY

df = pd.read_csv("solarpowergeneration.csv")

st.subheader("Data Distribution of Target (Power Generated)")

fig2, ax2 = plt.subplots()
ax2.hist(df["power-generated"], bins=20)
plt.title("Distribution of Power Generated")
st.pyplot(fig2)

#   FOOTER

st.markdown("---")
st.write("Developed with using Streamlit")
