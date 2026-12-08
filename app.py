# Streamlit ML web app: bank telemarketing prediction
# Loads a model saved with pickle (model.pkl) and predicts for one new customer.
# Deploy by uploading app.py, model.pkl and requirements.txt to GitHub,
# then creating an app on Streamlit Community Cloud.

import streamlit as st
import pandas as pd
import pickle

# --- Page setup (must be the first Streamlit command) ---
st.set_page_config(page_title="Bank Marketing ML Predictor", layout="centered")

# --- Open the file and load the model ---
file_to_load = 'model.pkl'
with open(file_to_load, 'rb') as file:
    loaded_model = pickle.load(file)

# --- Streamlit UI ---
st.title("Bank Telemarketing Prediction")

st.markdown("Enter a potential customer's details to predict their likelihood of subscribing to a term deposit.")

# User input. The ranges match the data the model was trained on.

age = st.slider("Customer age", 17, 98, 45)

previous = st.number_input("Number of previous campaign contacts", min_value=0, max_value=7, value=2, step=1)

pdays = st.number_input("Days since previous campaign contact", min_value=0, max_value=999, value=5, step=1)

euribor3m = st.number_input("Three-month Euribor rate", min_value=0.634, max_value=5.045, value=1.344, step=0.001, format="%.3f")

emp_var_rate = st.slider("Employment variation rate", -3.4, 1.4, -1.8, 0.1)

cons_conf_idx = st.slider("Consumer confidence index", -50.8, -26.9, -46.2, 0.1)

# The decision threshold turns a probability into a class.
# Lower thresholds allow more customers to be prioritized.

threshold = st.slider("Decision threshold (prioritize customers at or above this probability)", 0.05, 0.95, 0.50, 0.05)

# --- Prediction ---
if st.button("Predict Subscription"):

    # Column names and column order must match the training data
    new_customer = pd.DataFrame({
        'age': [age],
        'previous': [previous],
        'pdays': [pdays],
        'euribor3m': [euribor3m],
        'emp.var.rate': [emp_var_rate],
        'cons.conf.idx': [cons_conf_idx]
    })

    # Output 1: predicted probability of subscription (class 1 = subscribed)
    prob_subscribed = loaded_model.predict_proba(new_customer)[0, 1]

    # Output 2: predicted class, using the decision threshold
    if prob_subscribed >= threshold:
        predicted_class = "Subscribed"
    else:
        predicted_class = "Not Subscribed"

    # Display both outputs
    st.write(f"Predicted probability of subscription: **{prob_subscribed:.2%}**")

    if predicted_class == "Subscribed":
        st.success(f"Predicted class: **{predicted_class}**")
        st.write("Recommendation: Prioritize customer for a call.")
    else:
        st.warning(f"Predicted class: **{predicted_class}**")
        st.write("Recommendation: Lower call priority.")

    # Show the two probabilities as a simple bar chart
    chart_data = pd.DataFrame(
        {'Probability': [prob_subscribed, 1 - prob_subscribed]},
        index=['Subscribed', 'Not Subscribed']
    )

    st.write("Prediction breakdown:")
    st.bar_chart(chart_data)

    st.markdown("The model should be used to prioritize customers rather than automatically exclude potential subscribers.")

st.markdown("---")

st.markdown("**Developed by Katherine Vice & Sophia Bardunias | ANOP 330 Bank Telemarketing Project** | Powered by Streamlit")
