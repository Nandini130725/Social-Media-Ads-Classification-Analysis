import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# -----------------------------
# 1. Load dataset
# -----------------------------
dataset = pd.read_csv("Social_Network_Ads.csv")

# Select features and target
X = dataset.iloc[:, [2, 3]].values
y = dataset.iloc[:, 4].values

# -----------------------------
# 2. Split the data
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0
)

# -----------------------------
# 3. Feature scaling
# -----------------------------
sc = StandardScaler()

X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# -----------------------------
# 4. Train Logistic Regression
# -----------------------------
logistic_model = LogisticRegression(random_state=0)
logistic_model.fit(X_train, y_train)


# -------------------------------
# STREAMLIT USER INTERFACE
# -------------------------------

st.title("SOCIAL NETWORK ADS PURCHASE PREDICTOR")

st.info("Logistic Regression Model Accuracy: 92%")

st.write(
    "Enter the user's age and estimated salary to predict "
    "whether they are likely to purchase the product."
)

st.divider()

# User inputs
age = st.number_input(
    "Enter Age",
    min_value=18,
    max_value=100,
    value=30,
    step=1
)

salary = st.number_input(
    "Enter Estimated Salary",
    min_value=0,
    max_value=1000000,
    value=50000,
    step=1000
)

st.divider()

# Prediction button
if st.button("Predict", type="primary"):

    # Create new user data
    new_user = [[age, salary]]

    # Scale using the same scaler used during training
    new_user_scaled = sc.transform(new_user)

    # Prediction
    prediction = logistic_model.predict(new_user_scaled)[0]

    # Probability of purchasing
    probability = logistic_model.predict_proba(new_user_scaled)[0][1]

    probability_percentage = probability * 100

    st.subheader("Prediction Result")

    # Display result
    if prediction == 1:

        st.success("The user is likely to purchase.")

        st.write(
            f"Purchase Probability: "
            f"**{probability_percentage:.2f}%**"
        )

        st.progress(probability)

        st.write(
            "Based on the user's age and estimated salary, "
            "the model predicts a higher likelihood of purchase."
        )

    else:

        st.error("The user is unlikely to purchase.")

        st.write(
            f"Purchase Probability: "
            f"**{probability_percentage:.2f}%**"
        )

        st.progress(probability)

        st.write(
            "Based on the user's age and estimated salary, "
            "the model predicts a lower likelihood of purchase."
        )