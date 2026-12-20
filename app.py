
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Used Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)

st.title("Used-Car Selling Price Prediction")

st.write(
    "Group 2 Machine Learning Project "
    "- Multiple Linear Regression"
)

package = joblib.load(
    "multiple_linear_regression_Group2.joblib"
)

model = package["model"]
scaler = package["scaler"]
features = package["features"]

st.success("Group 2 model loaded successfully!")

st.subheader("Enter Car Information")

year = st.number_input(
    "Manufacturing Year", 1983, 2026, 2018
)

km_driven = st.number_input(
    "Kilometres Driven", 0, 3000000, 30000
)

mileage = st.number_input(
    "Mileage (km/ltr/kg)", 0.0, 100.0, 20.0
)

engine = st.number_input(
    "Engine Capacity (CC)", 100, 10000, 1197
)

max_power = st.number_input(
    "Maximum Power (bhp)", 1.0, 2000.0, 82.0
)

seats = st.number_input(
    "Number of Seats", 2, 20, 5
)

fuel = st.selectbox(
    "Fuel", ["CNG", "Diesel", "LPG", "Petrol"]
)

seller_type = st.selectbox(
    "Seller Type",
    ["Dealer", "Individual", "Trustmark Dealer"]
)

transmission = st.selectbox(
    "Transmission", ["Automatic", "Manual"]
)

owner = st.selectbox(
    "Owner",
    [
        "First Owner",
        "Fourth & Above Owner",
        "Second Owner",
        "Test Drive Car",
        "Third Owner"
    ]
)

if st.button("Predict Selling Price"):

    row = {feature: 0 for feature in features}

    values = {
        "year": year,
        "km_driven": km_driven,
        "mileage(km/ltr/kg)": mileage,
        "engine": engine,
        "max_power": max_power,
        "seats": seats
    }

    for column, value in values.items():
        if column in row:
            row[column] = value

    categories = {
        "fuel": fuel,
        "seller_type": seller_type,
        "transmission": transmission,
        "owner": owner
    }

    for column, value in categories.items():
        dummy = f"{column}_{value}"
        if dummy in row:
            row[dummy] = 1

    input_data = pd.DataFrame(
        [row], columns=features
    )

    scaled_data = scaler.transform(input_data)

    prediction = model.predict(scaled_data)[0]

    st.subheader("Prediction Result")

    st.metric(
        "Estimated Selling Price",
        f"{prediction:,.2f}"
    )

    st.info(
        "This is an estimated price, not a guaranteed market price."
    )

st.caption(
    "Student: Mbabazi Archange | Registration: 26RP00618"
)
