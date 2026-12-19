

# Customer Churn Prediction System

import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# Load trained model
MODEL_PATH = "random_forest_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# UI Styling
st.markdown("""
<style>
.stApp {
    background-color: #F5F8FC;
}
h1 {
    color: #193B65;
}
h2, h3 {
    color: #24476B;
}
div.stButton > button {
    background-color: #2864B4;
    color: white;
    border-radius: 8px;
    height: 48px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

# Main heading
st.title("Customer Churn Prediction System")
st.write("Predict customer churn using Machine Learning.")
st.divider()

# Customer Information
st.header("Customer Information")

col1, col2, col3 = st.columns(3)

with col1:
    tenure = st.number_input("Tenure (Months)", 0, 72, 12)
    monthly_charges = st.number_input(
        "Monthly Charges", min_value=0.0, value=50.0
    )
    total_charges = st.number_input(
        "Total Charges", min_value=0.0, value=600.0
    )

with col2:
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior = st.selectbox("Senior Citizen", ["Yes", "No"])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])

with col3:
    phone = st.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.selectbox(
        "Multiple Lines", ["Yes", "No phone service", "No"]
    )
    internet = st.selectbox(
        "Internet Service", ["DSL", "Fiber optic", "No"]
    )

# Additional Services
st.header("Additional Services")

col1, col2 = st.columns(2)

with col1:
    security = st.selectbox("Online Security", ["Yes", "No"])
    backup = st.selectbox("Online Backup", ["Yes", "No"])
    protection = st.selectbox("Device Protection", ["Yes", "No"])
    support = st.selectbox("Tech Support", ["Yes", "No"])

with col2:
    tv = st.selectbox("Streaming TV", ["Yes", "No"])
    movies = st.selectbox("Streaming Movies", ["Yes", "No"])
    contract = st.selectbox(
        "Contract", ["Month-to-month", "One year", "Two year"]
    )
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment = st.selectbox(
        "Payment Method",
        [
            "Credit card (automatic)",
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)"
        ]
    )

st.divider()

# Automatic Tenure Category
if tenure <= 12:
    tenure_category = "New Customer"
elif tenure <= 24:
    tenure_category = "Regular Customer"
elif tenure <= 48:
    tenure_category = "Loyal Customer"
else:
    tenure_category = "Long-Term Customer"

st.info(f"Customer Tenure Category: {tenure_category}")

# Prediction Button
if st.button(
    "Predict Customer Churn",
    type="primary",
    use_container_width=True
):

    # Create input data with 28 model features
    input_data = pd.DataFrame([{
        'Tenure_Months': tenure,
        'Monthly_Charges': monthly_charges,
        'Total_Charges': total_charges,

        'Total_Subscribed_Services': sum([
            internet != "No",
            phone == "Yes",
            multiple_lines == "Yes",
            security == "Yes",
            backup == "Yes",
            protection == "Yes",
            support == "Yes",
            tv == "Yes",
            movies == "Yes"
        ]),

        'Gender_Male': 1 if gender == "Male" else 0,
        'Senior_Citizen_Yes': 1 if senior == "Yes" else 0,
        'Partner_Yes': 1 if partner == "Yes" else 0,
        'Dependents_Yes': 1 if dependents == "Yes" else 0,
        'Phone_Service_Yes': 1 if phone == "Yes" else 0,

        'Multiple_Lines_No phone service':
            1 if multiple_lines == "No phone service" else 0,

        'Multiple_Lines_Yes':
            1 if multiple_lines == "Yes" else 0,

        'Internet_Service_Fiber optic':
            1 if internet == "Fiber optic" else 0,

        'Internet_Service_No':
            1 if internet == "No" else 0,

        'Online_Security_Yes': 1 if security == "Yes" else 0,
        'Online_Backup_Yes': 1 if backup == "Yes" else 0,
        'Device_Protection_Yes': 1 if protection == "Yes" else 0,
        'Tech_Support_Yes': 1 if support == "Yes" else 0,
        'Streaming_TV_Yes': 1 if tv == "Yes" else 0,
        'Streaming_Movies_Yes': 1 if movies == "Yes" else 0,

        'Contract_One year':
            1 if contract == "One year" else 0,

        'Contract_Two year':
            1 if contract == "Two year" else 0,

        'Paperless_Billing_Yes':
            1 if paperless == "Yes" else 0,

        'Payment_Method_Credit card (automatic)':
            1 if payment == "Credit card (automatic)" else 0,

        'Payment_Method_Electronic check':
            1 if payment == "Electronic check" else 0,

        'Payment_Method_Mailed check':
            1 if payment == "Mailed check" else 0,

        'Customer_Tenure_Category_ Loyal Customer':
            1 if tenure_category == "Loyal Customer" else 0,

        'Customer_Tenure_Category_ New Customer':
            1 if tenure_category == "New Customer" else 0,

        'Customer_Tenure_Category_ Regular Customer':
            1 if tenure_category == "Regular Customer" else 0
    }])

    # Arrange features in exact training order
    input_data = input_data.reindex(
        columns=model.feature_names_in_,
        fill_value=0
    )

    # Make prediction
    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0]

    churn_probability = (
        probability[list(model.classes_).index("Yes")] * 100
    )

    # Display results
    st.divider()
    st.header("Prediction Result")

    if prediction == "Yes":
        st.error("⚠️ This customer is likely to churn.")
    else:
        st.success("✅ This customer is unlikely to churn.")

    st.subheader("Churn Probability")

    st.progress(int(churn_probability))

    st.write(
        f"Estimated Churn Probability: {churn_probability:.2f}%"
    )
