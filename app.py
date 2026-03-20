import streamlit as st
import pandas as pd
import joblib

# --- 1. Load the Model and Features ---
@st.cache_resource
def load_model():
    model = joblib.load('zimbabwe_credit_rf_model.pkl')
    features = joblib.load('model_features.pkl')
    return model, features

model, expected_features = load_model()

# --- 2. App Header ---
# --- 2. App Header ---
st.set_page_config(page_title="Credit Risk Classification by varanda", layout="centered")
st.title("🏦 Zimbabwe Credit Risk Classification by varanda")
st.markdown("Enter the applicant's macroeconomic and demographic details to predict default risk.")
st.divider()

# --- 3. User Input Form ---
# We use columns to make the UI look professional
col1, col2 = st.columns(2)

with col1:
    st.subheader("Financial Details")
    credit_amount = st.number_input("Loan Amount Requested", min_value=100, max_value=50000, value=2500, step=100)
    duration = st.slider("Loan Duration (Months)", min_value=6, max_value=72, value=24)
    fcb_score = st.slider("FCB Credit Score", min_value=0, max_value=1000, value=650)
    
    # Currency matching logic
    loan_currency = st.selectbox("Loan Currency", ["USD", "ZiG"])
    income_currency = st.selectbox("Applicant's Income Currency", ["USD", "ZiG"])
    
with col2:
    st.subheader("Demographics & Account")
    age = st.number_input("Applicant Age", min_value=18, max_value=100, value=35)
    sex = st.selectbox("Gender", ["male", "female"])
    housing = st.selectbox("Housing Status", ["own", "rent", "free"])
    checking_account = st.selectbox("Checking Account Balance", ["little", "moderate", "rich", "quite rich"])
    saving_account = st.selectbox("Savings Account Balance", ["little", "moderate", "rich", "quite rich"])
    purpose = st.selectbox("Loan Purpose", ["business", "car", "education", "furniture/equipment", "radio/TV", "repairs", "vacation/others"])

# --- 4. Prediction Engine ---
st.divider()

if st.button("🔮 Analyze Credit Risk", type="primary", use_container_width=True):
    
    # Calculate the currency mismatch behind the scenes
    currency_mismatch = 0 if loan_currency == income_currency else 1

    # Create a dataframe with the user's raw input
    input_dict = {
        'Credit amount': credit_amount,
        'Duration': duration,
        'Age': age,
        'fcb_score': fcb_score,
        'currency_mismatch': currency_mismatch,
        'loan_currency': loan_currency,
        'income_currency': income_currency,
        'Sex': sex,
        'Housing': housing,
        'Checking account': checking_account,
        'Saving accounts': saving_account,
        'Purpose': purpose
    }
    
    raw_df = pd.DataFrame([input_dict])
    
    # One-Hot Encode the user's input
    encoded_df = pd.get_dummies(raw_df)
    
    # The crucial step: Align the web app's columns with the exact columns the AI expects
    # Missing columns get filled with 0
    final_input = encoded_df.reindex(columns=expected_features, fill_value=0)
    
    # Make the prediction
    prediction = model.predict(final_input)[0]
    probabilities = model.predict_proba(final_input)[0]
    
    # --- 5. Display Results ---
    st.subheader("Decision Output")
    
    if prediction == 1:
        st.error(f"🚨 **HIGH RISK**: Application Rejected")
        st.write(f"The model predicts a **{probabilities[1] * 100:.1f}%** probability of default.")
        st.write("Reasoning: Applicant profile aligns with historical minority-class defaults.")
    else:
        st.success(f"✅ **LOW RISK**: Application Approved")
        st.write(f"The model predicts a **{probabilities[0] * 100:.1f}%** probability of successful repayment.")