import streamlit as st
import pandas as pd
import numpy as np
import pickle
from imblearn.pipeline import Pipeline as ImbPipeline

st.set_page_config(
    page_title="Subscription Churn Predictor",
    page_icon="🔮",
    layout="centered"
)

# Model
@st.cache_resource
def load_model():
    try:
        with open('logistic_regression_model.pkl', 'rb') as file:
            model = pickle.load(file)
        return model
    except FileNotFoundError:
        st.error("⚠️ Error: 'logistic_regression_model.pkl' not found. Please make sure it is in the same directory as this script.")
        return None

pipeline = load_model()

# Layout
st.title("🔮 Subscription Churn Prediction App")
st.markdown("""
This application uses a **Logistic Regression Model** trained on the top 7 most critical customer behavioral features to predict whether a subscriber will stay or churn.
""")
st.write("---")

if pipeline is not None:
    # Extract feature names from the saved model pipeline
    features = pipeline.feature_names_in_

    st.subheader("📋 Enter Customer Metrics")
    
    # Store user entered values
    input_data = {}
    
    # Standard fallback defaults & bounds depending on the feature name detected
    for col in features:
        # Rename displayed column names (e.g., account_age_months -> Account Age Months)
        display_label = col.replace('_', ' ').title()
        
        # Default values
        if 'account_age' in col:
            def_val = 90
        elif 'average_viewing_duration' in col:
            def_val = 135.0
        elif 'content_downloads_per_month' in col:
            def_val = 12
        elif 'viewing_hours_per_week' in col:
            def_val = 12.0
        elif 'monthly_charges' in col:
            def_val = 12.0
        else:
            def_val = 0 

        # Widgets 
        if 'premium' in col or col == 'subscription_type_premium':
            # Binary flag
            input_data[col] = st.selectbox(
                label=f"{display_label}",
                options=[0, 1],
                index=1 if def_val == 1 else 0,
                format_func=lambda x: "Yes" if x == 1 else "No"
            )
        elif 'charges' in col or 'hours' in col or 'duration' in col:
            # Float inputs 
            input_data[col] = st.number_input(
                label=f"{display_label}",
                min_value=0.0,
                value=float(def_val),
                step=0.5
            )
        else:
            # Integer inputs
            input_data[col] = st.number_input(
                label=f"{display_label}",
                min_value=0,
                value=int(def_val),
                step=1
            )

    st.write("---")
    
    # Prediction button and results display
    if st.button("🔮 Predict Churn Status", type="primary"):
        # Convert user input dictionary to a single-row DataFrame
        input_df = pd.DataFrame([input_data], columns=features)
        
        # Get class prediction (0 or 1) and probabilities
        prediction = pipeline.predict(input_df)[0]
        prediction_proba = pipeline.predict_proba(input_df)[0]
        
        churn_probability = prediction_proba[1]
        retention_probability = prediction_proba[0]

        st.subheader("📊 Prediction Results")
        
        # Display clean metrics cards
        col1, col2 = st.columns(2)
        col1.metric("Churn Probability", f"{churn_probability * 100:.1f}%")
        col2.metric("Retention Confidence", f"{retention_probability * 100:.1f}%")

        # Display alert box depending on outcome
        if prediction == 1:
            st.error(f"🚨 **High Risk Warning:** This customer is predicted to **CHURN**.")
            st.markdown("💡 *Recommendation: Trigger proactive retention offers, discount popups, or direct support outreach immediately.*")
        else:
            st.success(f"✅ **Safe Status:** This customer is predicted to **NOT CHURN**.")
            st.markdown("💡 *Recommendation: Maintain standard engagement strategies; subscriber patterns look stable.*")