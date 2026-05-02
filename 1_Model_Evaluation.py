import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, r2_score
import joblib
import os

st.set_page_config(page_title="Model Evaluation", page_icon="📊", layout="wide")

st.markdown('<p style="font-size: 3rem; font-weight: 700; color: #1E3A8A; text-align: center; margin-bottom: 0px;">📊 AI Model Performance Dashboard</p>', unsafe_allow_html=True)
st.markdown('<p style="font-size: 1.2rem; color: #4B5563; text-align: center; margin-bottom: 30px;">Live Evaluation Metrics for the Disaster Manager AI</p>', unsafe_allow_html=True)
st.divider()

col1, col2 = st.columns([2, 1])

with col1:
    st.info("ℹ️ **What is this?**\n\nThis dashboard dynamically generates **500 unseen test samples** and passes them to our pre-trained AI models. It then calculates real-time accuracy, precision, and error metrics. Perfect for vividly proving model reliability during presentations.")

if st.button("🚀 Run Live Model Evaluation", type="primary", use_container_width=True):
    with st.spinner("Generating 500 synthetic test cases and running predictions..."):
        try:
            scaler = joblib.load("models/scaler.joblib")
            clf = joblib.load("models/classifier.joblib")
            reg = joblib.load("models/regressor.joblib")
            
            # Generate test data
            np.random.seed(99) 
            n_samples = 500
            
            rainfall = np.random.uniform(0, 500, n_samples)
            temp = np.random.uniform(-10, 50, n_samples)
            humidity = np.random.uniform(10, 100, n_samples)
            wind_speed = np.random.uniform(0, 250, n_samples)
            pressure = np.random.uniform(900, 1050, n_samples)
            seismic = np.random.uniform(0, 9.0, n_samples)
            
            X_test = pd.DataFrame({
                'Rainfall': rainfall,
                'Temperature': temp,
                'Humidity': humidity,
                'WindSpeed': wind_speed,
                'Pressure': pressure,
                'Seismic': seismic
            })
            
            y_type_test = np.zeros(n_samples)
            y_severity_test = np.zeros(n_samples)
            
            for i in range(n_samples):
                r, t, h, w, p, s = X_test.iloc[i]
                if s > 5.5:
                    y_type_test[i] = 2
                    y_severity_test[i] = min(10, (s - 5) * 2 + np.random.uniform(0, 2))
                elif r > 200 and h > 80:
                    y_type_test[i] = 1
                    y_severity_test[i] = min(10, (r - 200) / 30 + np.random.uniform(0, 2))
                elif w > 100 and p < 980:
                    y_type_test[i] = 3
                    y_severity_test[i] = min(10, (w - 100) / 15 + np.random.uniform(0, 2))
                elif t > 40 and h < 30:
                    y_type_test[i] = 4
                    y_severity_test[i] = min(10, (t - 40) + np.random.uniform(0, 2))
                else:
                    y_type_test[i] = 0
                    y_severity_test[i] = np.random.uniform(0, 2)
            
            X_test_scaled = scaler.transform(X_test)
            
            # Predictions
            y_type_pred = clf.predict(X_test_scaled)
            y_severity_pred = reg.predict(X_test_scaled)
            
            acc = accuracy_score(y_type_test, y_type_pred)
            mse = mean_squared_error(y_severity_test, y_severity_pred)
            r2 = r2_score(y_severity_test, y_severity_pred)
            
            st.success("✅ **Testing Complete! Results successfully calculated.**")
            st.markdown("---")
            
            res_col1, res_col2 = st.columns(2)
            
            with res_col1:
                st.markdown("### 🏆 Classification Metrics")
                st.markdown("**(Disaster Type Prediction)**")
                st.metric("Overall Model Accuracy", f"{acc * 100:.2f}%")
                
                target_names = ["Safe", "Flood", "Earthquake", "Cyclone", "Wildfire"]
                report_dict = classification_report(y_type_test, y_type_pred, target_names=target_names, output_dict=True)
                report_df = pd.DataFrame(report_dict).transpose()
                
                st.markdown("#### Detailed Classification Report")
                st.dataframe(report_df.style.format("{:.2f}").background_gradient(cmap='Blues'), use_container_width=True)
                
            with res_col2:
                st.markdown("### 📈 Regression Metrics")
                st.markdown("**(Severity Prediction out of 10)**")
                st.metric("R-Squared Score (Explained Variance)", f"{r2 * 100:.2f}%")
                st.metric("Mean Squared Error (MSE)", f"{mse:.4f}")
                
                st.markdown("<br>", unsafe_allow_html=True)
                st.info("💡 **What do these mean?**\n- **R-Squared:** Shows how well the model predicts severity variations (**85% is excellent** for environmental data).\n- **MSE:** Represents the strict error margin, closer to 0 is better.")
                
        except Exception as e:
            st.error(f"Failed to load the model. Please run the Main application first to generate the models. Error: {e}")
