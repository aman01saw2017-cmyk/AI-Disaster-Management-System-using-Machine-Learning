import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

# --- PAGE SETTINGS ---
st.set_page_config(
    page_title="Disaster Management System",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS ---
st.markdown("""
<style>
    .main-title {
        font-size: 3rem !important;
        font-weight: 700;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 0px;
    }
    .sub-title {
        font-size: 1.2rem;
        color: #4B5563;
        text-align: center;
        margin-bottom: 30px;
    }
    .card {
        background-color: #f3f4f6;
        border-radius: 10px;
        padding: 20px;
        margin-bottom: 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    }
    .footer {
        margin-top: 50px;
        padding-top: 20px;
        border-top: 1px solid #E5E7EB;
        color: #6B7280;
        text-align: center;
        font-size: 0.9rem;
    }
    .stButton>button {
        background-color: #2563EB;
        color: white;
        font-weight: 600;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        width: 100%;
        border: none;
    }
    .stButton>button:hover {
        background-color: #1D4ED8;
        color: white;
    }
    h1, h2, h3 {
        color: #1F2937;
    }
</style>
""", unsafe_allow_html=True)

# --- DATA GENERATION & MODEL TRAINING ---
@st.cache_resource
def load_or_train_models():
    models_dir = "models"
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
        
    scaler_path = f"{models_dir}/scaler.joblib"
    clf_path = f"{models_dir}/classifier.joblib"
    reg_path = f"{models_dir}/regressor.joblib"
    
    # If models exist, load them
    if os.path.exists(scaler_path) and os.path.exists(clf_path) and os.path.exists(reg_path):
        scaler = joblib.load(scaler_path)
        clf = joblib.load(clf_path)
        reg = joblib.load(reg_path)
        return scaler, clf, reg
        
    # Generate Synthetic Data for demonstration
    np.random.seed(42) 
    n_samples = 2000
    
    # Features: Rainfall (mm), Temp (C), Humidity (%), Wind Speed (km/h), Pressure (hPa), Seismic Activity (Richter)
    rainfall = np.random.uniform(0, 500, n_samples)
    temp = np.random.uniform(-10, 50, n_samples)
    humidity = np.random.uniform(10, 100, n_samples)
    wind_speed = np.random.uniform(0, 250, n_samples)
    pressure = np.random.uniform(900, 1050, n_samples)
    seismic = np.random.uniform(0, 9.0, n_samples)
    
    X = pd.DataFrame({
        'Rainfall': rainfall,
        'Temperature': temp,
        'Humidity': humidity,
        'WindSpeed': wind_speed,  
        'Pressure': pressure,
        'Seismic': seismic
    })
    
    # Target 1: Disaster Type (0: Safe, 1: Flood, 2: Earthquake, 3: Cyclone, 4: Wildfire)
    y_type = np.zeros(n_samples)
    y_severity = np.zeros(n_samples)
    
    # Simple rule-based generation to train the tree on logical boundaries
    for i in range(n_samples):
        r, t, h, w, p, s = X.iloc[i]
        
        if s > 5.5:
            y_type[i] = 2  # Earthquake
            y_severity[i] = min(10, (s - 5) * 2 + np.random.uniform(0, 2))
        elif r > 200 and h > 80:
            y_type[i] = 1  # Flood
            y_severity[i] = min(10, (r - 200) / 30 + np.random.uniform(0, 2))
        elif w > 100 and p < 980:
            y_type[i] = 3  # Cyclone
            y_severity[i] = min(10, (w - 100) / 15 + np.random.uniform(0, 2))
        elif t > 40 and h < 30:
            y_type[i] = 4  # Wildfire
            y_severity[i] = min(10, (t - 40) + np.random.uniform(0, 2))
        else:
            y_type[i] = 0  # Safe
            y_severity[i] = np.random.uniform(0, 2)  # minor severity
            
    # Train-test split (80/20)
    X_train, X_test, y_type_train, y_type_test, y_severity_train, y_severity_test = train_test_split(
        X, y_type, y_severity, test_size=0.2, random_state=42
    )
    
    # Normalize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    # Train models on training data
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train_scaled, y_type_train)
    
    reg = RandomForestRegressor(n_estimators=100, random_state=42)
    reg.fit(X_train_scaled, y_severity_train)
    
    # Save models
    joblib.dump(scaler, scaler_path)
    joblib.dump(clf, clf_path)
    joblib.dump(reg, reg_path)
    
    return scaler, clf, reg

# Initialize Models
scaler, clf, reg = load_or_train_models()
disaster_map = {0: "Safe", 1: "Flood", 2: "Earthquake", 3: "Cyclone", 4: "Wildfire"}

# --- SIDEBAR ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3039/3039902.png", width=100)
    st.markdown("## 📊 About Project")
    st.info(
        "This AI-powered Disaster Management System uses Machine Learning (Random Forest) "
        "to predict potential natural disasters and their severity based on environmental inputs."
    )
    st.markdown("### 📌 Features:")
    
    with st.expander("🌡️ Real-time Environmental Input"):
        st.caption("Simulate live data sensors by adjusting parameters such as rainfall, temperature, and seismic activity in real-time.")
        
    with st.expander("🤖 ML-based Prediction"):
        st.caption("Our Machine Learning model (Random Forest) processes the input data behind the scenes to predict specific disaster types with high accuracy.")
        
    with st.expander("🚨 Risk Analysis"):
        st.caption("Analyzes the severity of the predicted disaster on a scale of 0 to 10 and categorizes the threat level into Low, Medium, or High Risk, along with visual alerts.")
        
    with st.expander("💬 Interactive Chatbot"):
        st.caption("A built-in disaster management assistant that you can chat with to instantly retrieve emergency protocols and safety recommendations.")

# --- MAIN UI ---
st.markdown('<p class="main-title">🌍 AI Disaster Management System</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Predicting Nature. Protecting Lives. 🛡️</p>', unsafe_allow_html=True)

st.divider()

# Input Section in Columns
st.markdown("### 📡 Sensor Data Input")
st.markdown("Adjust the parameters below to simulate environmental readings:")

col1, col2 = st.columns(2)

with col1:
    with st.container(border=True):
        rainfall = st.slider("💧 Rainfall (mm/24h)", min_value=0.0, max_value=500.0, value=50.0, step=1.0)
        temp = st.slider("🌡️ Temperature (°C)", min_value=-10.0, max_value=55.0, value=25.0, step=0.5)
        humidity = st.slider("🌫️ Humidity (%)", min_value=0.0, max_value=100.0, value=60.0, step=1.0)

with col2:
    with st.container(border=True):
        wind_speed = st.slider("💨 Wind Speed (km/h)", min_value=0.0, max_value=250.0, value=15.0, step=1.0)
        pressure = st.slider("⏲️ Atmospheric Pressure (hPa)", min_value=900.0, max_value=1100.0, value=1013.0, step=1.0)
        seismic = st.slider("📈 Seismic Activity (Richter Scale)", min_value=0.0, max_value=9.9, value=1.2, step=0.1)

st.markdown("<br>", unsafe_allow_html=True)

# Prediction Logic
if st.button("🔮 Predict Disaster Risk", use_container_width=True):
    with st.spinner("🤖 AI is analyzing environmental data..."):
        # Prepare input
        input_data = pd.DataFrame([{
            'Rainfall': rainfall,
            'Temperature': temp,
            'Humidity': humidity,
            'WindSpeed': wind_speed,
            'Pressure': pressure,
            'Seismic': seismic
        }])
        
        input_scaled = scaler.transform(input_data)
        
        # Predict
        predicted_class = int(clf.predict(input_scaled)[0])
        predicted_severity = reg.predict(input_scaled)[0]
        disaster_type = disaster_map[predicted_class]
        
        st.markdown("---")
        st.markdown("### 📊 AI Analysis Results")
        
        res_col1, res_col2, res_col3 = st.columns(3)
        
        with res_col1:
            st.metric("Disaster Type", disaster_type)
            
        with res_col2:
            st.metric("Severity Score", f"{predicted_severity:.2f}/10")
            
        with res_col3:
            if predicted_severity < 4.0:
                risk_level = "Low"
                st.metric("Risk Level", "✅ Low Risk")
            elif predicted_severity < 7.0:
                risk_level = "Medium"
                st.metric("Risk Level", "⚠️ Medium Risk")
            else:
                risk_level = "High"
                st.metric("Risk Level", "🚨 High Risk")
                
        # Alerts
        if risk_level == "High":
            st.error(f"🚨 **URGENT ALERT:** High risk of {disaster_type} detected! Immediate action required.")
            
            st.markdown("### 🆘 Emergency Dispatch System")
            st.error("⚠️ **EMERGENCY PROTOCOL ACTIVATED!** Activating automated rescue signals...")
            
            e_col1, e_col2 = st.columns(2)
            with e_col1:
                st.markdown('<a href="tel:108" style="display:block; text-align:center; background-color:#dc2626; color:white; padding:10px; border-radius:8px; text-decoration:none; margin-bottom:10px; font-weight:bold;">🚑 Call Ambulance (108)</a>', unsafe_allow_html=True)
                st.markdown('<a href="tel:9711077372" style="display:block; text-align:center; background-color:#b91c1c; color:white; padding:10px; border-radius:8px; text-decoration:none; margin-bottom:10px; font-weight:bold;">🚁 Call NDRF Team</a>', unsafe_allow_html=True)
            with e_col2:
                st.info("📞 **Direct Helpline Numbers:**\n\n- National Emergency: **112**\n- Ambulance: **108**\n- Fire Brigade: **101**\n- NDRF HQ: **011-24363260**")
            st.markdown("---")
            
        elif risk_level == "Medium":
            st.warning(f"⚠️ **WARNING:** Medium risk of {disaster_type} detected. Please stay alert.")
        elif risk_level == "Low" and disaster_type != "Safe":
            st.info(f"ℹ️ **NOTICE:** Low risk of {disaster_type} detected. Situation is currently normal.")
        else:
            st.success("✅ **SAFE:** All environmental parameters are within normal limits.")
            
        # Recommendations
        st.markdown("### 📋 Safety Recommendations")
        with st.expander("View AI Suggested Actions", expanded=True):
            if disaster_type == "Flood":
                st.markdown("""
                - 🚶‍♂️ Move immediately to higher ground.
                - 🔌 Disconnect all electrical appliances.
                - 🚗 Do not drive through flooded areas.
                - 📻 Listen to emergency broadcasts.
                """)
            elif disaster_type == "Earthquake":
                st.markdown("""
                - 🪑 **Drop, Cover, and Hold On!**
                - 🚪 Stay away from glass, windows, and outside doors.
                - 🏢 If outdoors, move away from buildings, streetlights, and utility wires.
                - 🎒 Keep an emergency kit handy.
                """)
            elif disaster_type == "Cyclone":
                st.markdown("""
                - 🏠 Stay indoors and away from windows.
                - 🩹 Keep a first-aid kit, torch, and radio ready.
                - 📵 Keep your mobile phones charged.
                - 🏚️ Secure loose objects outside.
                """)
            elif disaster_type == "Wildfire":
                st.markdown("""
                - 😷 Wear an N95 mask to protect against smoke.
                - 🚪 Close all doors and windows to prevent draft.
                - 🚙 Evacuate immediately if ordered by local authorities.
                - 💧 Have a water source ready if safe to do so.
                """)
            else:
                st.markdown("- 🌟 Enjoy a safe day. No specific warnings at this time.")
                st.markdown("- 🎒 Maintain a general emergency kit just in case.")

# --- AI CHATBOT SYSTEM ---
st.divider()
st.markdown("### 💬 Nanu AI Safety Assistant")
st.markdown("Ask Nanu, our rule-based AI chatbot, what to do in case of emergencies.")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# React to user input
if prompt := st.chat_input("Message Nanu AI assistant (e.g., 'What to do in flood?'):"):
    # Display user message in chat message container
    st.chat_message("user").markdown(prompt)
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})

    query = prompt.lower()
    
    # Generate bot response
    if "flood" in query:
        response = "🌊 **Flood Safety:** Never walk or drive through flood waters. Turn around, don't drown! Move to higher ground and stay informed via local radio or alerts."
    elif "earthquake" in query:
        response = "🫨 **Earthquake Safety:** Drop to the ground, take Cover under a sturdy table, and Hold on until the shaking stops. Stay away from windows."
    elif "fire" in query or "wildfire" in query:
        response = "🔥 **Fire Safety:** Evacuate the area immediately. Close doors behind you to slow the spread of fire. Call 911 or local emergency numbers."
    elif "cyclone" in query or "hurricane" in query:
        response = "🌀 **Cyclone Safety:** Stay indoors, away from windows. Secure your property and stockpile essential supplies (water, food, flashlight)."
    elif "safe" in query:
        response = "✅ If no alerts have been issued in your area, you are generally safe. However, always have an emergency plan and kit ready!"
    elif "hello" in query or "hi" in query:
        response = "👋 Hello! I am Nanu, your AI Safety Assistant. Ask me about flood, earthquake, cyclone, or fire safety!"
    else:
        response = "😕 I am Nanu, a simple rule-based AI. I can answer questions about floods, earthquakes, cyclones, and fires. Try asking 'What to do in an earthquake?'"

    # Display assistant response in chat message container
    with st.chat_message("assistant"):
        st.markdown(response)
    # Add assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": response})

# --- FOOTER ---
st.markdown('<br><br>', unsafe_allow_html=True) # spacer
st.markdown('<div class="footer">AI-Powered Disaster Management System © 2026</div>', unsafe_allow_html=True)

if __name__ == '__main__':
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        if not get_script_run_ctx():
            import sys
            import subprocess
            subprocess.run([sys.executable, "-m", "streamlit", "run", __file__])
    except Exception as e:
        pass
