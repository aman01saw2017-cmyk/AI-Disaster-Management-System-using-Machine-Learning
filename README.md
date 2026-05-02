<div align="center">
  <h1>🌍 AI-Powered Disaster Management System</h1>
  <h3><i>Predicting Nature. Protecting Lives. 🛡️</i></h3>
</div>

<br />

## 📌 Overview
The **AI-Powered Disaster Management System** is an intelligent web application built to predict natural disasters (Floods, Earthquakes, Cyclones, and Wildfires) and assess their potential severity. By simulating and analyzing real-time environmental sensor data, the system provides early warnings, categorizes risk levels, and offers actionable safety protocols to help mitigate damage and save lives.

## ✨ Key Features

- **📡 Real-time Sensor Simulation**: Interactive sliders allow users to adjust environmental parameters (Rainfall, Temperature, Humidity, Wind Speed, Atmospheric Pressure, and Seismic Activity) to simulate live weather and geological data.
- **🤖 Machine Learning Predictions**: Powered by **Random Forest** models (Classifier & Regressor), the app accurately predicts the specific type of disaster and calculates a Severity Score (0-10).
- **🚨 Dynamic Risk Analysis**: Automatically categorizes threats into **Low, Medium, or High Risk**. Triggers visual alerts and immediate emergency protocols during critical situations.
- **🆘 Emergency Dispatch Links**: Features one-click quick-action buttons to directly contact emergency services like Ambulances (108) and NDRF Teams during high-risk detections.
- **💬 Nanu AI Safety Assistant**: A built-in interactive chatbot ready to instantly provide emergency protocols, safety recommendations, and survival tips for various natural disasters.

## 🛠️ Technology Stack
- **Frontend & App Framework**: [Streamlit](https://streamlit.io/)
- **Machine Learning**: Scikit-Learn (Random Forest Classifier & Regressor)
- **Data Manipulation**: Pandas, NumPy
- **Model Serialization**: Joblib

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/Disaster-Management-System.git
   cd Disaster-Management-System
   ```

2. **Install the required dependencies:**
   Make sure you have Python installed, then run:
   ```bash
   pip install streamlit pandas numpy scikit-learn joblib
   ```

3. **Run the application:**
   ```bash
   streamlit run app.py
   ```
   The application will open automatically in your default web browser.

## 🧠 How the AI Works
The application uses synthetic data generation to train two models on the fly (if pre-trained models are not found):
1. **Random Forest Classifier**: Determines the *Type* of disaster (Safe, Flood, Earthquake, Cyclone, Wildfire) based on logical environmental thresholds.
2. **Random Forest Regressor**: Calculates the *Severity* of the predicted disaster on a scale of 1 to 10.
The models are then saved in the `/models` directory for faster subsequent loads.

## 🤝 Contributing
Contributions, issues, and feature requests are welcome! Feel free to check the issues page if you want to contribute.

<div align="center">
  <i>Built with ❤️ for a safer tomorrow.</i>
</div>
