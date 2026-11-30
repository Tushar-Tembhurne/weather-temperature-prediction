import streamlit as st
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# ---------------------------------------------------------
# Page Configuration & Professional Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="Temperature Prediction Dashboard",
    page_icon="🌤️",
    layout="wide"
)

st.markdown("""
    <style>
    /* Soft professional light blue-grey background */
    .stApp {
        background-color: #eef2f7;
        color: #1f2937;
    }
    
    /* Force button text to be white and bold */
    div.stButton > button {
        color: #ffffff !important;
        background-color: #dc2626 !important;
        border: none !important;
        font-weight: 600 !important;
        padding: 10px 24px !important;
        border-radius: 8px !important;
    }

    /* Make input labels clearly visible and bold */
    .stNumberInput label, .stSelectbox label {
        color: #111827 !important;
        font-weight: 600 !important;
        font-size: 14px !important;
    }

    /* Clean white cards */
    .card {
        background-color: #ffffff;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #d1d5db;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        text-align: center;
        color: #1f2937;
        margin-bottom: 10px;
    }
    .metric-title {
        color: #4b5563;
        font-size: 14px;
        font-weight: 600;
    }
    .metric-value {
        color: #111827;
        font-size: 20px;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------

# Load Saved Model and Scaler
# ---------------------------------------------------------
@st.cache_resource
def load_assets():
    with open('xgb_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler

try:
    model, scaler = load_assets()
except FileNotFoundError:
    st.error("Error: 'xgb_model.pkl' or 'scaler.pkl' not found in directory.")
    st.stop()

# Helper function for dynamic weather icons
def get_weather_icon(temp):
    if temp > 25.0:
        return "☀️", "Hot / Clear"
    elif 15.0 <= temp <= 25.0:
        return "⛅", "Moderate / Mild"
    else:
        return "❄️", "Cold / Foggy"

# ---------------------------------------------------------
# Main Dashboard Layout
# ---------------------------------------------------------
st.title("🌡️Temperature Prediction Dashboard")

col_left, col_right = st.columns([1, 2.2], gap="large")

with col_left:
    st.subheader("⚙️ Input Parameters")
    
    with st.form("weather_input_form"):
        humidity_input = st.number_input("Humidity (%)", min_value=1.0, max_value=100.0, value=70.0, step=0.1)
        wind_speed = st.number_input("Wind Speed (km/h)", min_value=1.0, max_value=100.0, value=11.0, step=0.5)
        visibility = st.number_input("Visibility (km)", min_value=0.0, max_value=50.0, value=4.00, step=0.01)
        pressure = st.number_input("Pressure (millibars / hPa)", min_value=900.0, max_value=1100.0, value=1010.00, step=0.1)
        month = st.selectbox("Month", options=list(range(1, 13)), index=9, format_func=lambda x: pd.to_datetime(f"2024-{x:02d}-01").strftime('%B'))
        
        predict_btn = st.form_submit_button("🚀 Generate Tomorrow & Day after Tomorrow Forecast", use_container_width=True)

# Convert humidity back to fractional form if needed
humidity = humidity_input / 100.0 if humidity_input > 1.0 else humidity_input

# ---------------------------------------------------------
# Smart Auto-Inference Logic in the Background
# ---------------------------------------------------------
if humidity_input > 85.0:
    summary_enc = 3  # Overcast / Foggy
elif humidity_input >= 60.0:
    summary_enc = 1  # Partly Cloudy
else:
    summary_enc = 0  # Clear / Sunny

if month in [12, 1, 2] and humidity_input > 75.0:
    precip_enc = 1  # Snow
else:
    precip_enc = 0  # Rain

with col_right:
    st.subheader("📊 Weather Details & Forecast")
    
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(f"""
            <div class="card">
                <div class="metric-title">💨 Wind Speed</div>
                <div class="metric-value">{wind_speed} km/h</div>
            </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
            <div class="card">
                <div class="metric-title">💧 Humidity</div>
                <div class="metric-value">{humidity_input}%</div>
            </div>
        """, unsafe_allow_html=True)
    with m3:
        st.markdown(f"""
            <div class="card">
                <div class="metric-title">🌡️ Pressure</div>
                <div class="metric-value">{pressure} hPa</div>
            </div>
        """, unsafe_allow_html=True)

    m4, m5 = st.columns(2)
    with m4:
        st.markdown(f"""
            <div class="card">
                <div class="metric-title">👁️ Visibility</div>
                <div class="metric-value">{visibility} km</div>
            </div>
        """, unsafe_allow_html=True)
    with m5:
        st.markdown(f"""
            <div class="card">
                <div class="metric-title">📅 Selected Month</div>
                <div class="metric-value">{pd.to_datetime(f'2024-{month:02d}-01').strftime('%B')}</div>
            </div>
        """, unsafe_allow_html=True)

    # ---------------------------------------------------------
    # Today & Tomorrow AI Predictions Block (Max & Min)
    # ---------------------------------------------------------
    st.markdown("### 🔮 Predicted Temperature (Tomorrrow & Day after Tomorrow)")
    
    if predict_btn:
        forecast_cols = st.columns(2)
        days_labels = ["Tomorrow","Day after Tomorrow"]
        
        for i, day_label in enumerate(days_labels):
            sim_humidity = min(max(humidity + (i * 0.02), 0.0), 1.0)
            sim_pressure = pressure + (i * 1.2)
            sim_wind = max(wind_speed + (i * 0.4), 0.0)
            sim_vis = max(visibility - (i * 0.1), 1.0)
            
            raw_inputs = np.array([[sim_humidity, sim_wind, sim_vis, sim_pressure, month, summary_enc, precip_enc]])
            scaled_inputs = scaler.transform(raw_inputs)
            predicted_temp = model.predict(scaled_inputs)[0]
            
            # Calculate Estimated Max and Min temperatures around the model prediction
            estimated_max_temp = predicted_temp + 3.0
            estimated_min_temp = predicted_temp - 3.0
            
            icon, condition = get_weather_icon(predicted_temp)
            
            with forecast_cols[i]:
                st.markdown(f"""
                    <div class="card">
                        <div class="metric-title">{day_label} Forecast</div>
                        <div style="font-size: 36px; margin: 5px 0;">{icon}</div>
                        <div style="font-size: 18px; font-weight: bold; color: #dc2626; margin: 2px 0;">Max: {estimated_max_temp:.1f}°C</div>
                        <div style="font-size: 18px; font-weight: bold; color: #2563eb; margin: 2px 0;">Min: {estimated_min_temp:.1f}°C</div>
                        <div style="font-size: 13px; color: #6b7280; font-weight: 500; margin-top: 5px;">{condition}</div>
                    </div>
                """, unsafe_allow_html=True)

        st.success("Max and Min temperature forecast generated successfully!")
    else:
        st.info("👈 Adjust parameters and click **Generate Today & Tomorrow Forecast** to view predictions.")
        