# AI Temperature Prediction Dashboard

An interactive Machine Learning web application that forecasts temperature trends using an **XGBoost** regression model (`xgb_model.pkl`) and a fitted feature scaler (`scaler.pkl`), deployed on **Streamlit Community Cloud**.

## Live Demo & Repository
* **Live App:** https://weather-temperature-prediction-eb5qbmcvxafgjcibspgkun.streamlit.app/
* **GitHub Repository:** `https://github.com/Tushar-Tembhurne/weather-temperature-prediction`

## Key Features
* **7-Feature Predictive Pipeline:** Takes meteorological inputs including **Humidity**, **Wind Speed**, **Visibility**, **Pressure**, and **Month**, paired with **Smart Auto-Inference** for background categorical variables.
* **Today & Tomorrow Forecast:** Generates dynamic **Max**, **Min**, and **Average** temperature views along with weather condition indicators.
* **Interactive Web Interface:** Built with Streamlit for quick parameter adjustments and real-time forecast updates.

## Tech Stack & Artifacts
* **Language & Libraries:** Python, Streamlit, NumPy, Pandas, Scikit-learn (`1.7.2`), XGBoost
* **Saved Model Files:** `app.py`, `requirements.txt`, `scaler.pkl`, `xgb_model.pkl`

## Run Locally
1. Clone or download the repository files into a project folder (`app.py`, `requirements.txt`, `scaler.pkl`, `xgb_model.pkl`).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
