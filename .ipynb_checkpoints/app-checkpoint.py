import streamlit as st
import joblib
import pandas as pd
import base64

# ---------- Page Config ----------
st.set_page_config(
    page_title="Crop Recommendation System",
    page_icon="🌱",
    layout="wide"
)

# ---------- Background ----------
def set_bg(image_file):
    with open(image_file, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()

    st.markdown(
        f"""
        <style>
        .stApp {{
            background: linear-gradient(
                rgba(0,0,0,0.45),
                rgba(0,0,0,0.45)
            ),
            url("data:image/jpg;base64,{encoded}");
            background-size: cover;
            background-position: center;
        }}

        /* Glass main container */
        .block-container {{
            background: rgba(255, 255, 255, 0.15);
            backdrop-filter: blur(12px);
            border-radius: 18px;
            padding: 3rem;
            margin-top: 2rem;
        }}

        /* Title */
        h1 {{
            color: #ffffff;
            font-weight: 800;
            text-align: center;
        }}

        /* Text */
        p {{
            color: #f1f5f9;
            font-size: 18px;
            text-align: center;
        }}

        /* Sidebar */
        section[data-testid="stSidebar"] {{
            background: rgba(15, 23, 42, 0.95);
        }}

        section[data-testid="stSidebar"] * {{
            color: #e5e7eb;
        }}

        /* Button */
        div.stButton > button {{
            background: linear-gradient(135deg, #22c55e, #16a34a);
            color: white;
            font-size: 18px;
            font-weight: 600;
            padding: 12px 28px;
            border-radius: 12px;
            border: none;
        }}

        div.stButton > button:hover {{
            background: linear-gradient(135deg, #16a34a, #15803d);
            transform: scale(1.02);
        }}

        /* Success box */
        div[data-testid="stSuccess"] {{
            background-color: rgba(34, 197, 94, 0.15);
            color: white;
            border-radius: 12px;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

set_bg("background.jpg")   # place image in same folder

# ---------- Load Model ----------
model = joblib.load("models/best_crop_model.pkl")

# ---------- UI ----------
st.title("🌱 Crop Recommendation System")
st.write(
    "A machine learning based system that recommends the most suitable crop "
    "using soil nutrients and environmental conditions."
)

# ---------- Sidebar ----------
st.sidebar.header("🌾 Input Parameters")

N = st.sidebar.number_input("Nitrogen (N)", 0, 140, 0)
P = st.sidebar.number_input("Phosphorus (P)", 0, 145, 0)
K = st.sidebar.number_input("Potassium (K)", 0, 205, 0)
temperature = st.sidebar.number_input("Temperature (°C)", 0.0, 50.0, 0.0)
humidity = st.sidebar.number_input("Humidity (%)", 0.0, 100.0, 0.0)
ph = st.sidebar.number_input("pH Value", 0.0, 14.0, 0.0)
rainfall = st.sidebar.number_input("Rainfall (mm)", 0.0, 500.0, 0.0)

# ---------- Prediction ----------
st.markdown("<br>", unsafe_allow_html=True)

if st.button("🌾 Predict Best Crop"):
    data = pd.DataFrame(
        [[N, P, K, temperature, humidity, ph, rainfall]],
        columns=["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    )

    result = model.predict(data)
    st.success(f"✅ Recommended Crop: **{result[0]}**")
