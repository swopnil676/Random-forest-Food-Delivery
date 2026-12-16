import streamlit as st
import pickle
import pandas as pd

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Food Delivery Time Predictor",
    page_icon="🍔",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0e1117, #171c28);
        color: #ffffff;
    }

    .main-title {
        font-size: 42px;
        font-weight: 800;
        text-align: center;
        color: #ff914d;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        color: #aab2c0;
        font-size: 16px;
        margin-bottom: 35px;
    }

    .section-title {
        color: #ff914d;
        font-size: 22px;
        font-weight: 700;
        margin-bottom: 15px;
    }

    .result-card {
        background: linear-gradient(135deg, #252d3c, #1b2331);
        padding: 30px;
        border-radius: 18px;
        border: 1px solid #ff914d;
        text-align: center;
        margin-top: 25px;
    }

    .result-label {
        color: #b8c1d1;
        font-size: 17px;
    }

    .result-value {
        color: #ff914d;
        font-size: 42px;
        font-weight: 800;
    }

    div.stButton > button {
        background: linear-gradient(90deg, #ff914d, #ff6b35);
        color: white;
        border: none;
        border-radius: 10px;
        height: 48px;
        font-size: 17px;
        font-weight: 700;
        width: 100%;
    }

    div.stButton > button:hover {
        background: #ff6b35;
        color: white;
        border: none;
    }

    [data-testid="stForm"] {
        background: #1b2331;
        padding: 25px;
        border-radius: 15px;
        border: 1px solid #303b4d;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    with open('optimized_rf_model.pkl', 'rb') as file:
        model = pickle.load(file)

    with open('label_encoders.pkl', 'rb') as file:
        encoders = pickle.load(file)

    return model, encoders


try:
    optimized_rf_model, label_encoders = load_model()
except Exception as e:
    st.error(f"Error loading model or encoders: {e}")
    st.stop()


# ---------------- HEADER ----------------
st.markdown(
    '<div class="main-title">🍔 Food Delivery Time Predictor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Predict food delivery time using Machine Learning '
    'and an Optimized Random Forest Regressor.</div>',
    unsafe_allow_html=True
)

st.divider()


# ---------------- INPUT SECTION ----------------
st.markdown(
    '<div class="section-title">📦 Enter Delivery Details</div>',
    unsafe_allow_html=True
)

with st.form("delivery_form"):

    st.markdown("#### 📍 Delivery Information")

    col1, col2 = st.columns(2)

    with col1:
        distance_km = st.number_input(
            "Distance (km)",
            min_value=0.1,
            max_value=100.0,
            value=10.0,
            step=0.1
        )

    with col2:
        preparation_time_min = st.number_input(
            "Preparation Time (min)",
            min_value=1,
            max_value=60,
            value=20
        )

    st.divider()

    st.markdown("#### 🚦 Delivery Conditions")

    col3, col4 = st.columns(2)

    with col3:
        weather_selected = st.selectbox(
            "Weather",
            label_encoders['Weather'].classes_
        )

        traffic_level_selected = st.selectbox(
            "Traffic Level",
            label_encoders['Traffic_Level'].classes_
        )

    with col4:
        time_of_day_selected = st.selectbox(
            "Time of Day",
            label_encoders['Time_of_Day'].classes_
        )

        vehicle_type_selected = st.selectbox(
            "Vehicle Type",
            label_encoders['Vehicle_Type'].classes_
        )

    st.divider()

    st.markdown("#### 🛵 Courier Information")

    courier_experience_yrs = st.number_input(
        "Courier Experience (years)",
        min_value=0.0,
        max_value=20.0,
        value=2.0,
        step=0.1
    )

    predict_button = st.form_submit_button(
        "🚀 Predict Delivery Time"
    )


# ---------------- PREDICTION ----------------
if predict_button:

    # Encode categorical inputs
    weather_encoded = label_encoders['Weather'].transform(
        [weather_selected]
    )[0]

    traffic_level_encoded = label_encoders['Traffic_Level'].transform(
        [traffic_level_selected]
    )[0]

    time_of_day_encoded = label_encoders['Time_of_Day'].transform(
        [time_of_day_selected]
    )[0]

    vehicle_type_encoded = label_encoders['Vehicle_Type'].transform(
        [vehicle_type_selected]
    )[0]

    # Create input DataFrame
    input_data = pd.DataFrame(
        [[
            distance_km,
            weather_encoded,
            traffic_level_encoded,
            time_of_day_encoded,
            vehicle_type_encoded,
            preparation_time_min,
            courier_experience_yrs
        ]],
        columns=[
            'Distance_km',
            'Weather',
            'Traffic_Level',
            'Time_of_Day',
            'Vehicle_Type',
            'Preparation_Time_min',
            'Courier_Experience_yrs'
        ]
    )

    # Model prediction
    prediction = optimized_rf_model.predict(input_data)

    predicted_time = prediction[0]

    # ---------------- RESULT ----------------
    st.divider()

    st.markdown(
        '<div class="section-title">📊 Prediction Result</div>',
        unsafe_allow_html=True
    )

    st.markdown(f"""
        <div class="result-card">
            <div class="result-label">Estimated Food Delivery Time</div>
            <div class="result-value">{predicted_time:.2f} Minutes</div>
            <div class="result-label">Powered by Optimized Random Forest</div>
        </div>
    """, unsafe_allow_html=True)

    st.balloons()

    st.success("Prediction generated successfully!")


# ---------------- FOOTER ----------------
st.divider()

st.markdown("""
<div style="text-align:center; color:#8993a4; padding:15px;">
    Built with ❤️ using Python, Streamlit & Machine Learning
    <br><br>
    <b style="color:#ff914d;">Food Delivery Time Prediction</b>
</div>
""", unsafe_allow_html=True)