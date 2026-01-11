import streamlit as st
import joblib
import numpy as np
import time

# ---------------------------
# Page Configuration
# ---------------------------
st.set_page_config(
    page_title="Customer Repeat Purchase Predictor",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------
# Background and Button Styling
# ---------------------------
st.markdown(
    """
    <style>
    /* App Background Gradient */
    .stApp {
        background: linear-gradient(135deg, #add8e6 0%, #000000 100%);
        color: white;
    }
    /* Sidebar Gradient */
    .stSidebar {
        background: linear-gradient(180deg, #87cefa 0%, #000000 100%);
        color: white;
    }
    /* Button Styling */
    .stButton>button {
        background-color: #1e90ff;
        color: white;
        font-weight: bold;
        border-radius: 8px;
        padding: 10px 20px;
        border: none;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #00bfff;
        transform: scale(1.05);
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ---------------------------
# Load trained model
# ---------------------------
try:
    model = joblib.load('repeat_buyer_model.pkl')
except FileNotFoundError:
    st.error("Model file 'repeat_buyer_model.pkl' not found.")
    st.stop()

# ---------------------------
# Helper Functions for RFM Insights
# ---------------------------
def get_recency_insight(value):
    if value <= 30:
        return f"🟢 **Recency ({value} days):** Recently active customer."
    elif value <= 90:
        return f"🟡 **Recency ({value} days):** Moderate engagement."
    else:
        return f"🔴 **Recency ({value} days):** Dormant customer."

def get_frequency_insight(value):
    if value >= 5:
        return f"🟢 **Frequency ({value} purchases):** Loyal buyer."
    elif value >= 2:
        return f"🟡 **Frequency ({value} purchases):** Regular customer."
    else:
        return f"🔴 **Frequency ({value} purchase):** Infrequent buyer."

def get_monetary_insight(value):
    if value >= 1000:
        return f"🟢 **Monetary (${value}):** Valuable customer."
    elif value >= 250:
        return f"🟡 **Monetary (${value}):** Moderate contribution."
    else:
        return f"🔴 **Monetary (${value}):** Low spender."

# ---------------------------
# Sidebar
# ---------------------------
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/1683/1683788.png", width=100)
    st.markdown("<h2 style='text-align:center;color:white;text-shadow:1px 1px 3px black;'>AI Customer Insights</h2>", unsafe_allow_html=True)
    st.write(
        "Predict customer behavior using **Recency, Frequency, and Monetary (RFM)** analysis."
    )
    st.markdown("---")
    st.markdown("<h3 style='color:white;text-shadow:1px 1px 2px black;'>📊 RFM Metrics Guide</h3>", unsafe_allow_html=True)
    st.write("**📅 Recency:** Days since last purchase (Lower is better)")
    st.write("**🔄 Frequency:** Number of purchases (Higher is better)")
    st.write("**💰 Monetary:** Total amount spent (Higher is better)")

# ---------------------------
# Main App Title
# ---------------------------
st.markdown(
    """
    <h1 style="
        text-align:center;
        color:white;
        text-shadow: 2px 2px 5px rgba(0,0,0,0.7);
        font-size:48px;
    ">
        ✨ Customer Insights AI
    </h1>
    """,
    unsafe_allow_html=True
)
st.markdown("<p style='text-align:center;color:white;font-size:16px;'>Predict customer behavior with advanced RFM analysis</p>", unsafe_allow_html=True)

# ---------------------------
# Input Fields
# ---------------------------
col1, col2, col3 = st.columns(3)
with col1:
    recency = st.number_input("🗓️ Recency (Days)", min_value=0, max_value=1000, value=30)
with col2:
    frequency = st.number_input("🔄 Frequency (Purchases)", min_value=0, max_value=100, value=2)
with col3:
    monetary = st.number_input("💰 Monetary ($)", min_value=0, max_value=100000, value=500)

# ---------------------------
# Prediction
# ---------------------------
if st.button("Analyze Customer Profile 🚀"):
    with st.spinner("🧠 Analyzing profile..."):
        time.sleep(1)
        input_data = np.array([[recency, frequency, monetary]])
        probability = model.predict_proba(input_data)[0][1]
        prediction = 1 if probability >= 0.5 else 0

        # Customer Profile Result
        st.markdown("### 👤 Customer Profile")
        if prediction == 1:
            st.success(f"✅ Likely to Make a Repeat Purchase (Confidence: {probability:.1%})")
            st.balloons()
        else:
            st.warning(f"⚠️ High Churn Risk (Confidence: {probability:.1%})")

        # RFM Insights
        st.markdown("### 📊 RFM Insights Breakdown")
        st.markdown(get_recency_insight(recency))
        st.markdown(get_frequency_insight(frequency))
        st.markdown(get_monetary_insight(monetary))

        # Actionable Advice
        st.markdown("---")
        st.markdown("### 💡 Actionable Advice")
        if prediction == 1:
            st.info("Reward loyalty with exclusive offers, early access, or personalized messages.")
        else:
            st.info("Launch a targeted win-back campaign or survey to understand the customer's needs.")
