import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="المستشار الزراعي الذكي",
    page_icon="🌱",
    layout="centered"
)

model = joblib.load("model.joblib")
columns = joblib.load("columns.joblib")
scaler = joblib.load("scaler.joblib")
encoder = joblib.load("encoder.joblib")

st.title("🌱 المستشار الزراعي الذكي")

st.write(
    "تطبيق ذكي يساعد على اختيار المحصول الزراعي المناسب بناءً على خصائص التربة والمناخ."
)

st.divider()
st.subheader("إدخال البيانات")

col1, col2 = st.columns(2)

with col1:
    N = st.number_input("النيتروجين (N)", min_value=0.0, value=90.0)
    P = st.number_input("الفوسفور (P)", min_value=0.0, value=42.0)
    K = st.number_input("البوتاسيوم (K)", min_value=0.0, value=43.0)
    ph = st.number_input("حموضة التربة (pH)", 0.0, 14.0, 6.5)

with col2:
    temperature = st.number_input("درجة الحرارة", value=25.0)
    humidity = st.number_input("الرطوبة (%)", 0.0, 100.0, 80.0)
    rainfall = st.number_input("هطول الأمطار (mm)", min_value=0.0, value=200.0)

st.divider()

if st.button("تحديد المحصول المناسب", type="primary"):

    data = pd.DataFrame([{
        "N": N,
        "P": P,
        "K": K,
        "temperature": temperature,
        "humidity": humidity,
        "ph": ph,
        "rainfall": rainfall
    }])

    data = data[columns]
    data_scaled = scaler.transform(data)

    prediction = model.predict(data_scaled)
    crop = encoder.inverse_transform(prediction)[0]

    st.success(f"🌿 المحصول المقترح: {crop}")
    st.info("تم اختيار المحصول بناءً على البيانات المدخلة باستخدام نموذج تعلم الآلة.")

st.divider()
st.caption("مشروع المستشار الزراعي الذكي | تعلم الآلة")
