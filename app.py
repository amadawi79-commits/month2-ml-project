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

crop_names = {
    "rice": "الأرز",
    "maize": "الذرة",
    "chickpea": "الحمص",
    "kidneybeans": "الفاصوليا الحمراء",
    "pigeonpeas": "البازلاء الهندية",
    "mothbeans": "فاصوليا الموث",
    "mungbean": "الماش",
    "blackgram": "الماش الأسود",
    "lentil": "العدس",
    "pomegranate": "الرمان",
    "banana": "الموز",
    "mango": "المانجو",
    "grapes": "العنب",
    "watermelon": "البطيخ",
    "muskmelon": "الشمام",
    "apple": "التفاح",
    "orange": "البرتقال",
    "papaya": "البابايا",
    "coconut": "جوز الهند",
    "cotton": "القطن",
    "jute": "الجوت",
    "coffee": "البن"
}

st.title("🌱 المستشار الزراعي الذكي")

st.write(
    "تطبيق يساعد المزارعين على اختيار المحصول المناسب "
    "بناء على خصائص التربة والظروف المناخية."
)

st.info(
    "طريقة الاستخدام: أدخل بيانات التربة والمناخ، "
    "ثم اضغط على زر تحديد المحصول المناسب."
)

st.divider()
st.subheader("📋 إدخال البيانات")

col1, col2 = st.columns(2)

with col1:
    N = st.number_input("النيتروجين (N)", min_value=0.0, value=90.0)
    P = st.number_input("الفوسفور (P)", min_value=0.0, value=42.0)
    K = st.number_input("البوتاسيوم (K)", min_value=0.0, value=43.0)
    ph = st.number_input("حموضة التربة (pH)", 0.0, 14.0, 6.5)

with col2:
    temperature = st.number_input("درجة الحرارة (°C)", value=25.0)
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
    crop_ar = crop_names.get(crop, crop)

    st.subheader("📊 نتيجة التحليل")
    st.success(f"🌿 المحصول المقترح: {crop_ar} ({crop})")

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(data_scaled)[0]
        top_indices = probabilities.argsort()[::-1][:3]

        st.subheader("أفضل ثلاثة محاصيل مقترحة")

        for index in top_indices:
            name = encoder.inverse_transform(
                [model.classes_[index]]
            )[0]
            score = float(probabilities[index])

            st.write(
                f"{crop_names.get(name, name)}: {score * 100:.1f}%"
            )
            st.progress(score)

        st.caption(
            "النسب تمثل ترجيح النموذج وليست ضمانا لنجاح الزراعة."
        )

    st.subheader("💡 توصيات للمزارع")
    st.write("• التأكد من صحة بيانات تحليل التربة.")
    st.write("• مقارنة المحصول المقترح بالظروف المحلية.")
    st.write("• مراعاة توفر المياه وتكاليف الزراعة.")

    st.warning(
        "النتائج استرشادية، ويُنصح باستشارة مختص زراعي "
        "قبل اتخاذ القرار النهائي."
    )

st.divider()
st.caption("مشروع المستشار الزراعي الذكي | تعلم الآلة")
