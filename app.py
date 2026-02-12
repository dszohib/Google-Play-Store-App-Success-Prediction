import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Google Playstore App Success Predictor", layout="wide")

st.title("📱 Google Play Store App Success Prediction")
st.write("Predict whether your app will be successful based on its features.")

model = joblib.load("models/app_success_model.pkl")

st.sidebar.header("Enter App Details")

category = st.sidebar.selectbox("Category", ["GAME", "EDUCATION", "BUSINESS", "FINANCE", "LIFESTYLE", "TOOLS", "HEALTH", "SOCIAL"])
reviews = st.sidebar.number_input("Reviews", min_value=0, value=5000)
size_mb = st.sidebar.number_input("App Size (MB)", min_value=1.0, value=25.0)
app_type = st.sidebar.selectbox("Type", ["Free", "Paid"])
price = st.sidebar.number_input("Price", min_value=0.0, value=0.0)
content_rating = st.sidebar.selectbox("Content Rating", ["Everyone", "Teen", "Mature 17+", "Everyone 10+"])

input_data = pd.DataFrame([{
    "Category": category,
    "Reviews": reviews,
    "Size_MB": size_mb,
    "Type": app_type,
    "Price": price,
    "Content_Rating": content_rating
}])

if st.button("Predict Success"):
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.success(f"✅ This app is likely to be SUCCESSFUL! (Confidence: {round(probability*100,2)}%)")
    else:
        st.error(f"❌ This app is likely NOT successful. (Confidence: {round(probability*100,2)}%)")

st.subheader("📊 Preview Dataset (if exists)")
try:
    df = pd.read_csv("outputs/cleaned_apps.csv")
    st.dataframe(df.head(20), use_container_width=True)
except:
    st.warning("Run pipeline first to generate dataset.")
