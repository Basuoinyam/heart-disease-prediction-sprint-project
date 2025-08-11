import streamlit as st
import pandas as pd
import joblib
from PIL import Image
#upload a model
try:
    model=joblib.load(r"D:\New folder\PyCharm 2024.3\Heart_Disease_Project\models\final_model.pkl")
    scaler=joblib.load(r"D:\New folder\PyCharm 2024.3\Heart_Disease_Project\models\scaler.pkl")
except:
    st.error("Model or scaler file not found!")
# streamlit page
st.title("Heart Disease Prediction")
st.sidebar.header("Future Heart Disease")
st.sidebar.info("Simple Application to predict heart disease")
image=Image.open(r"D:\New folder\PyCharm 2024.3\Heart_Disease_Project\image\jpeg.jpg")
image_resize=image.resize((800,500))
st.image(image_resize)
features= [ "age","sex","cp","trestbps","chol","fbs","restecg","thalach","exang","oldpeak","slope","ca","thal"]


st.header("Heart Disease — Real-time Prediction")
st.markdown("Insert patient data below, then press Predict.")
# Create input widgets
input_data = {}
input_data['age'] = st.number_input('Age', min_value=1, max_value=120, value=54)
input_data['sex'] = st.selectbox('Sex', options=[1, 0], format_func=lambda x: 'Male' if x == 1 else 'Female')
input_data['cp'] = st.selectbox('Chest Pain Type (cp)', options=[1, 2, 3, 4])
input_data['trestbps'] = st.number_input('Resting blood pressure (trestbps)', min_value=50, max_value=250, value=130)
input_data['chol'] = st.number_input('Cholesterol (chol)', min_value=80, max_value=600, value=250)
input_data['fbs'] = st.selectbox('Fasting blood sugar > 120 mg/dl (fbs)', options=[0, 1])
input_data['restecg'] = st.selectbox('Restecg', options=[0, 1, 2])
input_data['thalach'] = st.number_input('Max heart rate achieved (thalach)', min_value=50, max_value=250, value=150)
input_data['exang'] = st.selectbox('Exercise induced angina (exang)', options=[0, 1])
input_data['oldpeak'] = st.number_input('ST depression (oldpeak)', min_value=0.0, max_value=10.0, value=1.0,step=0.1)
input_data['slope'] = st.selectbox('Slope', options=[0, 1, 2])
input_data['ca'] = st.selectbox('Number of major vessels (ca)', options=[0, 1, 2, 3])
input_data['thal'] = st.selectbox('Thal', options=[1, 2, 3])
# Convert to DataFrame (ensure same feature order)
x_input = pd.DataFrame([[input_data[f] for f in features]], columns=features)
p = st.sidebar.button('Predict heart disease')
if p:
    x_input_scaled = scaler.transform(x_input)
    pred=model.predict(x_input_scaled)
    st.subheader("Prediction")
    if pred == 1:
        st.warning("Model predicts presence of heart disease. Recommend clinical follow-up.")
    else:
        st.success("Model predicts low risk of heart disease.")






