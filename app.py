# app.py
import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image, ImageOps

model = load_model('mnist_model.h5')

st.title("📝 Handwritten Digit Recognition")
st.write("Upload an image of a handwritten digit (0–9).")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("L")
    image = ImageOps.invert(image)
    image = image.resize((28, 28))
    img_array = np.array(image).astype('float32') / 255
    img_array = img_array.reshape(1, 28, 28, 1)
    
    prediction = model.predict(img_array)
    st.image(image, caption='Processed Image', width=150)
    st.write("### Prediction:", np.argmax(prediction))
    st.bar_chart(prediction[0])
