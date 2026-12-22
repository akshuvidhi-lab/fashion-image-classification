import streamlit as st
import pickle
import numpy as np
from PIL import Image

st.title("Fashion Image Classification")
st.write("Kapdo ki photo daalo, model batayega ye kya hai")

# Model load
with open("fashion_model.pkl", "rb") as f:
    model = pickle.load(f)

labels = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
          "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

uploaded = st.file_uploader("Photo daalo", type=["jpg", "png", "jpeg"])

if uploaded is not None:
    img = Image.open(uploaded).convert("L").resize((28, 28))
    st.image(img, caption="Teri photo", width=200)
    arr = np.array(img).reshape(1, -1) / 255.0
    pred = model.predict(arr)[0]
    st.success(f"Ye hai: {labels[pred]}")
