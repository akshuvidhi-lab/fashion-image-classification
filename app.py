import streamlit as st
import numpy as np
from PIL import Image
from sklearn.datasets import fetch_openml
from sklearn.linear_model import LogisticRegression

st.title("Fashion Image Classification")
st.write("Kapdo ki photo daalo, model batayega ye kya hai")

labels = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
          "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

@st.cache_resource
def load_model():
    X, y = fetch_openml("Fashion-MNIST", version=1, return_X_y=True, as_frame=False)
    model = LogisticRegression(max_iter=200)
    model.fit(X[:5000], y[:5000].astype(int))
    return model

model = load_model()

uploaded = st.file_uploader("Photo daalo", type=["jpg", "png", "jpeg"])

if uploaded is not None:
    img = Image.open(uploaded).convert("L").resize((28, 28))
    st.image(img, caption="Teri photo", width=200)
    arr = (255 - np.array(img)).reshape(1, -1) / 255.0
    pred = model.predict(arr)[0]
    st.success(f"Ye hai: {labels[pred]}")
