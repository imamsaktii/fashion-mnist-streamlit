import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps

st.set_page_config(page_title="Fashion MNIST Classifier", page_icon="👕")
st.title("Fashion MNIST Image Classifier")
st.write("Upload gambar pakaian (kaos, sepatu, tas, dll), dan AI akan menebaknya!")


@st.cache_resource
def load_model():
    return tf.keras.models.load_model("fashion_mnist_model.keras", compile=False)


model = load_model()

labels = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
          "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

uploaded_file = st.file_uploader(
    "Pilih gambar...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('L')
    st.image(image, caption='Gambar yang diunggah', use_column_width=True)

    st.write("Memproses prediksi...")

    img_resized = ImageOps.pad(
        image, (28, 28), method=Image.Resampling.LANCZOS, color='white')
    img_array = np.array(img_resized).astype("float32") / 255.0

    if np.mean(img_array) > 0.5:
        img_array = 1 - img_array

    img_array = (img_array - np.min(img_array)) / \
        (np.max(img_array) - np.min(img_array) + 1e-8)
    img_array = img_array.reshape(1, 28, 28, 1)

    prediction = model.predict(img_array)
    class_index = np.argmax(prediction)
    confidence = np.max(prediction)

    st.success(f"**Prediksi:** {labels[class_index]}")
    st.info(f"**Tingkat Keyakinan:** {confidence * 100:.2f}%")
