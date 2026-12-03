import json

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

IMG_SIZE = (96, 96)

CLASS_INFO = {
    "AnnualCrop": ("🌾", "Fields of crops that are planted and harvested every year."),
    "Forest": ("🌲", "Dense tree cover and woodland."),
    "HerbaceousVegetation": ("🌿", "Natural grassland, shrubs and other non-woody plants."),
    "Highway": ("🛣️", "Major roads and motorways."),
    "Industrial": ("🏭", "Factories, warehouses and industrial buildings."),
    "Pasture": ("🐄", "Grassland used for grazing livestock."),
    "PermanentCrop": ("🍇", "Orchards, vineyards and other long-lived crops."),
    "Residential": ("🏘️", "Housing and urban residential areas."),
    "River": ("🏞️", "Rivers and flowing water."),
    "SeaLake": ("🌊", "Seas, lakes and other large water bodies."),
}

st.set_page_config(
    page_title="EuroSAT Land Cover Classifier",
    page_icon="🛰️",
    layout="wide",
)


@st.cache_resource
def load_model():
    return tf.keras.models.load_model("eurosat_model.keras")


@st.cache_data
def load_class_names():
    with open("class_names.json", "r") as file:
        return json.load(file)


def predict(model, image):
    resized = image.resize(IMG_SIZE)
    image_array = np.expand_dims(np.array(resized, dtype="float32"), axis=0)
    return model.predict(image_array, verbose=0)[0]


model = load_model()
class_names = load_class_names()

# ---------- Sidebar ----------
with st.sidebar:
    st.header("🛰️ About")
    st.write(
        "This app classifies Sentinel-2 satellite images from the "
        "**EuroSAT** dataset into 10 land cover classes."
    )
    st.markdown(
        "- **Model:** MobileNetV2 (transfer learning)\n"
        f"- **Input size:** {IMG_SIZE[0]}×{IMG_SIZE[1]} RGB\n"
        f"- **Classes:** {len(class_names)}"
    )

    st.subheader("Model comparison")
    st.image("model_comparison.png", width="stretch")
    st.caption("Test accuracy of the models trained during the project.")

    with st.expander("Land cover classes"):
        for name in class_names:
            emoji, description = CLASS_INFO.get(name, ("•", ""))
            st.markdown(f"{emoji} **{name}**: {description}")

# ---------- Main ----------
st.title("🛰️ EuroSAT Land Cover Classifier")
st.write(
    "Upload a satellite image and the model will predict what type of land it shows."
)

uploaded_file = st.file_uploader(
    "Upload a satellite image", type=["jpg", "jpeg", "png"]
)

if uploaded_file is None:
    st.info("👆 Upload a JPG or PNG image to get started.")
    st.stop()

image = Image.open(uploaded_file).convert("RGB")

left, right = st.columns([1, 1.3], gap="large")

with left:
    st.subheader("Uploaded image")
    st.image(image, width="stretch")
    st.caption(f"{uploaded_file.name} · {image.width}×{image.height} px")

with right:
    st.subheader("Prediction")

    with st.spinner("Analysing image..."):
        probabilities = predict(model, image)

    top_index = int(np.argmax(probabilities))
    top_class = class_names[top_index]
    confidence = float(probabilities[top_index]) * 100
    emoji, description = CLASS_INFO.get(top_class, ("", ""))

    if confidence >= 70:
        st.success(f"### {emoji} {top_class}")
    else:
        st.warning(f"### {emoji} {top_class}")
        st.caption("Low confidence: the image may not look like typical EuroSAT data.")

    st.write(description)

    st.metric("Confidence", f"{confidence:.2f}%")
    st.progress(min(confidence / 100, 1.0))

    st.markdown("**Top 3 predictions**")
    for rank, idx in enumerate(np.argsort(probabilities)[::-1][:3], start=1):
        st.write(f"{rank}. {class_names[idx]}: {probabilities[idx] * 100:.2f}%")

st.divider()
st.subheader("Confidence for all classes")
chart_data = pd.DataFrame(
    {"Class": class_names, "Confidence (%)": probabilities * 100}
).sort_values("Confidence (%)", ascending=False)
st.bar_chart(chart_data, x="Class", y="Confidence (%)", horizontal=True, sort=False)
