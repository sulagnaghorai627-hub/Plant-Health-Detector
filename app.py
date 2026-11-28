
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import zipfile
import tempfile
from pathlib import Path
from PIL import Image

st.set_page_config(
    page_title="PlantCare AI",
    page_icon="🌿",
    layout="centered"
)

st.title("🌿 PlantCare AI")
st.write("AI-powered experimental plant leaf classifier")

@st.cache_resource
def load_plant_model():
    base = Path(__file__).parent
    zip_path = base / "PlantCare_AI_Model.zip"

    if not zip_path.exists():
        raise FileNotFoundError(
            "PlantCare_AI_Model.zip not found in repository."
        )

    folder = Path(tempfile.mkdtemp())

    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(folder)

    model_files = list(folder.rglob("plant_health_model.keras"))
    class_files = list(folder.rglob("class_names.json"))

    if not model_files or not class_files:
        raise FileNotFoundError(
            "Model or class_names.json missing from ZIP."
        )

    model = tf.keras.models.load_model(
        model_files[0], compile=False
    )

    with open(class_files[0], "r") as f:
        classes = json.load(f)

    return model, classes


try:
    model, class_names = load_plant_model()
    st.success("PlantCare AI model loaded!")
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

uploaded = st.file_uploader(
    "Upload a plant leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded leaf", use_container_width=True)

    if st.button("Analyze Leaf", type="primary"):
        with st.spinner("Analyzing image..."):
            resized = image.resize((224, 224))
            array = np.array(resized, dtype=np.float32)
            array = np.expand_dims(array, axis=0)

            predictions = model.predict(array, verbose=0)[0]

            index = int(np.argmax(predictions))
            confidence = float(predictions[index]) * 100
            result = class_names[index]

        st.subheader("Analysis Result")
        st.write("**Predicted class:**", result)
        st.metric("Model confidence", f"{confidence:.2f}%")

        st.warning(
            "Experimental demonstration only. "
            "This model has low validation accuracy and "
            "cannot reliably diagnose plant diseases."
        )

        st.info(
            "For actual plant-health decisions, seek advice "
            "from a qualified agricultural expert."
        )
