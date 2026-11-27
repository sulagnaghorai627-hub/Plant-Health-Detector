import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json, os

st.set_page_config(page_title="PlantCare AI", page_icon="🌿", layout="wide")

st.markdown("""
<style>
.main {background: linear-gradient(135deg,#f5fbf5 0%,#edf7ef 100%);}
.hero {padding:28px;border-radius:20px;background:linear-gradient(120deg,#123c2a,#218653);color:white;}
.metric {background:white;padding:18px;border-radius:16px;border:1px solid #dcebdd;}
.small {color:#557060;font-size:14px}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>🌿 PlantCare AI</h1><h3>AI-powered Plant Health Detection & Advisory System</h3><p>Upload a leaf image to receive a model-based prediction and practical plant-care guidance.</p></div>', unsafe_allow_html=True)
st.write("")

MODEL_PATH="models/plant_health_model.keras"
CLASS_PATH="models/class_names.json"

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(CLASS_PATH):
        return None, None
    model=tf.keras.models.load_model(MODEL_PATH)
    with open(CLASS_PATH, encoding="utf-8") as f:
        classes=json.load(f)
    return model, classes

def advice(label):
    s=label.lower()
    if "healthy" in s:
        return ("No disease pattern was identified by the model.",
                ["Continue appropriate watering and sunlight.","Inspect leaves regularly for changes.","Avoid overcrowding and keep tools clean."])
    if "late_blight" in s or "late blight" in s:
        return ("The model detected a pattern associated with late blight.",
                ["Separate visibly affected plants where practical.","Avoid wetting foliage during watering.","Remove affected plant material safely and seek local agricultural guidance."])
    if "early_blight" in s or "early blight" in s:
        return ("The model detected a pattern associated with early blight.",
                ["Remove badly affected leaves using clean tools.","Water near the soil rather than over leaves.","Improve airflow and avoid handling wet plants."])
    if "powdery_mildew" in s or "powdery mildew" in s:
        return ("The model detected a pattern associated with powdery mildew.",
                ["Improve air circulation around the plant.","Avoid excessive nitrogen fertilisation.","Ask a local horticulture expert about suitable treatment for the crop."])
    if "rust" in s:
        return ("The model detected a pattern associated with a rust disease.",
                ["Remove heavily affected leaves where appropriate.","Avoid overhead irrigation.","Confirm the diagnosis with an agricultural expert."])
    return ("The model detected a possible plant disease pattern.",
            ["Check the plant and nearby leaves for similar symptoms.","Keep the plant area clean and improve airflow.","Confirm the result with an agricultural expert before treatment."])

model, class_names=load_model()
left,right=st.columns([1.1,0.9], gap="large")
with left:
    st.subheader("📷 Scan a plant leaf")
    uploaded=st.file_uploader("Upload a clear leaf photo", type=["jpg","jpeg","png"])
    if uploaded:
        image=Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded leaf image", use_container_width=True)
with right:
    st.subheader("🔬 AI analysis")
    if model is None:
        st.warning("The trained model is not installed yet.")
        st.write("To activate real predictions:")
        st.code("pip install -r requirements.txt\npython train.py\nstreamlit run app.py", language="bash")
        st.info("Add the PlantVillage dataset as described in README.md, then train the model.")
    elif uploaded:
        arr=np.array(image.resize((224,224)), dtype=np.float32)
        batch=np.expand_dims(arr, axis=0)
        probs=model.predict(batch, verbose=0)[0]
        order=np.argsort(probs)[::-1][:3]
        idx=int(order[0]); label=class_names[idx]; confidence=float(probs[idx])*100
        health="Healthy" if "healthy" in label.lower() else "Possible disease"
        st.markdown('<div class="metric">', unsafe_allow_html=True)
        st.metric("Model prediction", label.replace("___"," — ").replace("_"," ").title())
        st.metric("Prediction confidence", f"{confidence:.1f}%")
        st.caption("Confidence is the model's probability score, not a guaranteed diagnosis.")
        st.markdown('</div>', unsafe_allow_html=True)
        desc, steps=advice(label)
        st.write("**Interpretation**")
        st.write(desc)
        st.write("**Suggested next steps**")
        for x in steps: st.write("• "+x)
        with st.expander("View top 3 model predictions"):
            for i in order:
                st.write(f"**{class_names[int(i)].replace('_',' ').title()}** — {probs[int(i)]*100:.1f}%")
    else:
        st.info("Upload a leaf image to begin analysis.")

st.divider()
st.subheader("How it works")
c1,c2,c3=st.columns(3)
c1.markdown("### 1. Image input\nUpload a clear image of one leaf.")
c2.markdown("### 2. CNN model\nA MobileNetV2 transfer-learning model analyses visual patterns.")
c3.markdown("### 3. Advisory\nThe app displays likely class predictions and general care steps.")
st.caption("Educational prototype only. Results can be wrong due to lighting, camera quality, crop variety, or symptoms that resemble one another. Do not apply pesticides or make crop decisions based only on this prediction; consult a qualified local agricultural expert.")
