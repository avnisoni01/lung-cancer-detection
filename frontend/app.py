# ---------------------- IMPORTS ----------------------
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import os

# ---------------------- PAGE CONFIG ----------------------
st.set_page_config(
    page_title="Lung Cancer CT Scan Detection",
    layout="centered",
    page_icon="🫁"
)

st.title("Lung Cancer Detection 🫁")
st.markdown("Upload a CT scan and click **Predict** to see the result with confidence.")

# ---------------------- LOAD MODEL ----------------------
model_path = os.path.join("..", "lung_cancer_cnn_best.h5")  # relative path from frontend
model = load_model(model_path)
st.success("Model loaded successfully!")

# ---------------------- PREDICTION FUNCTION ----------------------
# Update these based on your training class_indices
# Example: {'cancer': 0, 'normal': 1} => cancer=0, normal=1
CANCER_INDEX = 0
NORMAL_INDEX = 1

def predict_ct_scan(uploaded_image):
    img = Image.open(uploaded_image).convert("RGB")
    img = img.resize((224,224))
    img_array = np.array(img)/255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    pred = model.predict(img_array)[0][0]

    # Flip logic based on class indices
    if CANCER_INDEX < NORMAL_INDEX:  # cancer mapped to lower value
        label = "Cancer 🟥" if pred < 0.5 else "Normal 🟩"
        confidence = 1-pred if pred<0.5 else pred
    else:  # cancer mapped to higher value
        label = "Cancer 🟥" if pred > 0.5 else "Normal 🟩"
        confidence = pred if pred>0.5 else 1-pred

    return label, confidence

# ---------------------- SINGLE IMAGE PREDICTION ----------------------
st.subheader("Predict Single CT Scan")
uploaded_file = st.file_uploader("Choose a CT scan image...", type=["jpg","jpeg","png"])

if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded CT Scan", use_column_width=True)
    
    if st.button("Predict"):
        label, confidence = predict_ct_scan(uploaded_file)
        
        # Show label with color
        if label.startswith("Cancer"):
            st.markdown(f"<h2 style='color:red;'>Prediction: {label}</h2>", unsafe_allow_html=True)
        else:
            st.markdown(f"<h2 style='color:green;'>Prediction: {label}</h2>", unsafe_allow_html=True)
        
        # Show confidence percentage
        st.markdown(f"**Confidence:** {confidence*100:.2f}%")
        
        # Optional: Show progress bar
        st.progress(float(confidence))

# ---------------------- INFO BOX ----------------------
st.markdown("""
---
**How it works:**  
- Model trained using EfficientNetB0 + data augmentation.  
- Binary classification: Normal vs Cancer.  
- Upload any CT scan and click **Predict** to see the result with confidence.
""")


# Load the trained model
model = load_model("lung_cancer_model.h5")
