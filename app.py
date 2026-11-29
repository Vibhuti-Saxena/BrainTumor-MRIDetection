import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2
from collections import OrderedDict
import pandas as pd
import altair as alt
import SimpleITK as sitk
from skimage import filters, morphology

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="NeuroScan AI", layout="wide")

# ---------------- CSS FIX ----------------
st.markdown("""
<style>
html, body, .stApp {
    background-color: #f5f7fb !important;
    color: #111111 !important;
}

/* Force text visible */
* {
    color: #111111 !important;
}

/* Fix chart text */
svg text {
    fill: black !important;
}

/* Card UI */
.card {
    background: white;
    padding: 18px;
    border-radius: 12px;
}

/* Metric fix */
[data-testid="stMetricValue"] {
    color: black !important;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)

# ---------------- CONSTANTS ----------------
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
CLASSES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]

# ---------------- PREPROCESS ----------------
def medical_preprocess(image_pil):
    img_gray = np.array(image_pil.convert('L'))
    sitk_img = sitk.GetImageFromArray(img_gray.astype(np.float32))
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    img_n4 = sitk.GetArrayFromImage(corrector.Execute(sitk_img))

    thresh = filters.threshold_otsu(img_n4)
    mask = morphology.remove_small_objects(img_n4 > thresh, min_size=500)
    img_stripped = img_n4 * morphology.binary_closing(mask, morphology.disk(5))

    rescaled = (img_stripped - np.min(img_stripped)) / (np.max(img_stripped) - np.min(img_stripped) + 1e-8)
    return Image.fromarray((rescaled * 255).astype(np.uint8)).convert('RGB')

# ---------------- MODEL LOADER ----------------
@st.cache_resource
def load_ensemble():
    configs = {
        "ResNet-50": ("resnet50", "best_resnet50.pth"),
        "EfficientNet": ("efficientnet_b0", "best_efficientnet_b0.pth"),
        "MobileNet": ("mobilenet_v3_large", "best_mobilenet.pth")
    }

    models_loaded = {}

    for name, (arch, path) in configs.items():
        if arch == "resnet50":
            m = models.resnet50()
            m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, 4))

        elif arch == "efficientnet_b0":
            m = models.efficientnet_b0()
            m.classifier[1] = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.classifier[1].in_features, 4))

        else:
            m = models.mobilenet_v3_large()
            in_feats = m.classifier[3].in_features
            m.classifier[3] = nn.Sequential(nn.Dropout(0.2), nn.Linear(in_feats, 4))

        state_dict = torch.load(path, map_location=DEVICE)
        new_sd = OrderedDict({k.replace("base.", ""): v for k, v in state_dict.items()})

        m.load_state_dict(new_sd)
        models_loaded[name] = m.to(DEVICE).eval()

    return models_loaded

# ---------------- GRAD CAM ----------------
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        self.target_layer.register_forward_hook(self.save_act)
        self.target_layer.register_full_backward_hook(self.save_grad)

    def save_act(self, m, i, o):
        self.activations = o

    def save_grad(self, m, i, o):
        self.gradients = o[0]

    def generate(self, input_tensor, class_idx):
        self.model.zero_grad()
        output = self.model(input_tensor)
        output[0, class_idx].backward()

        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        heatmap = torch.sum(weights * self.activations, dim=1).squeeze()

        heatmap = np.maximum(heatmap.detach().cpu().numpy(), 0)
        heatmap /= (np.max(heatmap) + 1e-8)
        return heatmap

# ---------------- HEADER ----------------
st.title("🧠 NeuroScan AI")
st.caption("Brain Tumor Detection with Explainability")

ensemble = load_ensemble()

uploaded_file = st.file_uploader("Upload MRI Image", type=["jpg", "png", "jpeg"])

# ---------------- MAIN ----------------
if uploaded_file:
    img_raw = Image.open(uploaded_file).convert("RGB")
    img_pre = medical_preprocess(img_raw)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    # -------- INFERENCE --------
    all_probs = []

    with st.spinner("Running AI models..."):
        for name, model in ensemble.items():
            tensor = transform(img_pre).unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                out = model(tensor)
                probs = torch.softmax(out, dim=1).cpu().numpy()

            all_probs.append(probs)

    final_probs = np.mean(all_probs, axis=0).flatten()
    pred_idx = np.argmax(final_probs)
    confidence = final_probs[pred_idx] * 100

    # -------- LAYOUT --------
    col1, col2, col3 = st.columns(3)

    # Image
    with col1:
        st.subheader("Preprocessed MRI")
        st.image(img_pre, use_container_width=True)

    # GradCAM
    with col2:
        st.subheader("Grad-CAM")

        target_layer = ensemble["EfficientNet"].features[-1]
        cam = GradCAM(ensemble["EfficientNet"], target_layer)

        input_tensor = transform(img_pre).unsqueeze(0).to(DEVICE)
        heatmap = cam.generate(input_tensor, pred_idx)

        img_cv = np.array(img_pre.resize((224, 224)))
        heatmap = cv2.resize(heatmap, (224, 224))
        heatmap = np.uint8(255 * heatmap)

        heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(img_cv, 0.6, heatmap_color, 0.4, 0)

        st.image(overlay, use_container_width=True)

    # Prediction + Chart
    with col3:
        st.subheader("Prediction")

        st.metric("Diagnosis", CLASSES[pred_idx])
        st.metric("Confidence", f"{confidence:.2f}%")

        df_chart = pd.DataFrame({
            "Class": CLASSES,
            "Probability": final_probs
        })

        chart = alt.Chart(df_chart).mark_bar().encode(
            x=alt.X('Class', axis=alt.Axis(labelColor='black')),
            y=alt.Y('Probability', axis=alt.Axis(labelColor='black')),
            color=alt.value("#2563eb")
        ).configure_axis(
            labelColor='black'
        ).properties(background='white')

        st.altair_chart(chart, use_container_width=True)

    # -------- MODEL BREAKDOWN --------
    st.divider()
    st.subheader("Model Agreement")

    breakdown = []
    for i, name in enumerate(ensemble.keys()):
        probs = all_probs[i].flatten()
        breakdown.append({
            "Model": name,
            "Prediction": CLASSES[np.argmax(probs)],
            "Confidence (%)": round(np.max(probs)*100, 2)
        })

    df = pd.DataFrame(breakdown)
    st.dataframe(df, use_container_width=True)

    if len(set(df["Prediction"])) > 1:
        st.error("⚠️ Models disagree — review required.")
    else:
        st.success("✅ All models agree.")