# streamlit_app.py
import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf
import cv2
import io

st.set_page_config(page_title="Multi-Disease X-ray Classifier", layout="wide")

# ---------------------------
# Configuration / constants
# ---------------------------
MODEL_PATH = "C:/Users/thiru/Downloads/final_multi_disease_model.h5" # change if your model filename differs
IMAGE_SIZE = (224, 224)
CLASSES = ['Normal', 'Pneumonia', 'TB', 'COVID']   # same order used during training

# ---------------------------
# Utilities
# ---------------------------
@st.cache(allow_output_mutation=True, show_spinner=True)
def load_model(path=MODEL_PATH):
    model = tf.keras.models.load_model(path, compile=False)
    return model

def preprocess_pil(img_pil):
    """PIL.Image -> (1, H, W, 3) normalized float32"""
    img = img_pil.convert("RGB").resize(IMAGE_SIZE)
    arr = np.array(img).astype(np.float32) / 255.0
    arr = np.expand_dims(arr, 0)
    return arr

def find_last_conv_layer(model):
    # find the last layer with 'conv' in layer.name
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D) or 'conv' in layer.name.lower():
            return layer.name
    # fallback
    raise ValueError("No convolutional layer found in the model.")

def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    """
    img_array: (1, H, W, 3), normalized floats
    returns heatmap resized to (H, W) floats 0..1
    """
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(last_conv_layer_name).output, model.output]
    )

    img_tensor = tf.convert_to_tensor(img_array)
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_tensor)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        loss = predictions[:, pred_index]

    # gradients of the output neuron (loss) wrt the conv layer output
    grads = tape.gradient(loss, conv_outputs)

    # vector of mean gradients for each channel
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]  # (H', W', C)
    pooled_grads = pooled_grads.numpy()

    # weight channels by corresponding gradients
    conv_outputs = conv_outputs.numpy()
    for i in range(pooled_grads.shape[0]):
        conv_outputs[:, :, i] *= pooled_grads[i]

    heatmap = np.sum(conv_outputs, axis=-1)
    heatmap = np.maximum(heatmap, 0)
    if np.max(heatmap) == 0:
        return np.zeros((img_array.shape[1], img_array.shape[2]))
    heatmap /= np.max(heatmap)

    # resize heatmap to original image size
    heatmap = cv2.resize(heatmap, (img_array.shape[2], img_array.shape[1]))
    return heatmap

def apply_heatmap_on_image(original_pil, heatmap, alpha=0.4):
    """
    original_pil: PIL RGB image already resized to IMAGE_SIZE
    heatmap: 2D array same HxW with 0..1
    returns overlay PIL image
    """
    img = np.array(original_pil).astype(np.uint8)  # H,W,3 RGB
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)  # BGR
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(img, 1 - alpha, heatmap_color, alpha, 0)
    return Image.fromarray(overlay)

# ---------------------------
# UI
# ---------------------------
st.title("🩺 Multi-Disease Chest X-ray Classifier with Grad-CAM")
st.markdown("Upload a chest X-ray (jpg/png). The model predicts disease and shows a Grad-CAM heatmap.")

col1, col2 = st.columns([1, 1])

with col1:
    uploaded = st.file_uploader("Upload X-ray image", type=["png", "jpg", "jpeg"])
    alpha = st.slider("Heatmap transparency (alpha)", 0.0, 1.0, 0.4, step=0.05)
    show_heatmap = st.checkbox("Show Grad-CAM heatmap", value=True)

with col2:
    st.markdown("**Model & Info**")
    st.write(f"Model file: `{MODEL_PATH}`")
    st.write(f"Image size used: {IMAGE_SIZE[0]}x{IMAGE_SIZE[1]}")

if uploaded is None:
    st.info("Upload an image to get a prediction.")
    st.stop()

# Read uploaded image
image_bytes = uploaded.read()
original_pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
display_pil = original_pil.copy().resize((400, 400))  # preview size
st.image(display_pil, caption="Uploaded X-ray (preview)", use_column_width=False)

# Load model
model = load_model(MODEL_PATH)

# Preprocess and predict
input_arr = preprocess_pil(original_pil)  # (1,H,W,3)
preds = model.predict(input_arr)[0]
top_idx = int(np.argmax(preds))
top_label = CLASSES[top_idx]
top_conf = float(preds[top_idx])

st.markdown(f"### Prediction: **{top_label}**  —  Confidence: **{top_conf:.3f}**")
st.markdown("**All class probabilities:**")
prob_df = {CLASSES[i]: float(preds[i]) for i in range(len(CLASSES))}
st.table(prob_df)

# Grad-CAM
if show_heatmap:
    try:
        # ensure the model's last conv accepts 3-channel inputs
        last_conv_name = find_last_conv_layer(model)
        heatmap = make_gradcam_heatmap(input_arr, model, last_conv_name, pred_index=top_idx)
        img_resized = original_pil.resize(IMAGE_SIZE)
        overlay_pil = apply_heatmap_on_image(img_resized, heatmap, alpha=alpha)

        st.image(overlay_pil, caption=f"Grad-CAM overlay (pred: {top_label})", use_column_width=False)
    except Exception as e:
        st.error("Grad-CAM failed: " + str(e))
        st.write("Attempting fallback: showing raw resized image.")
        st.image(original_pil.resize(IMAGE_SIZE))
