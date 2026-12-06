import numpy as np
import tensorflow as tf
import streamlit as st
import matplotlib
from PIL import Image

# ------------------------------------------------------------------
# IMPORTANT: this order must match the class order printed in Colab
# (print(class_names) after loading the dataset).
# ------------------------------------------------------------------
CLASS_NAMES = ["Mild_Demented", "Moderate_Demented", "Non_Demented", "Very_Mild_Demented"]
PRETTY = {
    "Mild_Demented": "Mild Demented",
    "Moderate_Demented": "Moderate Demented",
    "Non_Demented": "Non-Demented",
    "Very_Mild_Demented": "Very Mild Demented",
}
MODEL_PATH = "alzheimer_effnetb0.keras"
IMG_SIZE = (224, 224)
LOW_CONF = 0.60

st.set_page_config(page_title="Alzheimer's MRI Classifier", page_icon="🧠", layout="wide")


@st.cache_resource
def load_everything():
    model = tf.keras.models.load_model(MODEL_PATH)
    base = next(l for l in model.layers if "efficientnet" in l.name)
    conv_model = tf.keras.Model(base.input, base.get_layer("top_activation").output)
    head_layers = model.layers[model.layers.index(base) + 1:]
    return conv_model, head_layers


conv_model, head_layers = load_everything()
jet = matplotlib.colormaps["jet"]


def preprocess(pil_img):
    img = np.array(pil_img.convert("RGB"), dtype="float32")
    # training images were 128x128 upsampled to 224x224; mimic that
    img = tf.image.resize(img, (128, 128)).numpy()
    img = tf.image.resize(img, IMG_SIZE).numpy()
    return img


def looks_like_mri(pil_img):
    """Cheap sanity filter: MRI slices are (near-)grayscale with a dark background."""
    arr = np.array(pil_img.convert("RGB"), dtype="float32")
    color_spread = np.abs(arr[..., 0] - arr[..., 1]).mean() + np.abs(arr[..., 1] - arr[..., 2]).mean()
    dark_fraction = (arr.mean(axis=2) < 30).mean()
    return color_spread < 12 and dark_fraction > 0.10


def gradcam(img):
    x = tf.convert_to_tensor(img[None], tf.float32)
    with tf.GradientTape() as tape:
        conv_out = conv_model(x, training=False)
        tape.watch(conv_out)
        h = conv_out
        for layer in head_layers:
            h = layer(h, training=False)
        class_idx = int(tf.argmax(h[0]))
        score = h[:, class_idx]
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.reduce_sum(conv_out * weights[:, None, None, :], axis=-1)[0]
    cam = tf.nn.relu(cam)
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return cam.numpy(), class_idx, h[0].numpy()


def overlay(img, cam, alpha=0.4):
    cam_big = tf.image.resize(cam[..., None], IMG_SIZE).numpy()[..., 0]
    heat = jet(cam_big)[..., :3] * 255
    return np.clip((1 - alpha) * img + alpha * heat, 0, 255).astype("uint8")


# ----------------------------- UI -----------------------------
st.title("🧠 Alzheimer's MRI Classifier")
st.caption(
    "EfficientNetB0 (fine-tuned) with Grad-CAM explainability. "
    "Red areas in the heatmap influenced the prediction most."
)
st.warning(
    "**Educational demo only. Not a medical diagnosis tool.** Accuracy was measured on a public "
    "dataset where slices from the same patients may appear in both training and test sets, "
    "so reported performance is likely optimistic."
)

file = st.file_uploader("Upload a brain MRI image", type=["png", "jpg", "jpeg"])

if file is not None:
    pil_img = Image.open(file)
    if not looks_like_mri(pil_img):
        st.error(
            "This doesn't look like a brain MRI slice (MRI scans are grayscale with a dark "
            "background). The model was only trained on MRI images and would give a meaningless "
            "prediction for other pictures, so no prediction was made."
        )
        st.image(pil_img, width=250)
        st.stop()
    img = preprocess(pil_img)
    with st.spinner("Analyzing..."):
        cam, idx, probs = gradcam(img)

    pred = PRETTY[CLASS_NAMES[idx]]
    conf = float(probs[idx])

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Uploaded image")
        st.image(img.astype("uint8"), use_container_width=True)
    with col2:
        st.subheader("Grad-CAM heatmap")
        st.image(overlay(img, cam), use_container_width=True)

    st.subheader(f"Prediction: {pred} ({conf:.0%} confidence)")
    if conf < LOW_CONF:
        st.error("Low confidence. The model is unsure, so treat this result with extra caution.")

    st.write("**Class probabilities**")
    for name, p in zip(CLASS_NAMES, probs):
        st.progress(float(p), text=f"{PRETTY[name]}: {p:.1%}")
else:
    st.info("Upload an MRI image (PNG or JPG) to get started.")
