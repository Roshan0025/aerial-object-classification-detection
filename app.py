import os
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf

# Page Configuration
st.set_page_config(
    page_title="Aerial Object Classification & Detection",
    page_icon="🦅",
    layout="centered"
)

st.title("🦅 Aerial Object Classification & Detection 🚁")
st.markdown(
    "Upload an aerial image to classify it as a **Bird** or **Drone** using Deep Learning, "
    "and optionally run **YOLOv8** real-time object detection with bounding boxes."
)

# Sidebar Controls
st.sidebar.header("Model Settings")
mode = st.sidebar.radio(
    "Select Task:",
    ["Image Classification (Bird vs. Drone)", "Object Detection (YOLOv8)"]
)
conf_threshold = st.sidebar.slider("Confidence Threshold", 0.10, 0.95, 0.25, 0.05)

CLASSIFIER_PATH = "best_aerial_classifier.h5"
YOLO_PATH = "best_yolov8.pt"

@st.cache_resource
def load_classifier(path):
    return tf.keras.models.load_model(path)

@st.cache_resource
def load_yolo(path):
    from ultralytics import YOLO
    return YOLO(path)

uploaded_file = st.file_uploader("Upload an Aerial Image (.jpg, .jpeg, .png)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Aerial Image", use_container_width=True)

    if mode == "Image Classification (Bird vs. Drone)":
        if not os.path.exists(CLASSIFIER_PATH):
            st.error(
                f"Model file `{CLASSIFIER_PATH}` not found. "
                "Please run the training notebook and place `best_aerial_classifier.h5` in this folder."
            )
        else:
            with st.spinner("Running classification model..."):
                model = load_classifier(CLASSIFIER_PATH)
                img_resized = image.resize((224, 224))
                img_array = np.array(img_resized, dtype=np.float32) / 255.0
                img_batch = np.expand_dims(img_array, axis=0)

                prob_drone = float(model.predict(img_batch, verbose=0)[0][0])
                if prob_drone >= 0.5:
                    label = "Drone 🚁"
                    confidence = prob_drone * 100
                else:
                    label = "Bird 🦅"
                    confidence = (1.0 - prob_drone) * 100

            st.success(f"### Prediction: **{label}**")
            st.metric(label="Confidence Score", value=f"{confidence:.2f}%")
            st.progress(int(confidence))

    else:
        if not os.path.exists(YOLO_PATH):
            st.warning(
                f"YOLOv8 weights `{YOLO_PATH}` not found. "
                "Train the optional YOLOv8 section in the notebook and place `best_yolov8.pt` here."
            )
        else:
            with st.spinner("Running YOLOv8 Object Detection..."):
                yolo_model = load_yolo(YOLO_PATH)
                results = yolo_model.predict(image, conf=conf_threshold)
                annotated_img = results[0].plot()[:, :, ::-1]  # BGR to RGB

            st.image(annotated_img, caption="YOLOv8 Detection Output", use_container_width=True)
            boxes = results[0].boxes
            if len(boxes) == 0:
                st.info("No birds or drones detected above the selected confidence threshold.")
            else:
                st.write(f"**Detected Objects:** {len(boxes)}")
                for box in boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0]) * 100
                    cls_name = yolo_model.names[cls_id]
                    st.write(f"- **{cls_name}** ({conf:.2f}% confidence)")
