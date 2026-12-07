"""Traffic Light Detection with pretrained YOLO11n and Streamlit.

Run locally:
    python -m streamlit run app.py

The pretrained YOLO11n weights are downloaded automatically on first use.
This app detects traffic-light *objects*, not red/yellow/green signal states.
"""

from io import BytesIO

import streamlit as st
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO


MODEL_WEIGHTS = "yolo11n.pt"
TRAFFIC_LIGHT_CLASS_ID = 9  # COCO detection class index


st.set_page_config(
    page_title="Traffic Light Detection | YOLO11n",
    page_icon="🚦",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading the YOLO11n model...")
def load_model() -> YOLO:
    """Load the COCO-pretrained model once per app process."""
    return YOLO(MODEL_WEIGHTS)


def load_rgb_image(source) -> Image.Image:
    """Read Streamlit's uploaded/captured file into a PIL RGB image."""
    return Image.open(source).convert("RGB")


st.title("🚦 Traffic Light Detection")
st.write(
    "Detect **traffic lights** in images using a pretrained **YOLO11n** "
    "object-detection model. Upload a photo or capture one with your camera."
)

with st.sidebar:
    st.header("Detection settings")
    confidence = st.slider(
        "Minimum confidence",
        min_value=0.10,
        max_value=0.90,
        value=0.25,
        step=0.05,
        help="Lower values can find more objects but may increase false positives.",
    )
    st.divider()
    st.markdown("**Model:** YOLO11n (COCO-pretrained)")
    st.markdown("**Target class:** `traffic light` (COCO class `9`)")
    st.caption("This model finds traffic-light objects; it does not classify their colors.")

input_method = st.radio(
    "Select input method",
    ["Upload image", "Take camera picture"],
    horizontal=True,
)

if input_method == "Upload image":
    source = st.file_uploader(
        "Choose a traffic-light photo",
        type=["jpg", "jpeg", "png", "webp"],
        help="For reliable results, use a clear photo where the traffic light is visible.",
    )
else:
    source = st.camera_input("Take a photo")

if source is None:
    st.info("Upload an image or take a photo to start detection.")
    st.stop()

try:
    original_image = load_rgb_image(source)
except (UnidentifiedImageError, OSError, ValueError):
    st.error("Could not open this image. Try a different JPG, PNG, or WEBP file.")
    st.stop()

try:
    model = load_model()
    with st.spinner("Detecting traffic lights..."):
        # Limit the model output to COCO class 9 (traffic light).
        predictions = model.predict(
            source=original_image,
            classes=[TRAFFIC_LIGHT_CLASS_ID],
            conf=confidence,
            imgsz=640,
            device="cpu",  # Works on local machines and free CPU-only hosts.
            verbose=False,
        )
    result = predictions[0]
    annotated_image = result.plot(pil=True)  # Correct RGB PIL output.
    boxes = result.boxes
    detection_count = len(boxes) if boxes is not None else 0
except Exception as exc:
    st.error("Detection could not be completed. See the error below.")
    st.exception(exc)
    st.stop()

left, right = st.columns(2)
with left:
    st.subheader("Original image")
    st.image(original_image, use_container_width=True)
with right:
    st.subheader("YOLO detection result")
    st.image(annotated_image, use_container_width=True)

st.metric("Traffic lights detected", detection_count)

if detection_count:
    scores = boxes.conf.cpu().tolist()
    st.write("**Detection confidence:**")
    for index, score in enumerate(scores, start=1):
        st.write(f"Traffic light {index}: **{score:.1%}**")
else:
    st.warning(
        "No traffic light was detected above the selected confidence threshold. "
        "Try a clearer image or decrease the confidence threshold."
    )

buffer = BytesIO()
annotated_image.save(buffer, format="PNG")
st.download_button(
    label="Download detected image",
    data=buffer.getvalue(),
    file_name="traffic_light_detection.png",
    mime="image/png",
)

with st.expander("How this project works"):
    st.markdown(
        "1. The user uploads an image or takes a picture.\n"
        "2. Streamlit sends the image to the YOLO11n model running on the server.\n"
        "3. YOLO predicts bounding boxes and confidence scores.\n"
        "4. Predictions are filtered to COCO class 9 (traffic light).\n"
        "5. Streamlit displays the results and allows downloading the annotated image."
    )
