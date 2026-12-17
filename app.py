"""Vehicle Number Plate Recognition System (Streamlit)."""
import csv
import html
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from utils.detection_utils import crop_plate, detect_plates, draw_boxes, load_detector
from utils.ocr_utils import easyocr_agrees, load_easyocr, load_recognizer, read_plate

OUTPUT_DIR = Path(__file__).parent / "outputs"

st.set_page_config(page_title="Number Plate Recognition", page_icon="🚘", layout="wide")
st.markdown("""<style>
.plate {display:inline-block; background:#FFD84D; color:#111; border:4px solid #111;
  border-radius:10px; padding:10px 28px; font:700 2.6rem 'Arial Narrow', Arial, sans-serif;
  letter-spacing:.12em;}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading models (the first run downloads them)...")
def get_models():
    return load_detector(), load_recognizer(), load_easyocr()


def to_bgr(file) -> np.ndarray:
    """Open an upload, respecting the rotation stored by phone cameras."""
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def recognise(image: np.ndarray) -> list[dict]:
    """Detect every plate, then read only what is inside each plate box."""
    detector, recognizer, reader = get_models()
    results = []
    for box, score in detect_plates(detector, image):
        plate = crop_plate(image, box)
        text, confidence = read_plate(recognizer, plate)
        results.append(dict(box=box, plate=plate, text=text, detection=score,
                            confidence=confidence,
                            agrees=easyocr_agrees(reader, plate, text) if text else None))
    return results


def save_result(result: dict, source: str) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    cv2.imwrite(str(OUTPUT_DIR / f"plate_{stamp}.png"), result["plate"])
    log = OUTPUT_DIR / "results.csv"
    is_new = not log.exists()
    with log.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if is_new:
            writer.writerow(["time", "source_file", "plate_text", "confidence"])
        writer.writerow([stamp, source, result["text"], f"{result['confidence']:.2f}"])


st.title("Vehicle number plate recognition")
st.write("Upload a clear photo of a vehicle to find its plate and read the number.")
upload = st.file_uploader("Vehicle image", type=["jpg", "jpeg", "png", "bmp", "webp"])

if upload is None:
    st.info("Use a well-lit front or rear photo where the plate is clearly visible.")
    st.stop()

try:
    image = to_bgr(upload)
except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
    st.error("This file could not be opened. Upload a valid JPG, PNG, BMP or WEBP image.")
    st.stop()

# Cache per upload so button clicks do not run the models again.
if st.session_state.get("file_id") != upload.file_id:
    try:
        with st.spinner("Reading the plate..."):
            results = recognise(image)
    except Exception as error:
        st.error(f"Processing failed: {error}")
        st.stop()
    st.session_state.update(file_id=upload.file_id, results=results)

results = st.session_state["results"]
left, right = st.columns([3, 2], gap="large")

with left:
    shown = draw_boxes(image, [r["box"] for r in results])
    st.image(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB), caption=upload.name)

with right:
    if not results:
        st.warning("No number plate found. Try a closer, sharper photo.")
    for number, result in enumerate(results, start=1):
        st.subheader(f"Plate {number}")
        st.markdown(f'<div class="plate">{html.escape(result["text"] or "Unreadable")}</div>',
                    unsafe_allow_html=True)
        st.image(cv2.cvtColor(result["plate"], cv2.COLOR_BGR2RGB), width=260)
        st.write(f"Detection {result['detection']:.0%}, reading {result['confidence']:.0%}")
        if result["agrees"]:
            st.success("EasyOCR cross-check matches.")
        elif result["confidence"] < 0.8:
            st.warning("Not certain. Compare with the crop and correct it below.")
        elif result["agrees"] is False:
            st.info("EasyOCR read it differently. Check the crop before saving.")
        final = st.text_input("Plate number", result["text"],
                              key=f"text_{upload.file_id}_{number}").strip().upper()
        if st.button("Confirm and save", key=f"save_{upload.file_id}_{number}",
                     type="primary", disabled=not final):
            save_result({**result, "text": final}, upload.name)
            st.success(f"Saved {final}")
