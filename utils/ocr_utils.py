"""Plate reading: a plate-specific OCR model, cross-checked with EasyOCR."""
import re

import cv2
import numpy as np
from fast_plate_ocr import LicensePlateRecognizer

MODEL = "cct-s-v1-global-model"


def load_recognizer() -> LicensePlateRecognizer:
    return LicensePlateRecognizer(MODEL)


def load_easyocr():
    """Second opinion. Returns None if EasyOCR cannot be loaded."""
    try:
        import easyocr
        return easyocr.Reader(["en"], gpu=False)
    except Exception:
        return None


def compact(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def pretty(text: str) -> str:
    """Add a space between letters and digits without changing any character."""
    return re.sub(r"(?<=[A-Z])(?=\d)|(?<=\d)(?=[A-Z])", " ", compact(text))


def read_plate(recognizer, plate: np.ndarray) -> tuple[str, float]:
    """Return (text, confidence of the least certain character)."""
    if recognizer.config.image_color_mode == "rgb":
        source = cv2.cvtColor(plate, cv2.COLOR_BGR2RGB)
    else:
        source = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    prediction = recognizer.run(source, return_confidence=True)[0]
    text = compact(prediction.plate)
    if not text:
        return "", 0.0
    return pretty(text), float(np.min(prediction.char_probs[:len(text)]))


def easyocr_agrees(reader, plate: np.ndarray, text: str) -> bool | None:
    """True/False if EasyOCR could check the reading, otherwise None."""
    if reader is None:
        return None
    big = cv2.resize(plate, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    try:
        words = reader.readtext(big, detail=0)
    except Exception:
        return None
    return compact(text) in compact("".join(words))
