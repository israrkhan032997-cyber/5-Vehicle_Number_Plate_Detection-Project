"""Number plate detection with a pretrained YOLOv9 model (no training needed)."""
import cv2
import numpy as np
from open_image_models import LicensePlateDetector

MODEL = "yolo-v9-t-640-license-plate-end2end"
Box = tuple[int, int, int, int]  # x1, y1, x2, y2


def load_detector() -> LicensePlateDetector:
    """Downloads the small ONNX model once, then works offline."""
    return LicensePlateDetector(detection_model=MODEL, conf_thresh=0.3)


def detect_plates(detector, image: np.ndarray) -> list[tuple[Box, float]]:
    """Return (box, confidence) for every plate in a BGR image, best first."""
    height, width = image.shape[:2]
    plates = []
    for found in detector.predict(image):
        b = found.bounding_box
        box = (max(b.x1, 0), max(b.y1, 0), min(b.x2, width), min(b.y2, height))
        if box[2] > box[0] and box[3] > box[1]:
            plates.append((box, float(found.confidence)))
    return sorted(plates, key=lambda p: p[1], reverse=True)


def crop_plate(image: np.ndarray, box: Box) -> np.ndarray:
    x1, y1, x2, y2 = box
    return image[y1:y2, x1:x2].copy()


def draw_boxes(image: np.ndarray, boxes: list[Box]) -> np.ndarray:
    output = image.copy()
    for number, (x1, y1, x2, y2) in enumerate(boxes, start=1):
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 220, 0), 3)
        cv2.putText(output, str(number), (x1, max(y1 - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 0), 2)
    return output
