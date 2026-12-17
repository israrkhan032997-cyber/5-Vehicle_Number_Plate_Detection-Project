# Vehicle Number Plate Recognition System

Upload a vehicle photo; the app detects the plate, crops it and reads the number.
No model training, datasets or paid APIs.

## Setup (Windows, Python 3.10 to 3.12)
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py

On macOS/Linux activate with `source venv/bin/activate`.
The first run needs internet so EasyOCR can download its weights.

## How it works
1. Image input: fixes phone rotation.
2. Plate detection: pretrained YOLOv9 (open-image-models). Only plate regions are read.
3. OCR: fast-plate-ocr reads each plate; EasyOCR cross-checks it.
4. Output: number and crop on screen, saved to `outputs/` after you confirm.

## Structure
    app.py                    Streamlit interface
    utils/detection_utils.py  Plate detection and cropping
    utils/ocr_utils.py        Plate reading
    dataset/input_images/     Your test photos
    outputs/                  Saved crops and results

## Limitations
Blurry, dark, sharply angled or decorative plates may be missed or misread.

## Troubleshooting
- `streamlit` not recognised: run `python -m streamlit run app.py`.
- Install errors: make a fresh `venv` with Python 3.10 to 3.12.
