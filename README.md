<div align="center">

# Vehicle Number Plate Recognition System

**Find the number plate in a vehicle photo and read it automatically.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://vehiclenumberplatedetection-project-8pdvuhsg6t2ge3eubamh5v.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white)
![YOLOv9](https://img.shields.io/badge/Detection-YOLOv9-00A67E)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)

<br>

<a href="https://vehiclenumberplatedetection-project-8pdvuhsg6t2ge3eubamh5v.streamlit.app/">
  <img src="screenshots/app.png" alt="Vehicle Number Plate Recognition System: detected plate, cropped plate, scores and editable plate number" width="900">
</a>

<sub>The app detects the plate, shows the cropped plate with detection and reading scores, cross-checks the reading and lets you correct it before saving.</sub>

<br><br>

**[Try the live demo](https://vehiclenumberplatedetection-project-8pdvuhsg6t2ge3eubamh5v.streamlit.app/)**

</div>

---

## Overview

Parking areas, toll booths and security gates often record vehicles by typing each number by hand. This web app does that step automatically: upload a vehicle photo, and it finds the plate, reads the number and lets you confirm it before saving.

## Features

- Detects one or more number plates in a single photo.
- Shows the cropped plate together with detection and reading scores.
- Cross-checks every reading with a second OCR engine (EasyOCR).
- Lets you correct the number before saving it to `outputs/results.csv`.

## How It Works

1. **Detect.** A pretrained YOLOv9 model finds the plate and the app crops it.
2. **Read.** `fast-plate-ocr` reads the characters on the cropped plate.
3. **Cross-check.** EasyOCR reads the same plate, and the app reports whether both readings match.
4. **Confirm.** You review or edit the number, then save it to a CSV file.

## Tech Stack

| Area | Tools |
| --- | --- |
| Language | Python |
| Interface | Streamlit |
| Plate detection | Pretrained YOLOv9 model from `open-image-models` |
| Plate reading | `fast-plate-ocr`, with EasyOCR as a second check |
| Image processing | OpenCV, NumPy, Pillow |
| Model runtime | ONNX Runtime |

## Getting Started

Use Python 3.10 to 3.12.

1. Clone the repository:
   ```bash
   git clone https://github.com/israrkhan032997-cyber/Vehicle_Number_Plate_Detection-Project.git
   cd Vehicle_Number_Plate_Detection-Project
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate          # Windows
   source venv/bin/activate       # macOS / Linux
   ```
3. Install the requirements:
   ```bash
   pip install -r requirements.txt
   ```
4. Start the app:
   ```bash
   streamlit run app.py
   ```

The first run needs internet to download the models.

## Environment Variables

None. This project needs no environment variables or API keys.

## Project Structure

```
app.py                    Streamlit interface
utils/detection_utils.py  Plate detection and cropping
utils/ocr_utils.py        Plate reading
dataset/input_images/     Test photos
outputs/                  Saved plate crops and results
screenshots/              Images used in this README
requirements.txt          Python packages
```

## Limitations

- Blurry, dark, sharply angled or decorative plates may be missed or misread.
- Files saved on the live demo are temporary and can be lost when the app restarts.

## Author

**Israr Khan Sherani**, AI Engineer. [GitHub](https://github.com/israrkhan032997-cyber)
