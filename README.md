# Vehicle Number Plate Recognition System

A web app that finds the number plate in a vehicle photo and reads the number.
It helps parking areas, toll booths and security gates record vehicles without typing each number by hand.

## Live Demo
https://vehiclenumberplatedetection-project-8pdvuhsg6t2ge3eubamh5v.streamlit.app/

## Screenshot
![App output showing the detected plate BAJ 735](screenshots/app_output.png)

## Features
1. Detects one or more number plates in a photo.
2. Shows the cropped plate with detection and reading scores.
3. Cross checks the reading with EasyOCR.
4. Lets you correct the number before saving it to `outputs/results.csv`.

## Tech Stack
1. Language: Python
2. Interface: Streamlit
3. Plate detection: pretrained YOLOv9 model from `open-image-models`
4. Plate reading: `fast-plate-ocr`, with EasyOCR as a second check
5. Image processing: OpenCV, NumPy, Pillow
6. Model runtime: ONNX Runtime

## Getting Started
Use Python 3.10 to 3.12.

1. Clone the repository:
```
git clone https://github.com/israrkhan032997-cyber/Vehicle_Number_Plate_Detection-Project.git
cd Vehicle_Number_Plate_Detection-Project
```
2. Create and activate a virtual environment (Windows):
```
python -m venv venv
venv\Scripts\activate
```
On macOS or Linux, run `source venv/bin/activate` to activate it.

3. Install the requirements:
```
pip install -r requirements.txt
```
4. Start the app:
```
streamlit run app.py
```
The first run needs internet to download the models.

## Environment Variables
This project needs no environment variables or API keys.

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
Blurry, dark, sharply angled or decorative plates may be missed or misread.
Files saved on the live demo are temporary and can be lost when the app restarts.
