# Aerial Object Classification & Detection (Bird vs. Drone)

An end-to-end Deep Learning & Computer Vision project that classifies aerial images into **Bird** or **Drone** using a Custom CNN and Transfer Learning (MobileNetV2 & ResNet50), performs optional real-time object detection with **YOLOv8**, and deploys the solution via **Streamlit**.

## Project Structure
- `Aerial_Object_Classification_Detection.ipynb` — Complete Colab notebook (EDA, Preprocessing, Augmentation, Custom CNN, MobileNetV2, ResNet50, Model Comparison, and YOLOv8).
- `app.py` — Interactive Streamlit web app for Bird/Drone classification and YOLOv8 bounding-box detection.
- `requirements.txt` — Python dependencies.

## How to Run the Streamlit App Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
