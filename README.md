# Facial Emotion Recognition

Real-time facial emotion detection system using **Deep Learning** and **Computer Vision**, served via a **Flask REST API**. Detects faces in an image and classifies each into one of 7 emotions using a custom CNN built on **MobileNetV2** with a **Channel Attention** mechanism.

## Features
- Multi-face detection with per-face emotion classification
- 7 emotion classes: Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral
- Transfer learning (MobileNetV2) + Channel Attention for improved accuracy
- REST API — supports file upload and Base64 JSON input
- Returns bounding boxes, confidence scores, and annotated output image
- Auto-downloads face detection model on first run

## Tech Stack
**Language:** Python | **DL Frameworks:** TensorFlow, Keras | **CV:** OpenCV (DNN) | **Backend:** Flask, Flask-CORS | **Architecture:** MobileNetV2, CNN, Attention Mechanism | **Other:** NumPy, REST API, JSON

## Architecture
- **Face Detection:** OpenCV DNN — SSD (ResNet-10 backbone)
- **Backbone:** MobileNetV2 (frozen, pre-trained)
- **Attention:** Channel Attention (Squeeze-and-Excitation style)
- **Classifier Head:** Dense(256) → BatchNorm → Dropout → Dense(128) → BatchNorm → Dropout → Dense(7, softmax)
- **Input:** 96×96 RGB face crops

## API Endpoints

**`GET /health`** — Returns API status and supported emotion classes

**`POST /predict`** — Accepts `image` (multipart) or `image_b64` (JSON), optional `?conf=0.40` param
```json
{
  "faces": [
    {
      "face_box": {"x": 0, "y": 0, "w": 0, "h": 0, "confidence": 0.98},
      "emotion": "happy",
      "confidence": 92.4,
      "all_probs": {"happy": 92.4, "sad": 1.1, "...": "..."}
    }
  ],
  "annotated_image": "data:image/jpeg;base64,..."
}
```

## Installation & Usage
```bash
git clone https://github.com/repatijaswanth/FacialEmotionRecognition.git
cd FacialEmotionRecognition
pip install -r requirements.txt
python app.py
```
Place `best_model.weights.h5` in the project root before running. Server starts at `http://localhost:5000`.

```bash
curl -X POST http://localhost:5000/predict -F "image=@sample.jpg"
```

## Dependencies
flask>=3.0.0
flask-cors>=4.0.0
tensorflow>=2.16.0
numpy>=1.24.0
opencv-python>=4.8.0
## Skills Demonstrated
Deep Learning · CNN · Transfer Learning · Attention Mechanisms · Computer Vision · REST API Development · Flask · TensorFlow/Keras · OpenCV · Model Deployment

## Author
**Repati Jaswanth** — B.Tech CSE, SASTRA University
[GitHub](https://github.com/repatijaswanth) · [LinkedIn](https://linkedin.com/in/repati-jaswanth)

## License
MIT License
