"""
Facial Emotion Detection — Flask Backend
Model: MobileNetV2 + Channel Attention  (best_model.weights.h5)
Face Detector: OpenCV DNN (res10 SSD, no extra installs needed)
"""

import os, sys, json, base64, urllib.request, warnings
warnings.filterwarnings("ignore")

import numpy as np
import cv2
from flask import Flask, request, jsonify
from flask_cors import CORS

# ── Keras / TF imports ─────────────────────────────────────
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2

# ── Constants (must match training) ───────────────────────
EMOTIONS   = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
N_CLASSES  = 7
TARGET     = 96

WEIGHTS_PATH  = os.path.join(os.path.dirname(__file__), 'best_model.weights.h5')
PROTO_PATH    = os.path.join(os.path.dirname(__file__), 'face_deploy.prototxt')
MODEL_PATH    = os.path.join(os.path.dirname(__file__), 'face_res10.caffemodel')

PROTO_URL  = 'https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt'
MODEL_URL  = 'https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel'

app = Flask(__name__)
CORS(app)
app = Flask(__name__, static_folder='../frontend/build', static_url_path='/')

# ── Download face-detector files if missing ────────────────
def ensure_face_models():
    for path, url in [(PROTO_PATH, PROTO_URL), (MODEL_PATH, MODEL_URL)]:
        if not os.path.exists(path):
            print(f"[INFO] Downloading {os.path.basename(path)} …")
            urllib.request.urlretrieve(url, path)
            print(f"[INFO] Done → {path}")

# ── Build emotion model (same architecture as training) ────
def channel_attention(x, ratio=8):
    channels = x.shape[-1]
    se = layers.GlobalAveragePooling2D()(x)
    se = layers.Dense(channels // ratio, activation='relu')(se)
    se = layers.Dense(channels, activation='sigmoid')(se)
    se = layers.Reshape((1, 1, channels))(se)
    return layers.Multiply()([x, se])

def build_model():
    inputs   = tf.keras.Input(shape=(TARGET, TARGET, 3))
    backbone = MobileNetV2(include_top=False, weights=None,
                           input_shape=(TARGET, TARGET, 3))
    backbone.trainable = False
    x = backbone(inputs, training=False)
    x = channel_attention(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(N_CLASSES, activation='softmax')(x)
    return Model(inputs=inputs, outputs=outputs, name='EmotionModel')

# ── Global model & face-net (loaded once at startup) ───────
emotion_model = None
face_net      = None

def load_resources():
    global emotion_model, face_net

    ensure_face_models()

    print("[INFO] Loading OpenCV DNN face detector …")
    face_net = cv2.dnn.readNetFromCaffe(PROTO_PATH, MODEL_PATH)
    print("[INFO] Face detector ready.")

    if not os.path.exists(WEIGHTS_PATH):
        print(f"[ERROR] Weights not found: {WEIGHTS_PATH}")
        print("[ERROR] Copy best_model.weights.h5 into the backend/ folder.")
        sys.exit(1)

    print("[INFO] Building emotion model …")
    emotion_model = build_model()
    emotion_model.load_weights(WEIGHTS_PATH)
    # warm-up
    _ = emotion_model.predict(np.zeros((1, TARGET, TARGET, 3), dtype='float32'), verbose=0)
    print("[INFO] Emotion model ready.")

# ── Helpers ────────────────────────────────────────────────
def detect_faces(frame_bgr, conf_thresh=0.40):
    h, w = frame_bgr.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(frame_bgr, (300, 300)), 1.0,
                                 (300, 300), (104.0, 177.0, 123.0))
    face_net.setInput(blob)
    dets = face_net.forward()
    boxes = []
    for i in range(dets.shape[2]):
        conf = float(dets[0, 0, i, 2])
        if conf < conf_thresh:
            continue
        x1 = int(dets[0, 0, i, 3] * w);  y1 = int(dets[0, 0, i, 4] * h)
        x2 = int(dets[0, 0, i, 5] * w);  y2 = int(dets[0, 0, i, 6] * h)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        bw, bh = x2 - x1, y2 - y1
        if bw > 10 and bh > 10:
            boxes.append({'x': x1, 'y': y1, 'w': bw, 'h': bh, 'confidence': round(conf, 3)})
    boxes.sort(key=lambda b: b['w'] * b['h'], reverse=True)
    return boxes

def preprocess(face_rgb):
    img = cv2.resize(face_rgb, (TARGET, TARGET)).astype('float32') / 255.0
    return img[np.newaxis]

def draw_annotated(frame_bgr, faces, preds):
    COLORS = {
        0: (0,0,220), 1: (128,0,128), 2: (0,165,255),
        3: (0,200,0), 4: (180,0,0),   5: (0,220,255), 6: (180,180,180)
    }
    out = frame_bgr.copy()
    for face, pred in zip(faces, preds):
        x, y, w, h = face['x'], face['y'], face['w'], face['h']
        emo_idx = int(np.argmax(pred))
        conf    = float(np.max(pred))
        color   = COLORS[emo_idx]
        cv2.rectangle(out, (x, y), (x+w, y+h), color, 2)
        label = f"{EMOTIONS[emo_idx]} {conf*100:.0f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.rectangle(out, (x, y - th - 10), (x + tw + 6, y), color, -1)
        cv2.putText(out, label, (x+3, y-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2)
    return out

# ── Routes ─────────────────────────────────────────────────
@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'emotions': EMOTIONS})

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files and 'image_b64' not in request.json:
        return jsonify({'error': 'No image provided'}), 400

    # Accept multipart file OR base64 JSON
    if 'image' in request.files:
        file_bytes = np.frombuffer(request.files['image'].read(), np.uint8)
    else:
        data = request.json['image_b64']
        if ',' in data:
            data = data.split(',', 1)[1]
        file_bytes = np.frombuffer(base64.b64decode(data), np.uint8)

    frame_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if frame_bgr is None:
        return jsonify({'error': 'Could not decode image'}), 400

    conf_thresh = float(request.args.get('conf', 0.40))
    faces = detect_faces(frame_bgr, conf_thresh)

    if not faces:
        return jsonify({'faces': [], 'annotated_image': None,
                        'message': 'No face detected'})

    preds = []
    for face in faces:
        x, y, w, h = face['x'], face['y'], face['w'], face['h']
        face_rgb = cv2.cvtColor(frame_bgr[y:y+h, x:x+w], cv2.COLOR_BGR2RGB)
        pred = emotion_model.predict(preprocess(face_rgb), verbose=0)[0]
        preds.append(pred.tolist())

    # Build annotated image (base64 JPEG)
    annotated = draw_annotated(frame_bgr, faces, [np.array(p) for p in preds])
    _, buf = cv2.imencode('.jpg', annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    annotated_b64 = 'data:image/jpeg;base64,' + base64.b64encode(buf).decode()

    results = []
    for face, pred in zip(faces, preds):
        emo_idx = int(np.argmax(pred))
        results.append({
            'face_box':   face,
            'emotion':    EMOTIONS[emo_idx],
            'confidence': round(float(np.max(pred)) * 100, 1),
            'all_probs':  {EMOTIONS[i]: round(float(p) * 100, 2) for i, p in enumerate(pred)}
        })

    return jsonify({'faces': results, 'annotated_image': annotated_b64})

# ── Entry point ────────────────────────────────────────────
if __name__ == '__main__':
    load_resources()
    print("[INFO] Server running at http://localhost:5000")
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
    
@app.route('/', defaults={'path': ''})
@app.route('/<path:path>')
def serve_frontend(path):
    if path and os.path.exists(os.path.join(app.static_folder, path)):
        return app.send_static_file(path)
    return app.send_static_file('index.html')
