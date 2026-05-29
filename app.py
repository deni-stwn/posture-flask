"""
Flask backend untuk Sistem Deteksi Postur Duduk.
Menggunakan native browser webcam via JavaScript getUserMedia.

Skripsi: Nurazizah Zahra | Universitas Nusa Putra
"""

from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from ultralytics import YOLO
import cv2
import numpy as np
import base64
import os
from pathlib import Path
from posture_analyzer import classify_posture, ANGLE_RANGES


# ==================== SETUP FLASK ====================
app = Flask(__name__, template_folder='templates', static_folder='static')
CORS(app)

# ==================== LOAD MODEL ====================
print("Loading YOLOv8n-Pose model...")
MODEL_PATH = Path("models/best_model.pt")
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model tidak ditemukan: {MODEL_PATH}")

model = YOLO(str(MODEL_PATH))
print("Model siap.")


def _empty_posture():
    return {
        'class': 'no_person',
        'angles': {},
        'feedback': 'Tidak ada orang terdeteksi',
        'overall_status': 'neutral'
    }


def _extract_detection(result, img_width, img_height, source='original', was_flipped=False):
    if result.keypoints is None or len(result.keypoints.data) == 0:
        return _empty_posture(), None, -1.0

    kpts = result.keypoints.data[0].cpu().numpy()
    kpts = kpts.copy()

    box_xyxy = None
    predicted_class = None
    predicted_conf = None
    if result.boxes is not None and len(result.boxes) > 0:
        predicted_class = int(result.boxes.cls[0].cpu().numpy())
        predicted_conf = float(result.boxes.conf[0].cpu().numpy())
        box_xyxy = result.boxes.xyxy[0].cpu().numpy().astype(float)

    if was_flipped:
        kpts[:, 0] = img_width - kpts[:, 0]
        if box_xyxy is not None:
            x1, y1, x2, y2 = box_xyxy
            box_xyxy = np.array([img_width - x2, y1, img_width - x1, y2], dtype=float)

    keypoint_conf = kpts[:, 2] if kpts.shape[1] >= 3 else np.array([])
    visible_count = int(np.sum(keypoint_conf >= 0.15))
    avg_keypoint_conf = float(np.mean(keypoint_conf)) if keypoint_conf.size else 0.0
    box_score = predicted_conf if predicted_conf is not None else 0.0
    score = visible_count + avg_keypoint_conf + box_score

    posture_info = classify_posture(kpts, model_predicted_class=predicted_class)
    detection_info = {
        'class_name': model.names[predicted_class] if predicted_class is not None else posture_info['class'],
        'confidence': round(predicted_conf, 3) if predicted_conf is not None else None,
        'box': [round(float(v), 1) for v in box_xyxy] if box_xyxy is not None else None,
        'keypoints': [
            [round(float(point[0]), 1), round(float(point[1]), 1), round(float(point[2]), 3)]
            for point in kpts
        ],
        'image_size': {
            'width': int(img_width),
            'height': int(img_height)
        },
        'source': source,
        'visible_keypoints': visible_count,
        'avg_keypoint_confidence': round(avg_keypoint_conf, 3)
    }

    return posture_info, detection_info, score


def _detect_best_orientation(img, conf, flip_check=False):
    results = model(img, conf=conf, verbose=False)
    result = results[0]
    img_height, img_width = img.shape[:2]

    posture_info, detection_info, score = _extract_detection(
        result, img_width, img_height, source='original', was_flipped=False
    )

    if not flip_check:
        return result, posture_info, detection_info

    flipped_img = cv2.flip(img, 1)
    flipped_result = model(flipped_img, conf=conf, verbose=False)[0]
    flipped_posture, flipped_detection, flipped_score = _extract_detection(
        flipped_result, img_width, img_height, source='flip_check', was_flipped=True
    )

    if flipped_score > score:
        return result, flipped_posture, flipped_detection

    return result, posture_info, detection_info


# ==================== ROUTES ====================

@app.route('/')
def index():
    """Halaman utama."""
    return render_template('index.html')


@app.route('/api/health', methods=['GET'])
def health():
    """Endpoint untuk cek server."""
    return jsonify({
        'status': 'ok',
        'model': 'YOLOv8n-Pose',
        'keypoints': 4
    })


@app.route('/api/ranges', methods=['GET'])
def get_ranges():
    """Kirim range sudut ergonomis ke frontend."""
    return jsonify(ANGLE_RANGES)


@app.route('/api/detect', methods=['POST'])
def detect():
    """
    Endpoint deteksi postur.

    Request: { "image": "data:image/jpeg;base64,...", "conf": 0.5 }
    Response: {
      "success": true,
      "posture": {...},
      "annotated_image": "data:image/jpeg;base64,..."
    }
    """
    try:
        data = request.get_json()
        if 'image' not in data:
            return jsonify({'success': False, 'error': 'No image provided'}), 400

        conf = float(data.get('conf', 0.5))

        # Decode base64 → numpy image
        img_b64 = data['image']
        if ',' in img_b64:
            img_b64 = img_b64.split(',')[1]

        img_bytes = base64.b64decode(img_b64)
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            return jsonify({'success': False, 'error': 'Invalid image'}), 400

        flip_check = bool(data.get('flip_check', not data.get('annotated', True)))
        result, posture_info, detection_info = _detect_best_orientation(img, conf, flip_check)

        annotated_image = None
        if data.get('annotated', True):
            annotated = result.plot()
            _, buffer = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
            annotated_b64 = base64.b64encode(buffer).decode('utf-8')
            annotated_image = f'data:image/jpeg;base64,{annotated_b64}'

        return jsonify({
            'success': True,
            'posture': posture_info,
            'detection': detection_info,
            'annotated_image': annotated_image
        })

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


# ==================== RUN ====================
if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("Server berjalan di: http://localhost:5001")
    print("Buka browser dan izinkan akses webcam")
    print("=" * 60 + "\n")
    app.run(host='0.0.0.0', port=5001, debug=False)
