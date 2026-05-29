"""
Modul analisis postur duduk untuk model 4-keypoint custom.

Urutan keypoint (sesuai anotasi model):
    Index 0: punggung bawah / back bawah
    Index 1: bahu
    Index 2: kepala/leher
    Index 3: punggung
"""

import numpy as np


# Index keypoint (sesuai urutan anotasi model)
KP_HEAD = 2
KP_SHOULDER = 1
KP_BACK = 3
KP_LOWER_BACK = 0
MIN_KEYPOINT_VISIBILITY = 0.15


# ==================== RANGE SUDUT ERGONOMIS ====================
ANGLE_RANGES = {
    'neck': {
        'name': 'Kepala-Leher',
        'good_max': 20,
        'warning_max': 30,
        'bad_min': 30,
        'optimal_range': '0° - 20°',
        'unit': '°',
        'description': 'Kemiringan titik 2-1 terhadap garis vertikal'
    },
    'neck_back': {
        'name': 'Leher-Punggung',
        'good_min': 160,
        'good_max': 180,
        'warning_offset': 10,
        'optimal_range': '160° - 180°',
        'unit': '°',
        'description': 'Sudut titik 2-1-3'
    },
    'back': {
        'name': 'Punggung',
        'good_max': 20,
        'warning_max': 30,
        'bad_min': 30,
        'optimal_range': '0° - 20°',
        'unit': '°',
        'description': 'Kemiringan titik 1-0 terhadap garis vertikal'
    },
    'back_curve': {
        'name': 'Lengkung Punggung',
        'good_min': 160,
        'good_max': 180,
        'warning_offset': 10,
        'optimal_range': '160° - 180°',
        'unit': '°',
        'description': 'Sudut titik 1-3-0'
    }
}


def calculate_angle(p1, p2, p3):
    """Hitung sudut di p2 dibentuk vektor p1->p2 dan p3->p2."""
    p1 = np.array(p1, dtype=float)
    p2 = np.array(p2, dtype=float)
    p3 = np.array(p3, dtype=float)

    v1 = p1 - p2
    v2 = p3 - p2

    norm = np.linalg.norm(v1) * np.linalg.norm(v2)
    if norm < 1e-6:
        return 0.0

    cosine = np.dot(v1, v2) / norm
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def calculate_vertical_angle(point_top, point_bottom):
    """Hitung kemiringan garis vs sumbu vertikal."""
    dx = point_top[0] - point_bottom[0]
    dy = point_bottom[1] - point_top[1]
    return float(np.degrees(np.arctan2(abs(dx), abs(dy))))


def is_visible(point):
    """Cek apakah keypoint cukup terlihat untuk dipakai menghitung sudut."""
    return point is not None and len(point) >= 3 and point[2] >= MIN_KEYPOINT_VISIBILITY


def make_angle_result(angle_name, angle_value):
    """Bentuk payload sudut yang konsisten untuk frontend."""
    return {
        'value': round(angle_value, 1),
        'status': get_angle_status(angle_name, angle_value),
        'config': ANGLE_RANGES[angle_name]
    }


def get_angle_status(angle_name, angle_value):
    """Tentukan status (good/warning/bad) untuk satu sudut."""
    if angle_name not in ANGLE_RANGES:
        return None

    config = ANGLE_RANGES[angle_name]

    if 'good_min' in config and 'good_max' in config:
        good_min = config['good_min']
        good_max = config['good_max']
        warning_offset = config['warning_offset']

        if good_min <= angle_value <= good_max:
            return {
                'status': 'good', 'label': 'Baik', 'color': '#10b981',
                'icon': 'check', 'message': f'{config["name"]} ergonomis'
            }
        elif (good_min - warning_offset) <= angle_value < good_min:
            return {
                'status': 'warning', 'label': 'Peringatan', 'color': '#f59e0b',
                'icon': 'alert', 'message': f'{config["name"]} mulai menutup'
            }
        elif good_max < angle_value <= (good_max + warning_offset):
            return {
                'status': 'warning', 'label': 'Peringatan', 'color': '#f59e0b',
                'icon': 'alert', 'message': f'{config["name"]} mulai membuka'
            }
        else:
            return {
                'status': 'bad', 'label': 'Buruk', 'color': '#ef4444',
                'icon': 'x', 'message': f'{config["name"]} tidak ergonomis'
            }
    else:
        good_max = config['good_max']
        warning_max = config['warning_max']

        if angle_value <= good_max:
            return {
                'status': 'good', 'label': 'Baik', 'color': '#10b981',
                'icon': 'check', 'message': f'{config["name"]} tegak (ergonomis)'
            }
        elif angle_value <= warning_max:
            return {
                'status': 'warning', 'label': 'Peringatan', 'color': '#f59e0b',
                'icon': 'alert', 'message': f'{config["name"]} mulai miring'
            }
        else:
            return {
                'status': 'bad', 'label': 'Buruk', 'color': '#ef4444',
                'icon': 'x',
                'message': f'{config["name"]} terlalu menunduk/membungkuk'
            }


def classify_posture(keypoints, model_predicted_class=None):
    """Klasifikasi postur dari 4 keypoint dengan detail per sudut."""
    if keypoints is None or len(keypoints) < 4:
        return {
            'class': 'no_person',
            'angles': {},
            'feedback': 'Tidak ada orang terdeteksi',
            'overall_status': 'neutral'
        }

    head = keypoints[KP_HEAD]
    shoulder = keypoints[KP_SHOULDER]
    back = keypoints[KP_BACK]
    lower_back = keypoints[KP_LOWER_BACK]

    # Hitung sudut sesuai 4 titik anotasi:
    # 2 kepala/leher, 1 bahu, 3 punggung, 0 punggung bawah.
    # Tiap sudut dihitung mandiri supaya UI tetap menampilkan sudut yang titiknya jelas.
    angles = {}
    if is_visible(head) and is_visible(shoulder):
        neck_angle = calculate_vertical_angle(head[:2], shoulder[:2])
        angles['neck'] = make_angle_result('neck', neck_angle)

    if is_visible(head) and is_visible(shoulder) and is_visible(back):
        neck_back_angle = calculate_angle(head[:2], shoulder[:2], back[:2])
        angles['neck_back'] = make_angle_result('neck_back', neck_back_angle)

    if is_visible(shoulder) and is_visible(lower_back):
        back_angle = calculate_vertical_angle(shoulder[:2], lower_back[:2])
        angles['back'] = make_angle_result('back', back_angle)

    if is_visible(shoulder) and is_visible(back) and is_visible(lower_back):
        back_curve_angle = calculate_angle(shoulder[:2], back[:2], lower_back[:2])
        angles['back_curve'] = make_angle_result('back_curve', back_curve_angle)

    # Tentukan kelas
    if model_predicted_class is not None:
        class_name = 'Good' if model_predicted_class == 1 else 'Bad'
    else:
        bad_count = sum(1 for a in angles.values()
                        if a['status']['status'] == 'bad')
        class_name = 'Good' if bad_count == 0 else 'Bad'

    if not angles and model_predicted_class is None:
        return {
            'class': 'unclear',
            'angles': {},
            'feedback': 'Keypoint tubuh kurang jelas, atur posisi kamera',
            'overall_status': 'neutral'
        }

    if class_name == 'Good':
        feedback = 'Postur baik terdeteksi oleh model'
    else:
        feedback = 'Postur buruk terdeteksi oleh model'

    if len(angles) < len(ANGLE_RANGES):
        feedback += ' | Beberapa keypoint kurang jelas'

    overall_status = 'good' if class_name == 'Good' else 'bad'

    return {
        'class': class_name,
        'angles': angles,
        'feedback': feedback,
        'overall_status': overall_status
    }
