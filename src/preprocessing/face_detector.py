import os

import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:
    cv2 = None

from src.config import FACE_MODEL_PATH

# ROI geometry in units of the distance between the two eye landmarks, calibrated
# as the median over the annotated boxes of data_splits/train.csv.
EYE_SIZE = (0.920, 0.768)       # width, height
EYE_OFFSET = (-0.027, -0.083)   # box centre minus eye landmark; x is positive towards the nose
MOUTH_SIZE = (1.221, 0.957)
MOUTH_OFFSET = (-0.023, -0.079)  # box centre minus the midpoint of the mouth corners


class FaceDetector:
    """
    Finds the driver's face with OpenCV's YuNet model (OpenCV 4.8 or newer,
    including 5.x) and derives eye and mouth boxes from its facial landmarks,
    for inference on raw unannotated images.
    """
    def __init__(self, model_path=FACE_MODEL_PATH, score_threshold=0.6):
        if cv2 is None or not hasattr(cv2, 'FaceDetectorYN'):
            raise ImportError("FaceDetector needs opencv-python 4.8 or newer.")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Face detection model not found: {model_path}")
        self.detector = cv2.FaceDetectorYN.create(model_path, '', (320, 320), score_threshold)

    def detect_face_and_rois(self, image):
        """
        Args:
            image: PIL.Image, or OpenCV numpy array (BGR or grayscale)

        Returns:
            dict with 'face_detected', 'face_box' (or None), 'eye_boxes' (image-left
            first) and 'mouth_boxes'. The box lists are empty if no face is found.
        """
        if isinstance(image, Image.Image):
            bgr = np.ascontiguousarray(np.array(image.convert('RGB'))[:, :, ::-1])
        elif isinstance(image, np.ndarray):
            bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
        else:
            raise TypeError("image must be a PIL Image or numpy array")

        img_h, img_w = bgr.shape[:2]
        self.detector.setInputSize((img_w, img_h))
        _, faces = self.detector.detect(bgr)

        if faces is None or len(faces) == 0:
            return {'face_detected': False, 'face_box': None, 'eye_boxes': [], 'mouth_boxes': []}

        # Pick the largest face (the driver is closest to the camera).
        # Row layout: x, y, w, h, then five (x, y) landmarks, then the score.
        face = max(faces, key=lambda f: f[2] * f[3])
        points = face[4:14].reshape(5, 2)
        left_eye, right_eye = sorted(points[:2], key=lambda p: p[0])
        mouth_centre = (points[3] + points[4]) / 2
        eye_distance = float(np.linalg.norm(right_eye - left_eye))

        def box(point, offset_x, offset_y, size):
            cx = point[0] + offset_x * eye_distance
            cy = point[1] + offset_y * eye_distance
            w, h = size[0] * eye_distance, size[1] * eye_distance
            x1, y1 = max(0, round(float(cx - w / 2))), max(0, round(float(cy - h / 2)))
            x2, y2 = min(img_w, round(float(cx + w / 2))), min(img_h, round(float(cy + h / 2)))
            return {'x': x1, 'y': y1, 'width': x2 - x1, 'height': y2 - y1}

        eye_boxes = [box(left_eye, EYE_OFFSET[0], EYE_OFFSET[1], EYE_SIZE),
                     box(right_eye, -EYE_OFFSET[0], EYE_OFFSET[1], EYE_SIZE)]
        mouth_boxes = [box(mouth_centre, MOUTH_OFFSET[0], MOUTH_OFFSET[1], MOUTH_SIZE)]

        return {
            'face_detected': True,
            'face_box': {k: int(v) for k, v in zip(('x', 'y', 'width', 'height'), face[:4])},
            # A face partly outside the frame can leave a box with no area; drop those.
            'eye_boxes': [b for b in eye_boxes if b['width'] > 0 and b['height'] > 0],
            'mouth_boxes': [b for b in mouth_boxes if b['width'] > 0 and b['height'] > 0]
        }
