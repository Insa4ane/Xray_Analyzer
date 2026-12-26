import cv2
import numpy as np


def preprocess_bytes(data: bytes, size: int = 224, clip_limit=2.0, tile_grid=(8, 8)):
    buffer = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(buffer, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    img = clahe.apply(img)
    return cv2.resize(img, (size, size))