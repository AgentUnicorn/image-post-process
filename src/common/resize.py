import math

import cv2


def resize_image(image, scale=8):
    h, w = image.shape[:2]
    new_h, new_w = math.ceil(h / scale), math.ceil(w / scale)
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
