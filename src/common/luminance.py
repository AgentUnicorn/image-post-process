import cv2
import numpy as np


def compute_luminance(image_rgb, coefficients):
    lum = cv2.transform(image_rgb, coefficients)
    return np.maximum(lum, 1e-5)


def quantize_luminance(luminance, levels=10):
    return np.round(luminance * levels) / levels


def apply_gamma_correction(image, gamma):
    image = image.astype(np.float32) / 255.0
    return np.power(image, gamma)
