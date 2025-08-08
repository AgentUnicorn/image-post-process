import cv2
import numpy as np


def apply_threshold(img: np.ndarray, threshold: int, phi: float) -> np.ndarray:
    img_float = img.astype(np.float32)
    result = np.zeros_like(img_float)

    mask_high = img_float > threshold
    mask_low = np.logical_not(mask_high)

    result[mask_high] = 1.0
    result[mask_low] = 1.0 + np.tanh(phi * (img_float[mask_low] - threshold))

    result = np.clip(result, 0, 2)  # ensure output range [0, 2]
    result = (result / 2.0) * 255  # scale to [0, 255]

    return result.astype(np.uint8)


def difference_of_gaussians(
    image: np.ndarray,
    sigma_e: float,
    k: float,
    tau: float,
    phi: float,
    threshold: int,
    use_custom_threshold: bool,
) -> np.ndarray:
    kernel_size = (5, 5)
    blur1 = cv2.GaussianBlur(image, kernel_size, sigma_e)
    blur2 = cv2.GaussianBlur(image, kernel_size, sigma_e * k)
    blur_diff = cv2.absdiff((1 + tau) * blur1, tau * blur2)

    if use_custom_threshold:
        return apply_threshold(blur_diff, threshold, phi)
    return cv2.threshold(blur_diff, threshold, 255, cv2.THRESH_BINARY)[1]
