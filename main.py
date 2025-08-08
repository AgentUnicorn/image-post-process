import math
import os
import sys

import cv2
import numpy as np

from src.common import load_ascii_texture
from src.common.image import (
    display_images,
    load_image,
    render_ascii_edge,
    render_ascii_image,
    render_color_ascii_edge,
    render_color_ascii_image,
)
from src.common.luminance import (
    apply_gamma_correction,
    compute_luminance,
    quantize_luminance,
)
from src.common.resize import resize_image
from src.process.difference_of_gaussians import difference_of_gaussians

TEXTURE_PATH = "src/textures/fillASCII.png"

# TEST_IMAGE = "test/cute2.png"
# TEST_IMAGE = "test/cray.png"
TEST_IMAGE = "test/an.jpg"
TEST_IMAGE = "test/green-night.jpg"
TEXTURE_RES = 8
GAMMA = 1.0
LUMINANCE_COEFFS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32).reshape((1, 3))


def main():
    cwd = os.getcwd()

    # Load ASCII fill textures
    ascii_fill_texture_path = os.path.join(os.getcwd(), "src/textures/fillASCII.png")
    ascii_fill_texture, ascii_fill_sample, get_ascii_fill_glyph = load_ascii_texture(
        ascii_fill_texture_path
    )

    # Load ASCII edge textures
    ascii_edge_texture_path = os.path.join(os.getcwd(), "src/textures/edgesASCII.png")
    ascii_edge_texture, ascii_edge_sample, get_ascii_edge_glyph = load_ascii_texture(
        ascii_edge_texture_path
    )

    # Load and downscale image
    image = load_image(os.path.join(cwd, TEST_IMAGE))
    original_h, original_w = image.shape[:2]
    small = resize_image(image)

    image_rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    gamma_corrected = apply_gamma_correction(image_rgb, GAMMA)
    luminance = compute_luminance(gamma_corrected, LUMINANCE_COEFFS)
    quantized = quantize_luminance(luminance)

    out_img = render_color_ascii_image(
        quantized=quantized,
        downscale=small,
        get_glyph_fn=get_ascii_fill_glyph,
        tile_size=TEXTURE_RES,
        out_shape=(original_h, original_w),
    )

    # Edge Detecting
    image_gray = load_image(os.path.join(cwd, TEST_IMAGE), cv2.IMREAD_GRAYSCALE)
    original_h, original_w = image.shape[:2]

    dog = difference_of_gaussians(
        image=image_gray,
        sigma_e=2,
        k=2,
        tau=0.85,
        phi=0.1,
        threshold=50,
        use_custom_threshold=False,
    )

    sobelx = cv2.Sobel(dog, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(dog, cv2.CV_64F, 0, 1, ksize=3)

    gradient_magnitude = np.sqrt(sobelx**2 + sobely**2)
    theta = np.arctan2(sobely, sobelx)

    magnitude_norm = cv2.normalize(gradient_magnitude, None, 0, 1.0, cv2.NORM_MINMAX)

    threshhold = 0.05
    edge_mask = magnitude_norm > threshhold
    theta_filtered = np.where(edge_mask, theta, -1)  # Set -1 where no edge

    small_theta = resize_image(theta)
    small_edge_mask = resize_image(edge_mask.astype(np.uint8)) > 0.5
    small_theta_masked = np.where(small_edge_mask, small_theta, -1)
    abs_theta = np.where(small_theta_masked == -1, -1, np.abs(small_theta) / np.pi)

    sign_theta = np.sign(small_theta)

    # Initialize with -1 (no edge)
    direction_map = np.full(small_theta.shape, -1, dtype=np.int32)

    # Vertical
    mask_vertical = (abs_theta >= 0.0) & (abs_theta < 0.05) | (abs_theta > 0.9)
    direction_map[mask_vertical] = 0

    # Horizontal
    mask_horizontal = (abs_theta > 0.45) & (abs_theta < 0.55)
    direction_map[mask_horizontal] = 1

    # Diagonal Group 1 (0.05 < θ < 0.45)
    mask_diag1 = (abs_theta > 0.05) & (abs_theta < 0.45)
    direction_map[mask_diag1 & (sign_theta > 0)] = 3  # Backslash '\'
    direction_map[mask_diag1 & (sign_theta <= 0)] = 2  # Slash '/'

    # Diagonal Group 2 (0.55 < θ < 0.9)
    mask_diag2 = (abs_theta > 0.55) & (abs_theta < 0.9)
    direction_map[mask_diag2 & (sign_theta > 0)] = 2  # Slash '/'
    direction_map[mask_diag2 & (sign_theta <= 0)] = 3  # Backslash '\'

    # glyph_indices = np.where(
    #     small_theta == -1, -1, (small_theta * 4).astype(np.int32) % 4
    # )

    edge_out_img = render_color_ascii_edge(
        direction_map,
        downscale=small,
        get_glyph_fn=get_ascii_edge_glyph,
        tile_size=TEXTURE_RES,
        out_shape=(original_h, original_w),
    )

    # Replace 8x8 tiles in out_img with edge glyphs if they exist
    tile_size = TEXTURE_RES
    final_img = out_img.copy()
    for i in range(0, original_h, tile_size):
        for j in range(0, original_w, tile_size):
            # Check if this tile in edge_out_img is non-zero (i.e. contains edge glyph)
            tile = edge_out_img[i : i + tile_size, j : j + tile_size]

            # If tile has any non-zero pixel, treat it as an edge
            if np.any(tile > 0):
                final_img[i : i + tile_size, j : j + tile_size] = tile

    display_images(
        Output=out_img,
        # DoG=dog,
        # Gradient=gradient_magnitude,
        # Theta=theta_filtered,
        # EdgeOutput=edge_out_img,
        Final=final_img,
    )

    # cv2.imwrite(os.path.join(cwd, "output.png"), final_img)
    return 0


if __name__ == "__main__":
    sys.exit(main())
