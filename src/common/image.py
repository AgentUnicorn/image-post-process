import cv2
import numpy as np


def load_image(path, option=None):
    if option is not None:
        return cv2.imread(path, option)
    return cv2.imread(path)


def display_images(**images):
    for title, img in images.items():
        cv2.imshow(title, img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def render_ascii_image(quantized, get_glyph_fn, tile_size, out_shape):
    original_height, original_width = out_shape
    out_img = np.zeros(out_shape, dtype=np.uint8)

    for i in range(0, original_height, tile_size):
        for j in range(0, original_width, tile_size):
            block_i = i // tile_size
            block_j = j // tile_size

            lum = quantized[block_i, block_j]
            index = min(9, max(0, int(round(lum * 10))))
            ascii_tile = get_glyph_fn(index)

            h = min(tile_size, original_height - i)
            w = min(tile_size, original_width - j)

            out_img[i : i + h, j : j + w] = ascii_tile[:h, :w]

    return out_img


def render_color_ascii_image(quantized, downscale, get_glyph_fn, tile_size, out_shape):
    original_height, original_width = out_shape
    out_img = np.zeros((original_height, original_width, 3), dtype=np.uint8)

    for i in range(0, original_height, tile_size):
        for j in range(0, original_width, tile_size):
            block_i = i // tile_size
            block_j = j // tile_size

            lum = quantized[block_i, block_j]
            index = min(9, max(0, int(round(lum * 10))))

            ascii_tile = get_glyph_fn(index).astype(np.float32) / 255.0
            color = downscale[block_i, block_j].astype(np.float32) / 255.0

            colored_tile = (
                ascii_tile[..., None] * color[None, None, :]
            ) * 255.0  # shape: (8,8,3)
            colored_tile = np.clip(colored_tile, 0, 255).astype(np.uint8)

            h = min(tile_size, original_height - i)
            w = min(tile_size, original_width - j)

            out_img[i : i + h, j : j + w] = colored_tile[:h, :w]

    return out_img


def render_ascii_edge(magnitude, theta, get_glyph_fn, tile_size, out_shape):
    original_height, original_width = out_shape
    out_img = np.zeros(out_shape, dtype=np.uint8)

    for i in range(0, original_height, tile_size):
        for j in range(0, original_width, tile_size):
            block_i = i // tile_size
            block_j = j // tile_size

            edge = magnitude[block_i, block_j]
            if edge == 0:
                continue

            angle = theta[block_i, block_j]
            abs_angle = abs(angle)
            # angle_index = np.clip(math.floor(angle * 4), 0, 3)
            if 0.0 <= abs_angle < 0.05:
                angle_index = 1  # vertical
            elif 0.9 < abs_angle <= 1.0:
                angle_index = 1  # vertical
            elif 0.45 < abs_angle < 0.55:
                angle_index = 2  # horizontal
            elif 0.05 < abs_angle <= 0.45:
                angle_index = 4 if angle > 0 else 3
            elif 0.55 < abs_angle < 0.9:
                angle_index = 3 if angle > 0 else 4
            else:
                angle_index = 0

            ascii_tile = get_glyph_fn(angle_index)
            h = min(tile_size, original_height - i)
            w = min(tile_size, original_width - j)

            out_img[i : i + h, j : j + w] = ascii_tile[:h, :w]

    return out_img


def render_color_ascii_edge(
    magnitude, theta, downscale, get_glyph_fn, tile_size, out_shape
):
    original_height, original_width = out_shape
    out_img = np.zeros((original_height, original_width, 3), dtype=np.uint8)

    for i in range(0, original_height, tile_size):
        for j in range(0, original_width, tile_size):
            block_i = i // tile_size
            block_j = j // tile_size

            edge = magnitude[block_i, block_j]
            if edge == 0:
                continue

            angle = theta[block_i, block_j]
            abs_angle = abs(angle)
            # angle_index = np.clip(math.floor(angle * 4), 0, 3)
            if 0.0 <= abs_angle < 0.05:
                angle_index = 1  # vertical
            elif 0.9 < abs_angle <= 1.0:
                angle_index = 1  # vertical
            elif 0.45 < abs_angle < 0.55:
                angle_index = 2  # horizontal
            elif 0.05 < abs_angle <= 0.45:
                angle_index = 4 if angle > 0 else 3
            elif 0.55 < abs_angle < 0.9:
                angle_index = 3 if angle > 0 else 4
            else:
                angle_index = 0

            ascii_tile = get_glyph_fn(angle_index).astype(np.float32) / 255.0
            color = downscale[block_i, block_j].astype(np.float32) / 255.0
            colored_tile = (
                ascii_tile[..., None] * color[None, None, :]
            ) * 255.0  # shape: (8,8,3)
            colored_tile = np.clip(colored_tile, 0, 255).astype(np.uint8)

            h = min(tile_size, original_height - i)
            w = min(tile_size, original_width - j)

            out_img[i : i + h, j : j + w] = colored_tile[:h, :w]

    return out_img


def composite_tiles_with_edge(out_img, edge_out_img, edge_mask, tile_size):
    # Make a copy so we don’t modify the original
    composited_img = out_img.copy()

    img_h, img_w = edge_mask.shape
    tile_rows = img_h // tile_size
    tile_cols = img_w // tile_size

    for i in range(tile_rows):
        for j in range(tile_cols):
            if edge_mask[i, j]:  # if it's an edge tile
                y, x = i * tile_size, j * tile_size
                composited_img[y : y + tile_size, x : x + tile_size] = edge_out_img[
                    y : y + tile_size, x : x + tile_size
                ]

    return composited_img
