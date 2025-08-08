import numpy as np
from PIL import Image


def load_ascii_texture(path, texture_size=(8, 80), char_width=8):
    img = Image.open(path).convert("L")
    h, w = texture_size
    texture = np.array(img)

    # Define sampling function with wrap mode (REPEAT)
    def sample_ascii(u, v):
        u_wrapped = u % 1.0
        v_wrapped = v % 1.0
        x = int(u_wrapped * width)
        y = int(v_wrapped * height)
        return texture[y, x]

    def get_char_glyph(index):
        """Extract the 8×8 tile of the ASCII character at the given index (0-based)."""
        x_start = index * char_width
        x_end = x_start + char_width
        glyph = texture[:, x_start:x_end]
        return glyph

    return texture, sample_ascii, get_char_glyph
