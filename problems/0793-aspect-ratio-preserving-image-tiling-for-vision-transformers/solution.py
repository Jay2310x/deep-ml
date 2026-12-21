import numpy as np
from fractions import Fraction
def tile_image(image, tile_size, max_tiles):
    """
    Tile an image into (n_tiles, T, T, C) with an aspect-ratio preserving canvas.

    Args:
        image: array-like of shape (H, W, C)
        tile_size: int, side length T of each square tile
        max_tiles: int, maximum allowed n_h * n_w

    Returns:
        Nested list of shape (n_h*n_w, T, T, C).
    """
    img = np.asarray(image)
    H, W, C = img.shape
    T= int(tile_size)

    best_key = None
    best_n_h, best_n_w = 1,1
    for n_h in range(1, max_tiles +1):
        for n_w in range(1, max_tiles// n_h +1):
            err = Fraction(abs(n_h *W -H * n_w), n_w *W)
            key = (err, n_h* n_w, n_h)
            if best_key is None or key < best_key:
                best_key= key
                best_n_h, best_n_w = n_h, n_w

    new_H = best_n_h * T
    new_W = best_n_w * T
    row_idx = np.clip((np.arange(new_H, dtype=np.int64) * H) // new_H, 0, H - 1)
    col_idx = np.clip((np.arange(new_W, dtype=np.int64) * W) // new_W, 0, W - 1)
    resized = img[row_idx][:, col_idx]

    # 3 & 4. Split row-major into (n_h * n_w, T, T, C) and convert to nested list
    tiles = (
        resized.reshape(best_n_h, T, best_n_w, T, C)
        .transpose(0, 2, 1, 3, 4)
        .reshape(best_n_h * best_n_w, T, T, C)
    )
    return tiles.tolist()

    