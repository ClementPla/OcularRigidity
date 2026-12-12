import cc3d
import numpy as np
from tqdm.auto import tqdm


def keep_largest_connected_component(masks):
    """Per-frame largest CC."""
    masks = np.ascontiguousarray(masks)
    out = np.zeros_like(masks, dtype=bool)
    u8 = masks.view(np.uint8) if masks.dtype == np.bool_ else masks.astype(np.uint8)

    rows = masks.any(axis=2)

    for i in tqdm(
        range(masks.shape[0]), desc="Processing Frames", position=1, leave=False
    ):
        row = rows[i]
        if not row.any():
            continue
        lo = int(np.argmax(row))
        hi = len(row) - int(np.argmax(row[::-1]))
        out[i, lo:hi] = cc3d.largest_k(u8[i, lo:hi], k=1, connectivity=4) > 0
    return out
