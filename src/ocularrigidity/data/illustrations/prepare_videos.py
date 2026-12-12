from pathlib import Path

import cv2
import numpy as np
from decord import VideoReader, cpu

from ocularrigidity.data.compression import cube_to_mp4_fastest, read_gray


def _fps(path: str | Path) -> float:
    return VideoReader(str(path), ctx=cpu(0)).get_avg_fps()


def read_between_timestamps(
    path: str | Path, start: float | None = None, stop: float | None = None
) -> np.ndarray:
    """Frames of ``path`` between ``start`` and ``stop`` seconds, as (T, H, W) uint8.

    ``start=None`` reads from the beginning, ``stop=None`` until the end.
    """
    vr = VideoReader(str(path), ctx=cpu(0))
    fps = vr.get_avg_fps()
    first = 0 if start is None else max(0, int(round(start * fps)))
    last = len(vr) if stop is None else min(len(vr), int(round(stop * fps)))
    return read_gray(path, list(range(first, last)))


def extract_and_save(
    input_path: str | Path,
    output_path: str | Path,
    start: float | None = None,
    stop: float | None = None,
    window: tuple[int, int, int, int] | None = None,
    fps: float | None = None,
    scale: float = 1.0,
    compression: int = 15,
) -> None:
    """Write the ``start``-``stop`` seconds of ``input_path`` to ``output_path``.

    ``window = (y0, y1, x0, x1)`` crops every frame to ``[y0:y1, x0:x1]``.
    ``fps=None`` keeps the input's frame rate.
    ``scale`` resizes the (cropped) frames by that factor.
    ``compression`` is the encoder's QP, 0-51: higher means smaller and lossier.
    """
    frames = read_between_timestamps(input_path, start, stop)
    if window is not None:
        y0, y1, x0, x1 = window
        frames = frames[:, y0:y1, x0:x1]
    if scale != 1.0:
        H, W = frames.shape[1:]
        size = (2 * round(W * scale / 2), 2 * round(H * scale / 2))
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        frames = np.stack([cv2.resize(f, size, interpolation=interp) for f in frames])
    cube_to_mp4_fastest(
        frames,
        output_path,
        fps=_fps(input_path) if fps is None else fps,
        cq=compression,
    )


def _as_tile(item: np.ndarray | dict, rgb: bool) -> np.ndarray:
    if not isinstance(item, dict):
        item = {"video": item}
    video = np.asarray(item["video"], dtype=np.uint8)
    margin = item.get("margin", 0)
    color = item.get("margin_col", 0)
    if rgb:
        if video.ndim == 3:
            video = np.repeat(video[..., None], 3, axis=-1)
        color = np.broadcast_to(np.asarray(color, dtype=np.uint8), (3,))
    if margin:
        T, H, W = video.shape[:3]
        padded = np.empty((T, H + 2 * margin, W + 2 * margin, *video.shape[3:]), np.uint8)
        padded[...] = color
        padded[:, margin : margin + H, margin : margin + W] = video
        video = padded
    return video


def mosaic(videos: list[np.ndarray | dict], nrow: int, ncols: int) -> np.ndarray:
    """Stitch ``videos`` into an ``nrow`` x ``ncols`` grid, filled row by row.

    Each element is a (T, H, W) or (T, H, W, 3) uint8 array, or a dict with
    ``"video"``, optional ``"margin"`` (pixels around that video) and optional
    ``"margin_col"`` (scalar gray level or RGB triplet).
    Output is RGB if any video or margin color is RGB, and is truncated to the
    shortest video. Each tile is centered in its cell; empty space is black.
    """
    if len(videos) > nrow * ncols:
        raise ValueError(f"{len(videos)} videos do not fit in a {nrow}x{ncols} grid")
    rgb = any(
        np.ndim(v["video"] if isinstance(v, dict) else v) == 4
        or (isinstance(v, dict) and np.ndim(v.get("margin_col", 0)) > 0)
        for v in videos
    )
    tiles = [_as_tile(v, rgb) for v in videos]
    T = min(t.shape[0] for t in tiles)

    heights = [0] * nrow
    widths = [0] * ncols
    for i, t in enumerate(tiles):
        r, c = divmod(i, ncols)
        heights[r] = max(heights[r], t.shape[1])
        widths[c] = max(widths[c], t.shape[2])
    y_off = np.cumsum([0, *heights])
    x_off = np.cumsum([0, *widths])

    out = np.zeros((T, y_off[-1], x_off[-1], *((3,) if rgb else ())), np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, ncols)
        h, w = t.shape[1:3]
        y = y_off[r] + (heights[r] - h) // 2
        x = x_off[c] + (widths[c] - w) // 2
        out[:, y : y + h, x : x + w] = t[:T]
    return out
