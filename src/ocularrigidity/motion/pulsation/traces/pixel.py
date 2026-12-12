import numpy as np

from ocularrigidity.motion.pulsation.traces.base import (
    AbstractUniformTraceSource,
)
from ocularrigidity.motion.video_timeline_aligner import VideoTimelineAligner
from tqdm.auto import tqdm

from ocularrigidity.registration.fused import _encode

class PixelTraceSource(AbstractUniformTraceSource):
    def __init__(
        self,
        registered_video,
        aligner: VideoTimelineAligner,
        config=None,
    ):
        super().__init__(aligner, config)
        self.registered_video = registered_video

    def raw_signal(self) -> np.ndarray:
        if self._signal is None:
            frames = self.registered_video.registered_frames
            masks = self.registered_video.registered_masks.astype(bool)
            # Adjust mask -> trim

            # Return the trace as T x N where N is the number of pixels in the mask
            self._signal = frames[masks].reshape(frames.shape[0], -1)
        return self._signal

    @property
    def filtered_signal(self):
        return self.raw_signal()
    

class VideoTraceSource(PixelTraceSource):
    """A trace source that uses the registered video frames as the raw signal."""

    def raw_signal(self) -> np.ndarray:
        if self._signal is None:
            frames = self.registered_video.registered_frames
            # Return the trace as T x N where N is the number of pixels in the mask
            self._signal = frames
        return self._signal


class DeepEncodedFeaturesTraceSource(AbstractUniformTraceSource):
    """A trace source that uses the deep encoded features as the raw signal.

    Encoder features (pyramid level ``feature_level``) are average-pooled to a ``grid`` of spatial cells and
    flattened, giving a ``(T, C * gh * gw)`` signal. ``grid=1`` pools over the
    whole frame.
    """

    def __init__(
        self,
        model,
        registered_video,
        aligner: VideoTimelineAligner,
        config=None,
        device="cuda",
        batch_size=32,
        grid: int | tuple[int, int] = (4, 4),
        feature_level: int = -3,
    ):
        super().__init__(aligner, config)
        self.model = model
        self.device = device
        self.batch_size = batch_size
        self.registered_video = registered_video
        self.grid = grid
        self.feature_level = feature_level

    def raw_signal(self) -> np.ndarray:
        if self._signal is not None:
            return self._signal

        import torch
        import torch.nn.functional as F

        frames = self.registered_video.registered_frames
        T = frames.shape[0]
        if isinstance(frames, np.ndarray):
            frames = torch.from_numpy(np.ascontiguousarray(frames))

        signal = None
        for s in tqdm(
            range(0, T, self.batch_size),
            desc="Extracting deep features",
            disable=not self.verbose,
            leave=False,
        ):
            e = min(s + self.batch_size, T)
            batch = frames[s:e].to(self.device, non_blocking=True)
            features = _encode(self.model, batch, amp_dtype=torch.bfloat16)[self.feature_level]
            features = F.adaptive_avg_pool2d(features.float(), self.grid).flatten(1)
            if signal is None:
                signal = np.zeros((T, features.shape[1]), dtype=np.float32)
            signal[s:e] = features.cpu().numpy()

        self._signal = signal
        return self._signal
