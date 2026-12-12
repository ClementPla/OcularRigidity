"""Cardiac rate from the recurrence of similar frames.

Each sample's nearest neighbours in feature space (outside a short exclusion
window) tend to sit a whole number of beats away. Pooling those time gaps into a
histogram gives peaks at multiples of the period; a comb over candidate periods
picks the one that lines up with all of them.

Two failure modes are guarded against. Just past the exclusion window the
histogram has an excess of near neighbours from slow image change; comb teeth
shorter than ``min_tooth_s`` ignore it. Dropping those teeth makes a comb at twice
the period nearly as good as the right one, and breathing adds a recurrence near
3 s whose half lands near 40 bpm. So the double rate is taken when the histogram
also peaks at the odd half-period multiples: any excess at all below
``octave_check_bpm``, at least ``octave_min_ratio`` of the best comb above it.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.distance import pdist, squareform

from ocularrigidity.motion.pulsation.rate.base import (
    AbstractRateEstimator,
    RateEstimate,
)
from ocularrigidity.motion.pulsation.traces import Traces


@dataclass
class RecurrenceConfig:
    max_gap_s: float = 0.3  # shorter gaps are bridged by linear interpolation
    min_segment_s: float = 10.0
    highpass_hz: float | None = 0.2
    smooth: int = 3  # moving average, in samples
    trim_s: float = 1.0  # discarded at each segment end (filter edges)
    n_pcs: int | None = 50
    theiler_s: float = 0.3  # neighbours closer in time than this are ignored
    k_nn: int = 10
    hist_start_s: float = 0.4  # time differences below this are dominated by slow change
    bin_s: float = 0.02
    max_lag_s: float = 5.0
    bpm_range: tuple[float, float] = (40.0, 120.0)
    period_step_s: float = 0.005
    background_sigma_s: float = 0.6
    min_tooth_s: float = 0.6
    octave_check_bpm: float = 50.0
    octave_min_ratio: float = 0.5


def _segments(kept: np.ndarray) -> list[np.ndarray]:
    pos = np.flatnonzero(kept)
    if len(pos) == 0:
        return []
    return np.split(pos, np.flatnonzero(np.diff(pos) > 1) + 1)


def _bridge_short_gaps(x: np.ndarray, fs: float, max_gap_s: float) -> np.ndarray:
    x = x.copy()
    gap = np.isnan(x).any(axis=1).astype(int)
    starts = np.flatnonzero(np.diff(np.r_[0, gap]) == 1)
    ends = np.flatnonzero(np.diff(np.r_[gap, 0]) == -1) + 1
    for s, e in zip(starts, ends):
        if s == 0 or e == len(x) or (e - s) / fs > max_gap_s:
            continue
        w = (np.arange(1, e - s + 1) / (e - s + 1))[:, None]
        x[s:e] = (1 - w) * x[s - 1] + w * x[e]
    return x


class RecurrenceRateEstimator(AbstractRateEstimator):
    def __init__(self, config: RecurrenceConfig | None = None):
        self.config = config or RecurrenceConfig()

    def _preprocess(self, x: np.ndarray, fs: float) -> tuple[np.ndarray, int]:
        cfg = self.config
        if cfg.highpass_hz:
            sos = butter(2, cfg.highpass_hz, "highpass", fs=fs, output="sos")
            x = sosfiltfilt(sos, x, axis=0)
        if cfg.smooth > 1:
            x = uniform_filter1d(x, cfg.smooth, axis=0)
        trim = int(cfg.trim_s * fs)
        x = x[trim : len(x) - trim]
        x = (x - x.mean(0)) / (x.std(0) + 1e-8)
        if cfg.n_pcs and x.shape[1] > cfg.n_pcs:
            u, s, _ = np.linalg.svd(x, full_matrices=False)
            x = u[:, : cfg.n_pcs] * s[: cfg.n_pcs]
        return x, trim

    def _neighbour_lags(self, x: np.ndarray, t: np.ndarray) -> np.ndarray:
        cfg = self.config
        D = squareform(pdist(x, metric="correlation"))
        D[np.abs(t[:, None] - t[None, :]) < cfg.theiler_s] = np.inf
        nn = np.argpartition(D, cfg.k_nn, axis=1)[:, : cfg.k_nn]
        return np.abs(t[:, None] - t[nn]).ravel()

    def estimate(self, traces: Traces) -> RateEstimate:
        x = traces.source_map
        if x is None:
            x = np.full((len(traces.uniform_time), traces.n_traces), np.nan)
            x[traces.kept_mask] = traces.values
        return self.estimate_array(x, traces.uniform_time, traces.fs)

    def estimate_array(self, x: np.ndarray, t_all: np.ndarray, fs: float) -> RateEstimate:
        """``x`` is ``(T, F)`` on the uniform grid ``t_all``, NaN in gaps."""
        cfg = self.config
        x = _bridge_short_gaps(np.asarray(x, float), fs, cfg.max_gap_s)

        lags, durations = [], []
        for rows in _segments(~np.isnan(x).any(axis=1)):
            if len(rows) < cfg.min_segment_s * fs:
                continue
            xs, trim = self._preprocess(x[rows], fs)
            ts = t_all[rows][trim : len(rows) - trim]
            lags.append(self._neighbour_lags(xs, ts))
            durations.append(ts[-1] - ts[0])

        if not lags:
            return RateEstimate(
                freq=np.nan,
                notes=[f"No gap-free segment of at least {cfg.min_segment_s:.0f} s."],
                confidence="failed",
            )

        start = max(cfg.theiler_s, cfg.hist_start_s)
        edges = np.arange(start, cfg.max_lag_s + cfg.bin_s, cfg.bin_s)
        hist, _ = np.histogram(np.concatenate(lags), edges)
        centers = edges[:-1] + cfg.bin_s / 2
        background = gaussian_filter1d(hist.astype(float), cfg.background_sigma_s / cfg.bin_s)
        excess = hist - background

        lo, hi = 60.0 / cfg.bpm_range[1], 60.0 / cfg.bpm_range[0]
        periods = np.arange(lo, hi + cfg.period_step_s, cfg.period_step_s)
        last = centers[-1] - cfg.background_sigma_s

        def comb(p):
            teeth = np.arange(1, int(last / p) + 1) * p
            teeth = teeth[teeth >= cfg.min_tooth_s]
            return np.mean(np.interp(teeth, centers, excess)) if len(teeth) else -np.inf

        score = np.array([comb(p) for p in periods])
        best = int(np.argmax(score))
        period = float(periods[best])

        finite = score[np.isfinite(score)]
        mad = np.median(np.abs(finite - np.median(finite))) * 1.4826
        prominence = float((score[best] - np.median(finite)) / (mad + 1e-12))

        octave_switched = False
        if period / 2 >= lo:
            slow = 60.0 / period < cfg.octave_check_bpm
            half = period / 2
            odd = np.arange(1, int(last / half) + 1, 2) * half
            odd = odd[odd >= (start if slow else cfg.min_tooth_s)]
            threshold = 0.0 if slow else cfg.octave_min_ratio * score[best]
            if len(odd) and np.mean(np.interp(odd, centers, excess)) > threshold:
                period, octave_switched = half, True

        return RateEstimate(
            freq=1.0 / period,
            diagnostics={
                "period_s": period,
                "prominence": prominence,
                "octave_switched": octave_switched,
                "n_segments": len(durations),
                "analysed_s": float(np.sum(durations)),
                "hist_centers": centers,
                "hist": hist,
                "hist_background": background,
                "periods": periods,
                "comb_score": score,
            },
            confidence="unknown",
        )
