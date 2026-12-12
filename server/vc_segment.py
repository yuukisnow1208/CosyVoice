"""Silence-aware source segmentation for voice conversion.

The upstream VC frontend asserts that every source / prompt clip is <= 30 s
because both go through ``_extract_speech_token``.  A long source is therefore
split before inference: each slice stays under the official limit, and the
slices are concatenated again after conversion.

This module is intentionally independent of FastAPI and torch so it can be
unit-tested with plain numpy arrays.
"""
from __future__ import annotations

import numpy as np

# Upstream accepts <= 30 s.  Long sources use 29 s slices so resampling and
# rounding can never push a slice over the assertion.
SINGLE_MAX_SEC = 30.0
SLICE_MAX_SEC = 29.0
SLICE_MIN_SEC = 3.0
MIN_SILENCE_SEC = 0.30
FRAME_SEC = 0.02
MIN_SOURCE_SEC = 2.0
MAX_SOURCE_SEC = 600.0


def _silence_runs(silent: np.ndarray, frame_sec: float) -> list[tuple[float, float]]:
    """Return silence runs as (start_sec, end_sec), merging adjacent frames."""
    runs: list[tuple[float, float]] = []
    start = None
    for i, flag in enumerate(silent):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            runs.append((start * frame_sec, i * frame_sec))
            start = None
    if start is not None:
        runs.append((start * frame_sec, len(silent) * frame_sec))
    return runs


def _plan_long(samples: np.ndarray, sr: int) -> tuple[list[dict], list[str]]:
    duration = len(samples) / sr
    frame_len = max(1, int(sr * FRAME_SEC))
    usable = (len(samples) // frame_len) * frame_len
    if usable == 0:
        return [{'start': 0.0, 'end': duration, 'hard_split': False}], []

    frames = samples[:usable].reshape(-1, frame_len)
    rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    db = 20.0 * np.log10(rms + 1e-8)
    # Adaptive floor: quiet recordings and noisy recordings need different
    # thresholds, so derive one from the clip's own 10th / 90th percentile.
    noise = float(np.percentile(db, 10))
    speech = float(np.percentile(db, 90))
    threshold = noise + min(12.0, max(6.0, (speech - noise) * 0.35))
    threshold = float(np.clip(threshold, -55.0, -25.0))
    silent = db <= threshold

    runs = [r for r in _silence_runs(silent, FRAME_SEC)
            if r[1] - r[0] >= MIN_SILENCE_SEC]
    mids = [(a + b) / 2.0 for a, b in runs]

    segments: list[dict] = []
    warnings: list[str] = []
    start = 0.0
    while duration - start > SINGLE_MAX_SEC:
        # Leave at least SLICE_MIN_SEC for the tail, otherwise a 31 s source
        # would produce a useless 2 s final slice.
        max_end = min(start + SLICE_MAX_SEC, duration - SLICE_MIN_SEC)
        candidates = [m for m in mids
                      if start + SLICE_MIN_SEC <= m <= max_end]
        if candidates:
            cut = max(candidates)
            hard = False
        else:
            cut = max_end
            hard = True
        segments.append({'start': round(start, 3), 'end': round(cut, 3),
                         'hard_split': hard})
        start = cut

    segments.append({'start': round(start, 3), 'end': round(duration, 3),
                     'hard_split': False})
    if any(s['hard_split'] for s in segments):
        warnings.append('未检测到足够静音，部分长音频切点落在语音中，可能出现断字。')
    return segments, warnings


def plan_segments(samples: np.ndarray, sample_rate: int) -> tuple[list[dict], list[str]]:
    """Split a mono waveform into VC-safe slices.

    ``samples`` is a 1-D float array.  Returns ``(segments, warnings)`` where
    each segment is ``{start, end, hard_split}`` in seconds.  A source <= 30 s
    stays a single segment, so short clips keep the original one-shot path.
    """
    if samples.ndim != 1:
        samples = samples.reshape(-1)
    duration = len(samples) / max(1, sample_rate)
    if duration <= SINGLE_MAX_SEC:
        return [{'start': 0.0, 'end': round(duration, 3), 'hard_split': False}], []
    return _plan_long(samples.astype(np.float32, copy=False), sample_rate)
