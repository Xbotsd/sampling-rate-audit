"""The processing pipeline as a graph of stages, and what "degraded" means per stage.

V3 measured one thing: a feature computed from a record resampled to a grid. That model
assumes the grid is the only thing that changed. A real acquisition chain has stages — an
analog anti-alias filter, a resampling step, a segmentation rule, the feature call itself — and
each can be wrong independently, in ways that sometimes cancel.

This module makes that chain explicit so the attribution layer has something to attribute over.
A :class:`Stage` is a transform ``(x, fs, target_fs) -> (x, fs)``; a :class:`Pipeline` is an
ordered list of them. Every stage carries a **degradation** that is a plausible real mistake
rather than an arbitrary perturbation:

* ``anti_alias`` — the analog cutoff set too wide, so content above the target Nyquist folds
  back instead of being removed;
* ``resample`` — decimation instead of band-limited resampling, the classic "take every k-th
  sample" that aliases instead of resampling;
* ``segment`` — a window defined in samples rather than seconds, so the analysed duration
  changes when the rate changes;
* ``feature`` — the feature called with a stale rate, so per-second quantities divide by the
  wrong number.

The pipeline performs the grid change itself, which is what makes attribution interesting: with
the resampler as a node, "the grid" stops being a single cause and becomes a path.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from leakage_audit import REGISTRY, resample_fft

Transform = Callable[[np.ndarray, float, float], tuple[np.ndarray, float]]


@dataclass
class Stage:
    """One node of the chain, with a correct form and a degraded form."""

    name: str
    kind: str
    correct: Transform
    degraded: Transform
    note: str = ""

    def apply(self, x: np.ndarray, fs: float, target_fs: float, *,
              degraded: bool) -> tuple[np.ndarray, float]:
        fn = self.degraded if degraded else self.correct
        return fn(x, fs, target_fs)


@dataclass
class Pipeline:
    """An ordered chain of stages, evaluated with any subset of them degraded."""

    stages: list[Stage]
    band: float = 20.0
    feature: str = "spec_entropy"

    @property
    def names(self) -> list[str]:
        return [s.name for s in self.stages]

    def run(self, x: np.ndarray, fs: float, target_fs: float,
            degraded: set[str] | frozenset[str] = frozenset()) -> tuple[np.ndarray, float]:
        for stage in self.stages:
            x, fs = stage.apply(x, fs, target_fs, degraded=stage.name in degraded)
        return x, fs

    def feature_value(self, x: np.ndarray, fs: float, target_fs: float,
                      degraded: set[str] | frozenset[str] = frozenset()) -> float:
        y, fs_out = self.run(x, fs, target_fs, degraded)
        fn = REGISTRY[self.feature][0]
        return float(fn(y, fs_out))

    def as_dict(self) -> dict:
        return {"band": self.band, "feature": self.feature,
                "stages": [{"name": s.name, "kind": s.kind, "note": s.note}
                           for s in self.stages]}


# ---------------------------------------------------------------------- stage builders
def _lowpass(x: np.ndarray, fs: float, cutoff: float) -> tuple[np.ndarray, float]:
    """Band-limit by FFT at ``cutoff`` Hz, preserving the rate."""
    n = x.size
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    spec[freqs > cutoff] = 0.0
    return np.fft.irfft(spec, n=n), fs


def make_anti_alias(band: float) -> Stage:
    """Correct: cutoff at the content band. Degraded: cutoff at half the band.

    The too-narrow filter is the more interesting degradation of the two, because it removes
    real content. It therefore *opposes* aliasing in the same chain, which is how a pipeline
    ends up looking acceptable while both stages are wrong.
    """

    def correct(x, fs, target_fs):
        return _lowpass(x, fs, band)

    def degraded(x, fs, target_fs):
        return x, fs  # bypassed: nothing removes the content above the band

    return Stage("anti_alias", "filter", correct, degraded,
                 "filter bypassed, so content above the band reaches the resampler")


def make_resample(band: float) -> Stage:
    """Correct: band-limited FFT resampling. Degraded: decimation, which aliases."""

    def correct(x, fs, target_fs):
        if target_fs >= fs:
            return x, fs
        return resample_fft(x, fs, target_fs, lp_hz=band), target_fs

    def degraded(x, fs, target_fs):
        step = max(1, int(round(fs / target_fs)))
        return x[::step], fs / step

    return Stage("resample", "resample", correct, degraded,
                 "decimation without a low-pass folds high content into the band")


def make_segment(seconds: float, reference_fs: float = 400.0) -> Stage:
    """Correct: a window in seconds. Degraded: the same *count* of samples at every rate."""

    def correct(x, fs, target_fs):
        n = int(round(seconds * fs))
        return (x[:n] if x.size > n else x), fs

    def degraded(x, fs, target_fs):
        n = int(round(0.25 * seconds * fs))
        return (x[:n] if x.size > n else x), fs

    return Stage("segment", "segment", correct, degraded,
                 "a window four times too short raises the variability of every rate statistic")


def make_feature(feature: str) -> Stage:
    """Correct: the feature called with the true rate. Degraded: with a stale rate."""

    def correct(x, fs, target_fs):
        return x, fs

    def degraded(x, fs, target_fs):
        return x, fs * 2.0

    return Stage("feature", "feature", correct, degraded,
                 "stale rate metadata makes per-second quantities divide by the wrong number")


def standard_pipeline(feature: str = "spec_entropy", band: float = 20.0,
                      seconds: float = 10.0) -> Pipeline:
    """The four-stage chain the audit's own preprocessing implements, made explicit."""
    return Pipeline([make_anti_alias(band), make_resample(band),
                     make_segment(seconds), make_feature(feature)],
                    band=band, feature=feature)


# ---------------------------------------------------------------------- the record set
@dataclass
class RecordSet:
    """Synthetic band-limited records, plus the reference values the deficit is measured from."""

    n_records: int = 6
    band: float = 20.0
    content_hz: float = 200.0
    duration: float = 10.0
    fs_ref: float = 8000.0
    seed: int = 0
    signals: list[np.ndarray] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        n = int(self.duration * self.fs_ref)
        t = np.arange(n) / self.fs_ref
        kmax = max(1, int(self.content_hz * self.duration))
        for _ in range(self.n_records):
            x = np.zeros(n)
            for k in range(1, kmax + 1):
                x += rng.rayleigh(1.0) * np.cos(
                    2 * np.pi * k * self.content_hz / kmax * t + rng.uniform(0, 2 * np.pi))
            self.signals.append(x / (np.std(x) + 1e-12))
