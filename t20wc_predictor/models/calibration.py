"""Probability calibration using isotonic regression for T20I predictions."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.isotonic import IsotonicRegression


class ProbabilityCalibrator:
    def __init__(self):
        self._calibrator: IsotonicRegression | None = None

    def fit(self, predicted_probs: np.ndarray, actual_outcomes: np.ndarray) -> None:
        self._calibrator = IsotonicRegression(
            y_min=0.01, y_max=0.99, out_of_bounds="clip"
        )
        self._calibrator.fit(predicted_probs, actual_outcomes)

    def calibrate(self, raw_probs: np.ndarray) -> np.ndarray:
        if self._calibrator is None:
            return raw_probs
        return self._calibrator.predict(raw_probs)

    def calibrate_single(self, raw_prob: float) -> float:
        result = self.calibrate(np.array([raw_prob]))
        return float(result[0])

    def reliability_diagram_data(
        self, predicted: np.ndarray, actual: np.ndarray, n_bins: int = 10,
    ) -> dict:
        bin_edges = np.linspace(0, 1, n_bins + 1)
        bin_midpoints = (bin_edges[:-1] + bin_edges[1:]) / 2
        observed_freq = []
        bin_counts = []

        for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
            mask = (predicted >= lo) & (predicted < hi)
            n = mask.sum()
            bin_counts.append(int(n))
            if n > 0:
                observed_freq.append(float(actual[mask].mean()))
            else:
                observed_freq.append(float("nan"))

        return {
            "bin_midpoints": bin_midpoints.tolist(),
            "observed_frequency": observed_freq,
            "bin_counts": bin_counts,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"calibrator": self._calibrator}, path)

    def load(self, path: Path) -> None:
        data = joblib.load(path)
        self._calibrator = data["calibrator"]
