"""Post-toss log-odds additive adjustment model for T20I matches.

Same mathematical formulation as IPL:
    logit(P_adjusted) = logit(P_baseline) + sum(beta_i * signal_i)

With 5 signals for T20WC (vs 4 for IPL):
    toss, xi, pitch, weather, tournament_form
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


class PostTossAdjustment:
    SIGNAL_NAMES = ["toss", "xi", "pitch", "weather", "tournament_form"]

    def __init__(self):
        self.coefficients: np.ndarray = np.zeros(5)
        self._fitted = False

    def fit(
        self,
        baselines: np.ndarray,
        toss_signals: np.ndarray,
        xi_signals: np.ndarray,
        pitch_signals: np.ndarray,
        weather_signals: np.ndarray,
        tournament_form_signals: np.ndarray,
        outcomes: np.ndarray,
    ) -> dict:
        baselines_clipped = np.clip(baselines, 0.01, 0.99)
        offsets = logit(baselines_clipped)

        X = np.column_stack([
            toss_signals, xi_signals, pitch_signals,
            weather_signals, tournament_form_signals,
        ])
        y = outcomes.astype(float)

        def neg_log_likelihood(betas):
            logits = offsets + X @ betas
            probs = expit(logits)
            ll = np.sum(
                y * np.log(probs + 1e-15) + (1 - y) * np.log(1 - probs + 1e-15)
            )
            penalty = 0.1 * np.sum(betas ** 2)
            return -ll + penalty

        result = minimize(
            neg_log_likelihood,
            x0=np.zeros(5),
            method="L-BFGS-B",
            options={"maxiter": 1000},
        )

        self.coefficients = result.x
        self._fitted = True

        return {
            "coefficients": dict(zip(self.SIGNAL_NAMES, self.coefficients)),
            "success": result.success,
            "neg_log_likelihood": result.fun,
        }

    def adjust(
        self,
        p_baseline: float,
        toss_signal: float = 0.0,
        xi_signal: float = 0.0,
        pitch_signal: float = 0.0,
        weather_signal: float = 0.0,
        tournament_form_signal: float = 0.0,
    ) -> float:
        p_clipped = np.clip(p_baseline, 0.01, 0.99)
        base_logit = logit(p_clipped)

        signals = np.array([
            toss_signal, xi_signal, pitch_signal,
            weather_signal, tournament_form_signal,
        ])
        adjusted_logit = base_logit + np.dot(self.coefficients, signals)

        return float(expit(adjusted_logit))

    def get_adjustment_breakdown(
        self,
        p_baseline: float,
        toss_signal: float = 0.0,
        xi_signal: float = 0.0,
        pitch_signal: float = 0.0,
        weather_signal: float = 0.0,
        tournament_form_signal: float = 0.0,
    ) -> dict:
        signals = [toss_signal, xi_signal, pitch_signal,
                   weather_signal, tournament_form_signal]
        deltas = {
            name: float(coeff * signal)
            for name, coeff, signal in zip(
                self.SIGNAL_NAMES, self.coefficients, signals
            )
        }
        deltas["total_delta"] = sum(deltas.values())
        deltas["p_baseline"] = p_baseline
        deltas["p_adjusted"] = self.adjust(
            p_baseline, toss_signal, xi_signal, pitch_signal,
            weather_signal, tournament_form_signal,
        )
        return deltas

    def compute_toss_signal(
        self,
        toss_winner: str,
        toss_decision: str,
        team_1: str,
        venue_toss_field_win_pct: float,
    ) -> float:
        venue_advantage = venue_toss_field_win_pct - 0.5
        if toss_decision == "field":
            advantage = venue_advantage
        else:
            advantage = -venue_advantage
        if toss_winner == team_1:
            return advantage
        else:
            return -advantage

    def compute_weather_signal(
        self,
        dew_factor: float,
        team_1_bats_first: bool,
    ) -> float:
        if team_1_bats_first:
            return -dew_factor * 0.5
        else:
            return dew_factor * 0.5

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"coefficients": self.coefficients, "fitted": self._fitted},
            path,
        )

    def load(self, path: Path) -> None:
        data = joblib.load(path)
        self.coefficients = data["coefficients"]
        self._fitted = data["fitted"]
