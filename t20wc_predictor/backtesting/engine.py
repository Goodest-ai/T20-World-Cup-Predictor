"""Walk-forward backtesting engine for T20I predictions.

Backtests against past T20 World Cups: 2021, 2022, 2024.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from t20wc_predictor.backtesting.metrics import generate_report, print_report
from t20wc_predictor.config.settings import Settings
from t20wc_predictor.features.pipeline import FEATURE_COLUMNS, TARGET_COLUMN, FeaturePipeline
from t20wc_predictor.models.adjustment import PostTossAdjustment
from t20wc_predictor.models.baseline import BaselineModel
from t20wc_predictor.models.calibration import ProbabilityCalibrator

logger = logging.getLogger(__name__)


class WalkForwardBacktester:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings()
        self.results: list[dict] = []

    def run(
        self,
        matches_df: pd.DataFrame,
        ball_df: pd.DataFrame,
        test_tournaments: list[str] | None = None,
    ) -> pd.DataFrame:
        """Run walk-forward backtesting on T20 World Cup tournaments.

        For each test tournament:
        1. Train on ALL T20I data before that tournament
        2. Predict each match in the test tournament
        3. Record predictions vs actual outcomes
        """
        if test_tournaments is None:
            # Past T20 World Cups to test against
            test_tournaments = ["2021", "2022", "2024"]

        all_results = []

        for year in test_tournaments:
            logger.info("Backtesting T20 World Cup %s...", year)

            # Filter World Cup matches for this year
            wc_matches = matches_df[
                (matches_df["is_world_cup"] == True)
                & (matches_df["season"].astype(str).str.contains(year))
            ]

            if len(wc_matches) == 0:
                logger.warning("No World Cup matches found for %s", year)
                continue

            season_results = self._backtest_tournament(
                matches_df, ball_df, year, wc_matches
            )
            all_results.extend(season_results)
            logger.info("Year %s: %d matches evaluated", year, len(season_results))

        results_df = pd.DataFrame(all_results)
        self.results = all_results

        if len(results_df) > 0:
            report = generate_report(results_df)
            print_report(report)

        return results_df

    def _backtest_tournament(
        self,
        matches_df: pd.DataFrame,
        ball_df: pd.DataFrame,
        test_year: str,
        wc_matches: pd.DataFrame,
    ) -> list[dict]:
        """Backtest a single World Cup tournament."""
        # Training data: all T20I matches before the tournament start
        tournament_start = wc_matches["date"].min()
        train_matches = matches_df[
            matches_df["date"] < tournament_start
        ].reset_index(drop=True)

        if len(train_matches) < 100:
            logger.warning("Insufficient training data for %s", test_year)
            return []

        # Build training features
        logger.info("Building training features (%d matches)...", len(train_matches))
        pipeline = FeaturePipeline(self.settings)
        train_features = pipeline.build_training_features(train_matches, ball_df)

        if len(train_features) < 100:
            return []

        # Train/val split
        val_size = max(30, int(len(train_features) * 0.15))
        X_train = train_features[FEATURE_COLUMNS].iloc[:-val_size]
        y_train = train_features[TARGET_COLUMN].iloc[:-val_size]
        X_val = train_features[FEATURE_COLUMNS].iloc[-val_size:]
        y_val = train_features[TARGET_COLUMN].iloc[-val_size:]

        # Train baseline
        logger.info("Training baseline model...")
        baseline = BaselineModel(self.settings.lgbm)
        baseline.train(X_train, y_train, eval_set=(X_val, y_val))

        # Calibrator
        val_preds = baseline.predict_proba(X_val)
        calibrator = ProbabilityCalibrator()
        calibrator.fit(val_preds, y_val.values)

        # Adjustment model
        train_preds = baseline.predict_proba(train_features[FEATURE_COLUMNS])
        adjustment = PostTossAdjustment()

        toss_signals = (train_features["venue_toss_field_win_pct"] - 0.5).values
        xi_signals = np.zeros(len(train_features))
        pitch_signals = np.zeros(len(train_features))
        weather_signals = train_features["dew_factor"].values
        tournament_form_signals = np.zeros(len(train_features))

        adjustment.fit(
            baselines=train_preds,
            toss_signals=toss_signals,
            xi_signals=xi_signals,
            pitch_signals=pitch_signals,
            weather_signals=weather_signals,
            tournament_form_signals=tournament_form_signals,
            outcomes=train_features[TARGET_COLUMN].values,
        )

        # Evaluate on tournament matches
        combined = pd.concat([train_matches, wc_matches]).reset_index(drop=True)
        test_pipeline = FeaturePipeline(self.settings)
        all_features = test_pipeline.build_training_features(combined, ball_df)

        test_features = all_features[
            all_features["is_world_cup"] == True
        ]
        # Filter to just the target year
        test_features = test_features[
            test_features["season"].astype(str).str.contains(test_year)
        ].reset_index(drop=True)

        results = []
        for _, row in test_features.iterrows():
            features = row[FEATURE_COLUMNS]

            p_baseline = float(baseline.predict_proba(
                pd.DataFrame([features])[FEATURE_COLUMNS]
            )[0])

            toss_sig = float(row.get("venue_toss_field_win_pct", 0.5) - 0.5)
            weather_sig = float(row["dew_factor"])
            p_adjusted = adjustment.adjust(
                p_baseline, toss_signal=toss_sig, weather_signal=weather_sig,
            )
            p_calibrated = calibrator.calibrate_single(p_adjusted)

            results.append({
                "match_id": row.get("match_id", ""),
                "season": str(row.get("season", test_year)),
                "team_1": row.get("team_1", ""),
                "team_2": row.get("team_2", ""),
                "stage": row.get("stage", ""),
                "p_predicted": p_baseline,
                "p_adjusted": p_adjusted,
                "p_calibrated": p_calibrated,
                "actual_outcome": int(row[TARGET_COLUMN]),
            })

        return results
