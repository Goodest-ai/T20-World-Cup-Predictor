"""LightGBM baseline model for pre-toss T20I win probability prediction."""

from __future__ import annotations

from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from t20wc_predictor.config.settings import LGBMConfig
from t20wc_predictor.features.pipeline import FEATURE_COLUMNS


class BaselineModel:
    def __init__(self, config: LGBMConfig | None = None):
        self.config = config or LGBMConfig()
        self.model: lgb.LGBMClassifier | None = None
        self.feature_names: list[str] = list(FEATURE_COLUMNS)

    def train(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        eval_set: tuple[pd.DataFrame, pd.Series] | None = None,
    ) -> None:
        params = self.config.to_lgbm_params()
        self.model = lgb.LGBMClassifier(**params)

        fit_kwargs: dict = {}
        if eval_set is not None:
            X_val, y_val = eval_set
            fit_kwargs["eval_set"] = [(X_val, y_val)]
            fit_kwargs["callbacks"] = [
                lgb.early_stopping(stopping_rounds=self.config.early_stopping_rounds),
                lgb.log_evaluation(period=0),
            ]

        self.feature_names = list(X.columns)
        self.model.fit(X, y, **fit_kwargs)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not trained. Call train() first.")
        proba = self.model.predict_proba(X[self.feature_names])
        return proba[:, 1]

    def predict_single(self, features: dict) -> float:
        X = pd.DataFrame([features])[self.feature_names]
        return float(self.predict_proba(X)[0])

    def feature_importance(self) -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("Model not trained.")
        return (
            pd.DataFrame({
                "feature": self.feature_names,
                "importance": self.model.feature_importances_,
            })
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"model": self.model, "feature_names": self.feature_names, "config": self.config},
            path,
        )

    def load(self, path: Path) -> None:
        data = joblib.load(path)
        self.model = data["model"]
        self.feature_names = data["feature_names"]
        self.config = data.get("config", self.config)
