"""Centralized configuration for the T20 World Cup prediction system."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "t20wc_predictor" / "data"


class APIConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="T20WC_")

    cricapi_key: str = ""
    cricapi_base_url: str = "https://api.cricapi.com/v1"
    weather_api_key: str = ""
    weather_base_url: str = "https://api.openweathermap.org/data/2.5"
    request_timeout_seconds: int = 10
    poll_interval_seconds: int = 30


class EloConfig(BaseSettings):
    k_factor: int = 32  # higher K for internationals (fewer matches, higher variance)
    initial_rating: float = 1500.0
    year_decay: float = 0.85  # yearly regression toward mean
    margin_cap: float = 2.0
    # ICC tiers for initial ratings of new/rare teams
    full_member_initial: float = 1550.0
    associate_initial: float = 1350.0


class LGBMConfig(BaseSettings):
    objective: str = "binary"
    metric: str = "binary_logloss"
    num_leaves: int = 15  # fewer leaves: less T20I data than IPL
    learning_rate: float = 0.03
    n_estimators: int = 600
    min_child_samples: int = 15
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_alpha: float = 0.2
    reg_lambda: float = 2.0  # stronger regularization for sparser data
    early_stopping_rounds: int = 50
    verbose: int = -1

    def to_lgbm_params(self) -> dict:
        return {
            "objective": self.objective,
            "metric": self.metric,
            "num_leaves": self.num_leaves,
            "learning_rate": self.learning_rate,
            "n_estimators": self.n_estimators,
            "min_child_samples": self.min_child_samples,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "reg_alpha": self.reg_alpha,
            "reg_lambda": self.reg_lambda,
            "verbose": self.verbose,
        }


class FeatureConfig(BaseSettings):
    momentum_window: int = 5
    momentum_decay: float = 0.8
    player_min_balls_faced: int = 60  # lower threshold for internationals
    player_min_balls_bowled: int = 36
    player_recency_halflife: int = 20
    matchup_min_balls: int = 20  # lower for international matchups (rarer)
    fatigue_window_days: int = 5  # tighter window in tournament cricket
    fatigue_decay_per_match: float = 0.12
    fatigue_floor: float = 0.7
    powerplay_min_innings: int = 8
    death_min_overs: int = 20


class PathConfig(BaseSettings):
    raw_data_dir: Path = DATA_DIR / "raw"
    processed_data_dir: Path = DATA_DIR / "processed"
    model_dir: Path = DATA_DIR / "models"

    def ensure_dirs(self) -> None:
        for d in [self.raw_data_dir, self.processed_data_dir, self.model_dir]:
            d.mkdir(parents=True, exist_ok=True)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    api: APIConfig = Field(default_factory=APIConfig)
    elo: EloConfig = Field(default_factory=EloConfig)
    lgbm: LGBMConfig = Field(default_factory=LGBMConfig)
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    paths: PathConfig = Field(default_factory=PathConfig)


# ICC Full Member nations (Test-playing countries)
ICC_FULL_MEMBERS = {
    "India", "Australia", "England", "South Africa", "New Zealand",
    "Pakistan", "Sri Lanka", "West Indies", "Bangladesh", "Zimbabwe",
    "Afghanistan", "Ireland",
}

# Team name normalization for Cricsheet data
TEAM_NAME_MAP: dict[str, str] = {
    "U.S.A.": "United States of America",
    "USA": "United States of America",
    "United States": "United States of America",
    "UAE": "United Arab Emirates",
    "U.A.E.": "United Arab Emirates",
    "PNG": "Papua New Guinea",
    "P.N.G.": "Papua New Guinea",
    "Hong Kong": "Hong Kong",
    "Czech Republic": "Czech Republic",
}


def normalize_team_name(name: str) -> str:
    return TEAM_NAME_MAP.get(name, name)


def is_full_member(team: str) -> bool:
    return normalize_team_name(team) in ICC_FULL_MEMBERS
