"""Player impact rating computation for T20I cricket.

Adapted for international cricket:
- Lower minimum sample thresholds (fewer matches per player)
- League averages calibrated to T20I norms (lower than IPL)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from t20wc_predictor.config.settings import FeatureConfig


def compute_batting_rating(
    ball_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    player: str,
    before_date: str,
    config: FeatureConfig | None = None,
) -> float:
    """Compute a batter's impact rating as a z-score composite."""
    cfg = config or FeatureConfig()

    player_balls = ball_df[ball_df["batter"] == player].copy()

    if "date" not in player_balls.columns:
        date_map = matches_df.set_index("match_id")["date"].to_dict()
        player_balls["date"] = player_balls["match_id"].map(date_map)

    player_balls = player_balls[player_balls["date"] < before_date]

    if len(player_balls) < cfg.player_min_balls_faced:
        return 0.0

    runs = player_balls["batter_runs"].sum()
    balls = len(player_balls)
    dismissals = player_balls["is_wicket"].sum()
    boundaries = player_balls["is_boundary"].sum()

    sr = (runs / balls * 100) if balls > 0 else 0
    avg = (runs / dismissals) if dismissals > 0 else runs
    boundary_pct = (boundaries / balls * 100) if balls > 0 else 0

    # T20I league averages (slightly lower than IPL)
    league_sr = 128.0
    league_avg = 23.0
    league_boundary_pct = 11.0

    sr_std = 22.0
    avg_std = 10.0
    boundary_std = 5.0

    z_sr = (sr - league_sr) / sr_std
    z_avg = (avg - league_avg) / avg_std
    z_boundary = (boundary_pct - league_boundary_pct) / boundary_std

    return round(0.4 * z_sr + 0.35 * z_avg + 0.25 * z_boundary, 4)


def compute_bowling_rating(
    ball_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    player: str,
    before_date: str,
    config: FeatureConfig | None = None,
) -> float:
    """Compute a bowler's impact rating as a z-score composite."""
    cfg = config or FeatureConfig()

    player_balls = ball_df[ball_df["bowler"] == player].copy()

    if "date" not in player_balls.columns:
        date_map = matches_df.set_index("match_id")["date"].to_dict()
        player_balls["date"] = player_balls["match_id"].map(date_map)

    player_balls = player_balls[player_balls["date"] < before_date]

    if len(player_balls) < cfg.player_min_balls_bowled:
        return 0.0

    balls = len(player_balls)
    runs_conceded = player_balls["total_runs"].sum()
    wickets = player_balls["is_wicket"].sum()
    dots = player_balls["is_dot"].sum()

    economy = (runs_conceded / balls * 6) if balls > 0 else 8.0
    wicket_rate = (wickets / balls * 6) if balls > 0 else 0.0
    dot_pct = (dots / balls * 100) if balls > 0 else 0.0

    # T20I averages
    league_economy = 7.8
    league_wr = 1.1
    league_dot_pct = 40.0

    economy_std = 1.5
    wr_std = 0.5
    dot_std = 8.0

    z_economy = -(economy - league_economy) / economy_std
    z_wr = (wicket_rate - league_wr) / wr_std
    z_dot = (dot_pct - league_dot_pct) / dot_std

    return round(0.35 * z_economy + 0.35 * z_wr + 0.3 * z_dot, 4)


def compute_player_impact(
    ball_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    player: str,
    before_date: str,
    config: FeatureConfig | None = None,
) -> float:
    """Compute overall player impact (auto-detects role)."""
    cfg = config or FeatureConfig()
    bat = compute_batting_rating(ball_df, matches_df, player, before_date, cfg)
    bowl = compute_bowling_rating(ball_df, matches_df, player, before_date, cfg)

    has_bat = bat != 0.0
    has_bowl = bowl != 0.0

    if has_bat and has_bowl:
        return round(0.5 * bat + 0.5 * bowl, 4)
    elif has_bat:
        return bat
    elif has_bowl:
        return bowl
    return 0.0


def compute_team_player_impact(
    playing_xi: list[str],
    ball_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    before_date: str,
    config: FeatureConfig | None = None,
) -> float:
    """Sum of individual player impact ratings for a playing XI."""
    total = 0.0
    for player in playing_xi:
        total += compute_player_impact(ball_df, matches_df, player, before_date, config)
    return round(total, 4)
