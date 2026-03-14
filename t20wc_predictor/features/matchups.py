"""Head-to-head team records for T20I matches."""

from __future__ import annotations

import pandas as pd

from t20wc_predictor.config.settings import normalize_team_name


def compute_h2h_features(
    matches_df: pd.DataFrame,
    team_a: str,
    team_b: str,
    before_date: str,
) -> dict:
    """Compute head-to-head features between two international teams."""
    team_a = normalize_team_name(team_a)
    team_b = normalize_team_name(team_b)

    prior = matches_df[matches_df["date"] < before_date]

    h2h = prior[
        ((prior["team_1"] == team_a) & (prior["team_2"] == team_b))
        | ((prior["team_1"] == team_b) & (prior["team_2"] == team_a))
    ]

    n_matches = len(h2h)
    if n_matches == 0:
        return {
            "h2h_total_matches": 0,
            "h2h_win_pct": 0.50,
            "h2h_recent_3_win_pct": 0.50,
        }

    with_result = h2h[h2h["winner"].notna()]
    if len(with_result) == 0:
        return {
            "h2h_total_matches": n_matches,
            "h2h_win_pct": 0.50,
            "h2h_recent_3_win_pct": 0.50,
        }

    wins_a = (with_result["winner"] == team_a).sum()
    win_pct = wins_a / len(with_result)

    recent = with_result.sort_values("date").tail(3)
    recent_wins_a = (recent["winner"] == team_a).sum()
    recent_win_pct = recent_wins_a / len(recent)

    return {
        "h2h_total_matches": n_matches,
        "h2h_win_pct": round(win_pct, 4),
        "h2h_recent_3_win_pct": round(recent_win_pct, 4),
    }


def compute_bowler_batter_matchup(
    ball_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    bowlers: list[str],
    batters: list[str],
    before_date: str,
    min_balls: int = 20,
) -> dict:
    """Aggregate matchup data for a bowling attack vs batting lineup."""
    prior_ids = set(
        matches_df[matches_df["date"] < before_date]["match_id"].tolist()
    )

    matchup_balls = ball_df[
        (ball_df["match_id"].isin(prior_ids))
        & (ball_df["bowler"].isin(bowlers))
        & (ball_df["batter"].isin(batters))
    ]

    n_balls = len(matchup_balls)
    if n_balls < min_balls:
        return {
            "matchup_sr": 128.0,
            "matchup_dismissal_rate": 0.05,
            "matchup_sample_size": n_balls,
        }

    runs = matchup_balls["batter_runs"].sum()
    wickets = matchup_balls["is_wicket"].sum()

    sr = (runs / n_balls * 100) if n_balls > 0 else 128.0
    dismissal_rate = (wickets / n_balls) if n_balls > 0 else 0.05

    return {
        "matchup_sr": round(sr, 2),
        "matchup_dismissal_rate": round(dismissal_rate, 4),
        "matchup_sample_size": n_balls,
    }
