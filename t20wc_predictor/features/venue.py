"""Venue-specific feature extraction for T20I matches."""

from __future__ import annotations

import pandas as pd

from t20wc_predictor.config.venues import get_venue_info


def compute_venue_features(
    matches_df: pd.DataFrame,
    ball_df: pd.DataFrame,
    venue: str,
    before_date: str,
) -> dict:
    """Compute venue features using only T20I matches BEFORE the given date."""
    prior = matches_df[
        (matches_df["venue"] == venue) & (matches_df["date"] < before_date)
    ]

    n_matches = len(prior)
    defaults = {
        "venue_avg_first_innings": 155.0,
        "venue_avg_second_innings": 140.0,
        "venue_chase_win_pct": 0.50,
        "venue_toss_field_win_pct": 0.50,
        "venue_boundary_pct": 0.50,
        "venue_matches_count": 0,
    }

    if n_matches < 3:  # lower threshold for T20I (fewer matches per venue)
        return defaults

    with_result = prior[prior["winner"].notna()]
    if len(with_result) > 0:
        chase_wins = 0
        for _, m in with_result.iterrows():
            if m["toss_decision"] == "bat":
                batting_first = m["toss_winner"]
            else:
                batting_first = (
                    m["team_2"] if m["toss_winner"] == m["team_1"] else m["team_1"]
                )
            batting_second = m["team_2"] if batting_first == m["team_1"] else m["team_1"]
            if m["winner"] == batting_second:
                chase_wins += 1
        chase_win_pct = chase_wins / len(with_result)
    else:
        chase_win_pct = 0.50

    toss_field = prior[prior["toss_decision"] == "field"]
    if len(toss_field) > 0:
        tf_with_result = toss_field[toss_field["winner"].notna()]
        if len(tf_with_result) > 0:
            toss_field_win_pct = (
                tf_with_result["toss_winner"] == tf_with_result["winner"]
            ).mean()
        else:
            toss_field_win_pct = 0.50
    else:
        toss_field_win_pct = 0.50

    venue_match_ids = prior["match_id"].tolist()
    venue_balls = ball_df[ball_df["match_id"].isin(venue_match_ids)]

    if len(venue_balls) > 0:
        innings_totals = (
            venue_balls.groupby(["match_id", "innings"])["total_runs"]
            .sum().reset_index()
        )
        first_inn = innings_totals[innings_totals["innings"] == 1]["total_runs"]
        second_inn = innings_totals[innings_totals["innings"] == 2]["total_runs"]
        avg_first = first_inn.mean() if len(first_inn) > 0 else 155.0
        avg_second = second_inn.mean() if len(second_inn) > 0 else 140.0

        total_runs = venue_balls["total_runs"].sum()
        boundary_runs = venue_balls[venue_balls["is_boundary"]]["batter_runs"].sum()
        boundary_pct = boundary_runs / total_runs if total_runs > 0 else 0.50
    else:
        avg_first = 155.0
        avg_second = 140.0
        boundary_pct = 0.50

    return {
        "venue_avg_first_innings": round(avg_first, 2),
        "venue_avg_second_innings": round(avg_second, 2),
        "venue_chase_win_pct": round(chase_win_pct, 4),
        "venue_toss_field_win_pct": round(toss_field_win_pct, 4),
        "venue_boundary_pct": round(boundary_pct, 4),
        "venue_matches_count": n_matches,
    }


def compute_dew_factor(
    venue_name: str,
    match_date: str,
    is_evening: bool = True,
) -> float:
    """Compute dew impact score between 0.0 and 1.0 for subcontinent venues."""
    venue_info = get_venue_info(venue_name)

    if venue_info is None:
        return 0.3

    dew_base = {"high": 0.7, "medium": 0.4, "low": 0.1}[venue_info.dew_factor]

    try:
        month = pd.Timestamp(match_date).month
    except Exception:
        month = 3  # WC 2026 is Feb-Mar

    # Feb-March is relatively cooler; less dew than May
    month_factors = {1: 0.6, 2: 0.7, 3: 0.8, 4: 0.9, 5: 1.0, 6: 1.0}
    month_factor = month_factors.get(month, 0.5)

    time_factor = 1.0 if is_evening else 0.3

    return round(dew_base * month_factor * time_factor, 4)
