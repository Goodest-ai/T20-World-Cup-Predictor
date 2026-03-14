"""Advanced feature computations for T20 World Cup prediction.

Includes T20WC-specific features not present in the IPL system:
1. Subcontinent Conditions Familiarity
2. Knockout Pressure Index
3. Tournament Form (within-tournament momentum)
4. Powerplay Specialist Rating
5. Death Bowling Reliability Score
6. Squad Fatigue / Workload Index
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from t20wc_predictor.config.settings import FeatureConfig
from t20wc_predictor.config.tournament import STAGE_PRESSURE, SUBCONTINENT_TEAMS
from t20wc_predictor.config.venues import is_subcontinent_venue


def compute_conditions_familiarity(
    matches_df: pd.DataFrame,
    team: str,
    venue: str,
    before_date: str,
) -> float:
    """Compute how familiar a team is with subcontinent conditions.

    Subcontinent teams playing in India/Sri Lanka have a natural advantage.
    This feature quantifies it based on:
    - Is the team from the subcontinent?
    - How many matches has the team played at this venue or in the host country?

    Returns score in [0.0, 1.0]: 1.0 = very familiar, 0.0 = completely unfamiliar.
    """
    is_subcontinent_team = team in SUBCONTINENT_TEAMS
    is_subcontinent = is_subcontinent_venue(venue)

    if not is_subcontinent:
        return 0.5  # neutral if not playing in subcontinent

    # Base from team origin
    base = 0.7 if is_subcontinent_team else 0.3

    # Bonus for recent matches at subcontinent venues
    prior = matches_df[
        (matches_df["date"] < before_date)
        & ((matches_df["team_1"] == team) | (matches_df["team_2"] == team))
    ]

    if len(prior) == 0:
        return base

    # Count subcontinent venue matches in last 2 years
    recent_cutoff = pd.Timestamp(before_date) - pd.Timedelta(days=730)
    recent = prior[prior["date"] >= recent_cutoff]

    subcon_matches = 0
    for _, m in recent.iterrows():
        if is_subcontinent_venue(m["venue"]):
            subcon_matches += 1

    experience_bonus = min(subcon_matches * 0.03, 0.2)

    return round(min(base + experience_bonus, 1.0), 4)


def compute_knockout_pressure(
    matches_df: pd.DataFrame,
    team: str,
    stage: str,
    before_date: str,
) -> float:
    """Compute knockout pressure factor.

    Teams with more ICC tournament knockout experience handle pressure better.
    Returns score in [0.0, 1.0]: 1.0 = experienced under pressure.
    """
    stage_pressure = STAGE_PRESSURE.get(stage, 0.3)

    # Count prior World Cup knockout matches
    prior = matches_df[
        (matches_df["date"] < before_date)
        & (matches_df["is_world_cup"] == True)
        & ((matches_df["team_1"] == team) | (matches_df["team_2"] == team))
    ]

    knockout_stages = {"semi_final", "final", "semi-final", "quarter-final",
                       "Super Eight", "Super 8", "knockout"}
    knockout_matches = prior[prior["stage"].isin(knockout_stages)]

    n_knockout = len(knockout_matches)
    if n_knockout == 0:
        # No knockout experience: pressure hits harder
        pressure_handling = 0.3
    else:
        # More experience = better handling
        wins = knockout_matches[knockout_matches["winner"] == team]
        win_rate = len(wins) / n_knockout if n_knockout > 0 else 0.0
        pressure_handling = min(0.4 + 0.1 * n_knockout + 0.2 * win_rate, 1.0)

    # Combine: stage pressure * (1 - experience deficit)
    # High stage pressure + low experience = large negative signal
    # High stage pressure + high experience = small/positive signal
    return round(pressure_handling * stage_pressure, 4)


def compute_tournament_form(
    matches_df: pd.DataFrame,
    team: str,
    before_date: str,
    tournament_start_date: str = "2026-02-07",
) -> float:
    """Compute within-tournament momentum.

    Only looks at matches within the current tournament.
    More predictive than general form for knockout stages.

    Returns [0.0, 1.0]: 1.0 = unbeaten in tournament.
    """
    tourney_matches = matches_df[
        (matches_df["date"] >= tournament_start_date)
        & (matches_df["date"] < before_date)
        & ((matches_df["team_1"] == team) | (matches_df["team_2"] == team))
        & (matches_df["winner"].notna())
    ].sort_values("date")

    n = len(tourney_matches)
    if n == 0:
        return 0.5  # no tournament data yet

    # Exponentially weighted recent form
    decay = 0.8
    wins = []
    for _, row in tourney_matches.iterrows():
        wins.append(1.0 if row["winner"] == team else 0.0)

    weights = [decay ** (n - i - 1) for i in range(n)]
    momentum = sum(w * r for w, r in zip(weights, wins)) / sum(weights)

    return round(momentum, 4)


def compute_workload_index(
    matches_df: pd.DataFrame,
    ball_df: pd.DataFrame,
    team: str,
    playing_xi: list[str],
    match_date: str,
    config: FeatureConfig | None = None,
) -> float:
    """Compute team fatigue from tournament schedule density.

    T20 World Cup has matches every 2-3 days. Teams with back-to-back games
    show measurable performance drops.
    """
    cfg = config or FeatureConfig()
    ref_date = pd.Timestamp(match_date)
    window_start = ref_date - pd.Timedelta(days=cfg.fatigue_window_days)

    recent = matches_df[
        (matches_df["date"] >= window_start)
        & (matches_df["date"] < ref_date)
        & ((matches_df["team_1"] == team) | (matches_df["team_2"] == team))
    ]

    if len(recent) == 0:
        return 1.0

    player_fatigue = []
    for player in playing_xi:
        recent_ids = recent["match_id"].tolist()
        player_recent = ball_df[
            (ball_df["match_id"].isin(recent_ids))
            & ((ball_df["batter"] == player) | (ball_df["bowler"] == player))
        ]

        matches_played = player_recent["match_id"].nunique()
        fatigue = max(
            cfg.fatigue_floor,
            1.0 - cfg.fatigue_decay_per_match * matches_played,
        )

        bowler_balls = ball_df[
            (ball_df["match_id"].isin(recent_ids))
            & (ball_df["bowler"] == player)
        ]
        overs_bowled = len(bowler_balls) / 6.0
        if overs_bowled > 8:
            fatigue *= 0.95

        player_fatigue.append(fatigue)

    return round(np.mean(player_fatigue) if player_fatigue else 1.0, 4)


def compute_powerplay_rating(
    ball_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    team: str,
    before_date: str,
    batting: bool = True,
    config: FeatureConfig | None = None,
) -> float:
    """Compute team's T20I powerplay performance rating."""
    cfg = config or FeatureConfig()

    prior_ids = set(
        matches_df[matches_df["date"] < before_date]["match_id"].tolist()
    )

    pp_balls = ball_df[
        (ball_df["match_id"].isin(prior_ids))
        & (ball_df["over"] < 6)
    ]

    if len(pp_balls) == 0:
        return 0.0

    if batting:
        team_pp = pp_balls[pp_balls["batting_team"] == team]
    else:
        team_match_ids = set(
            matches_df[
                (matches_df["date"] < before_date)
                & ((matches_df["team_1"] == team) | (matches_df["team_2"] == team))
            ]["match_id"].tolist()
        )
        team_pp = pp_balls[
            (pp_balls["match_id"].isin(team_match_ids))
            & (pp_balls["batting_team"] != team)
        ]

    innings_count = team_pp.groupby("match_id")["innings"].first().nunique()
    if innings_count < cfg.powerplay_min_innings:
        return 0.0

    if batting:
        total_runs = team_pp["total_runs"].sum()
        total_balls = len(team_pp)
        team_rr = (total_runs / total_balls * 6) if total_balls > 0 else 7.0

        league_runs = pp_balls["total_runs"].sum()
        league_balls = len(pp_balls)
        league_rr = (league_runs / league_balls * 6) if league_balls > 0 else 7.0

        rr_std = 1.5
        return round((team_rr - league_rr) / rr_std, 4)
    else:
        total_runs = team_pp["total_runs"].sum()
        total_balls = len(team_pp)
        team_economy = (total_runs / total_balls * 6) if total_balls > 0 else 7.5

        league_runs = pp_balls["total_runs"].sum()
        league_balls = len(pp_balls)
        league_economy = (league_runs / league_balls * 6) if league_balls > 0 else 7.5

        econ_std = 1.5
        return round(-(team_economy - league_economy) / econ_std, 4)


def compute_death_bowling_score(
    ball_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    team: str,
    before_date: str,
    config: FeatureConfig | None = None,
) -> float:
    """Compute death bowling reliability score for a T20I team."""
    cfg = config or FeatureConfig()

    prior_ids = set(
        matches_df[matches_df["date"] < before_date]["match_id"].tolist()
    )

    death_balls = ball_df[
        (ball_df["match_id"].isin(prior_ids))
        & (ball_df["over"] >= 16)
        & (ball_df["over"] <= 19)
    ]

    if len(death_balls) == 0:
        return 0.0

    team_match_ids = set(
        matches_df[
            (matches_df["date"] < before_date)
            & ((matches_df["team_1"] == team) | (matches_df["team_2"] == team))
        ]["match_id"].tolist()
    )

    team_death = death_balls[
        (death_balls["match_id"].isin(team_match_ids))
        & (death_balls["batting_team"] != team)
    ]

    total_balls = len(team_death)
    if total_balls < cfg.death_min_overs * 6:
        return 0.0

    runs = team_death["total_runs"].sum()
    dots = team_death["is_dot"].sum()
    boundaries = team_death["is_boundary"].sum()
    wickets = team_death["is_wicket"].sum()

    economy = runs / total_balls * 6
    dot_pct = dots / total_balls * 100
    boundary_pct = boundaries / total_balls * 100
    wpo = wickets / (total_balls / 6)

    # T20I death over averages
    league_economy = 9.5
    league_dot_pct = 30.0
    league_boundary_pct = 16.0
    league_wpo = 1.1

    econ_std = 2.0
    dot_std = 6.0
    boundary_std = 5.0
    wpo_std = 0.5

    z_economy = -(economy - league_economy) / econ_std
    z_dots = (dot_pct - league_dot_pct) / dot_std
    z_boundary = -(boundary_pct - league_boundary_pct) / boundary_std
    z_wickets = (wpo - league_wpo) / wpo_std

    return round(0.3 * z_economy + 0.25 * z_dots + 0.2 * z_boundary + 0.25 * z_wickets, 4)


def compute_momentum(
    matches_df: pd.DataFrame,
    team: str,
    before_date: str,
    config: FeatureConfig | None = None,
) -> float:
    """Compute general T20I momentum from recent results."""
    cfg = config or FeatureConfig()

    team_matches = matches_df[
        (matches_df["date"] < before_date)
        & ((matches_df["team_1"] == team) | (matches_df["team_2"] == team))
        & (matches_df["winner"].notna())
    ].sort_values("date")

    recent = team_matches.tail(cfg.momentum_window)
    n = len(recent)

    if n == 0:
        return 0.5

    wins = []
    for _, row in recent.iterrows():
        wins.append(1.0 if row["winner"] == team else 0.0)

    weights = [cfg.momentum_decay ** (n - i - 1) for i in range(n)]
    momentum = sum(w * r for w, r in zip(weights, wins)) / sum(weights)

    return round(momentum, 4)
