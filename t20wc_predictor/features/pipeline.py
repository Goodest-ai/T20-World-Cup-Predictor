"""Feature pipeline orchestrator for T20 World Cup predictions.

Produces a 31-feature matrix (vs 27 for IPL) with 4 additional
World Cup-specific features: conditions familiarity, knockout pressure,
tournament form, and ICC tier classification.

OPTIMIZED: Uses pre-indexed lookups and cumulative aggregation to avoid
repeated full-DataFrame scans. Cuts runtime from ~80min to ~5min on 3000+ matches.
"""

from __future__ import annotations

import logging
from collections import defaultdict

import numpy as np
import pandas as pd

from t20wc_predictor.config.settings import Settings, is_full_member, normalize_team_name
from t20wc_predictor.config.tournament import STAGE_PRESSURE, SUBCONTINENT_TEAMS
from t20wc_predictor.config.venues import get_venue_info, is_subcontinent_venue
from t20wc_predictor.features.elo import EloSystem
from t20wc_predictor.features.matchups import compute_h2h_features

logger = logging.getLogger(__name__)

FEATURE_COLUMNS = [
    "elo_team_1",
    "elo_team_2",
    "elo_diff",
    "venue_avg_first_innings",
    "venue_avg_second_innings",
    "venue_chase_win_pct",
    "venue_toss_field_win_pct",
    "venue_boundary_pct",
    "venue_matches_count",
    "h2h_win_pct",
    "h2h_recent_3_win_pct",
    "h2h_total_matches",
    "player_impact_1",
    "player_impact_2",
    "player_impact_diff",
    "pp_batting_1",
    "pp_batting_2",
    "pp_bowling_1",
    "pp_bowling_2",
    "death_bowling_1",
    "death_bowling_2",
    "momentum_1",
    "momentum_2",
    "workload_1",
    "workload_2",
    "dew_factor",
    "conditions_familiarity_1",
    "conditions_familiarity_2",
    "knockout_pressure_1",
    "knockout_pressure_2",
    "is_full_member_both",
]

TARGET_COLUMN = "team_1_wins"


# ── Pre-computation helpers ─────────────────────────────────────

def _precompute_player_cum_stats(ball_df: pd.DataFrame, match_dates: dict[str, str]):
    """Build cumulative player batting/bowling stats indexed by match_id.

    Returns two dicts:
        bat_stats[player][match_id] = {runs, balls, dismissals, boundaries}
        bowl_stats[player][match_id] = {runs_conceded, balls, wickets, dots}

    Stats represent CUMULATIVE values from all matches BEFORE this match_id's date.
    """
    # Sort ball_df by match date for chronological accumulation
    ball_df = ball_df.copy()
    ball_df["_date"] = ball_df["match_id"].map(match_dates)
    ball_df = ball_df.sort_values("_date")

    # Get unique match order
    match_order = ball_df.drop_duplicates("match_id")[["match_id", "_date"]].values.tolist()

    # Per-match aggregates
    batter_match_agg = (
        ball_df.groupby(["match_id", "batter"])
        .agg(
            runs=("batter_runs", "sum"),
            balls=("batter_runs", "count"),
            dismissals=("is_wicket", "sum"),
            boundaries=("is_boundary", "sum"),
        )
        .reset_index()
    )

    bowler_match_agg = (
        ball_df.groupby(["match_id", "bowler"])
        .agg(
            runs_conceded=("total_runs", "sum"),
            balls=("total_runs", "count"),
            wickets=("is_wicket", "sum"),
            dots=("is_dot", "sum"),
        )
        .reset_index()
    )

    # Build cumulative stats: for each match, store the stats BEFORE that match
    bat_running = defaultdict(lambda: {"runs": 0, "balls": 0, "dismissals": 0, "boundaries": 0})
    bowl_running = defaultdict(lambda: {"runs_conceded": 0, "balls": 0, "wickets": 0, "dots": 0})

    bat_cum = {}  # match_id -> {player -> stats}
    bowl_cum = {}

    # Index per-match aggregates
    batter_by_match = defaultdict(list)
    for _, r in batter_match_agg.iterrows():
        batter_by_match[r["match_id"]].append(r)

    bowler_by_match = defaultdict(list)
    for _, r in bowler_match_agg.iterrows():
        bowler_by_match[r["match_id"]].append(r)

    for mid, _ in match_order:
        # Snapshot current cumulative stats BEFORE this match
        # We store references to the running dict, so we need copies
        bat_cum[mid] = {p: dict(s) for p, s in bat_running.items()}
        bowl_cum[mid] = {p: dict(s) for p, s in bowl_running.items()}

        # Update running stats WITH this match's data
        for r in batter_by_match.get(mid, []):
            p = r["batter"]
            bat_running[p]["runs"] += int(r["runs"])
            bat_running[p]["balls"] += int(r["balls"])
            bat_running[p]["dismissals"] += int(r["dismissals"])
            bat_running[p]["boundaries"] += int(r["boundaries"])

        for r in bowler_by_match.get(mid, []):
            p = r["bowler"]
            bowl_running[p]["runs_conceded"] += int(r["runs_conceded"])
            bowl_running[p]["balls"] += int(r["balls"])
            bowl_running[p]["wickets"] += int(r["wickets"])
            bowl_running[p]["dots"] += int(r["dots"])

    return bat_cum, bowl_cum


def _player_impact_from_cum(bat_stats: dict, bowl_stats: dict,
                            player: str, min_bat: int, min_bowl: int) -> float:
    """Compute player impact z-score from pre-computed cumulative stats."""
    bs = bat_stats.get(player, {})
    ws = bowl_stats.get(player, {})

    bat_rating = 0.0
    has_bat = False
    if bs.get("balls", 0) >= min_bat:
        runs = bs["runs"]
        balls = bs["balls"]
        dismissals = bs["dismissals"]
        boundaries = bs["boundaries"]
        sr = (runs / balls * 100) if balls > 0 else 0
        avg = (runs / dismissals) if dismissals > 0 else runs
        boundary_pct = (boundaries / balls * 100) if balls > 0 else 0
        z_sr = (sr - 128.0) / 22.0
        z_avg = (avg - 23.0) / 10.0
        z_bnd = (boundary_pct - 11.0) / 5.0
        bat_rating = 0.4 * z_sr + 0.35 * z_avg + 0.25 * z_bnd
        has_bat = True

    bowl_rating = 0.0
    has_bowl = False
    if ws.get("balls", 0) >= min_bowl:
        rc = ws["runs_conceded"]
        bb = ws["balls"]
        wk = ws["wickets"]
        dt = ws["dots"]
        economy = (rc / bb * 6) if bb > 0 else 8.0
        wr = (wk / bb * 6) if bb > 0 else 0.0
        dot_pct = (dt / bb * 100) if bb > 0 else 0.0
        z_econ = -(economy - 7.8) / 1.5
        z_wr = (wr - 1.1) / 0.5
        z_dot = (dot_pct - 40.0) / 8.0
        bowl_rating = 0.35 * z_econ + 0.35 * z_wr + 0.3 * z_dot
        has_bowl = True

    if has_bat and has_bowl:
        return round(0.5 * bat_rating + 0.5 * bowl_rating, 4)
    elif has_bat:
        return round(bat_rating, 4)
    elif has_bowl:
        return round(bowl_rating, 4)
    return 0.0


def _precompute_team_phase_stats(ball_df: pd.DataFrame, match_dates: dict[str, str],
                                 matches_df: pd.DataFrame):
    """Pre-compute cumulative powerplay and death bowling stats per team.

    Returns two dicts keyed by match_id:
        pp_cum[match_id] = {team -> {bat_runs, bat_balls, bowl_runs, bowl_balls, ...}}
        death_cum[match_id] = {team -> {bowl_runs, bowl_balls, bowl_wickets, bowl_dots, bowl_boundaries}}
    """
    ball_df = ball_df.copy()
    ball_df["_date"] = ball_df["match_id"].map(match_dates)

    # Powerplay: overs 0-5
    pp = ball_df[ball_df["over"] < 6].copy()
    # Death: overs 16-19
    death = ball_df[(ball_df["over"] >= 16) & (ball_df["over"] <= 19)].copy()

    # Build team mapping for each match: which teams played
    match_teams = {}
    for _, row in matches_df.iterrows():
        match_teams[row["match_id"]] = (row["team_1"], row["team_2"])

    # PP aggregation per match per batting team
    pp_match_bat = (
        pp.groupby(["match_id", "batting_team"])
        .agg(runs=("total_runs", "sum"), balls=("total_runs", "count"))
        .reset_index()
    )

    # Death aggregation per match per bowling team (batting_team != bowling team)
    death_match = (
        death.groupby(["match_id", "batting_team"])
        .agg(
            runs=("total_runs", "sum"),
            balls=("total_runs", "count"),
            wickets=("is_wicket", "sum"),
            dots=("is_dot", "sum"),
            boundaries=("is_boundary", "sum"),
        )
        .reset_index()
    )

    # Sort matches chronologically
    match_order = matches_df.sort_values("date")[["match_id"]].values.flatten().tolist()

    # Cumulative PP batting and bowling stats
    pp_running = defaultdict(lambda: {"bat_runs": 0, "bat_balls": 0,
                                       "bowl_runs": 0, "bowl_balls": 0,
                                       "bat_innings": 0, "bowl_innings": 0})
    pp_cum = {}

    # Index pp_match_bat by match_id
    pp_by_match = defaultdict(list)
    for _, r in pp_match_bat.iterrows():
        pp_by_match[r["match_id"]].append(r)

    death_running = defaultdict(lambda: {"runs": 0, "balls": 0, "wickets": 0,
                                          "dots": 0, "boundaries": 0})
    death_cum = {}

    death_by_match = defaultdict(list)
    for _, r in death_match.iterrows():
        death_by_match[r["match_id"]].append(r)

    # League-wide cumulative PP stats
    league_pp_runs = 0
    league_pp_balls = 0

    # League-wide cumulative death stats
    league_death_runs = 0
    league_death_balls = 0

    for mid in match_order:
        # Snapshot before this match
        pp_cum[mid] = {t: dict(s) for t, s in pp_running.items()}
        pp_cum[mid]["_league"] = {"runs": league_pp_runs, "balls": league_pp_balls}
        death_cum[mid] = {t: dict(s) for t, s in death_running.items()}
        death_cum[mid]["_league"] = {"runs": league_death_runs, "balls": league_death_balls}

        teams = match_teams.get(mid)
        if not teams:
            continue

        # Update PP stats
        for r in pp_by_match.get(mid, []):
            bat_team = r["batting_team"]
            bowl_team = teams[1] if bat_team == teams[0] else teams[0]
            pp_running[bat_team]["bat_runs"] += int(r["runs"])
            pp_running[bat_team]["bat_balls"] += int(r["balls"])
            pp_running[bat_team]["bat_innings"] += 1
            pp_running[bowl_team]["bowl_runs"] += int(r["runs"])
            pp_running[bowl_team]["bowl_balls"] += int(r["balls"])
            pp_running[bowl_team]["bowl_innings"] += 1
            league_pp_runs += int(r["runs"])
            league_pp_balls += int(r["balls"])

        # Update death stats
        for r in death_by_match.get(mid, []):
            bat_team = r["batting_team"]
            bowl_team = teams[1] if bat_team == teams[0] else teams[0]
            death_running[bowl_team]["runs"] += int(r["runs"])
            death_running[bowl_team]["balls"] += int(r["balls"])
            death_running[bowl_team]["wickets"] += int(r["wickets"])
            death_running[bowl_team]["dots"] += int(r["dots"])
            death_running[bowl_team]["boundaries"] += int(r["boundaries"])
            league_death_runs += int(r["runs"])
            league_death_balls += int(r["balls"])

    return pp_cum, death_cum


def _compute_pp_rating_from_cum(pp_snap: dict, team: str, batting: bool,
                                min_innings: int) -> float:
    """Compute powerplay z-score rating from pre-computed cumulative snapshot."""
    team_stats = pp_snap.get(team, {})
    league = pp_snap.get("_league", {"runs": 0, "balls": 0})

    if batting:
        t_runs = team_stats.get("bat_runs", 0)
        t_balls = team_stats.get("bat_balls", 0)
        t_innings = team_stats.get("bat_innings", 0)
    else:
        t_runs = team_stats.get("bowl_runs", 0)
        t_balls = team_stats.get("bowl_balls", 0)
        t_innings = team_stats.get("bowl_innings", 0)

    if t_innings < min_innings or t_balls == 0:
        return 0.0

    team_rr = (t_runs / t_balls * 6)
    l_runs, l_balls = league["runs"], league["balls"]
    league_rr = (l_runs / l_balls * 6) if l_balls > 0 else 7.0

    if batting:
        return round((team_rr - league_rr) / 1.5, 4)
    else:
        return round(-(team_rr - league_rr) / 1.5, 4)


def _compute_death_score_from_cum(death_snap: dict, team: str, min_overs: int) -> float:
    """Compute death bowling z-score from pre-computed cumulative snapshot."""
    ts = death_snap.get(team, {})
    total_balls = ts.get("balls", 0)

    if total_balls < min_overs * 6:
        return 0.0

    runs = ts["runs"]
    dots = ts["dots"]
    boundaries = ts["boundaries"]
    wickets = ts["wickets"]

    economy = runs / total_balls * 6
    dot_pct = dots / total_balls * 100
    boundary_pct = boundaries / total_balls * 100
    wpo = wickets / (total_balls / 6)

    z_economy = -(economy - 9.5) / 2.0
    z_dots = (dot_pct - 30.0) / 6.0
    z_boundary = -(boundary_pct - 16.0) / 5.0
    z_wickets = (wpo - 1.1) / 0.5

    return round(0.3 * z_economy + 0.25 * z_dots + 0.2 * z_boundary + 0.25 * z_wickets, 4)


# ── Venue features (cached) ─────────────────────────────────────

class _VenueStatsTracker:
    """Incrementally tracked venue stats for fast lookup."""

    def __init__(self):
        self.venue_matches = defaultdict(list)  # venue -> list of match dicts
        self.venue_balls = defaultdict(lambda: {"first_runs": [], "second_runs": [],
                                                 "total_runs": 0, "boundary_runs": 0})

    def add_match(self, row: dict, first_inn_runs: float, second_inn_runs: float,
                  total_runs: int, boundary_runs: int):
        self.venue_matches[row["venue"]].append(row)
        vb = self.venue_balls[row["venue"]]
        if first_inn_runs > 0:
            vb["first_runs"].append(first_inn_runs)
        if second_inn_runs > 0:
            vb["second_runs"].append(second_inn_runs)
        vb["total_runs"] += total_runs
        vb["boundary_runs"] += boundary_runs

    def get_features(self, venue: str) -> dict:
        matches = self.venue_matches.get(venue, [])
        n = len(matches)
        defaults = {
            "venue_avg_first_innings": 155.0,
            "venue_avg_second_innings": 140.0,
            "venue_chase_win_pct": 0.50,
            "venue_toss_field_win_pct": 0.50,
            "venue_boundary_pct": 0.50,
            "venue_matches_count": 0,
        }
        if n < 3:
            return defaults

        with_result = [m for m in matches if m.get("winner")]
        if with_result:
            chase_wins = 0
            for m in with_result:
                if m["toss_decision"] == "bat":
                    batting_first = m["toss_winner"]
                else:
                    batting_first = m["team_2"] if m["toss_winner"] == m["team_1"] else m["team_1"]
                batting_second = m["team_2"] if batting_first == m["team_1"] else m["team_1"]
                if m["winner"] == batting_second:
                    chase_wins += 1
            chase_win_pct = chase_wins / len(with_result)
        else:
            chase_win_pct = 0.50

        toss_field = [m for m in matches if m["toss_decision"] == "field"]
        if toss_field:
            tf_with_result = [m for m in toss_field if m.get("winner")]
            if tf_with_result:
                tf_wins = sum(1 for m in tf_with_result if m["toss_winner"] == m["winner"])
                toss_field_win_pct = tf_wins / len(tf_with_result)
            else:
                toss_field_win_pct = 0.50
        else:
            toss_field_win_pct = 0.50

        vb = self.venue_balls.get(venue, {})
        first_runs = vb.get("first_runs", [])
        second_runs = vb.get("second_runs", [])
        avg_first = np.mean(first_runs) if first_runs else 155.0
        avg_second = np.mean(second_runs) if second_runs else 140.0
        total_runs = vb.get("total_runs", 0)
        boundary_runs = vb.get("boundary_runs", 0)
        boundary_pct = boundary_runs / total_runs if total_runs > 0 else 0.50

        return {
            "venue_avg_first_innings": round(avg_first, 2),
            "venue_avg_second_innings": round(avg_second, 2),
            "venue_chase_win_pct": round(chase_win_pct, 4),
            "venue_toss_field_win_pct": round(toss_field_win_pct, 4),
            "venue_boundary_pct": round(boundary_pct, 4),
            "venue_matches_count": n,
        }


# ── Dew factor (pure computation, no data needed) ──────────────

def _compute_dew_factor(venue_name: str, match_date: str) -> float:
    venue_info = get_venue_info(venue_name)
    if venue_info is None:
        return 0.3
    dew_base = {"high": 0.7, "medium": 0.4, "low": 0.1}[venue_info.dew_factor]
    try:
        month = pd.Timestamp(match_date).month
    except Exception:
        month = 3
    month_factors = {1: 0.6, 2: 0.7, 3: 0.8, 4: 0.9, 5: 1.0, 6: 1.0}
    month_factor = month_factors.get(month, 0.5)
    return round(dew_base * month_factor * 1.0, 4)


# ── Momentum (matches_df only, already fast) ────────────────────

def _compute_momentum(team_match_history: list[dict], decay: float = 0.8,
                      window: int = 5) -> float:
    recent = team_match_history[-window:] if team_match_history else []
    n = len(recent)
    if n == 0:
        return 0.5
    weights = [decay ** (n - i - 1) for i in range(n)]
    wins = [1.0 if m["won"] else 0.0 for m in recent]
    return round(sum(w * r for w, r in zip(weights, wins)) / sum(weights), 4)


# ── Conditions familiarity (fast with pre-tracked match counts) ──

def _compute_conditions_familiarity(team: str, venue: str,
                                     subcon_match_count: int) -> float:
    is_subcontinent_team = team in SUBCONTINENT_TEAMS
    is_subcon = is_subcontinent_venue(venue)

    if not is_subcon:
        return 0.5

    base = 0.7 if is_subcontinent_team else 0.3
    experience_bonus = min(subcon_match_count * 0.03, 0.2)
    return round(min(base + experience_bonus, 1.0), 4)


# ── Knockout pressure ───────────────────────────────────────────

def _compute_knockout_pressure(team: str, stage: str,
                                knockout_total: int, knockout_wins: int) -> float:
    stage_pressure = STAGE_PRESSURE.get(stage, 0.3)
    if knockout_total == 0:
        pressure_handling = 0.3
    else:
        win_rate = knockout_wins / knockout_total
        pressure_handling = min(0.4 + 0.1 * knockout_total + 0.2 * win_rate, 1.0)
    return round(pressure_handling * stage_pressure, 4)


# ── Workload (simplified: use match count in window) ────────────

def _compute_workload(recent_match_count: int, fatigue_decay: float = 0.05,
                      fatigue_floor: float = 0.7) -> float:
    if recent_match_count == 0:
        return 1.0
    fatigue = max(fatigue_floor, 1.0 - fatigue_decay * recent_match_count)
    return round(fatigue, 4)


# ── Main Pipeline Class ────────────────────────────────────────

class FeaturePipeline:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings()
        self.elo_system = EloSystem(config=self.settings.elo)
        self._elo_df: pd.DataFrame | None = None

    def build_training_features(
        self,
        matches_df: pd.DataFrame,
        ball_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Build feature matrix for all matches with optimized batch pre-computation."""
        matches = matches_df.sort_values("date").reset_index(drop=True)
        total = len(matches)

        logger.info("Computing Elo ratings for %d matches...", total)
        self._elo_df = self.elo_system.compute_all_ratings(matches)

        # ── Step 1: Build match date map ──
        match_dates = dict(zip(matches["match_id"], matches["date"].astype(str)))

        # ── Step 2: Pre-compute per-match ball aggregates for venue tracking ──
        logger.info("Pre-computing ball aggregates...")
        ball_innings_totals = (
            ball_df.groupby(["match_id", "innings"])
            .agg(total_runs=("total_runs", "sum"))
            .reset_index()
        )
        # Compute boundary runs per match
        _bdf = ball_df.copy()
        _bdf["_boundary_runs"] = _bdf["batter_runs"] * _bdf["is_boundary"].astype(int)
        ball_match_totals = (
            _bdf.groupby("match_id")
            .agg(
                total_runs=("total_runs", "sum"),
                boundary_runs=("_boundary_runs", "sum"),
            )
            .reset_index()
        )
        del _bdf

        innings_lookup = defaultdict(dict)
        for _, r in ball_innings_totals.iterrows():
            innings_lookup[r["match_id"]][int(r["innings"])] = int(r["total_runs"])

        match_ball_totals = {}
        for _, r in ball_match_totals.iterrows():
            match_ball_totals[r["match_id"]] = {
                "total_runs": int(r["total_runs"]),
                "boundary_runs": int(r["boundary_runs"]),
            }

        # ── Step 3: Pre-compute cumulative player stats ──
        logger.info("Pre-computing cumulative player stats...")
        bat_cum, bowl_cum = _precompute_player_cum_stats(ball_df, match_dates)

        # ── Step 4: Pre-compute cumulative team powerplay/death stats ──
        logger.info("Pre-computing cumulative team phase stats...")
        pp_cum, death_cum = _precompute_team_phase_stats(ball_df, match_dates, matches)

        # ── Step 5: Build per-match XI lookup from ball data ──
        logger.info("Building per-match XI lookup...")
        ball_batters = ball_df.groupby(["match_id", "batting_team"])["batter"].apply(set).to_dict()
        ball_bowlers = ball_df.groupby(["match_id", "batting_team"])["bowler"].apply(set).to_dict()

        def get_xi(match_id: str, team: str, other_team: str) -> list[str]:
            batters = ball_batters.get((match_id, team), set())
            bowlers = ball_bowlers.get((match_id, other_team), set())  # team bowls when other bats
            return list(batters | bowlers)

        # ── Step 6: Incremental trackers ──
        venue_tracker = _VenueStatsTracker()
        # Per-team match history for momentum
        team_history = defaultdict(list)  # team -> [{won: bool}]
        # Per-team recent match count (last 14 days) for workload
        team_recent_matches = defaultdict(list)  # team -> [date_str]
        # Per-team subcontinent match count (last 2 years) for conditions familiarity
        team_subcon_matches = defaultdict(list)  # team -> [date_str]
        # Per-team WC knockout stats for knockout pressure
        team_knockout_total = defaultdict(int)
        team_knockout_wins = defaultdict(int)

        knockout_stages = {"semi_final", "final", "semi-final", "quarter-final",
                           "Super Eight", "Super 8", "knockout"}

        # ── Step 7: Main loop — build features per match ──
        logger.info("Building features for %d matches...", total)
        feature_rows = []
        cfg = self.settings.features

        for idx in range(total):
            if idx % 500 == 0:
                logger.info("Processing match %d / %d", idx, total)

            row = matches.iloc[idx]
            team_1 = row["team_1"]
            team_2 = row["team_2"]
            venue = row["venue"]
            date_str = str(row["date"])
            winner = row.get("winner")
            match_id = row["match_id"]

            if pd.isna(winner):
                # Still update trackers even for no-result matches
                self._update_trackers_post(
                    row, match_id, team_1, team_2, venue, date_str, winner,
                    venue_tracker, innings_lookup, match_ball_totals,
                    team_history, team_recent_matches, team_subcon_matches,
                    team_knockout_total, team_knockout_wins, knockout_stages,
                )
                continue

            # Elo
            elo_row = self._elo_df.iloc[idx]
            elo_1 = elo_row["elo_team_1"]
            elo_2 = elo_row["elo_team_2"]

            # Venue
            venue_feats = venue_tracker.get_features(venue)

            # H2H
            h2h = compute_h2h_features(matches, team_1, team_2, date_str)

            # Player impact from pre-computed cumulative stats
            xi_1 = get_xi(match_id, team_1, team_2)
            xi_2 = get_xi(match_id, team_2, team_1)

            bat_snap = bat_cum.get(match_id, {})
            bowl_snap = bowl_cum.get(match_id, {})
            pi_1 = sum(
                _player_impact_from_cum(bat_snap, bowl_snap, p,
                                        cfg.player_min_balls_faced, cfg.player_min_balls_bowled)
                for p in xi_1
            )
            pi_2 = sum(
                _player_impact_from_cum(bat_snap, bowl_snap, p,
                                        cfg.player_min_balls_faced, cfg.player_min_balls_bowled)
                for p in xi_2
            )

            # Powerplay from pre-computed cumulative stats
            pp_snap = pp_cum.get(match_id, {})
            pp_bat_1 = _compute_pp_rating_from_cum(pp_snap, team_1, True, cfg.powerplay_min_innings)
            pp_bat_2 = _compute_pp_rating_from_cum(pp_snap, team_2, True, cfg.powerplay_min_innings)
            pp_bowl_1 = _compute_pp_rating_from_cum(pp_snap, team_1, False, cfg.powerplay_min_innings)
            pp_bowl_2 = _compute_pp_rating_from_cum(pp_snap, team_2, False, cfg.powerplay_min_innings)

            # Death bowling
            death_snap = death_cum.get(match_id, {})
            death_1 = _compute_death_score_from_cum(death_snap, team_1, cfg.death_min_overs)
            death_2 = _compute_death_score_from_cum(death_snap, team_2, cfg.death_min_overs)

            # Momentum
            mom_1 = _compute_momentum(team_history[team_1], cfg.momentum_decay, cfg.momentum_window)
            mom_2 = _compute_momentum(team_history[team_2], cfg.momentum_decay, cfg.momentum_window)

            # Workload (recent match count in fatigue window)
            ref_date = pd.Timestamp(date_str)
            window_start = ref_date - pd.Timedelta(days=cfg.fatigue_window_days)
            recent_1 = sum(1 for d in team_recent_matches[team_1] if pd.Timestamp(d) >= window_start)
            recent_2 = sum(1 for d in team_recent_matches[team_2] if pd.Timestamp(d) >= window_start)
            wl_1 = _compute_workload(recent_1, cfg.fatigue_decay_per_match, cfg.fatigue_floor)
            wl_2 = _compute_workload(recent_2, cfg.fatigue_decay_per_match, cfg.fatigue_floor)

            # Dew
            dew = _compute_dew_factor(venue, date_str)

            # Conditions familiarity
            cutoff_2y = ref_date - pd.Timedelta(days=730)
            subcon_1 = sum(1 for d in team_subcon_matches[team_1] if pd.Timestamp(d) >= cutoff_2y)
            subcon_2 = sum(1 for d in team_subcon_matches[team_2] if pd.Timestamp(d) >= cutoff_2y)
            cf_1 = _compute_conditions_familiarity(team_1, venue, subcon_1)
            cf_2 = _compute_conditions_familiarity(team_2, venue, subcon_2)

            # Knockout pressure
            stage = row.get("stage", "bilateral")
            kp_1 = _compute_knockout_pressure(team_1, stage,
                                               team_knockout_total[team_1], team_knockout_wins[team_1])
            kp_2 = _compute_knockout_pressure(team_2, stage,
                                               team_knockout_total[team_2], team_knockout_wins[team_2])

            # ICC tier
            both_full = int(is_full_member(team_1) and is_full_member(team_2))

            team_1_wins = 1 if normalize_team_name(winner) == team_1 else 0

            feature_rows.append({
                "match_id": match_id,
                "date": row["date"],
                "season": row["season"],
                "team_1": team_1,
                "team_2": team_2,
                "venue": venue,
                "stage": stage,
                "is_world_cup": row.get("is_world_cup", False),
                "elo_team_1": elo_1,
                "elo_team_2": elo_2,
                "elo_diff": elo_1 - elo_2,
                "venue_avg_first_innings": venue_feats["venue_avg_first_innings"],
                "venue_avg_second_innings": venue_feats["venue_avg_second_innings"],
                "venue_chase_win_pct": venue_feats["venue_chase_win_pct"],
                "venue_toss_field_win_pct": venue_feats["venue_toss_field_win_pct"],
                "venue_boundary_pct": venue_feats["venue_boundary_pct"],
                "venue_matches_count": venue_feats["venue_matches_count"],
                "h2h_win_pct": h2h["h2h_win_pct"],
                "h2h_recent_3_win_pct": h2h["h2h_recent_3_win_pct"],
                "h2h_total_matches": h2h["h2h_total_matches"],
                "player_impact_1": round(pi_1, 4),
                "player_impact_2": round(pi_2, 4),
                "player_impact_diff": round(pi_1 - pi_2, 4),
                "pp_batting_1": pp_bat_1,
                "pp_batting_2": pp_bat_2,
                "pp_bowling_1": pp_bowl_1,
                "pp_bowling_2": pp_bowl_2,
                "death_bowling_1": death_1,
                "death_bowling_2": death_2,
                "momentum_1": mom_1,
                "momentum_2": mom_2,
                "workload_1": wl_1,
                "workload_2": wl_2,
                "dew_factor": dew,
                "conditions_familiarity_1": cf_1,
                "conditions_familiarity_2": cf_2,
                "knockout_pressure_1": kp_1,
                "knockout_pressure_2": kp_2,
                "is_full_member_both": both_full,
                TARGET_COLUMN: team_1_wins,
            })

            # Update trackers AFTER feature extraction (temporal safety)
            self._update_trackers_post(
                row, match_id, team_1, team_2, venue, date_str, winner,
                venue_tracker, innings_lookup, match_ball_totals,
                team_history, team_recent_matches, team_subcon_matches,
                team_knockout_total, team_knockout_wins, knockout_stages,
            )

        df = pd.DataFrame(feature_rows)
        logger.info("Built feature matrix: %d matches x %d features", len(df), len(FEATURE_COLUMNS))
        return df

    @staticmethod
    def _update_trackers_post(
        row, match_id, team_1, team_2, venue, date_str, winner,
        venue_tracker, innings_lookup, match_ball_totals,
        team_history, team_recent_matches, team_subcon_matches,
        team_knockout_total, team_knockout_wins, knockout_stages,
    ):
        """Update all incremental trackers after processing a match."""
        # Venue tracker
        inn = innings_lookup.get(match_id, {})
        mbt = match_ball_totals.get(match_id, {"total_runs": 0, "boundary_runs": 0})
        venue_tracker.add_match(
            {"venue": venue, "winner": winner, "toss_winner": row["toss_winner"],
             "toss_decision": row["toss_decision"], "team_1": team_1, "team_2": team_2},
            first_inn_runs=inn.get(1, 0),
            second_inn_runs=inn.get(2, 0),
            total_runs=mbt["total_runs"],
            boundary_runs=mbt["boundary_runs"],
        )

        # Team match history (momentum)
        if pd.notna(winner):
            team_history[team_1].append({"won": winner == team_1})
            team_history[team_2].append({"won": winner == team_2})

        # Recent matches (workload)
        team_recent_matches[team_1].append(date_str)
        team_recent_matches[team_2].append(date_str)

        # Subcontinent matches (conditions familiarity)
        if is_subcontinent_venue(venue):
            team_subcon_matches[team_1].append(date_str)
            team_subcon_matches[team_2].append(date_str)

        # Knockout stats
        stage = row.get("stage", "bilateral")
        is_wc = row.get("is_world_cup", False)
        if is_wc and stage in knockout_stages and pd.notna(winner):
            team_knockout_total[team_1] += 1
            team_knockout_total[team_2] += 1
            team_knockout_wins[winner] += 1

    def build_single_match_features(
        self,
        team_a: str,
        team_b: str,
        venue: str,
        date: str,
        matches_df: pd.DataFrame,
        ball_df: pd.DataFrame,
        stage: str = "semi_final",
        playing_xi_a: list[str] | None = None,
        playing_xi_b: list[str] | None = None,
    ) -> dict:
        """Compute features for a single upcoming match.

        This method uses the original per-function approach (acceptable for single match).
        """
        from t20wc_predictor.features.advanced import (
            compute_conditions_familiarity,
            compute_death_bowling_score,
            compute_knockout_pressure,
            compute_momentum,
            compute_powerplay_rating,
            compute_workload_index,
        )
        from t20wc_predictor.features.player import compute_team_player_impact
        from t20wc_predictor.features.venue import compute_dew_factor, compute_venue_features

        team_a = normalize_team_name(team_a)
        team_b = normalize_team_name(team_b)

        elo_a = self.elo_system.get_rating(team_a)
        elo_b = self.elo_system.get_rating(team_b)

        venue_feats = compute_venue_features(matches_df, ball_df, venue, date)
        h2h = compute_h2h_features(matches_df, team_a, team_b, date)

        xi_a = playing_xi_a or []
        xi_b = playing_xi_b or []

        pi_a = compute_team_player_impact(xi_a, ball_df, matches_df, date, self.settings.features) if xi_a else 0.0
        pi_b = compute_team_player_impact(xi_b, ball_df, matches_df, date, self.settings.features) if xi_b else 0.0

        pp_bat_a = compute_powerplay_rating(ball_df, matches_df, team_a, date, True, self.settings.features)
        pp_bat_b = compute_powerplay_rating(ball_df, matches_df, team_b, date, True, self.settings.features)
        pp_bowl_a = compute_powerplay_rating(ball_df, matches_df, team_a, date, False, self.settings.features)
        pp_bowl_b = compute_powerplay_rating(ball_df, matches_df, team_b, date, False, self.settings.features)

        death_a = compute_death_bowling_score(ball_df, matches_df, team_a, date, self.settings.features)
        death_b = compute_death_bowling_score(ball_df, matches_df, team_b, date, self.settings.features)

        mom_a = compute_momentum(matches_df, team_a, date, self.settings.features)
        mom_b = compute_momentum(matches_df, team_b, date, self.settings.features)

        wl_a = compute_workload_index(matches_df, ball_df, team_a, xi_a, date, self.settings.features) if xi_a else 1.0
        wl_b = compute_workload_index(matches_df, ball_df, team_b, xi_b, date, self.settings.features) if xi_b else 1.0

        dew = compute_dew_factor(venue, date)
        cf_a = compute_conditions_familiarity(matches_df, team_a, venue, date)
        cf_b = compute_conditions_familiarity(matches_df, team_b, venue, date)
        kp_a = compute_knockout_pressure(matches_df, team_a, stage, date)
        kp_b = compute_knockout_pressure(matches_df, team_b, stage, date)

        both_full = int(is_full_member(team_a) and is_full_member(team_b))

        return {
            "elo_team_1": elo_a, "elo_team_2": elo_b, "elo_diff": elo_a - elo_b,
            "venue_avg_first_innings": venue_feats["venue_avg_first_innings"],
            "venue_avg_second_innings": venue_feats["venue_avg_second_innings"],
            "venue_chase_win_pct": venue_feats["venue_chase_win_pct"],
            "venue_toss_field_win_pct": venue_feats["venue_toss_field_win_pct"],
            "venue_boundary_pct": venue_feats["venue_boundary_pct"],
            "venue_matches_count": venue_feats["venue_matches_count"],
            "h2h_win_pct": h2h["h2h_win_pct"],
            "h2h_recent_3_win_pct": h2h["h2h_recent_3_win_pct"],
            "h2h_total_matches": h2h["h2h_total_matches"],
            "player_impact_1": pi_a, "player_impact_2": pi_b,
            "player_impact_diff": pi_a - pi_b,
            "pp_batting_1": pp_bat_a, "pp_batting_2": pp_bat_b,
            "pp_bowling_1": pp_bowl_a, "pp_bowling_2": pp_bowl_b,
            "death_bowling_1": death_a, "death_bowling_2": death_b,
            "momentum_1": mom_a, "momentum_2": mom_b,
            "workload_1": wl_a, "workload_2": wl_b,
            "dew_factor": dew,
            "conditions_familiarity_1": cf_a, "conditions_familiarity_2": cf_b,
            "knockout_pressure_1": kp_a, "knockout_pressure_2": kp_b,
            "is_full_member_both": both_full,
        }
