"""Elo rating system for international T20 teams.

Adapted from the IPL system with key differences:
- Higher K factor (32 vs 20): fewer matches per team, higher variance
- ICC tier-aware initial ratings: Full Members start at 1550, Associates at 1350
- Yearly decay instead of season-based
- World Cup matches weighted higher (K * 1.5)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

from t20wc_predictor.config.settings import EloConfig, ICC_FULL_MEMBERS, normalize_team_name


@dataclass
class EloSystem:
    config: EloConfig = field(default_factory=EloConfig)
    ratings: dict[str, float] = field(default_factory=dict)
    history: list[dict] = field(default_factory=list)

    def get_rating(self, team: str) -> float:
        team = normalize_team_name(team)
        if team not in self.ratings:
            if team in ICC_FULL_MEMBERS:
                self.ratings[team] = self.config.full_member_initial
            else:
                self.ratings[team] = self.config.associate_initial
        return self.ratings[team]

    def expected_score(self, team_a: str, team_b: str) -> float:
        r_a = self.get_rating(team_a)
        r_b = self.get_rating(team_b)
        return 1.0 / (1.0 + 10.0 ** ((r_b - r_a) / 400.0))

    def margin_multiplier(self, win_type: str | None, margin: int | None) -> float:
        if win_type is None or margin is None:
            return 1.0
        if win_type == "runs":
            return min(1.0 + math.log1p(margin) / 5.0, self.config.margin_cap)
        elif win_type == "wickets":
            return 1.0 + (10 - margin) * 0.05
        return 1.0

    def update(
        self,
        winner: str,
        loser: str,
        win_type: str | None = None,
        margin: int | None = None,
        is_world_cup: bool = False,
        match_date: str | None = None,
        match_id: str | None = None,
    ) -> None:
        winner = normalize_team_name(winner)
        loser = normalize_team_name(loser)

        r_w_before = self.get_rating(winner)
        r_l_before = self.get_rating(loser)

        e_w = self.expected_score(winner, loser)
        mult = self.margin_multiplier(win_type, margin)

        # World Cup matches get 1.5x K factor (higher stakes, stronger signal)
        k = self.config.k_factor * mult
        if is_world_cup:
            k *= 1.5

        self.ratings[winner] = r_w_before + k * (1.0 - e_w)
        self.ratings[loser] = r_l_before + k * (0.0 - (1.0 - e_w))

        self.history.append({
            "match_id": match_id,
            "date": match_date,
            "winner": winner,
            "loser": loser,
            "winner_elo_before": r_w_before,
            "loser_elo_before": r_l_before,
            "winner_elo_after": self.ratings[winner],
            "loser_elo_after": self.ratings[loser],
            "k_effective": k,
            "is_world_cup": is_world_cup,
        })

    def apply_year_reset(self) -> None:
        """Regress all ratings toward the mean at year boundary."""
        decay = self.config.year_decay
        base = self.config.initial_rating
        for team in self.ratings:
            self.ratings[team] = decay * self.ratings[team] + (1.0 - decay) * base

    def compute_all_ratings(self, matches_df: pd.DataFrame) -> pd.DataFrame:
        """Walk through matches chronologically, computing Elo for each."""
        self.ratings.clear()
        self.history.clear()

        matches = matches_df.sort_values("date").copy()
        elo_records = []
        prev_year = None

        for _, row in matches.iterrows():
            current_year = pd.Timestamp(row["date"]).year

            if prev_year is not None and current_year != prev_year:
                self.apply_year_reset()
            prev_year = current_year

            team_1 = normalize_team_name(row["team_1"])
            team_2 = normalize_team_name(row["team_2"])

            elo_records.append({
                "match_id": row["match_id"],
                "team_1": team_1,
                "team_2": team_2,
                "elo_team_1": self.get_rating(team_1),
                "elo_team_2": self.get_rating(team_2),
            })

            winner = row.get("winner")
            if winner and pd.notna(winner):
                winner = normalize_team_name(winner)
                loser = team_2 if winner == team_1 else team_1
                self.update(
                    winner=winner,
                    loser=loser,
                    win_type=row.get("win_type"),
                    margin=row.get("win_margin"),
                    is_world_cup=bool(row.get("is_world_cup", False)),
                    match_date=str(row["date"]),
                    match_id=row["match_id"],
                )

        return pd.DataFrame(elo_records)
