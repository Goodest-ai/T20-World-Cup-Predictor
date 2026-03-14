"""Tests for T20WC feature computation modules."""

from __future__ import annotations

import pandas as pd
import pytest

from t20wc_predictor.features.advanced import (
    compute_conditions_familiarity,
    compute_death_bowling_score,
    compute_knockout_pressure,
    compute_momentum,
    compute_powerplay_rating,
    compute_tournament_form,
    compute_workload_index,
)
from t20wc_predictor.features.matchups import compute_h2h_features
from t20wc_predictor.features.venue import compute_dew_factor, compute_venue_features


class TestVenueFeatures:
    def test_venue_features_insufficient_data(self, sample_matches_df, sample_ball_df):
        feats = compute_venue_features(
            sample_matches_df, sample_ball_df, "Unknown Ground", "2024-06-10"
        )
        assert feats["venue_matches_count"] == 0

    def test_dew_factor_mumbai_evening(self):
        dew = compute_dew_factor("Wankhede Stadium", "2026-03-05", is_evening=True)
        assert dew > 0.4  # High dew venue, March

    def test_dew_factor_kandy_afternoon(self):
        dew = compute_dew_factor("Pallekele International Cricket Stadium", "2026-02-15", is_evening=False)
        assert dew < 0.2  # Medium dew, afternoon

    def test_dew_factor_unknown_venue(self):
        dew = compute_dew_factor("Unknown Stadium", "2026-03-01")
        assert dew == 0.3


class TestH2HFeatures:
    def test_h2h_no_prior_matches(self, sample_matches_df):
        feats = compute_h2h_features(
            sample_matches_df, "Nepal", "Italy", "2026-03-01"
        )
        assert feats["h2h_total_matches"] == 0

    def test_h2h_with_matches(self, sample_matches_df):
        feats = compute_h2h_features(
            sample_matches_df, "India", "England", "2024-12-01"
        )
        assert feats["h2h_total_matches"] >= 1

    def test_h2h_temporal_ordering(self, sample_matches_df):
        feats = compute_h2h_features(
            sample_matches_df, "India", "England", "2024-01-01"
        )
        assert feats["h2h_total_matches"] == 0


class TestConditionsFamiliarity:
    def test_subcontinent_team_at_home(self, sample_matches_df):
        cf = compute_conditions_familiarity(
            sample_matches_df, "India", "Wankhede Stadium", "2026-03-05"
        )
        assert cf > 0.6  # India at Indian venue

    def test_non_subcontinent_team_away(self, sample_matches_df):
        cf = compute_conditions_familiarity(
            sample_matches_df, "England", "Wankhede Stadium", "2026-03-05"
        )
        assert cf < 0.5  # England at Indian venue


class TestKnockoutPressure:
    def test_pressure_with_experience(self, sample_matches_df):
        kp = compute_knockout_pressure(
            sample_matches_df, "India", "semi_final", "2024-12-01"
        )
        assert kp > 0  # India has WC knockout experience in fixture

    def test_pressure_no_experience(self, sample_matches_df):
        kp = compute_knockout_pressure(
            sample_matches_df, "Nepal", "semi_final", "2026-03-01"
        )
        assert kp > 0  # Still produces a value


class TestTournamentForm:
    def test_form_no_tournament_data(self, sample_matches_df):
        tf = compute_tournament_form(
            sample_matches_df, "India", "2026-03-05", "2026-02-07"
        )
        assert tf == 0.5  # No matches in this tournament yet

    def test_form_all_wins(self):
        df = pd.DataFrame([
            {"date": pd.Timestamp(f"2026-02-{10+i}"), "team_1": "India", "team_2": f"Team{i}",
             "winner": "India", "season": "2025/26", "is_world_cup": True,
             "stage": "group", "venue": "Wankhede Stadium"}
            for i in range(4)
        ])
        tf = compute_tournament_form(df, "India", "2026-02-20", "2026-02-07")
        assert tf > 0.9


class TestMomentum:
    def test_momentum_no_data(self, sample_matches_df):
        m = compute_momentum(sample_matches_df, "Unknown Team", "2026-03-01")
        assert m == 0.5

    def test_momentum_all_wins(self):
        df = pd.DataFrame([
            {"date": pd.Timestamp(f"2026-02-0{i+1}"), "team_1": "A", "team_2": "B",
             "winner": "A", "season": "2025/26"}
            for i in range(5)
        ])
        m = compute_momentum(df, "A", "2026-02-10")
        assert m > 0.9


class TestAdvancedFeatures:
    def test_workload_fully_rested(self, sample_matches_df, sample_ball_df):
        wl = compute_workload_index(
            sample_matches_df, sample_ball_df,
            "India", ["Rohit Sharma"], "2020-01-01"
        )
        assert wl == 1.0

    def test_powerplay_default(self, sample_matches_df, sample_ball_df):
        pp = compute_powerplay_rating(
            sample_ball_df, sample_matches_df,
            "Nepal", "2026-03-01", batting=True
        )
        assert pp == 0.0

    def test_death_bowling_default(self, sample_matches_df, sample_ball_df):
        death = compute_death_bowling_score(
            sample_ball_df, sample_matches_df,
            "Nepal", "2026-03-01"
        )
        assert death == 0.0
