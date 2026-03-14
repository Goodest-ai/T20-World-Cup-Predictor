"""Tests for the T20I Elo rating system."""

from __future__ import annotations

import pytest

from t20wc_predictor.config.settings import EloConfig
from t20wc_predictor.features.elo import EloSystem


class TestEloSystem:
    def test_full_member_initial_rating(self, elo_system):
        assert elo_system.get_rating("India") == 1550.0

    def test_associate_initial_rating(self, elo_system):
        assert elo_system.get_rating("Netherlands") == 1350.0

    def test_expected_score_symmetric(self, elo_system):
        e_a = elo_system.expected_score("India", "England")
        e_b = elo_system.expected_score("England", "India")
        assert abs(e_a + e_b - 1.0) < 1e-10

    def test_expected_score_full_vs_associate(self, elo_system):
        e = elo_system.expected_score("India", "Netherlands")
        assert e > 0.5  # Full member starts higher

    def test_rating_increases_after_win(self, elo_system):
        before = elo_system.get_rating("India")
        elo_system.update("India", "England")
        assert elo_system.get_rating("India") > before

    def test_world_cup_multiplier(self, elo_system):
        # WC match should produce bigger rating change
        system1 = EloSystem(config=EloConfig())
        system1.update("India", "England", is_world_cup=False)
        change_normal = abs(system1.get_rating("India") - 1550.0)

        system2 = EloSystem(config=EloConfig())
        system2.update("India", "England", is_world_cup=True)
        change_wc = abs(system2.get_rating("India") - 1550.0)

        assert change_wc > change_normal

    def test_year_reset_regresses_to_mean(self, elo_system):
        elo_system.ratings["India"] = 1700
        elo_system.ratings["Namibia"] = 1200
        elo_system.apply_year_reset()

        assert elo_system.get_rating("India") < 1700
        assert elo_system.get_rating("Namibia") > 1200

    def test_margin_multiplier_runs(self, elo_system):
        m_small = elo_system.margin_multiplier("runs", 5)
        m_large = elo_system.margin_multiplier("runs", 100)
        assert m_large > m_small
        assert m_large <= 2.0

    def test_compute_all_ratings(self, elo_system, sample_matches_df):
        elo_df = elo_system.compute_all_ratings(sample_matches_df)
        assert len(elo_df) == len(sample_matches_df)
        assert "elo_team_1" in elo_df.columns

    def test_team_name_normalization(self, elo_system):
        elo_system.update("USA", "Oman")
        assert "United States of America" in elo_system.ratings
