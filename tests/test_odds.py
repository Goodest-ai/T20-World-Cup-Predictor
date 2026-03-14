"""Tests for the betting odds analysis module."""

import pytest

from t20wc_predictor.odds import (
    compute_edge,
    expected_value,
    format_match_report,
    implied_probability,
    kelly_fraction,
    overround_pct,
    remove_overround,
)


class TestImpliedProbability:
    def test_even_odds(self):
        assert implied_probability(2.00) == pytest.approx(0.50)

    def test_favourite(self):
        assert implied_probability(1.60) == pytest.approx(0.625)

    def test_underdog(self):
        assert implied_probability(2.35) == pytest.approx(1 / 2.35)

    def test_dead_cert(self):
        assert implied_probability(1.00) == pytest.approx(1.0)

    def test_long_shot(self):
        assert implied_probability(10.0) == pytest.approx(0.10)

    def test_invalid_odds(self):
        with pytest.raises(ValueError):
            implied_probability(0)
        with pytest.raises(ValueError):
            implied_probability(-1.5)


class TestRemoveOverround:
    def test_sums_to_one(self):
        imp_a = implied_probability(1.60)  # 0.625
        imp_b = implied_probability(2.35)  # 0.4255
        fair_a, fair_b = remove_overround(imp_a, imp_b)
        assert fair_a + fair_b == pytest.approx(1.0)

    def test_preserves_ratio(self):
        imp_a, imp_b = 0.6, 0.5
        fair_a, fair_b = remove_overround(imp_a, imp_b)
        assert fair_a / fair_b == pytest.approx(imp_a / imp_b)

    def test_no_overround(self):
        fair_a, fair_b = remove_overround(0.5, 0.5)
        assert fair_a == pytest.approx(0.5)
        assert fair_b == pytest.approx(0.5)


class TestOverroundPct:
    def test_typical_overround(self):
        imp_a = implied_probability(1.60)
        imp_b = implied_probability(2.35)
        vig = overround_pct(imp_a, imp_b)
        assert vig > 0  # Bookmaker always has margin
        assert vig == pytest.approx((imp_a + imp_b - 1.0) * 100)

    def test_fair_market(self):
        vig = overround_pct(0.5, 0.5)
        assert vig == pytest.approx(0.0)


class TestComputeEdge:
    def test_positive_edge(self):
        # Model says 60%, book implies 50% (odds 2.00)
        edge = compute_edge(0.60, 2.00)
        assert edge == pytest.approx(0.10)

    def test_negative_edge(self):
        # Model says 40%, book implies 50% (odds 2.00)
        edge = compute_edge(0.40, 2.00)
        assert edge == pytest.approx(-0.10)

    def test_no_edge(self):
        edge = compute_edge(0.50, 2.00)
        assert edge == pytest.approx(0.0)


class TestExpectedValue:
    def test_positive_ev(self):
        # 60% × 2.00 - 1 = 0.20
        ev = expected_value(0.60, 2.00)
        assert ev == pytest.approx(0.20)

    def test_negative_ev(self):
        # 40% × 2.00 - 1 = -0.20
        ev = expected_value(0.40, 2.00)
        assert ev == pytest.approx(-0.20)

    def test_break_even(self):
        ev = expected_value(0.50, 2.00)
        assert ev == pytest.approx(0.0)


class TestKellyFraction:
    def test_positive_edge(self):
        # Model 60%, odds 2.00 → edge=0.10, kelly = 0.10 / 1.00 = 0.10
        k = kelly_fraction(0.60, 2.00)
        assert k == pytest.approx(0.10)

    def test_no_edge_returns_zero(self):
        k = kelly_fraction(0.40, 2.00)
        assert k == 0.0

    def test_exact_edge_returns_zero(self):
        k = kelly_fraction(0.50, 2.00)
        assert k == 0.0

    def test_large_edge(self):
        # Model 80%, odds 3.00 → edge=0.467, kelly = 0.467 / 2.0 = 0.233
        k = kelly_fraction(0.80, 3.00)
        edge = 0.80 - 1 / 3.0
        assert k == pytest.approx(edge / 2.0)


class TestFormatMatchReport:
    def test_contains_value_marker_when_edge_positive(self):
        report = format_match_report(
            team_a="England",
            team_b="India",
            model_prob_a=0.459,
            odds_a=2.65,
            odds_b=1.47,
        )
        assert "VALUE" in report
        assert "England" in report

    def test_no_value_when_no_edge(self):
        report = format_match_report(
            team_a="South Africa",
            team_b="New Zealand",
            model_prob_a=0.61,
            odds_a=1.60,
            odds_b=2.35,
        )
        assert "NONE" in report

    def test_contains_overround(self):
        report = format_match_report(
            team_a="Team A",
            team_b="Team B",
            model_prob_a=0.55,
            odds_a=1.80,
            odds_b=2.10,
        )
        assert "Overround" in report

    def test_bankroll_stake_shown_when_provided(self):
        report = format_match_report(
            team_a="England",
            team_b="India",
            model_prob_a=0.459,
            odds_a=2.65,
            odds_b=1.47,
            bankroll=1000,
            kelly_multiplier=0.25,
        )
        assert "bankroll" in report
        assert "$" in report

    def test_kelly_shown_for_value_bet(self):
        report = format_match_report(
            team_a="England",
            team_b="India",
            model_prob_a=0.459,
            odds_a=2.65,
            odds_b=1.47,
        )
        assert "Kelly" in report

    def test_match_label_shown(self):
        report = format_match_report(
            team_a="A",
            team_b="B",
            model_prob_a=0.5,
            odds_a=2.0,
            odds_b=2.0,
            match_label="SF1 | Eden Gardens",
        )
        assert "SF1 | Eden Gardens" in report
