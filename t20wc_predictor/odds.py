"""Betting odds analysis utilities.

Converts model win probabilities into actionable betting metrics:
implied probability, edge, expected value, and Kelly criterion sizing.
"""

from __future__ import annotations


def implied_probability(decimal_odds: float) -> float:
    """Convert decimal odds to implied probability.

    Example: 1.60 → 0.625 (62.5%)
    """
    if decimal_odds <= 0:
        raise ValueError(f"Decimal odds must be positive, got {decimal_odds}")
    return 1.0 / decimal_odds


def remove_overround(implied_a: float, implied_b: float) -> tuple[float, float]:
    """Normalize implied probabilities to remove bookmaker margin (overround).

    Bookmaker odds typically sum to >100%. This divides each by the total
    to produce fair (vig-free) probabilities summing to 1.0.
    """
    total = implied_a + implied_b
    if total == 0:
        return 0.5, 0.5
    return implied_a / total, implied_b / total


def overround_pct(implied_a: float, implied_b: float) -> float:
    """Compute the bookmaker's overround (vig) as a percentage.

    Example: implied probs summing to 1.051 → overround = 5.1%
    """
    return (implied_a + implied_b - 1.0) * 100


def compute_edge(model_prob: float, decimal_odds: float) -> float:
    """Compute edge: model probability minus bookmaker's implied probability.

    Positive edge = model thinks the outcome is more likely than the book.
    """
    return model_prob - implied_probability(decimal_odds)


def expected_value(model_prob: float, decimal_odds: float) -> float:
    """Compute expected value of a unit bet.

    EV = model_prob * decimal_odds - 1
    Positive EV means the bet is profitable in expectation.
    """
    return model_prob * decimal_odds - 1.0


def kelly_fraction(model_prob: float, decimal_odds: float) -> float:
    """Compute optimal Kelly criterion stake as fraction of bankroll.

    kelly = edge / (decimal_odds - 1)

    Returns 0.0 when there's no positive edge (never recommend negative stakes).
    """
    edge = compute_edge(model_prob, decimal_odds)
    if edge <= 0:
        return 0.0
    return edge / (decimal_odds - 1.0)


def format_match_report(
    team_a: str,
    team_b: str,
    model_prob_a: float,
    odds_a: float,
    odds_b: float,
    match_label: str = "",
    bankroll: float | None = None,
    kelly_multiplier: float = 0.25,
) -> str:
    """Generate a formatted odds analysis report for a single match.

    Args:
        team_a: Name of team A (model's team_1).
        team_b: Name of team B.
        model_prob_a: Model's win probability for team A (0-1).
        odds_a: Bookmaker decimal odds for team A.
        odds_b: Bookmaker decimal odds for team B.
        match_label: Optional header line (e.g., "SF1 | 2026-03-04 | Eden Gardens").
        bankroll: Optional bankroll amount for concrete stake sizing.
        kelly_multiplier: Fraction of full Kelly to use (default 0.25 = quarter-Kelly).

    Returns:
        Formatted string report.
    """
    model_prob_b = 1.0 - model_prob_a

    imp_a = implied_probability(odds_a)
    imp_b = implied_probability(odds_b)
    fair_a, fair_b = remove_overround(imp_a, imp_b)
    vig = overround_pct(imp_a, imp_b)

    edge_a = compute_edge(model_prob_a, odds_a)
    edge_b = compute_edge(model_prob_b, odds_b)
    ev_a = expected_value(model_prob_a, odds_a)
    ev_b = expected_value(model_prob_b, odds_b)

    kelly_a = kelly_fraction(model_prob_a, odds_a)
    kelly_b = kelly_fraction(model_prob_b, odds_b)

    lines = []
    lines.append("=" * 60)
    lines.append(f"  ODDS ANALYSIS: {team_a} vs {team_b}")
    if match_label:
        lines.append(f"  {match_label}")
    lines.append("=" * 60)
    lines.append("")

    # Header
    lines.append(f"  {'':20s} {'Model':>7s} {'Book':>8s} {'Fair':>7s} {'Edge':>7s} {'EV':>8s}")

    # Team A row
    value_marker_a = "  \u2705 VALUE" if edge_a > 0 else ""
    lines.append(
        f"  {team_a:20s} {model_prob_a:6.1%} {imp_a:7.1%} {fair_a:6.1%} "
        f"{edge_a:+6.1%} {ev_a:+7.1%}{value_marker_a}"
    )

    # Team B row
    value_marker_b = "  \u2705 VALUE" if edge_b > 0 else ""
    lines.append(
        f"  {team_b:20s} {model_prob_b:6.1%} {imp_b:7.1%} {fair_b:6.1%} "
        f"{edge_b:+6.1%} {ev_b:+7.1%}{value_marker_b}"
    )

    lines.append("")
    lines.append(f"  Overround: {vig:.1f}%")

    # Value bet summary
    has_value_a = edge_a > 0
    has_value_b = edge_b > 0

    if has_value_a or has_value_b:
        if has_value_a and has_value_b:
            # Rare: both have positive edge (mispriced market)
            value_team = team_a if edge_a > edge_b else team_b
            value_odds = odds_a if edge_a > edge_b else odds_b
            value_kelly = kelly_a if edge_a > edge_b else kelly_b
        elif has_value_a:
            value_team = team_a
            value_odds = odds_a
            value_kelly = kelly_a
        else:
            value_team = team_b
            value_odds = odds_b
            value_kelly = kelly_b

        frac_kelly = value_kelly * kelly_multiplier
        frac_label = _kelly_fraction_label(kelly_multiplier)

        lines.append(f"  Value bet: {value_team} at {value_odds:.2f}")
        lines.append(
            f"  Kelly (full): {value_kelly:.1%} | Kelly ({frac_label}): {frac_kelly:.1%}"
        )

        if bankroll is not None:
            stake = bankroll * frac_kelly
            lines.append(f"  Suggested stake (${bankroll:,.0f} bankroll): ${stake:,.2f}")
    else:
        lines.append("  Value bet: NONE")

    lines.append("")
    return "\n".join(lines)


def _kelly_fraction_label(multiplier: float) -> str:
    """Human-readable label for Kelly fraction multiplier."""
    fractions = {0.25: "\u00bc", 0.5: "\u00bd", 0.33: "\u2153", 0.1: "1/10"}
    return fractions.get(multiplier, f"{multiplier:.0%}")
