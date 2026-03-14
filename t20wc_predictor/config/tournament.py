"""T20 World Cup 2026 tournament-specific configuration.

Groups, fixtures, knockout structure, and participating teams.
"""

from __future__ import annotations

# ── Group Stage ─────────────────────────────────────────────────────────

GROUPS: dict[str, list[str]] = {
    "A": ["India", "Pakistan", "United States of America", "Netherlands", "Namibia"],
    "B": ["Sri Lanka", "Australia", "Ireland", "Zimbabwe", "Oman"],
    "C": ["West Indies", "England", "Scotland", "Nepal", "Italy"],
    "D": ["Afghanistan", "New Zealand", "South Africa", "Canada", "United Arab Emirates"],
}

# ── Super 8 Groups (as determined by results) ──────────────────────────

SUPER_8_GROUPS: dict[str, list[str]] = {
    "1": ["India", "South Africa", "Zimbabwe", "West Indies"],
    "2": ["Pakistan", "Sri Lanka", "England", "New Zealand"],
}

# ── Semi-Final Matchups ────────────────────────────────────────────────

SEMI_FINALS = [
    {
        "match": "SF1",
        "date": "2026-03-04",
        "team_1": "South Africa",
        "team_2": "New Zealand",
        "venue": "Eden Gardens",
        "city": "Kolkata",
    },
    {
        "match": "SF2",
        "date": "2026-03-05",
        "team_1": "India",
        "team_2": "England",
        "venue": "Wankhede Stadium",
        "city": "Mumbai",
    },
]

FINAL = {
    "match": "Final",
    "date": "2026-03-08",
    "venue": "Narendra Modi Stadium",
    "city": "Ahmedabad",
}

# ── Subcontinent Teams (home advantage in India/Sri Lanka) ──────────────

SUBCONTINENT_TEAMS = {
    "India", "Pakistan", "Sri Lanka", "Bangladesh", "Afghanistan", "Nepal",
}

# ── ICC Tier Classification ─────────────────────────────────────────────

ICC_FULL_MEMBERS = {
    "India", "Australia", "England", "South Africa", "New Zealand",
    "Pakistan", "Sri Lanka", "West Indies", "Bangladesh", "Zimbabwe",
    "Afghanistan", "Ireland",
}

ICC_ASSOCIATES_IN_WC = {
    "United States of America", "Netherlands", "Namibia", "Oman",
    "Scotland", "Nepal", "Italy", "Canada", "United Arab Emirates",
}

# ── Match Stage Weights (for knockout pressure feature) ─────────────────

STAGE_PRESSURE: dict[str, float] = {
    "group": 0.3,
    "super_8": 0.6,
    "semi_final": 0.85,
    "final": 1.0,
}

# ── All 20 Participating Teams ──────────────────────────────────────────

ALL_TEAMS = sorted(ICC_FULL_MEMBERS | ICC_ASSOCIATES_IN_WC)
