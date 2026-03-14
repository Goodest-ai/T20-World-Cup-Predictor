"""Shared test fixtures for the T20 World Cup prediction system."""

from __future__ import annotations

import pandas as pd
import pytest

from t20wc_predictor.config.settings import EloConfig, Settings
from t20wc_predictor.features.elo import EloSystem


@pytest.fixture
def settings():
    return Settings()


@pytest.fixture
def elo_system():
    return EloSystem(config=EloConfig())


@pytest.fixture
def sample_match_json():
    return {
        "meta": {"data_version": "0.1", "created": "2024-06-10", "revision": 1},
        "info": {
            "balls_per_over": 6,
            "teams": ["India", "England"],
            "venue": "Wankhede Stadium",
            "city": "Mumbai",
            "dates": ["2024-06-10"],
            "season": "2024",
            "gender": "male",
            "match_type": "T20",
            "toss": {"winner": "India", "decision": "field"},
            "outcome": {"winner": "India", "by": {"wickets": 7}},
            "players": {
                "India": ["Rohit Sharma", "V Kohli", "S Yadav", "KL Rahul",
                          "H Pandya", "R Jadeja", "A Patel", "J Bumrah",
                          "M Shami", "A Singh", "K Yadav"],
                "England": ["J Buttler", "P Salt", "J Root", "H Brook",
                            "B Stokes", "M Ali", "L Livingstone", "C Woakes",
                            "M Wood", "A Rashid", "R Topley"],
            },
            "player_of_match": ["J Bumrah"],
            "event": {"name": "ICC Men's T20 World Cup", "match_number": 42},
        },
        "innings": [
            {
                "team": "England",
                "overs": [
                    {
                        "over": 0,
                        "deliveries": [
                            {
                                "batter": "J Buttler",
                                "bowler": "J Bumrah",
                                "non_striker": "P Salt",
                                "runs": {"batter": 0, "extras": 0, "total": 0},
                            },
                            {
                                "batter": "J Buttler",
                                "bowler": "J Bumrah",
                                "non_striker": "P Salt",
                                "runs": {"batter": 4, "extras": 0, "total": 4},
                            },
                            {
                                "batter": "J Buttler",
                                "bowler": "J Bumrah",
                                "non_striker": "P Salt",
                                "runs": {"batter": 0, "extras": 0, "total": 0},
                                "wickets": [
                                    {"player_out": "J Buttler", "kind": "bowled"}
                                ],
                            },
                            {
                                "batter": "J Root",
                                "bowler": "J Bumrah",
                                "non_striker": "P Salt",
                                "runs": {"batter": 1, "extras": 0, "total": 1},
                            },
                            {
                                "batter": "P Salt",
                                "bowler": "J Bumrah",
                                "non_striker": "J Root",
                                "runs": {"batter": 6, "extras": 0, "total": 6},
                            },
                            {
                                "batter": "P Salt",
                                "bowler": "J Bumrah",
                                "non_striker": "J Root",
                                "runs": {"batter": 0, "extras": 0, "total": 0},
                            },
                        ],
                    },
                ],
            },
            {
                "team": "India",
                "overs": [
                    {
                        "over": 0,
                        "deliveries": [
                            {
                                "batter": "Rohit Sharma",
                                "bowler": "C Woakes",
                                "non_striker": "V Kohli",
                                "runs": {"batter": 4, "extras": 0, "total": 4},
                            },
                            {
                                "batter": "Rohit Sharma",
                                "bowler": "C Woakes",
                                "non_striker": "V Kohli",
                                "runs": {"batter": 2, "extras": 0, "total": 2},
                            },
                            {
                                "batter": "Rohit Sharma",
                                "bowler": "C Woakes",
                                "non_striker": "V Kohli",
                                "runs": {"batter": 0, "extras": 1, "total": 1},
                                "extras": {"wides": 1},
                            },
                            {
                                "batter": "Rohit Sharma",
                                "bowler": "C Woakes",
                                "non_striker": "V Kohli",
                                "runs": {"batter": 6, "extras": 0, "total": 6},
                            },
                            {
                                "batter": "Rohit Sharma",
                                "bowler": "C Woakes",
                                "non_striker": "V Kohli",
                                "runs": {"batter": 1, "extras": 0, "total": 1},
                            },
                            {
                                "batter": "V Kohli",
                                "bowler": "C Woakes",
                                "non_striker": "Rohit Sharma",
                                "runs": {"batter": 0, "extras": 0, "total": 0},
                            },
                        ],
                    },
                ],
            },
        ],
    }


@pytest.fixture
def sample_matches_df():
    return pd.DataFrame([
        {
            "match_id": "t001", "date": pd.Timestamp("2024-06-01"),
            "season": "2024", "venue": "Wankhede Stadium", "city": "Mumbai",
            "team_1": "India", "team_2": "England",
            "toss_winner": "India", "toss_decision": "field",
            "winner": "India", "win_margin": 7, "win_type": "wickets",
            "result": None, "dls_applied": False,
            "event_name": "ICC Men's T20 World Cup", "stage": "semi_final",
            "is_world_cup": True, "match_number": 42,
        },
        {
            "match_id": "t002", "date": pd.Timestamp("2024-06-02"),
            "season": "2024", "venue": "Eden Gardens", "city": "Kolkata",
            "team_1": "South Africa", "team_2": "New Zealand",
            "toss_winner": "New Zealand", "toss_decision": "bat",
            "winner": "South Africa", "win_margin": 15, "win_type": "runs",
            "result": None, "dls_applied": False,
            "event_name": "ICC Men's T20 World Cup", "stage": "semi_final",
            "is_world_cup": True, "match_number": 43,
        },
        {
            "match_id": "t003", "date": pd.Timestamp("2024-05-15"),
            "season": "2024", "venue": "R.Premadasa Stadium", "city": "Colombo",
            "team_1": "India", "team_2": "Australia",
            "toss_winner": "Australia", "toss_decision": "field",
            "winner": "India", "win_margin": 20, "win_type": "runs",
            "result": None, "dls_applied": False,
            "event_name": "ICC Men's T20 World Cup", "stage": "group",
            "is_world_cup": True, "match_number": 10,
        },
        {
            "match_id": "t004", "date": pd.Timestamp("2024-03-10"),
            "season": "2024", "venue": "Wankhede Stadium", "city": "Mumbai",
            "team_1": "India", "team_2": "South Africa",
            "toss_winner": "South Africa", "toss_decision": "bat",
            "winner": "South Africa", "win_margin": 3, "win_type": "wickets",
            "result": None, "dls_applied": False,
            "event_name": "T20I Series", "stage": "bilateral",
            "is_world_cup": False, "match_number": None,
        },
    ])


@pytest.fixture
def sample_ball_df():
    import random
    rows = []
    for match_id, team_bat, team_bowl in [
        ("t001", "England", "India"),
        ("t001", "India", "England"),
        ("t002", "South Africa", "New Zealand"),
        ("t002", "New Zealand", "South Africa"),
        ("t003", "India", "Australia"),
        ("t003", "Australia", "India"),
        ("t004", "South Africa", "India"),
        ("t004", "India", "South Africa"),
    ]:
        for over in range(20):
            for ball in range(1, 7):
                batter_runs = random.choice([0, 0, 0, 1, 1, 2, 4, 6])
                rows.append({
                    "match_id": match_id,
                    "innings": 1 if ball <= 3 else 2,
                    "over": over,
                    "ball": ball,
                    "batting_team": team_bat,
                    "batter": f"{team_bat}_Bat{ball}",
                    "bowler": f"{team_bowl}_Bowl{(over % 5) + 1}",
                    "non_striker": f"{team_bat}_Bat{(ball % 6) + 1}",
                    "batter_runs": batter_runs,
                    "extras_total": 0,
                    "total_runs": batter_runs,
                    "extras_type": None,
                    "is_boundary": batter_runs in [4, 6],
                    "is_dot": batter_runs == 0,
                    "is_wicket": random.random() < 0.05,
                    "wicket_kind": None,
                    "player_out": None,
                })
    return pd.DataFrame(rows)
