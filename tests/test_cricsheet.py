"""Tests for Cricsheet T20I data ingestion."""

from __future__ import annotations

import pytest

from t20wc_predictor.ingestion.schemas import CricsheetMatch
from t20wc_predictor.ingestion.cricsheet import (
    extract_innings_data,
    extract_match_summary,
    extract_playing_xi,
)


class TestCricsheetParsing:
    def test_parse_valid_match(self, sample_match_json):
        match = CricsheetMatch.model_validate(sample_match_json)
        assert match.info.teams == ["India", "England"]
        assert match.info.toss.winner == "India"

    def test_extract_match_summary(self, sample_match_json):
        match = CricsheetMatch.model_validate(sample_match_json)
        summary = extract_match_summary(match, "test_t20i")

        assert summary["team_1"] == "India"
        assert summary["team_2"] == "England"
        assert summary["winner"] == "India"
        assert summary["win_type"] == "wickets"
        assert summary["is_world_cup"] is True
        assert summary["venue"] == "Wankhede Stadium"

    def test_extract_innings_data(self, sample_match_json):
        match = CricsheetMatch.model_validate(sample_match_json)
        rows = extract_innings_data(match, "test_t20i")

        assert len(rows) > 0
        first = rows[0]
        assert first["batter"] == "J Buttler"
        assert first["bowler"] == "J Bumrah"

    def test_extract_wicket(self, sample_match_json):
        match = CricsheetMatch.model_validate(sample_match_json)
        rows = extract_innings_data(match, "test_t20i")
        wickets = [r for r in rows if r["is_wicket"]]
        assert len(wickets) == 1
        assert wickets[0]["player_out"] == "J Buttler"
        assert wickets[0]["wicket_kind"] == "bowled"

    def test_extract_playing_xi(self, sample_match_json):
        match = CricsheetMatch.model_validate(sample_match_json)
        xi = extract_playing_xi(match)
        assert "India" in xi
        assert "England" in xi
        assert len(xi["India"]) == 11

    def test_world_cup_detection(self, sample_match_json):
        match = CricsheetMatch.model_validate(sample_match_json)
        summary = extract_match_summary(match, "test_wc")
        assert summary["is_world_cup"] is True

    def test_team_name_normalization(self):
        json_data = {
            "meta": {"data_version": "0.1", "created": "2024-01-01", "revision": 1},
            "info": {
                "teams": ["USA", "India"],
                "venue": "Nassau County International Cricket Stadium",
                "city": "New York",
                "dates": ["2024-06-12"],
                "season": "2024",
                "toss": {"winner": "USA", "decision": "bat"},
                "outcome": {"winner": "USA", "by": {"runs": 5}},
                "players": {"USA": ["P1"] * 11, "India": ["P2"] * 11},
                "event": {"name": "ICC Men's T20 World Cup"},
            },
            "innings": [],
        }
        match = CricsheetMatch.model_validate(json_data)
        summary = extract_match_summary(match, "test_usa")
        assert summary["team_1"] == "United States of America"
        assert summary["winner"] == "United States of America"
