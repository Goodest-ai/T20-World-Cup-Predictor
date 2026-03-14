"""Historical data ingestion from Cricsheet JSON files for T20 International matches.

Downloads, parses, and transforms T20I match data from cricsheet.org
into structured DataFrames for feature engineering.
"""

from __future__ import annotations

import io
import json
import logging
import zipfile
from pathlib import Path

import pandas as pd
import requests

from t20wc_predictor.config.settings import normalize_team_name
from t20wc_predictor.ingestion.schemas import CricsheetMatch

logger = logging.getLogger(__name__)

# T20I JSON data from Cricsheet (all men's T20 internationals)
CRICSHEET_T20I_URL = "https://cricsheet.org/downloads/t20s_male_json.zip"


def download_t20i_data(output_dir: Path) -> Path:
    """Download and extract T20I JSON data from Cricsheet.

    Returns the directory containing extracted JSON files.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading T20I data from %s", CRICSHEET_T20I_URL)

    resp = requests.get(CRICSHEET_T20I_URL, timeout=120)
    resp.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        zf.extractall(output_dir)

    json_files = list(output_dir.glob("*.json"))
    logger.info("Extracted %d JSON files to %s", len(json_files), output_dir)
    return output_dir


def parse_match(filepath: Path) -> CricsheetMatch | None:
    """Parse a single Cricsheet JSON file into a validated model."""
    try:
        with open(filepath) as f:
            data = json.load(f)
        return CricsheetMatch.model_validate(data)
    except Exception as e:
        logger.warning("Failed to parse %s: %s", filepath.name, e)
        return None


def extract_match_summary(match: CricsheetMatch, match_id: str) -> dict:
    """Extract match-level summary from a parsed T20I match."""
    info = match.info
    outcome = info.outcome

    win_margin = None
    win_type = None
    if outcome.by:
        if "runs" in outcome.by:
            win_type = "runs"
            win_margin = outcome.by["runs"]
        elif "wickets" in outcome.by:
            win_type = "wickets"
            win_margin = outcome.by["wickets"]

    team_1 = normalize_team_name(info.teams[0])
    team_2 = normalize_team_name(info.teams[1])
    winner = normalize_team_name(outcome.winner) if outcome.winner else None
    toss_winner = normalize_team_name(info.toss.winner)

    # Detect tournament stage from event info
    event_name = ""
    stage = "bilateral"
    if info.event:
        event_name = info.event.name or ""
        if info.event.stage:
            stage = info.event.stage.lower()
        elif "World Cup" in event_name or "World Twenty20" in event_name:
            stage = "world_cup_group"  # default for WC matches

    is_world_cup = (
        "World Cup" in event_name
        or "World Twenty20" in event_name
        or "WT20" in event_name
    )

    return {
        "match_id": match_id,
        "date": info.dates[0],
        "season": str(info.season),
        "venue": info.venue or "",
        "city": info.city or "",
        "team_1": team_1,
        "team_2": team_2,
        "toss_winner": toss_winner,
        "toss_decision": info.toss.decision,
        "winner": winner,
        "win_margin": win_margin,
        "win_type": win_type,
        "result": outcome.result,
        "dls_applied": outcome.method == "D/L" if outcome.method else False,
        "player_of_match": info.player_of_match[0] if info.player_of_match else None,
        "event_name": event_name,
        "stage": stage,
        "is_world_cup": is_world_cup,
        "match_number": info.event.match_number if info.event else None,
    }


def extract_innings_data(match: CricsheetMatch, match_id: str) -> list[dict]:
    """Extract ball-by-ball data from a parsed match."""
    rows = []

    for innings_num, innings in enumerate(match.innings, start=1):
        team = normalize_team_name(innings.team)

        for over_data in innings.overs:
            over_num = over_data.over

            for ball_num, delivery in enumerate(over_data.deliveries, start=1):
                extras_type = None
                extras_detail = {}
                if delivery.extras:
                    extras_detail = delivery.extras.model_dump(exclude_none=True)
                    if extras_detail:
                        extras_type = list(extras_detail.keys())[0]

                is_boundary = (
                    delivery.runs.batter == 4 or delivery.runs.batter == 6
                ) and not (delivery.runs.non_boundary or False)

                is_wicket = delivery.wickets is not None and len(delivery.wickets) > 0
                wicket_kind = delivery.wickets[0].kind if is_wicket else None
                player_out = delivery.wickets[0].player_out if is_wicket else None

                rows.append({
                    "match_id": match_id,
                    "innings": innings_num,
                    "over": over_num,
                    "ball": ball_num,
                    "batting_team": team,
                    "batter": delivery.batter,
                    "bowler": delivery.bowler,
                    "non_striker": delivery.non_striker,
                    "batter_runs": delivery.runs.batter,
                    "extras_total": delivery.runs.extras,
                    "total_runs": delivery.runs.total,
                    "extras_type": extras_type,
                    "is_boundary": is_boundary,
                    "is_dot": delivery.runs.total == 0,
                    "is_wicket": is_wicket,
                    "wicket_kind": wicket_kind,
                    "player_out": player_out,
                })

    return rows


def extract_playing_xi(match: CricsheetMatch) -> dict[str, list[str]]:
    """Extract playing XI for each team."""
    return {
        normalize_team_name(team): players
        for team, players in match.info.players.items()
    }


def _iter_matches(data_dir: Path):
    """Yield (match_id, CricsheetMatch) for all valid JSON files."""
    json_files = sorted(data_dir.glob("*.json"))
    for filepath in json_files:
        if filepath.name in ("README.txt",):
            continue
        match = parse_match(filepath)
        if match is not None:
            match_id = filepath.stem
            yield match_id, match


def build_match_dataset(data_dir: Path, output_path: Path | None = None) -> pd.DataFrame:
    """Build match-level DataFrame from all T20I Cricsheet JSON files."""
    summaries = []
    for match_id, match in _iter_matches(data_dir):
        try:
            summary = extract_match_summary(match, match_id)
            summaries.append(summary)
        except Exception as e:
            logger.warning("Failed to extract summary for %s: %s", match_id, e)

    df = pd.DataFrame(summaries)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output_path, index=False)
        logger.info("Saved match dataset (%d rows) to %s", len(df), output_path)

    return df


def build_ball_by_ball_dataset(
    data_dir: Path, output_path: Path | None = None
) -> pd.DataFrame:
    """Build ball-by-ball DataFrame from all T20I Cricsheet JSON files."""
    all_rows: list[dict] = []
    for match_id, match in _iter_matches(data_dir):
        try:
            rows = extract_innings_data(match, match_id)
            all_rows.extend(rows)
        except Exception as e:
            logger.warning("Failed to extract innings for %s: %s", match_id, e)

    df = pd.DataFrame(all_rows)

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output_path, index=False)
        logger.info("Saved ball-by-ball dataset (%d rows) to %s", len(df), output_path)

    return df
