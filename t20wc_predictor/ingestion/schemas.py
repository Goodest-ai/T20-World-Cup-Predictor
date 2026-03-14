"""Pydantic v2 models matching the Cricsheet JSON specification for T20I matches."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Runs(BaseModel):
    batter: int
    extras: int
    total: int
    non_boundary: bool | None = None


class Extras(BaseModel):
    byes: int | None = None
    legbyes: int | None = None
    noballs: int | None = None
    wides: int | None = None
    penalty: int | None = None


class Fielder(BaseModel):
    name: str | None = None


class Wicket(BaseModel):
    player_out: str
    kind: str
    fielders: list[Fielder] | None = None


class ReplacementEntry(BaseModel):
    match_in: str = Field(alias="in")
    out: str
    reason: str
    team: str

    model_config = {"populate_by_name": True}


class Replacements(BaseModel):
    match: list[ReplacementEntry] | None = None
    role: list[dict] | None = None


class Delivery(BaseModel):
    batter: str
    bowler: str
    non_striker: str
    runs: Runs
    extras: Extras | None = None
    wickets: list[Wicket] | None = None
    replacements: Replacements | None = None


class Over(BaseModel):
    over: int
    deliveries: list[Delivery]


class Toss(BaseModel):
    winner: str
    decision: str


class Outcome(BaseModel):
    winner: str | None = None
    result: str | None = None
    by: dict | None = None
    method: str | None = None


class EventInfo(BaseModel):
    name: str | None = None
    match_number: int | None = None
    group: str | int | None = None
    stage: str | None = None


class MatchInfo(BaseModel):
    balls_per_over: int = 6
    teams: list[str]
    venue: str | None = None
    city: str | None = None
    dates: list[str]
    season: str | int
    gender: str = "male"
    match_type: str = "T20"
    toss: Toss
    outcome: Outcome
    players: dict[str, list[str]] = {}
    player_of_match: list[str] | None = None
    overs: int | None = None
    event: EventInfo | None = None
    match_type_number: int | None = None


class Target(BaseModel):
    overs: int | None = None
    runs: int | None = None


class Innings(BaseModel):
    team: str
    overs: list[Over]
    super_over: bool | None = None
    target: Target | None = None
    powerplays: list[dict] | None = None


class CricsheetMeta(BaseModel):
    data_version: str | None = None
    created: str | None = None
    revision: int | None = None


class CricsheetMatch(BaseModel):
    meta: CricsheetMeta
    info: MatchInfo
    innings: list[Innings]
