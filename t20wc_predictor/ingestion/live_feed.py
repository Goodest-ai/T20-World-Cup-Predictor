"""Async real-time data ingestion for T20 World Cup matches.

Uses CricAPI for live match data and OpenWeatherMap for venue weather.
"""

from __future__ import annotations

import asyncio
import logging
from typing import AsyncGenerator

import aiohttp

from t20wc_predictor.config.settings import APIConfig
from t20wc_predictor.config.venues import get_venue_coords

logger = logging.getLogger(__name__)


class LiveMatchClient:
    """Async client for CricAPI live match data."""

    def __init__(self, config: APIConfig | None = None):
        self.config = config or APIConfig()
        self._session: aiohttp.ClientSession | None = None

    async def __aenter__(self) -> LiveMatchClient:
        timeout = aiohttp.ClientTimeout(total=self.config.request_timeout_seconds)
        self._session = aiohttp.ClientSession(
            timeout=timeout,
            headers={"Accept": "application/json"},
        )
        return self

    async def __aexit__(self, *args) -> None:
        if self._session:
            await self._session.close()
            self._session = None

    @property
    def session(self) -> aiohttp.ClientSession:
        if self._session is None:
            raise RuntimeError("Client not initialized. Use 'async with' context.")
        return self._session

    async def _get(self, endpoint: str, **params) -> dict:
        params["apikey"] = self.config.cricapi_key
        url = f"{self.config.cricapi_base_url}/{endpoint}"

        async with self.session.get(url, params=params) as resp:
            resp.raise_for_status()
            data = await resp.json()

        if data.get("status") != "success":
            raise ValueError(f"API error: {data.get('status', 'unknown')}")

        return data

    async def get_current_matches(self) -> list[dict]:
        """Get currently active T20 World Cup matches."""
        data = await self._get("currentMatches", offset="0")
        matches = data.get("data", [])
        wc_matches = [
            m for m in matches
            if "World Cup" in m.get("name", "")
            or "T20 World Cup" in m.get("series", "")
            or "WT20" in m.get("name", "")
        ]
        return wc_matches

    async def get_match_info(self, match_id: str) -> dict:
        data = await self._get("match_info", id=match_id)
        return data.get("data", {})

    async def get_match_squad(self, match_id: str) -> dict:
        data = await self._get("match_squad", id=match_id)
        return data.get("data", {})

    async def poll_live_score(
        self,
        match_id: str,
        interval_seconds: int | None = None,
        max_polls: int = 500,
    ) -> AsyncGenerator[dict, None]:
        interval = interval_seconds or self.config.poll_interval_seconds
        backoff = 1
        polls = 0

        while polls < max_polls:
            try:
                info = await self.get_match_info(match_id)
                yield info
                backoff = 1
                polls += 1

                if info.get("matchEnded", False):
                    logger.info("Match %s has ended.", match_id)
                    return

            except aiohttp.ClientError as e:
                logger.warning("API request failed (backoff=%ds): %s", backoff, e)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60)
                continue
            except Exception as e:
                logger.error("Unexpected error during polling: %s", e)
                raise

            await asyncio.sleep(interval)

    def extract_toss_info(self, match_info: dict) -> dict | None:
        toss = match_info.get("tossWinner")
        decision = match_info.get("tossChoice")
        if not toss or not decision:
            return None
        return {"toss_winner": toss, "toss_decision": decision.lower()}

    def extract_playing_xi(self, squad_info: dict) -> dict[str, list[str]]:
        result = {}
        for team_data in squad_info.get("squad", []):
            team_name = team_data.get("teamName", "")
            players = [
                p.get("name", "")
                for p in team_data.get("players", [])
                if p.get("playing11", False)
            ]
            if team_name and players:
                result[team_name] = players
        return result


async def get_match_weather(
    lat: float, lon: float, api_key: str,
    base_url: str = "https://api.openweathermap.org/data/2.5",
) -> dict:
    url = f"{base_url}/weather"
    params = {"lat": lat, "lon": lon, "appid": api_key, "units": "metric"}

    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=10)
    ) as session:
        async with session.get(url, params=params) as resp:
            resp.raise_for_status()
            data = await resp.json()

    return {
        "temperature": data.get("main", {}).get("temp"),
        "humidity": data.get("main", {}).get("humidity"),
        "wind_speed": data.get("wind", {}).get("speed"),
        "description": data.get("weather", [{}])[0].get("description", ""),
        "dew_point": data.get("main", {}).get("dew_point"),
    }


async def fetch_pre_match_data(
    match_id: str, config: APIConfig | None = None,
) -> dict:
    cfg = config or APIConfig()

    async with LiveMatchClient(cfg) as client:
        match_info, squad_info = await asyncio.gather(
            client.get_match_info(match_id),
            client.get_match_squad(match_id),
        )

        result = {
            "match_id": match_id,
            "match_info": match_info,
            "toss": client.extract_toss_info(match_info),
            "playing_xi": client.extract_playing_xi(squad_info),
        }

        venue = match_info.get("venue", "")
        coords = get_venue_coords(venue)
        if coords and cfg.weather_api_key:
            try:
                weather = await get_match_weather(
                    lat=coords[0], lon=coords[1], api_key=cfg.weather_api_key,
                )
                result["weather"] = weather
            except Exception as e:
                logger.warning("Failed to fetch weather: %s", e)
                result["weather"] = None
        else:
            result["weather"] = None

        return result
