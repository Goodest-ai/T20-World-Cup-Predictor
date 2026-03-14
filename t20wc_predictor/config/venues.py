"""Venue metadata for T20 World Cup 2026 stadiums.

The 2026 T20 World Cup is co-hosted by India and Sri Lanka across 8 venues.
Also includes historical T20I venues for training data.
"""

from __future__ import annotations

from pydantic import BaseModel
from typing import Literal


class VenueInfo(BaseModel):
    name: str
    city: str
    country: str
    latitude: float
    longitude: float
    ground_type: Literal["batting", "bowling", "balanced"]
    dew_factor: Literal["high", "medium", "low"]
    altitude_meters: int = 0
    boundary_size_meters: int = 65
    is_subcontinent: bool = False


# ── T20 World Cup 2026 Venues ──────────────────────────────────────────

WC2026_VENUES: dict[str, VenueInfo] = {
    "Narendra Modi Stadium": VenueInfo(
        name="Narendra Modi Stadium", city="Ahmedabad", country="India",
        latitude=23.0917, longitude=72.5953,
        ground_type="batting", dew_factor="medium",
        boundary_size_meters=76, is_subcontinent=True,
    ),
    "Narendra Modi Stadium, Ahmedabad": VenueInfo(
        name="Narendra Modi Stadium", city="Ahmedabad", country="India",
        latitude=23.0917, longitude=72.5953,
        ground_type="batting", dew_factor="medium",
        boundary_size_meters=76, is_subcontinent=True,
    ),
    "MA Chidambaram Stadium": VenueInfo(
        name="MA Chidambaram Stadium", city="Chennai", country="India",
        latitude=13.0627, longitude=80.2792,
        ground_type="bowling", dew_factor="high",
        boundary_size_meters=62, is_subcontinent=True,
    ),
    "MA Chidambaram Stadium, Chepauk": VenueInfo(
        name="MA Chidambaram Stadium", city="Chennai", country="India",
        latitude=13.0627, longitude=80.2792,
        ground_type="bowling", dew_factor="high",
        boundary_size_meters=62, is_subcontinent=True,
    ),
    "MA Chidambaram Stadium, Chepauk, Chennai": VenueInfo(
        name="MA Chidambaram Stadium", city="Chennai", country="India",
        latitude=13.0627, longitude=80.2792,
        ground_type="bowling", dew_factor="high",
        boundary_size_meters=62, is_subcontinent=True,
    ),
    "Arun Jaitley Stadium": VenueInfo(
        name="Arun Jaitley Stadium", city="Delhi", country="India",
        latitude=28.6377, longitude=77.2433,
        ground_type="balanced", dew_factor="medium",
        boundary_size_meters=64, is_subcontinent=True,
    ),
    "Arun Jaitley Stadium, Delhi": VenueInfo(
        name="Arun Jaitley Stadium", city="Delhi", country="India",
        latitude=28.6377, longitude=77.2433,
        ground_type="balanced", dew_factor="medium",
        boundary_size_meters=64, is_subcontinent=True,
    ),
    "Eden Gardens": VenueInfo(
        name="Eden Gardens", city="Kolkata", country="India",
        latitude=22.5646, longitude=88.3433,
        ground_type="balanced", dew_factor="high",
        boundary_size_meters=68, is_subcontinent=True,
    ),
    "Wankhede Stadium": VenueInfo(
        name="Wankhede Stadium", city="Mumbai", country="India",
        latitude=18.9388, longitude=72.8258,
        ground_type="batting", dew_factor="high",
        boundary_size_meters=70, is_subcontinent=True,
    ),
    "R.Premadasa Stadium": VenueInfo(
        name="R.Premadasa Stadium", city="Colombo", country="Sri Lanka",
        latitude=6.9147, longitude=79.8576,
        ground_type="balanced", dew_factor="high",
        boundary_size_meters=65, is_subcontinent=True,
    ),
    "R.Premadasa Stadium, Colombo": VenueInfo(
        name="R.Premadasa Stadium", city="Colombo", country="Sri Lanka",
        latitude=6.9147, longitude=79.8576,
        ground_type="balanced", dew_factor="high",
        boundary_size_meters=65, is_subcontinent=True,
    ),
    "Sinhalese Sports Club Ground": VenueInfo(
        name="Sinhalese Sports Club Ground", city="Colombo", country="Sri Lanka",
        latitude=6.9103, longitude=79.8631,
        ground_type="batting", dew_factor="high",
        boundary_size_meters=60, is_subcontinent=True,
    ),
    "Pallekele International Cricket Stadium": VenueInfo(
        name="Pallekele International Cricket Stadium", city="Kandy", country="Sri Lanka",
        latitude=7.2786, longitude=80.6100,
        ground_type="bowling", dew_factor="medium",
        altitude_meters=500, boundary_size_meters=64, is_subcontinent=True,
    ),
}

# ── Historical T20I Venues (for training data) ─────────────────────────

HISTORICAL_VENUES: dict[str, VenueInfo] = {
    "Dubai International Cricket Stadium": VenueInfo(
        name="Dubai International Cricket Stadium", city="Dubai", country="UAE",
        latitude=25.0620, longitude=55.2196,
        ground_type="balanced", dew_factor="medium",
        boundary_size_meters=68, is_subcontinent=False,
    ),
    "Sheikh Zayed Stadium": VenueInfo(
        name="Sheikh Zayed Stadium", city="Abu Dhabi", country="UAE",
        latitude=24.4539, longitude=54.6067,
        ground_type="bowling", dew_factor="medium",
        boundary_size_meters=72, is_subcontinent=False,
    ),
    "Melbourne Cricket Ground": VenueInfo(
        name="Melbourne Cricket Ground", city="Melbourne", country="Australia",
        latitude=-37.8200, longitude=144.9834,
        ground_type="balanced", dew_factor="low",
        boundary_size_meters=75, is_subcontinent=False,
    ),
    "Sydney Cricket Ground": VenueInfo(
        name="Sydney Cricket Ground", city="Sydney", country="Australia",
        latitude=-33.8917, longitude=151.2247,
        ground_type="batting", dew_factor="low",
        boundary_size_meters=64, is_subcontinent=False,
    ),
    "Kensington Oval": VenueInfo(
        name="Kensington Oval", city="Bridgetown", country="West Indies",
        latitude=13.1043, longitude=-59.6142,
        ground_type="batting", dew_factor="medium",
        boundary_size_meters=62, is_subcontinent=False,
    ),
    "Providence Stadium": VenueInfo(
        name="Providence Stadium", city="Guyana", country="West Indies",
        latitude=6.8095, longitude=-58.1583,
        ground_type="balanced", dew_factor="high",
        boundary_size_meters=64, is_subcontinent=False,
    ),
    "Nassau County International Cricket Stadium": VenueInfo(
        name="Nassau County Cricket Stadium", city="New York", country="USA",
        latitude=40.7198, longitude=-73.5118,
        ground_type="bowling", dew_factor="medium",
        boundary_size_meters=63, is_subcontinent=False,
    ),
    "M Chinnaswamy Stadium": VenueInfo(
        name="M Chinnaswamy Stadium", city="Bengaluru", country="India",
        latitude=12.9788, longitude=77.5996,
        ground_type="batting", dew_factor="medium",
        altitude_meters=920, boundary_size_meters=58, is_subcontinent=True,
    ),
    "Rajiv Gandhi International Stadium": VenueInfo(
        name="Rajiv Gandhi International Stadium", city="Hyderabad", country="India",
        latitude=17.4065, longitude=78.5506,
        ground_type="balanced", dew_factor="medium",
        boundary_size_meters=66, is_subcontinent=True,
    ),
}

# Merge all venues
VENUE_METADATA: dict[str, VenueInfo] = {**WC2026_VENUES, **HISTORICAL_VENUES}


def get_venue_info(venue_name: str) -> VenueInfo | None:
    return VENUE_METADATA.get(venue_name)


def get_venue_coords(venue_name: str) -> tuple[float, float] | None:
    info = get_venue_info(venue_name)
    if info:
        return (info.latitude, info.longitude)
    return None


def is_subcontinent_venue(venue_name: str) -> bool:
    info = get_venue_info(venue_name)
    return info.is_subcontinent if info else False
