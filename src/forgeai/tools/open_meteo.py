"""Keyless forecast lookup through the public Open-Meteo API."""

from __future__ import annotations

import httpx


def forecast(location: str, days: int = 3) -> dict[str, object]:
    if not location.strip():
        raise ValueError("A location is required")
    if not 1 <= days <= 7:
        raise ValueError("Forecast days must be between 1 and 7")
    timeout = httpx.Timeout(10)
    try:
        geo = httpx.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": location, "count": 1, "language": "en", "format": "json"},
            timeout=timeout,
        )
        geo.raise_for_status()
        results = geo.json().get("results") or []
        if not results:
            raise ValueError(f"No weather location found for {location!r}")
        place = results[0]
        weather = httpx.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "forecast_days": days,
                "timezone": "auto",
            },
            timeout=timeout,
        )
        weather.raise_for_status()
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Open-Meteo request failed: {exc}") from exc
    return {"location": place.get("name", location), "forecast": weather.json()}
