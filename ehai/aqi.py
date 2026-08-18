"""Real-time and forecast air-quality retrieval through Open-Meteo."""

from __future__ import annotations

import logging
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .config import Settings, get_settings

LOGGER = logging.getLogger(__name__)

CURRENT_VARIABLES = [
    "us_aqi",
    "us_aqi_pm2_5",
    "us_aqi_pm10",
    "us_aqi_nitrogen_dioxide",
    "us_aqi_ozone",
    "us_aqi_sulphur_dioxide",
    "us_aqi_carbon_monoxide",
    "pm2_5",
    "pm10",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "ozone",
]

HOURLY_VARIABLES = CURRENT_VARIABLES.copy()


def categorize_us_aqi(value: float | int | None) -> dict[str, str | int | float | None]:
    """Return the standard category label for a U.S. AQI value."""

    if value is None:
        return {"aqi": None, "category": "unknown", "health_message": "AQI unavailable."}
    aqi = float(value)
    if aqi <= 50:
        category = "good"
        message = "Air quality is generally satisfactory."
    elif aqi <= 100:
        category = "moderate"
        message = "Unusually sensitive people may consider reducing prolonged outdoor exertion."
    elif aqi <= 150:
        category = "unhealthy_for_sensitive_groups"
        message = "Sensitive groups should reduce prolonged or heavy outdoor exertion."
    elif aqi <= 200:
        category = "unhealthy"
        message = "Everyone may experience effects; sensitive groups face greater risk."
    elif aqi <= 300:
        category = "very_unhealthy"
        message = "Health alert: the risk of health effects is increased for everyone."
    else:
        category = "hazardous"
        message = "Health warning of emergency conditions; avoid outdoor exposure where possible."
    return {"aqi": aqi, "category": category, "health_message": message}


class OpenMeteoAQIClient:
    """Fetch current modeled AQI and short-term air-quality forecasts."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.session = requests.Session()
        retry = Retry(
            total=4,
            backoff_factor=0.5,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"GET"}),
            respect_retry_after_header=True,
        )
        self.session.mount("https://", HTTPAdapter(max_retries=retry))

    def _get(self, params: dict[str, Any]) -> dict[str, Any]:
        response = self.session.get(
            self.settings.open_meteo_aqi_url,
            params=params,
            timeout=self.settings.aqi_timeout_seconds,
        )
        response.raise_for_status()
        return response.json()

    @staticmethod
    def _dominant_pollutant(current: dict[str, Any]) -> dict[str, Any] | None:
        component_map = {
            "PM2.5": "us_aqi_pm2_5",
            "PM10": "us_aqi_pm10",
            "NO2": "us_aqi_nitrogen_dioxide",
            "O3": "us_aqi_ozone",
            "SO2": "us_aqi_sulphur_dioxide",
            "CO": "us_aqi_carbon_monoxide",
        }
        available = [
            (name, current.get(field))
            for name, field in component_map.items()
            if current.get(field) is not None
        ]
        if not available:
            return None
        name, value = max(available, key=lambda item: float(item[1]))
        return {"pollutant": name, "component_aqi": float(value)}

    def current(self, latitude: float, longitude: float, timezone: str = "auto") -> dict:
        """Return the latest API time step and its AQI interpretation."""

        payload = self._get(
            {
                "latitude": latitude,
                "longitude": longitude,
                "current": ",".join(CURRENT_VARIABLES),
                "timezone": timezone,
                "forecast_days": 1,
            }
        )
        current = payload.get("current") or {}
        return {
            "latitude": payload.get("latitude", latitude),
            "longitude": payload.get("longitude", longitude),
            "timezone": payload.get("timezone", timezone),
            "timezone_abbreviation": payload.get("timezone_abbreviation"),
            "elevation": payload.get("elevation"),
            "current": current,
            "current_units": payload.get("current_units") or {},
            "aqi_category": categorize_us_aqi(current.get("us_aqi")),
            "dominant_pollutant": self._dominant_pollutant(current),
            "data_source": "Open-Meteo Air Quality API / CAMS modeled air-quality data",
        }

    def forecast(
        self,
        latitude: float,
        longitude: float,
        forecast_days: int = 3,
        timezone: str = "auto",
    ) -> dict:
        """Return hourly pollutant concentrations and AQI for up to seven days."""

        forecast_days = max(1, min(int(forecast_days), 7))
        payload = self._get(
            {
                "latitude": latitude,
                "longitude": longitude,
                "hourly": ",".join(HOURLY_VARIABLES),
                "timezone": timezone,
                "forecast_days": forecast_days,
            }
        )
        hourly = payload.get("hourly") or {}
        times = hourly.get("time") or []
        aqis = hourly.get("us_aqi") or []
        # Add category labels without changing the original hourly arrays.
        categories = [categorize_us_aqi(value)["category"] for value in aqis]
        return {
            "latitude": payload.get("latitude", latitude),
            "longitude": payload.get("longitude", longitude),
            "timezone": payload.get("timezone", timezone),
            "hourly": hourly,
            "hourly_units": payload.get("hourly_units") or {},
            "aqi_categories": categories,
            "points": len(times),
            "data_source": "Open-Meteo Air Quality API / CAMS modeled air-quality forecast",
        }
