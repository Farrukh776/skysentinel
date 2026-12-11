"""Central configuration, read from environment variables (.env locally, secrets in CI)."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

# The six forecast metrics (precipitation has two targets: amount and probability).
TARGETS = [
    "aqi",
    "temperature_c",
    "precip_mm",
    "rain_prob",
    "humidity_pct",
    "uv_index",
    "wind_speed_ms",
    "wind_dir_deg",
]


@dataclass(frozen=True)
class Settings:
    city: str = os.getenv("CITY_NAME", "Karachi")
    lat: float = float(os.getenv("CITY_LAT", "24.8607"))
    lon: float = float(os.getenv("CITY_LON", "67.0011"))
    tz: str = os.getenv("CITY_TZ", "Asia/Karachi")
    openweather_key: str = os.getenv("OPENWEATHER_API_KEY", "")
    aqicn_token: str = os.getenv("AQICN_TOKEN", "")
    hopsworks_key: str = os.getenv("HOPSWORKS_API_KEY", "")
    hopsworks_project: str = os.getenv("HOPSWORKS_PROJECT", "")
    groq_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    groq_fallback_model: str = os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b")


settings = Settings()
