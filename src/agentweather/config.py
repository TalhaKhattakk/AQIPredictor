"""Project settings: non-secret values from config.yaml, secrets from the environment."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config.yaml"

SECRET_NAMES = (
    "OPENWEATHER_API_KEY",
    "AQICN_TOKEN",
    "HOPSWORKS_API_KEY",
    "HOPSWORKS_PROJECT",
    "GROQ_API_KEY",
)


@dataclass(frozen=True)
class City:
    name: str
    latitude: float
    longitude: float
    timezone: str
    aqicn_station: str


@dataclass(frozen=True)
class Settings:
    raw: dict[str, Any]
    city: City

    def section(self, name: str) -> dict[str, Any]:
        return self.raw.get(name, {})

    @staticmethod
    def secret(name: str, required: bool = True) -> str | None:
        # pasted keys often pick up a space or line break at the end
        value = (os.getenv(name) or "").strip() or None
        if required and not value:
            raise RuntimeError(
                f"Missing environment variable {name}. "
                "Add it to .env locally or to GitHub Secrets in CI."
            )
        return value


@lru_cache(maxsize=1)
def get_settings(path: Path = CONFIG_PATH) -> Settings:
    load_dotenv(ROOT / ".env")
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    city = City(**raw["city"])
    if city.name == "CHANGE_ME":
        raise RuntimeError("Set the city name and coordinates in config.yaml.")
    return Settings(raw=raw, city=city)


def missing_secrets() -> list[str]:
    """Names of required secrets that are not set (handy for a setup check)."""
    load_dotenv(ROOT / ".env")
    return [name for name in SECRET_NAMES if not (os.getenv(name) or "").strip()]
