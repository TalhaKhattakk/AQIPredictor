"""Check settings and API keys before a run.

    python scripts/check_setup.py              # what is missing
    python scripts/check_setup.py --hopsworks  # also try to log in to Hopsworks

Keys are shown only as a length and a short fingerprint, so two copies of a key can be
compared (for example .env and GitHub Secrets) without printing them.
"""

import argparse
import hashlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentweather.config import SECRET_NAMES, get_settings, missing_secrets  # noqa: E402

# without these the pipeline cannot save anything; the others only switch a feature off
REQUIRED = {"HOPSWORKS_API_KEY", "HOPSWORKS_PROJECT"}


def fingerprint(value):
    return hashlib.sha256(value.encode()).hexdigest()[:8]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hopsworks", action="store_true", help="try to log in to Hopsworks")
    args = parser.parse_args()

    missing = missing_secrets()
    problems = [f"missing secret: {name}" for name in missing if name in REQUIRED]
    try:
        settings = get_settings()
        print(f"City: {settings.city.name} ({settings.city.latitude}, {settings.city.longitude})")
    except RuntimeError as exc:
        problems.append(str(exc))

    for name in SECRET_NAMES:
        raw = os.getenv(name) or ""
        value = raw.strip()
        if value:
            extra = " (spaces or line breaks around it are ignored)" if raw != value else ""
            print(f"{name}: {len(value)} characters, fingerprint {fingerprint(value)}{extra}")
        else:
            print(f"{name}: not set" + ("" if name in REQUIRED else " (optional for now)"))

    if args.hopsworks and not problems:
        from agentweather import store

        try:
            store._project()
            print("Hopsworks login OK")
        except Exception as exc:  # noqa: BLE001 - report any login problem the same way
            problems.append(f"Hopsworks login failed ({type(exc).__name__}). "
                            "Check HOPSWORKS_API_KEY and HOPSWORKS_PROJECT.")

    for problem in problems:
        print(f"  - {problem}")
    print("Setup OK" if not problems else f"{len(problems)} item(s) to fix")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
