"""Report which API keys and settings are still missing. Run: python scripts/check_setup.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentweather.config import get_settings, missing_secrets  # noqa: E402


def main() -> int:
    problems = [f"missing secret: {name}" for name in missing_secrets()]
    try:
        settings = get_settings()
        print(f"City: {settings.city.name} ({settings.city.latitude}, {settings.city.longitude})")
    except RuntimeError as exc:
        problems.append(str(exc))
    for problem in problems:
        print(f"  - {problem}")
    print("Setup OK" if not problems else f"{len(problems)} item(s) to fix")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
