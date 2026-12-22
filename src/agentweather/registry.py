"""Saving and loading the deployed forecaster in the Hopsworks Model Registry.

Only forecasters that beat the current one are saved, so the newest version is always
the one in use (the champion).
"""

import json
import logging
import tempfile
from pathlib import Path

import joblib

from .store import _project

log = logging.getLogger(__name__)

MODEL_NAME = "lahore_forecaster"
FILE = "forecaster.joblib"


def _registry():
    return _project().get_model_registry()


def champion():
    """(version, forecaster) currently in use, or None if nothing is registered yet."""
    versions = _registry().get_models(MODEL_NAME) or []
    if not versions:
        return None
    latest = max(versions, key=lambda m: m.version)
    folder = Path(latest.download(tempfile.mkdtemp()))
    log.info("loaded %s version %d", MODEL_NAME, latest.version)
    return latest.version, joblib.load(folder / FILE)


def publish(forecaster, metrics, description, extra_files=()):
    """Register a new version and return its number."""
    folder = Path(tempfile.mkdtemp())
    joblib.dump(forecaster, folder / FILE, compress=3)
    (folder / "choice.json").write_text(json.dumps(forecaster.choice, indent=2))
    for path in extra_files:
        (folder / Path(path).name).write_bytes(Path(path).read_bytes())
    model = _registry().python.create_model(
        name=MODEL_NAME,
        metrics={k: round(float(v), 4) for k, v in metrics.items()},
        description=description,
    )
    model.save(str(folder))
    log.info("registered %s version %d", MODEL_NAME, model.version)
    return model.version
