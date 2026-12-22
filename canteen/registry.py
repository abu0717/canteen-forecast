"""Model registry.

models/model_v1.joblib   the fitted Pipeline
models/model_v1.json     its metrics and training details
models/registry.json     which version is live, and the history of changes
"""
import json

import joblib

from . import config


def _path():
    return config.MODELS_DIR / "registry.json"


def read_registry() -> dict:
    return json.loads(_path().read_text()) if _path().exists() else {"live": None, "history": []}


def save_model(version: str, pipeline, meta: dict):
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, config.MODELS_DIR / f"model_{version}.joblib")
    (config.MODELS_DIR / f"model_{version}.json").write_text(json.dumps(meta, indent=2, default=str))


def load_model(version: str):
    pipe = joblib.load(config.MODELS_DIR / f"model_{version}.joblib")
    meta = json.loads((config.MODELS_DIR / f"model_{version}.json").read_text())
    return pipe, meta


def load_live():
    """(pipeline, meta) of the live model, or (None, None) before the first release."""
    live = read_registry()["live"]
    return load_model(live) if live else (None, None)


def set_live(version: str, reason: str, when: str):
    """Switch the live model. Rolling back = set_live('v1', 'rollback', ...)."""
    reg = read_registry()
    reg["history"].append({"from": reg["live"], "to": version, "reason": reason, "time": when})
    reg["live"] = version
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    _path().write_text(json.dumps(reg, indent=2))
