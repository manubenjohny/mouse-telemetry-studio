"""Where the program keeps its data.

The data folder holds a self-contained folder per recording (signal copy, marks, verdicts, results).
Its place is chosen by, in this order:
    1. the environment variable MTS_DATA
    2. "data_dir" in the settings file  <home>/.mouse-telemetry-studio/config.json
    3. the "data" folder beside the program, if it already holds something (how earlier versions worked)
    4. <home>/Mouse Telemetry Studio Data
The settings file lives in the user's home folder, so the program folder itself can be replaced or moved.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

VERSION = "0.9.14"
APP_DIR = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent.parent
CONFIG = Path.home() / ".mouse-telemetry-studio" / "config.json"
DEFAULT = Path.home() / "Mouse Telemetry Studio Data"


def read() -> dict:
    try:
        return json.loads(CONFIG.read_text())
    except (OSError, ValueError):
        return {}


def write(values: dict) -> None:
    cfg = dict(read(), **values)
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    tmp = CONFIG.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, indent=1))
    tmp.replace(CONFIG)


def data_dir() -> Path:
    if os.environ.get("MTS_DATA"):
        return Path(os.environ["MTS_DATA"])
    cfg = read()
    if cfg.get("data_dir"):
        return Path(cfg["data_dir"])
    legacy = APP_DIR / "data"
    try:
        if legacy.is_dir() and any(legacy.iterdir()):
            return legacy
    except OSError:
        pass
    return DEFAULT


def chosen_by() -> str:
    if os.environ.get("MTS_DATA"):
        return "env"
    if read().get("data_dir"):
        return "setting"
    return "beside" if data_dir() == APP_DIR / "data" else "default"
