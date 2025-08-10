from __future__ import annotations
import yaml, os

def load_config(path: str = None) -> dict:
    path = path or os.environ.get("MOSAIC_CONFIG", "config/config.yaml")
    with open(path, "r") as f:
        return yaml.safe_load(f)
