"""Chargement de config.yaml et du fichier .env."""
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: Path = ROOT / "config.yaml") -> dict:
    load_dotenv(ROOT / ".env")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["db_path"] = os.getenv("ETICS_DB_PATH", cfg["db_path"])
    return cfg
