"""Rutas del proyecto. Las opciones explícitas de cada comando tienen prioridad."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def location(key, fallback):
    return Path(os.environ.get(key) or fallback).expanduser().resolve()


DATA = location("TDV_DATA", ROOT / "datasets")
OUTPUT = location("TDV_OUTPUT", ROOT.parent / "tdv-results")
CHECKPOINTS = location("TDV_CHECKPOINTS", OUTPUT / "checkpoints")


def checkpoint(folder, filename="best.pth"):
    for base in (CHECKPOINTS, CHECKPOINTS / "inferencia", OUTPUT / "runs"):
        candidate = base / folder / filename
        if candidate.is_file():
            return candidate
    return CHECKPOINTS / folder / filename


def official_model(name):
    for base in (CHECKPOINTS / "Oficiales", CHECKPOINTS / "oficiales", CHECKPOINTS):
        if (base / name).is_file():
            return base / name
    return CHECKPOINTS / "Oficiales" / name
