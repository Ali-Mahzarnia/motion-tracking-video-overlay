"""
stereo_session.py — Session state for the two-camera stereo overlay pipeline.

State file: stereo_session.json
Keys: video_path, mt_path, roi_a, roi_b, sync, cam_a, cam_b
"""

from __future__ import annotations
import json
from pathlib import Path


def load(path: str = "stereo_session.json") -> dict:
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else {}


def save(path: str, session: dict) -> None:
    Path(path).write_text(json.dumps(session, indent=2))
    print(f"  Session saved → {Path(path).resolve()}")
