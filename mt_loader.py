"""
Module A — Motion-Tracking (MT) data loader.

Parses Polhemus-style MT .txt files into a tidy table and provides a fast
per-frame lookup of every sensor's pose.

File format (whitespace-delimited, Windows CRLF line endings):
    SEU Sns  FrameNum  BB    X(CM)  Y(CM)  Z(CM)  Az(DEG)  El(DEG)  Ro(DEG)

Conventions confirmed by the user:
  - SEU is always 1 (source/emitter box, fixed under the bed) -> ignored for analysis.
  - X, Y, Z are in centimeters, right-handed Polhemus frame.
  - Az / El / Ro are azimuth / elevation / roll in degrees.
  - Sensor map (1-15): 1-3 left-hand fingertips, 4-5 right-hand fingertips,
    6-8 Term manikin, 9-11 Preterm manikin, 12/13 spare, 14 laryngoscope blade tip,
    15 laryngoscope handle tip, 16 spare.

Sampling rate: 240 Hz.
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from dataclasses import dataclass


SENSOR_LABELS = {
    1:  "L-hand thumb",
    2:  "L-hand index",
    3:  "L-hand pinky",
    4:  "R-hand thumb",
    5:  "R-hand index",
    6:  "Term forehead",
    7:  "Term sternum",
    8:  "Term neck (T3)",
    9:  "Preterm forehead",
    10: "Preterm sternum",
    11: "Preterm neck (T3)",
    12: "SPARE 1",
    13: "SPARE 2",
    14: "Blade tip",
    15: "Handle tip",
    16: "SPARE 3",
}

# The 10 fixed-width columns in the file, in order.
_COLUMNS = ["SEU", "Sns", "FrameNum", "BB", "X", "Y", "Z", "Az", "El", "Ro"]
_NUMERIC = ["X", "Y", "Z", "Az", "El", "Ro"]


@dataclass
class SensorPose:
    """Pose of a single sensor at a single frame."""
    sensor: int
    x: float
    y: float
    z: float
    az: float
    el: float
    ro: float

    @property
    def position(self) -> np.ndarray:
        """3D position as a (3,) numpy array in cm."""
        return np.array([self.x, self.y, self.z], dtype=float)

    @property
    def label(self) -> str:
        return SENSOR_LABELS.get(self.sensor, f"Sensor {self.sensor}")


class MTData:
    """In-memory MT dataset with per-frame sensor lookup."""

    def __init__(self, df: pd.DataFrame):
        self.df = df
        # Pre-index by frame for O(1)-ish lookups.
        self._by_frame = {fn: g for fn, g in df.groupby("FrameNum")}
        self.frames = sorted(self._by_frame.keys())

    # ---- construction ----------------------------------------------------
    @classmethod
    def from_file(cls, path: str) -> "MTData":
        # delim_whitespace handles the irregular multi-space alignment and the
        # trailing \r is stripped by the python engine; skip the header row and
        # supply our own names so we don't depend on the messy "X(CM)...." text.
        df = pd.read_csv(
            path,
            sep=r"\s+",
            skiprows=1,
            names=_COLUMNS,
            header=None,
            engine="python",
        )
        # Coerce types. FrameNum kept as int; SEU/Sns/BB as int.
        df["SEU"] = df["SEU"].astype(int)
        df["Sns"] = df["Sns"].astype(int)
        df["FrameNum"] = df["FrameNum"].astype(int)
        for c in _NUMERIC:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        # Drop any fully-blank rows that slipped through.
        df = df.dropna(subset=_NUMERIC, how="all").reset_index(drop=True)
        return cls(df)

    # ---- queries ----------------------------------------------------------
    def sensors_present(self) -> list[int]:
        """All sensor IDs that appear anywhere in the file."""
        return sorted(self.df["Sns"].unique().tolist())

    def frame_range(self) -> tuple[int, int]:
        return self.frames[0], self.frames[-1]

    def n_frames(self) -> int:
        return len(self.frames)

    def get_frame(self, frame_num: int) -> dict[int, SensorPose]:
        """Return {sensor_id: SensorPose} for one frame."""
        if frame_num not in self._by_frame:
            raise KeyError(f"FrameNum {frame_num} not in dataset "
                           f"(range {self.frames[0]}–{self.frames[-1]}).")
        g = self._by_frame[frame_num]
        out = {}
        for _, row in g.iterrows():
            s = int(row["Sns"])
            out[s] = SensorPose(s, row["X"], row["Y"], row["Z"],
                                row["Az"], row["El"], row["Ro"])
        return out

    def get_sensor_track(self, sensor_id: int) -> pd.DataFrame:
        """Time series (all frames) for one sensor, indexed by FrameNum."""
        sub = self.df[self.df["Sns"] == sensor_id].copy()
        return sub.set_index("FrameNum").sort_index()

    def summary(self) -> str:
        lo, hi = self.frame_range()
        present = self.sensors_present()
        lines = [
            f"MT dataset: {len(self.df)} rows",
            f"Frames: {self.n_frames()} unique  (FrameNum {lo} … {hi})",
            f"Sensors present: {present}",
        ]
        for s in present:
            lines.append(f"   {s:>2}  {SENSOR_LABELS.get(s, '?')}")
        return "\n".join(lines)


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "OMSNI_24_MT_smaller.txt"
    mt = MTData.from_file(path)
    print(mt.summary())
    print("\nFirst frame poses:")
    first = mt.frames[0]
    for sid, pose in mt.get_frame(first).items():
        print(f"  s{sid:>2} {pose.label:<24} "
              f"pos=({pose.x:7.3f},{pose.y:7.3f},{pose.z:7.3f}) cm  "
              f"Az={pose.az:8.3f} El={pose.el:8.3f} Ro={pose.ro:8.3f}")
