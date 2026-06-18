#!/usr/bin/env python3
"""
sensor_distance_check.py — inter-sensor distance consistency check.

For two sensors across all MT frames where both are present, compute
Euclidean distance (cm) and report summary stats + sampled rows.

Usage:
  python sensor_distance_check.py
  python sensor_distance_check.py "OMSNI 16 MT.txt"
  python sensor_distance_check.py "OMSNI 16 MT.txt" --sid1 14 --sid2 15
"""

import argparse
import sys
import math
import pandas as pd

DEFAULT_MT = "OMSNI 16 MT.txt"
COLUMNS    = ["SEU", "Sns", "FrameNum", "BB", "X", "Y", "Z", "Az", "El", "Ro"]
NUMERIC    = ["X", "Y", "Z", "Az", "El", "Ro"]


def load_mt(path: str) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        sep=r"\s+",
        skiprows=1,
        names=COLUMNS,
        header=None,
        engine="python",
    )
    df["Sns"]      = df["Sns"].astype(int)
    df["FrameNum"] = df["FrameNum"].astype(int)
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["X", "Y", "Z"]).reset_index(drop=True)
    return df


def verify_parse(df: pd.DataFrame, sid1: int, sid2: int) -> None:
    """Print a few raw rows so the user can cross-check against the file."""
    print("\n── Parse verification (first 3 rows of each sensor) ──────────────")
    for sid in (sid1, sid2):
        sub = df[df["Sns"] == sid].head(3)
        if sub.empty:
            print(f"  S{sid}: NOT FOUND in file — check sensor ID.")
            continue
        print(f"  S{sid}:")
        for _, r in sub.iterrows():
            print(f"    FrameNum={int(r.FrameNum):>8}  "
                  f"X={r.X:>9.4f}  Y={r.Y:>9.4f}  Z={r.Z:>9.4f} cm")
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("mt_file", nargs="?", default=DEFAULT_MT, metavar="MT_FILE")
    ap.add_argument("--sid1", type=int, default=None, metavar="SID")
    ap.add_argument("--sid2", type=int, default=None, metavar="SID")
    ap.add_argument("--every", type=int, default=1000, metavar="N",
                    help="Print one row every N frames (default 1000)")
    args = ap.parse_args()

    # ── Load ──────────────────────────────────────────────────────────────────
    print(f"Loading {args.mt_file} …")
    try:
        df = load_mt(args.mt_file)
    except FileNotFoundError:
        print(f"  [!] File not found: {args.mt_file}"); sys.exit(1)

    present = sorted(df["Sns"].unique().tolist())
    print(f"  {len(df)} rows  |  sensors present: {present}")

    # ── Sensor IDs ────────────────────────────────────────────────────────────
    if args.sid1 is not None and args.sid2 is not None:
        sid1, sid2 = args.sid1, args.sid2
    else:
        print(f"\nSensors present: {present}")
        try:
            sid1 = int(input("  Sensor ID 1: ").strip())
            sid2 = int(input("  Sensor ID 2: ").strip())
        except (ValueError, EOFError):
            print("  Invalid input."); sys.exit(1)

    # ── Verify parse ──────────────────────────────────────────────────────────
    verify_parse(df, sid1, sid2)

    # ── Build per-frame lookup ────────────────────────────────────────────────
    s1 = df[df["Sns"] == sid1].set_index("FrameNum")[["X", "Y", "Z"]]
    s2 = df[df["Sns"] == sid2].set_index("FrameNum")[["X", "Y", "Z"]]

    common_frames = sorted(s1.index.intersection(s2.index))
    if not common_frames:
        print(f"  [!] No frames where both S{sid1} and S{sid2} are present."); sys.exit(1)

    print(f"  Frames with both S{sid1} and S{sid2}: {len(common_frames)}")
    print(f"  (Frame range {common_frames[0]} – {common_frames[-1]})\n")

    # ── Compute distances ─────────────────────────────────────────────────────
    distances = []
    sampled   = []          # (frame, dist, x1,y1,z1, x2,y2,z2)
    every     = args.every

    for i, fn in enumerate(common_frames):
        x1, y1, z1 = float(s1.loc[fn, "X"]), float(s1.loc[fn, "Y"]), float(s1.loc[fn, "Z"])
        x2, y2, z2 = float(s2.loc[fn, "X"]), float(s2.loc[fn, "Y"]), float(s2.loc[fn, "Z"])
        d = math.sqrt((x1-x2)**2 + (y1-y2)**2 + (z1-z2)**2)
        distances.append(d)
        if i % every == 0:
            sampled.append((fn, d, x1, y1, z1, x2, y2, z2))

    CM_PER_IN = 2.54

    # ── Sampled table ─────────────────────────────────────────────────────────
    hdr = (f"{'FrameNum':>10}  {'dist_cm':>8}  {'dist_in':>8}  "
           f"{'S'+str(sid1)+'_X':>9} {'S'+str(sid1)+'_Y':>9} {'S'+str(sid1)+'_Z':>9}  "
           f"{'S'+str(sid2)+'_X':>9} {'S'+str(sid2)+'_Y':>9} {'S'+str(sid2)+'_Z':>9}")
    sep = "─" * len(hdr)
    print(f"── Every {every}th frame ({'first of each group'}) ───────────────────────────────")
    print(hdr)
    print(sep)
    for fn, d, x1, y1, z1, x2, y2, z2 in sampled:
        print(f"{fn:>10}  {d:>8.4f}  {d/CM_PER_IN:>8.4f}  "
              f"{x1:>9.4f} {y1:>9.4f} {z1:>9.4f}  "
              f"{x2:>9.4f} {y2:>9.4f} {z2:>9.4f}")
    print(sep)

    # ── Summary stats over ALL frames ─────────────────────────────────────────
    n   = len(distances)
    mn  = min(distances)
    mx  = max(distances)
    avg = sum(distances) / n
    var = sum((d - avg)**2 for d in distances) / n
    std = math.sqrt(var)

    def _in(cm): return cm / CM_PER_IN

    print(f"\n── Distance summary  S{sid1} ↔ S{sid2}  ({n} frames) ────────────────────")
    print(f"  {'':6}  {'cm':>10}  {'inches':>10}")
    print(f"  min  :  {mn:>10.4f}  {_in(mn):>10.4f}")
    print(f"  max  :  {mx:>10.4f}  {_in(mx):>10.4f}")
    print(f"  mean :  {avg:>10.4f}  {_in(avg):>10.4f}")
    print(f"  std  :  {std:>10.4f}  {_in(std):>10.4f}")
    print(f"  range:  {mx-mn:>10.4f}  {_in(mx-mn):>10.4f}  (max-min; ≈0 for rigid body)")

    if std > 0.5:
        print(f"\n  [!] std {std:.3f} cm ({_in(std):.4f} in) > 0.5 cm — distance is NOT constant.")
        print(f"      Possible causes: sensor slip, MT tracking error, or non-rigid motion.")
    else:
        print(f"\n  [ok] std {std:.3f} cm ({_in(std):.4f} in) — distance is consistent across frames.")


if __name__ == "__main__":
    main()
