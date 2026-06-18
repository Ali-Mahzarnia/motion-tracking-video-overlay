#!/usr/bin/env python3
"""
blade_jump_scan.py

Scan S14 and S15 for frame-to-frame position jumps (implausibly large
displacement in one step). Classifies each jump by sign-flip pattern
(hemisphere flip vs smooth fast motion) and checks coincidence with
S14↔S15 distance plateau changes.

Usage:
  python blade_jump_scan.py
  python blade_jump_scan.py "OMSNI 16 MT.txt" --jump-thr 2.0 --dist-thr 1.0
"""
import argparse, math, sys
from collections import Counter
import numpy as np
import pandas as pd

DEFAULT_MT   = "OMSNI 16 MT.txt"
SID1, SID2   = 14, 15
JUMP_THR     = 2.0    # cm per frame (at 240 Hz → 4.8 m/s; clearly impossible)
DIST_THR     = 1.0    # cm — S14↔S15 distance jump to call it a plateau change
REFLECT_TOL  = 2.5    # cm — tolerance for axis-negation check
COINCIDE_W   = 5      # frames — window for jump ↔ distance-change coincidence
COLS = ["SEU","Sns","FrameNum","BB","X","Y","Z","Az","El","Ro"]
NUM  = ["X","Y","Z","Az","El","Ro"]


def _load(path):
    df = pd.read_csv(path, sep=r"\s+", skiprows=1, names=COLS,
                     header=None, engine="python")
    df["Sns"]      = df["Sns"].astype(int)
    df["FrameNum"] = df["FrameNum"].astype(int)
    for c in NUM:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["X","Y","Z"]).reset_index(drop=True)


def _classify(old, new, tol):
    """
    Classify a position jump.
    Checks which axes approximately negate (|new + old| < tol → hemisphere flip
    on that axis) vs shift (no special pattern).
    Returns a string label.
    """
    o, n = np.array(old), np.array(new)
    neg  = np.abs(n + o) < tol          # axis appears to negate
    n_neg = int(neg.sum())
    if n_neg == 3:
        return "POINT-REFLECTION  (all XYZ negate → mirror through origin)"
    if n_neg == 2:
        axes = "".join(c for c, f in zip("XYZ", neg) if f)
        return f"TWO-AXIS-FLIP  ({axes} negate)"
    if n_neg == 1:
        ax = next(c for c, f in zip("XYZ", neg) if f)
        return f"SINGLE-AXIS-FLIP  ({ax} negates)"
    return "FAST-MOTION  (no sign-flip pattern)"


def _short(c):
    if "POINT"  in c: return "POINT-REFLECTION"
    if "TWO"    in c: return "TWO-AXIS-FLIP"
    if "SINGLE" in c: return "SINGLE-AXIS-FLIP"
    return "FAST-MOTION"


def scan_jumps(frames, xyz, jump_thr, reflect_tol):
    jumps = []
    for i in range(len(frames) - 1):
        gap      = frames[i+1] - frames[i]
        eff_thr  = jump_thr * gap          # scale for missing frames
        delta    = xyz[i+1] - xyz[i]
        dist     = float(np.linalg.norm(delta))
        if dist > eff_thr:
            jumps.append(dict(
                fn_before = int(frames[i]),
                fn_after  = int(frames[i+1]),
                gap       = int(gap),
                before    = xyz[i].tolist(),
                after     = xyz[i+1].tolist(),
                delta     = delta.tolist(),
                dist_cm   = dist,
                cls       = _classify(xyz[i], xyz[i+1], reflect_tol),
            ))
    return jumps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mt_file",       nargs="?", default=DEFAULT_MT)
    ap.add_argument("--sid1",        type=int,   default=SID1)
    ap.add_argument("--sid2",        type=int,   default=SID2)
    ap.add_argument("--jump-thr",    type=float, default=JUMP_THR)
    ap.add_argument("--dist-thr",    type=float, default=DIST_THR)
    ap.add_argument("--reflect-tol", type=float, default=REFLECT_TOL)
    ap.add_argument("--max-show",    type=int,   default=25)
    args = ap.parse_args()

    print(f"\nLoading {args.mt_file} …")
    try:
        df = _load(args.mt_file)
    except FileNotFoundError:
        sys.exit(f"  [!] File not found: {args.mt_file}")

    sensor_data = {}
    for sid in (args.sid1, args.sid2):
        sub = df[df.Sns == sid].sort_values("FrameNum")
        if sub.empty:
            print(f"  S{sid} not found."); continue
        frames = sub["FrameNum"].values
        xyz    = sub[["X","Y","Z"]].values
        jumps  = scan_jumps(frames, xyz, args.jump_thr, args.reflect_tol)
        sensor_data[sid] = dict(frames=frames, xyz=xyz, jumps=jumps)

        # ── Per-sensor report ─────────────────────────────────────────────
        print(f"\n{'═'*68}")
        print(f"  S{sid}  —  {len(frames)} frames   "
              f"{len(jumps)} jumps > {args.jump_thr} cm/frame")
        print(f"{'═'*68}")

        if not jumps:
            print(f"  None found above threshold.")
            continue

        sizes = [j["dist_cm"] for j in jumps]
        print(f"  Jump size (cm): min={min(sizes):.2f}  "
              f"median={float(np.median(sizes)):.2f}  max={max(sizes):.2f}")

        counts = Counter(_short(j["cls"]) for j in jumps)
        print(f"  Classification breakdown:")
        for cls, cnt in sorted(counts.items(), key=lambda x: -x[1]):
            print(f"    {cls:<24}: {cnt}  ({100*cnt/len(jumps):.0f}%)")

        show = sorted(jumps, key=lambda j: -j["dist_cm"])[:args.max_show]
        print(f"\n  {'fn_before':>10}  {'fn_after':>10}  {'gap':>4}  "
              f"{'dist_cm':>8}  classification")
        print(f"  " + "─"*72)
        for j in show:
            ob, oa, d = j["before"], j["after"], j["delta"]
            print(f"  {j['fn_before']:>10}  {j['fn_after']:>10}  {j['gap']:>4}  "
                  f"{j['dist_cm']:>8.3f}  {j['cls']}")
            print(f"    before  X={ob[0]:+8.3f}  Y={ob[1]:+8.3f}  Z={ob[2]:+8.3f}")
            print(f"    after   X={oa[0]:+8.3f}  Y={oa[1]:+8.3f}  Z={oa[2]:+8.3f}")
            print(f"    delta   X={d[0]:+8.3f}  Y={d[1]:+8.3f}  Z={d[2]:+8.3f}")
            # Highlight ratio new/old for each axis (near −1 = flip)
            ratio = [oa[k]/ob[k] if abs(ob[k]) > 0.1 else float('nan')
                     for k in range(3)]
            rs = "  ".join(f"{c}:{r:+.2f}" if not math.isnan(r) else f"{c}:---"
                           for c, r in zip("XYZ", ratio))
            print(f"    ratio new/old:  {rs}")

    if len(sensor_data) < 2:
        sys.exit()

    # ── Distance jump analysis ────────────────────────────────────────────────
    print(f"\n{'═'*68}")
    print(f"  S{args.sid1}↔S{args.sid2} DISTANCE JUMPS  (threshold {args.dist_thr} cm)")
    print(f"{'═'*68}")

    r1, r2 = sensor_data[args.sid1], sensor_data[args.sid2]
    fn1_idx = {fn: i for i, fn in enumerate(r1["frames"])}
    fn2_idx = {fn: i for i, fn in enumerate(r2["frames"])}
    common  = sorted(set(r1["frames"]) & set(r2["frames"]))

    dist_by_fn = {}
    for fn in common:
        xyz1 = r1["xyz"][fn1_idx[fn]]
        xyz2 = r2["xyz"][fn2_idx[fn]]
        dist_by_fn[fn] = float(np.linalg.norm(xyz1 - xyz2))

    dist_fns   = sorted(dist_by_fn)
    dist_jumps = []
    for k in range(len(dist_fns) - 1):
        fa, fb = dist_fns[k], dist_fns[k+1]
        if fb - fa > 10:
            continue                          # skip across data gaps
        da, db = dist_by_fn[fa], dist_by_fn[fb]
        dd = db - da
        if abs(dd) > args.dist_thr:
            dist_jumps.append(dict(fn_before=fa, fn_after=fb,
                                   d_before=da, d_after=db, delta=dd))

    print(f"  {len(dist_jumps)} distance jumps > {args.dist_thr} cm")
    if dist_jumps:
        ddist = [abs(j["delta"]) for j in dist_jumps]
        print(f"  Size: min={min(ddist):.3f}  median={float(np.median(ddist)):.3f}  "
              f"max={max(ddist):.3f} cm")

        show_d = sorted(dist_jumps, key=lambda j: -abs(j["delta"]))[:20]
        print(f"\n  {'fn_before':>10}  {'fn_after':>10}  "
              f"{'d_before':>9}  {'d_after':>9}  {'delta':>8}")
        print(f"  " + "─"*56)
        for j in show_d:
            print(f"  {j['fn_before']:>10}  {j['fn_after']:>10}  "
                  f"{j['d_before']:>9.4f}  {j['d_after']:>9.4f}  {j['delta']:>+8.4f}")

    # ── Coincidence analysis ──────────────────────────────────────────────────
    print(f"\n{'═'*68}")
    print(f"  COINCIDENCE: sensor jumps ↔ distance jumps  (±{COINCIDE_W} frames)")
    print(f"{'═'*68}")

    # Build a set of all frame numbers "near" any distance jump
    dist_jump_frames = set()
    for j in dist_jumps:
        for fn in range(j["fn_before"] - COINCIDE_W, j["fn_after"] + COINCIDE_W + 1):
            dist_jump_frames.add(fn)

    total_sensor_jumps = 0
    total_coincident   = 0

    for sid in (args.sid1, args.sid2):
        jumps = sensor_data[sid]["jumps"]
        total_sensor_jumps += len(jumps)
        if not jumps:
            print(f"  S{sid}: 0 sensor jumps.")
            continue

        coinc     = [j for j in jumps
                     if j["fn_before"] in dist_jump_frames
                     or j["fn_after"]  in dist_jump_frames]
        no_coinc  = [j for j in jumps if j not in coinc]
        total_coincident += len(coinc)

        print(f"\n  S{sid}:  {len(coinc)}/{len(jumps)} sensor jumps "
              f"coincide with a distance jump  "
              f"({100*len(coinc)/max(1,len(jumps)):.0f}%)")

        if coinc:
            print(f"  Coincident (first 8):")
            for j in coinc[:8]:
                print(f"    fn {j['fn_before']:>8}→{j['fn_after']:<8}  "
                      f"{j['dist_cm']:6.2f} cm  {j['cls'][:45]}")

        if no_coinc:
            print(f"  NOT coincident — {len(no_coinc)} sensor jumps with NO distance change:")
            for j in no_coinc[:8]:
                print(f"    fn {j['fn_before']:>8}→{j['fn_after']:<8}  "
                      f"{j['dist_cm']:6.2f} cm  {j['cls'][:45]}")

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'═'*68}")
    print(f"  SUMMARY")
    print(f"{'═'*68}")
    all_jumps = sensor_data[args.sid1]["jumps"] + sensor_data[args.sid2]["jumps"]
    all_cls   = Counter(_short(j["cls"]) for j in all_jumps)
    print(f"  Total sensor jumps (S{args.sid1}+S{args.sid2}): {len(all_jumps)}")
    for cls, cnt in sorted(all_cls.items(), key=lambda x: -x[1]):
        print(f"    {cls:<24}: {cnt}")
    print(f"  Distance jumps >  {args.dist_thr} cm: {len(dist_jumps)}")
    pct = 100*total_coincident/max(1,total_sensor_jumps)
    print(f"  Sensor jumps coinciding with distance jump: "
          f"{total_coincident}/{total_sensor_jumps}  ({pct:.0f}%)")

    print(f"\n  Interpretation guide:")
    print(f"  — Mostly POINT-REFLECTION + coincide with distance jump")
    print(f"    → Hemisphere flip (discrete teleport). Fixable in post-processing.")
    print(f"  — Mostly FAST-MOTION + coincide with distance jump")
    print(f"    → Real rapid motion or tracking loss. Harder to fix.")
    print(f"  — Sensor jumps do NOT coincide with distance jump")
    print(f"    → Both sensors flipped together (net distance unchanged).")
    print(f"  — Many distance jumps with NO sensor jump")
    print(f"    → Smooth field distortion (not discrete flips). Unfixable.")
    print()


if __name__ == "__main__":
    main()
