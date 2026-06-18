#!/usr/bin/env python3
"""
distortion_check.py — Why does the S14↔S15 distance vary?

Tests three hypotheses:
  (a) FIELD DISTORTION  — distance varies with spatial region (midpoint location).
  (b) PROXIMITY EFFECT  — distance correlates with how close the blade is to the
                          manikin sensors (S9/S10/S11), which may cause EM interference.
  (c) RANDOM/MOTION     — variation disappears on the stillest frames, implying it is
                          motion artefact or noise, not a systematic spatial effect.

Usage:
  python distortion_check.py
  python distortion_check.py "OMSNI 16 MT.txt"
  python distortion_check.py "OMSNI 16 MT.txt" --s1 14 --s2 15 --bin 5
"""

import argparse, sys, math, collections
import pandas as pd
import numpy as np

DEFAULT_MT      = "OMSNI 16 MT.txt"
COLUMNS         = ["SEU","Sns","FrameNum","BB","X","Y","Z","Az","El","Ro"]
NUMERIC         = ["X","Y","Z","Az","El","Ro"]
DEFAULT_SID1    = 14
DEFAULT_SID2    = 15
MANIKIN_SIDS    = [9, 10, 11]
MIN_BIN_FRAMES  = 10     # ignore spatial bins with fewer frames than this
STILL_FRACTION  = 0.20   # bottom fraction of frame-to-frame movement = "still"


# ── Parser ────────────────────────────────────────────────────────────────────

def load_mt(path):
    df = pd.read_csv(path, sep=r"\s+", skiprows=1, names=COLUMNS,
                     header=None, engine="python")
    df["Sns"]      = df["Sns"].astype(int)
    df["FrameNum"] = df["FrameNum"].astype(int)
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["X","Y","Z"]).reset_index(drop=True)


# ── Small helpers ─────────────────────────────────────────────────────────────

def _sep(ch="─", n=70): print(ch * n)

def _dist3(a, b):
    return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2)

def _pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    mx, my = x.mean(), y.mean()
    num = ((x-mx)*(y-my)).sum()
    den = math.sqrt(((x-mx)**2).sum() * ((y-my)**2).sum())
    return float(num/den) if den > 1e-12 else 0.0

def _stats(vals):
    a = np.asarray(vals, float)
    return a.min(), a.max(), a.mean(), a.std()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("mt_file", nargs="?", default=DEFAULT_MT)
    ap.add_argument("--s1",  type=int, default=DEFAULT_SID1)
    ap.add_argument("--s2",  type=int, default=DEFAULT_SID2)
    ap.add_argument("--bin", type=float, default=5.0, dest="bin_cm",
                    help="Spatial bin size in cm (default 5)")
    args = ap.parse_args()

    print(f"Loading {args.mt_file} …")
    try:
        df = load_mt(args.mt_file)
    except FileNotFoundError:
        print(f"  [!] File not found: {args.mt_file}"); sys.exit(1)

    sid1, sid2 = args.s1, args.s2
    bin_cm = args.bin_cm

    s1 = df[df["Sns"]==sid1].set_index("FrameNum")[["X","Y","Z"]]
    s2 = df[df["Sns"]==sid2].set_index("FrameNum")[["X","Y","Z"]]
    common = sorted(s1.index.intersection(s2.index))

    if not common:
        print(f"  [!] No frames where both S{sid1} and S{sid2} are present.")
        sys.exit(1)

    print(f"  S{sid1} frames: {len(s1)}  |  S{sid2} frames: {len(s2)}  "
          f"|  common: {len(common)}\n")

    # ── Per-frame metrics ─────────────────────────────────────────────────────
    frames     = np.array(common)
    dist       = np.zeros(len(frames))
    mid_x      = np.zeros(len(frames))
    mid_y      = np.zeros(len(frames))
    mid_z      = np.zeros(len(frames))

    for i, fn in enumerate(common):
        x1,y1,z1 = s1.loc[fn,"X"], s1.loc[fn,"Y"], s1.loc[fn,"Z"]
        x2,y2,z2 = s2.loc[fn,"X"], s2.loc[fn,"Y"], s2.loc[fn,"Z"]
        dist[i]  = math.sqrt((x1-x2)**2+(y1-y2)**2+(z1-z2)**2)
        mid_x[i] = (x1+x2)/2
        mid_y[i] = (y1+y2)/2
        mid_z[i] = (z1+z2)/2

    overall_std  = dist.std()
    overall_mean = dist.mean()

    # ══════════════════════════════════════════════════════════════════════════
    # (a) FIELD DISTORTION — bin by midpoint spatial region
    # ══════════════════════════════════════════════════════════════════════════
    _sep("═")
    print(f"  (a) FIELD DISTORTION — S{sid1}↔S{sid2} distance by spatial region")
    print(f"      Bin size: {bin_cm} cm  |  Min frames per bin: {MIN_BIN_FRAMES}")
    _sep()

    def _bin(v): return round(float(v) / bin_cm) * bin_cm

    bin_data = collections.defaultdict(list)
    for i in range(len(frames)):
        key = (_bin(mid_x[i]), _bin(mid_y[i]), _bin(mid_z[i]))
        bin_data[key].append(dist[i])

    populated = {k: v for k, v in bin_data.items() if len(v) >= MIN_BIN_FRAMES}
    print(f"  Populated bins (≥{MIN_BIN_FRAMES} frames): {len(populated)} "
          f"of {len(bin_data)} total\n")

    if populated:
        print(f"  {'Region (X,Y,Z cm)':>26}  {'N':>5}  {'mean_cm':>8}  "
              f"{'std_cm':>8}  {'min_cm':>8}  {'max_cm':>8}")
        _sep("-", 70)
        bin_means = []
        for key in sorted(populated, key=lambda k: -len(populated[k])):
            vals = np.array(populated[key])
            bin_means.append(vals.mean())
            print(f"  ({key[0]:>5.1f},{key[1]:>5.1f},{key[2]:>5.1f})  "
                  f"{len(vals):>5}  {vals.mean():>8.4f}  {vals.std():>8.4f}  "
                  f"{vals.min():>8.4f}  {vals.max():>8.4f}")
        _sep("-", 70)
        bin_means = np.array(bin_means)
        between_bin_std = bin_means.std()
        print(f"\n  Between-region std of mean distances: {between_bin_std:.4f} cm")
        print(f"  Overall distance std (all frames):     {overall_std:.4f} cm")
        distortion_ratio = between_bin_std / overall_std if overall_std > 1e-9 else 0
        print(f"  Ratio between/overall:                 {distortion_ratio:.2f}")
        if distortion_ratio > 0.5:
            print("  → STRONG evidence for field distortion "
                  "(region explains most of the variation).")
        elif distortion_ratio > 0.2:
            print("  → MODERATE evidence for field distortion.")
        else:
            print("  → WEAK evidence for field distortion "
                  "(distance does not vary strongly by region).")
    else:
        print("  No bins have enough frames to report. Try --bin with a larger value.")
        between_bin_std = None; distortion_ratio = None

    # ══════════════════════════════════════════════════════════════════════════
    # (b) PROXIMITY to manikin (S9/S10/S11)
    # ══════════════════════════════════════════════════════════════════════════
    print()
    _sep("═")
    print(f"  (b) PROXIMITY — blade distance to manikin sensors {MANIKIN_SIDS}")
    _sep()

    manikin_tracks = {}
    for ms in MANIKIN_SIDS:
        sub = df[df["Sns"]==ms].set_index("FrameNum")[["X","Y","Z"]]
        if not sub.empty:
            manikin_tracks[ms] = sub

    if not manikin_tracks:
        print("  [!] No manikin sensors found — skipping proximity analysis.")
        prox_r = None
    else:
        # Frames where blade midpoint AND all available manikin sensors are present
        manikin_common = set(common)
        for sub in manikin_tracks.values():
            manikin_common &= set(sub.index)
        manikin_common = sorted(manikin_common)

        if len(manikin_common) < 10:
            print(f"  [!] Only {len(manikin_common)} frames with both blade and manikin — "
                  "not enough for correlation.")
            prox_r = None
        else:
            # Build arrays aligned to manikin_common
            idx_map = {fn: i for i, fn in enumerate(common)}
            prox_dist  = []    # blade midpoint → manikin centroid
            blade_dist = []    # S14↔S15 distance at those frames

            for fn in manikin_common:
                # manikin centroid
                cx = np.mean([float(manikin_tracks[ms].loc[fn,"X"])
                              for ms in manikin_tracks])
                cy = np.mean([float(manikin_tracks[ms].loc[fn,"Y"])
                              for ms in manikin_tracks])
                cz = np.mean([float(manikin_tracks[ms].loc[fn,"Z"])
                              for ms in manikin_tracks])
                i = idx_map[fn]
                pd_val = math.sqrt((mid_x[i]-cx)**2+(mid_y[i]-cy)**2+(mid_z[i]-cz)**2)
                prox_dist.append(pd_val)
                blade_dist.append(dist[i])

            prox_dist  = np.array(prox_dist)
            blade_dist_arr = np.array(blade_dist)
            prox_r     = _pearson(prox_dist, blade_dist_arr)

            mn_p, mx_p, avg_p, std_p = _stats(prox_dist)
            print(f"  Frames analysed: {len(manikin_common)}")
            print(f"  Blade-to-manikin distance: "
                  f"min={mn_p:.2f}  max={mx_p:.2f}  mean={avg_p:.2f}  std={std_p:.2f} cm")
            print(f"\n  Pearson r (blade↔manikin dist  vs  S{sid1}↔S{sid2} dist): "
                  f"{prox_r:+.4f}")

            abs_r = abs(prox_r)
            if abs_r > 0.5:
                print("  → STRONG proximity correlation.")
            elif abs_r > 0.25:
                print("  → MODERATE proximity correlation.")
            else:
                print("  → WEAK proximity correlation "
                      "(S14↔S15 distance does not track blade-manikin distance).")

            # Quartile breakdown: sort frames into 4 proximity bins
            q = np.percentile(prox_dist, [0, 25, 50, 75, 100])
            print(f"\n  Distance variation by proximity quartile:")
            print(f"  {'Quartile':>12}  {'blade-manikin range':>22}  "
                  f"{'N':>5}  {'S'+str(sid1)+'↔S'+str(sid2)+' mean':>14}  "
                  f"{'std':>8}")
            _sep("-", 70)
            for qi in range(4):
                mask = (prox_dist >= q[qi]) & (prox_dist < q[qi+1])
                if qi == 3: mask = prox_dist >= q[qi]
                vals = blade_dist_arr[mask]
                if len(vals) == 0: continue
                print(f"  Q{qi+1} (nearest→far)  "
                      f"{q[qi]:>5.1f} – {q[qi+1]:>5.1f} cm  "
                      f"{mask.sum():>5}  {vals.mean():>14.4f}  {vals.std():>8.4f}")

    # ══════════════════════════════════════════════════════════════════════════
    # (c) STILL FRAMES — is the variation gone when blade barely moves?
    # ══════════════════════════════════════════════════════════════════════════
    print()
    _sep("═")
    print(f"  (c) STILL FRAMES — distance std on the {STILL_FRACTION*100:.0f}% "
          f"most-still frames")
    _sep()

    # Frame-to-frame midpoint displacement (consecutive common frames only)
    displacements = np.full(len(frames), np.nan)
    for i in range(1, len(frames)):
        displacements[i] = math.sqrt(
            (mid_x[i]-mid_x[i-1])**2 +
            (mid_y[i]-mid_y[i-1])**2 +
            (mid_z[i]-mid_z[i-1])**2)

    valid_disp = ~np.isnan(displacements)
    if valid_disp.sum() < 10:
        print("  [!] Too few consecutive frames to compute movement.")
        still_std = None
    else:
        thresh = np.nanpercentile(displacements, STILL_FRACTION * 100)
        still_mask = valid_disp & (displacements <= thresh)
        still_dists = dist[still_mask]
        still_std   = float(still_dists.std())
        n_still     = still_mask.sum()
        print(f"  Movement threshold (bottom {STILL_FRACTION*100:.0f}%): "
              f"≤ {thresh:.4f} cm/frame")
        print(f"  Still frames: {n_still}  |  All frames: {len(frames)}")
        print(f"\n  S{sid1}↔S{sid2} distance std:")
        print(f"    All frames  : {overall_std:.4f} cm")
        print(f"    Still frames: {still_std:.4f} cm")
        ratio_still = still_std / overall_std if overall_std > 1e-9 else 1.0
        print(f"    Ratio still/all: {ratio_still:.3f}")
        if ratio_still < 0.3:
            print("  → Std drops sharply when still: variation is "
                  "MOTION/POSITION-DRIVEN, not random noise.")
        elif ratio_still < 0.7:
            print("  → Std partially reduced when still: mixed signal "
                  "(some position effect, some noise).")
        else:
            print("  → Std stays similar when still: variation appears "
                  "RANDOM (electronic noise, not motion or position).")

    # ══════════════════════════════════════════════════════════════════════════
    # CONCLUSION
    # ══════════════════════════════════════════════════════════════════════════
    print()
    _sep("═")
    print(f"  CONCLUSION — S{sid1}↔S{sid2} distance variation ({overall_std:.4f} cm std)")
    _sep()
    print(f"  Overall: mean={overall_mean:.4f} cm  "
          f"std={overall_std:.4f} cm  ({overall_std/2.54:.4f} in)")

    scores = {}
    if distortion_ratio is not None:
        scores["field_distortion"] = distortion_ratio
        print(f"\n  (a) Field distortion  — between-region/overall ratio: "
              f"{distortion_ratio:.2f}  "
              + ("★ likely" if distortion_ratio > 0.5 else
                 "◑ possible" if distortion_ratio > 0.2 else "✗ unlikely"))
    else:
        print("\n  (a) Field distortion  — insufficient data")

    if prox_r is not None:
        abs_r = abs(prox_r)
        scores["proximity"] = abs_r
        print(f"  (b) Proximity effect  — |Pearson r|: {abs_r:.2f}  "
              + ("★ likely" if abs_r > 0.5 else
                 "◑ possible" if abs_r > 0.25 else "✗ unlikely"))
    else:
        print("  (b) Proximity effect  — insufficient data")

    if still_std is not None:
        ratio_still = still_std / overall_std if overall_std > 1e-9 else 1.0
        scores["random_noise"] = 1.0 - ratio_still
        print(f"  (c) Motion/position   — still-frame ratio: {ratio_still:.2f}  "
              + ("★ variation is position-driven" if ratio_still < 0.3 else
                 "◑ partial" if ratio_still < 0.7 else "✗ still present when still"))
    else:
        print("  (c) Motion/position   — insufficient data")

    if scores:
        best = max(scores, key=scores.get)
        labels = {"field_distortion": "FIELD DISTORTION (EM spatial non-uniformity)",
                  "proximity":        "PROXIMITY EFFECT (interference when near manikin)",
                  "random_noise":     "MOTION/POSITION ARTEFACT (not random noise)"}
        print(f"\n  Most likely cause: {labels.get(best, best)}")
    _sep("═")


if __name__ == "__main__":
    main()
