#!/usr/bin/env python3
"""
blade_orientation_analysis.py

Tests whether S14↔S15 distance error correlates with blade ORIENTATION
vs blade POSITION. Four analyses:

  1. Simple Pearson r: error vs X/Y/Z midpoint and vs Az/El/Ro
  2. Partial correlations: error~orientation | position, and vice versa
  3. Pure-reorientation windows: position held constant, orientation varying —
     correlate error with angles to isolate blade self-distortion
  4. Verdict

Angle wrapping: numpy.unwrap on time series + sin/cos components. Both are
reported; disagreement flags a wrapping artefact.

Usage:
  python blade_orientation_analysis.py
  python blade_orientation_analysis.py "OMSNI 16 MT.txt" --true-cm 9.652
  python blade_orientation_analysis.py --sid1 14 --sid2 15 \\
      --pos-win 240 --pos-thr 0.5 --ori-thr 5.0
"""
import argparse, math, sys
import numpy as np
import pandas as pd

DEFAULT_MT = "OMSNI 16 MT.txt"
TRUE_CM    = 9.652   # S14↔S15 true distance in cm  (3.8 in × 2.54)
SID1, SID2 = 14, 15
COLS = ["SEU","Sns","FrameNum","BB","X","Y","Z","Az","El","Ro"]
NUM  = ["X","Y","Z","Az","El","Ro"]


# ── I/O ───────────────────────────────────────────────────────────────────────

def _load(path):
    df = pd.read_csv(path, sep=r"\s+", skiprows=1, names=COLS,
                     header=None, engine="python")
    df["Sns"]      = df["Sns"].astype(int)
    df["FrameNum"] = df["FrameNum"].astype(int)
    for c in NUM:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["X","Y","Z"]).reset_index(drop=True)


# ── Statistics ────────────────────────────────────────────────────────────────

def _r(a, b):
    if np.std(a) < 1e-10 or np.std(b) < 1e-10:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _partial_r(y, x, controls):
    """Partial r of y~x controlling for controls (list of 1-D arrays)."""
    C = np.column_stack([np.ones(len(y))] + list(controls))
    def resid(v):
        beta, *_ = np.linalg.lstsq(C, v, rcond=None)
        return v - C @ beta
    return _r(resid(y), resid(x))


def _angle_trio(arr_deg):
    """(unwrapped_deg, sin, cos) for an angle array in degrees."""
    rad = np.deg2rad(arr_deg)
    return np.rad2deg(np.unwrap(rad)), np.sin(rad), np.cos(rad)


def _star(r):
    a = abs(r) if not math.isnan(r) else 0
    if a > 0.7: return "★★★ strong"
    if a > 0.4: return "★★  moderate"
    if a > 0.2: return "★   weak"
    return "    negligible"


def _row(name, r, width=20):
    tag = "nan" if math.isnan(r) else f"{r:>+.4f}"
    print(f"  {name:<{width}} r = {tag}   {_star(r)}")


# ══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawTextHelpFormatter,
                                 description=__doc__)
    ap.add_argument("mt_file",  nargs="?", default=DEFAULT_MT)
    ap.add_argument("--true-cm", type=float, default=TRUE_CM,
                    help=f"True S{{sid1}}↔S{{sid2}} distance in cm (default {TRUE_CM})")
    ap.add_argument("--sid1",   type=int, default=SID1)
    ap.add_argument("--sid2",   type=int, default=SID2)
    ap.add_argument("--pos-win", type=int,   default=240,
                    help="Window size for pure-reorientation detection (MT frames, default 240)")
    ap.add_argument("--pos-thr", type=float, default=0.5,
                    help="Max position std (cm) to qualify as stationary (default 0.5)")
    ap.add_argument("--ori-thr", type=float, default=5.0,
                    help="Min orientation std (deg) to qualify as rotating (default 5.0)")
    args = ap.parse_args()

    # ── Load ─────────────────────────────────────────────────────────────────
    print(f"\nLoading {args.mt_file} …")
    try:
        df = _load(args.mt_file)
    except FileNotFoundError:
        sys.exit(f"  [!] File not found: {args.mt_file}")

    s1 = df[df.Sns == args.sid1].set_index("FrameNum")[["X","Y","Z","Az","El","Ro"]]
    s2 = df[df.Sns == args.sid2].set_index("FrameNum")[["X","Y","Z"]]
    common = sorted(s1.index.intersection(s2.index))
    if len(common) < 50:
        sys.exit(f"  [!] Only {len(common)} common frames — aborting.")
    print(f"  {len(common)} common frames  (S{args.sid1} ∩ S{args.sid2})")

    # ── Build per-frame arrays ────────────────────────────────────────────────
    rows = []
    for fn in common:
        x1,y1,z1 = float(s1.loc[fn,"X"]), float(s1.loc[fn,"Y"]), float(s1.loc[fn,"Z"])
        x2,y2,z2 = float(s2.loc[fn,"X"]), float(s2.loc[fn,"Y"]), float(s2.loc[fn,"Z"])
        dist = math.sqrt((x1-x2)**2 + (y1-y2)**2 + (z1-z2)**2)
        rows.append((fn,
                     dist - args.true_cm,       # error (cm)
                     (x1+x2)/2, (y1+y2)/2, (z1+z2)/2,   # midpoint
                     float(s1.loc[fn,"Az"]),
                     float(s1.loc[fn,"El"]),
                     float(s1.loc[fn,"Ro"])))

    dat = np.array(rows)
    fn_arr = dat[:,0].astype(int)
    err    = dat[:,1]
    mx, my, mz     = dat[:,2], dat[:,3], dat[:,4]
    az_raw, el_raw, ro_raw = dat[:,5], dat[:,6], dat[:,7]

    az_unw, az_sin, az_cos = _angle_trio(az_raw)
    el_unw, el_sin, el_cos = _angle_trio(el_raw)
    ro_unw, ro_sin, ro_cos = _angle_trio(ro_raw)

    print(f"  Error  mean={err.mean():+.4f} cm  std={err.std():.4f} cm  "
          f"range=[{err.min():.4f}, {err.max():.4f}] cm")
    print(f"  True   = {args.true_cm} cm  "
          f"(angles from S{args.sid1}; S{args.sid2} is tip)")

    # ══════════════════════════════════════════════════════════════════════════
    print("\n" + "═"*64)
    print("  1. SIMPLE PEARSON r   (error vs each predictor)")
    print("═"*64)

    print("  — Position (blade midpoint) —")
    for name, arr in [("X_mid", mx), ("Y_mid", my), ("Z_mid", mz)]:
        _row(f"{name} (cm)", _r(err, arr))

    print("  — Orientation, unwrapped (np.unwrap on time series) —")
    for name, arr in [("Az_unwrap (°)", az_unw),
                      ("El_unwrap (°)", el_unw),
                      ("Ro_unwrap (°)", ro_unw)]:
        _row(name, _r(err, arr))

    print("  — Orientation, sin/cos (wrapping-safe) —")
    for name, arr in [("sin(Az)", az_sin), ("cos(Az)", az_cos),
                      ("sin(El)", el_sin), ("cos(El)", el_cos),
                      ("sin(Ro)", ro_sin), ("cos(Ro)", ro_cos)]:
        _row(name, _r(err, arr))

    # Warn if unwrap and sin/cos strongly disagree for any angle
    for ang, unw, sc1, sc2, label in [
            (az_raw, az_unw, az_sin, az_cos, "Az"),
            (el_raw, el_unw, el_sin, el_cos, "El"),
            (ro_raw, ro_unw, ro_sin, ro_cos, "Ro")]:
        r_unw  = abs(_r(err, unw))
        r_sc   = max(abs(_r(err, sc1)), abs(_r(err, sc2)))
        if abs(r_unw - r_sc) > 0.15:
            print(f"  [!] {label}: unwrap|r|={r_unw:.3f} vs sin/cos|r|={r_sc:.3f} — "
                  f"likely wrapping artefact; trust sin/cos.")

    # ══════════════════════════════════════════════════════════════════════════
    pos_ctrl  = [mx, my, mz]
    ori_ctrl  = [az_sin, az_cos, el_sin, el_cos, ro_sin, ro_cos]

    print("\n" + "═"*64)
    print("  2. PARTIAL CORRELATIONS")
    print("═"*64)

    print("  — Orientation → error,  controlling for XYZ position —")
    for name, arr in [("Az_unwrap (°)", az_unw),
                      ("El_unwrap (°)", el_unw),
                      ("Ro_unwrap (°)", ro_unw)]:
        _row(name, _partial_r(err, arr, pos_ctrl))

    print("  — Position → error,  controlling for orientation (sin/cos) —")
    for name, arr in [("X_mid (cm)", mx), ("Y_mid (cm)", my), ("Z_mid (cm)", mz)]:
        _row(name, _partial_r(err, arr, ori_ctrl))

    # ══════════════════════════════════════════════════════════════════════════
    W = args.pos_win
    N = len(err)
    print("\n" + "═"*64)
    print(f"  3. PURE-REORIENTATION WINDOWS")
    print(f"     win={W} frames ({W/240:.1f}s @ 240Hz)  "
          f"pos_std<{args.pos_thr}cm  ori_std>{args.ori_thr}°")
    print("═"*64)

    qual_e, qual_a, qual_l, qual_r, qual_fns = [], [], [], [], []
    all_pos_stds, all_ori_stds = [], []

    for i in range(0, N - W + 1, max(1, W // 4)):   # 75% overlap for coverage
        sl = slice(i, i + W)
        pos_std = float(np.column_stack([mx[sl], my[sl], mz[sl]]).std(axis=0).max())
        ori_std = float(np.column_stack([az_unw[sl], el_unw[sl], ro_unw[sl]])
                        .std(axis=0).max())
        all_pos_stds.append(pos_std)
        all_ori_stds.append(ori_std)
        if pos_std < args.pos_thr and ori_std > args.ori_thr:
            qual_e.append(err[sl])
            qual_a.append(az_unw[sl])
            qual_l.append(el_unw[sl])
            qual_r.append(ro_unw[sl])
            qual_fns.append((int(fn_arr[i]), int(fn_arr[min(i+W-1,N-1)])))

    print(f"  Observed pos_std: min={min(all_pos_stds):.3f}  "
          f"median={float(np.median(all_pos_stds)):.3f}  "
          f"max={max(all_pos_stds):.3f} cm")
    print(f"  Observed ori_std: min={min(all_ori_stds):.3f}  "
          f"median={float(np.median(all_ori_stds)):.3f}  "
          f"max={max(all_ori_stds):.3f}°")

    if not qual_e:
        print(f"\n  No windows satisfy both thresholds simultaneously.")
        print(f"  → Cannot isolate pure reorientation in this recording.")
        print(f"     Try:  --pos-thr {min(all_pos_stds)*2:.1f}  "
              f"--ori-thr {max(all_ori_stds)*0.5:.1f}")
    else:
        all_e = np.concatenate(qual_e)
        all_a = np.concatenate(qual_a)
        all_l = np.concatenate(qual_l)
        all_r2 = np.concatenate(qual_r)

        unique_wins = len(qual_fns)
        print(f"\n  {unique_wins} qualifying windows  ({len(all_e)} frames total)")
        print(f"  Frame ranges (first 5): {qual_fns[:5]}"
              + ("…" if len(qual_fns) > 5 else ""))
        print(f"  Error in these windows: "
              f"mean={all_e.mean():+.4f}  std={all_e.std():.4f}  "
              f"range=[{all_e.min():.4f}, {all_e.max():.4f}] cm")

        print(f"\n  Correlations inside pure-reorientation windows:")
        for name, arr in [("Az_unwrap (°)", all_a),
                          ("El_unwrap (°)", all_l),
                          ("Ro_unwrap (°)", all_r2)]:
            _row(name, _r(all_e, arr))

        # Check if error range in these windows is meaningful
        if all_e.std() < 0.05:
            print(f"\n  [note] Error std only {all_e.std():.4f} cm in these windows — "
                  f"orientation may not matter much here.")
        else:
            print(f"\n  [note] Error std = {all_e.std():.4f} cm in pure-reorientation "
                  f"windows vs {err.std():.4f} cm overall.")

    # ══════════════════════════════════════════════════════════════════════════
    print("\n" + "═"*64)
    print("  VERDICT")
    print("═"*64)

    # Strongest simple |r| for each group
    pos_rs  = {n: abs(_r(err, a)) for n, a in
               [("X_mid",mx),("Y_mid",my),("Z_mid",mz)]}
    ori_rs  = {n: abs(_r(err, a)) for n, a in
               [("Az_unw",az_unw),("El_unw",el_unw),("Ro_unw",ro_unw),
                ("sin(Az)",az_sin),("cos(Az)",az_cos),
                ("sin(El)",el_sin),("cos(El)",el_cos),
                ("sin(Ro)",ro_sin),("cos(Ro)",ro_cos)]}
    # Partial rs
    p_ori = {n: abs(_partial_r(err, a, pos_ctrl)) for n, a in
             [("Az_unw",az_unw),("El_unw",el_unw),("Ro_unw",ro_unw)]}
    p_pos = {n: abs(_partial_r(err, a, ori_ctrl)) for n, a in
             [("X_mid",mx),("Y_mid",my),("Z_mid",mz)]}

    best_pos_name = max(pos_rs, key=pos_rs.get)
    best_ori_name = max(ori_rs, key=ori_rs.get)
    best_pp_name  = max(p_pos,  key=p_pos.get)
    best_po_name  = max(p_ori,  key=p_ori.get)

    print(f"  Best simple   position  predictor: {best_pos_name:12s}  |r|={pos_rs[best_pos_name]:.3f}")
    print(f"  Best simple   orientation pred.:   {best_ori_name:12s}  |r|={ori_rs[best_ori_name]:.3f}")
    print(f"  Best partial  position  (ctrl ori):{best_pp_name:12s}  |r|={p_pos[best_pp_name]:.3f}")
    print(f"  Best partial  orient.   (ctrl pos):{best_po_name:12s}  |r|={p_ori[best_po_name]:.3f}")

    sp = pos_rs[best_pos_name]
    so = ori_rs[best_ori_name]
    pp = p_pos[best_pp_name]
    po = p_ori[best_po_name]

    print()
    if po > 0.4 and po > pp:
        verdict = ("ORIENTATION drives error even after removing position effects. "
                   "Rotating the blade in place changes the measured distance. "
                   "This is consistent with the blade's own metal distorting the "
                   "Polhemus field as its angle relative to the transmitter changes.")
    elif pp > 0.4 and pp > po:
        verdict = ("POSITION drives error even after removing orientation. "
                   "The blade's measured length changes mainly as it moves through "
                   "space — consistent with a spatially-varying background field "
                   "distortion from fixed metallic objects.")
    elif sp > 0.4 or so > 0.4:
        verdict = ("CONFOUNDED. Position and orientation are correlated with each "
                   "other (collinear), so partial correlations are weaker than simple "
                   "ones. Cannot cleanly separate the two effects from this data.")
    else:
        verdict = ("WEAK signal overall (all |r| < 0.4). Distance error may be "
                   "dominated by random sensor noise rather than systematic spatial "
                   "or orientation-dependent distortion.")
    print(f"  → {verdict}")
    print()


if __name__ == "__main__":
    main()
