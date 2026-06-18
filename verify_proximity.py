#!/usr/bin/env python3
"""
verify_proximity.py — stress-test the S14↔S15 distance-error ↔ manikin-proximity finding.

Four tests:
  1. PARTIAL CORRELATION  — r(dist_error, manikin_prox | blade_XYZ)
     Survives → proximity drives error (EM interference).
     Vanishes → spatial location drives error (field distortion).
  2. REVERSE CHECK        — same r for hand sensors (S1-S5); if hands correlate
                            as strongly as manikin → any nearby metal causes it.
  3. DIRECTION CHECK      — is the error systematically shorter (sensors pulled
                            together) or random sign?
  4. WORST FRAMES         — 10 frames with largest |measured − TRUE_LENGTH|,
                            full XYZ for both sensors.

Verdict: proximity (interference) | spatial region (field distortion) | confounded

Usage:
  python verify_proximity.py "OMSNI 16 MT.txt"
  python verify_proximity.py "OMSNI 16 MT.txt" --true-length 9.65
"""
from __future__ import annotations
import argparse, sys, math
import numpy as np
import pandas as pd

# ── Constants ─────────────────────────────────────────────────────────────────
TRUE_LENGTH  = 9.65      # cm — on-table measured S14↔S15 true distance
SID1, SID2   = 14, 15
MANIKIN_SIDS = [9, 10, 11]
HAND_SIDS    = [1, 2, 3, 4, 5]
N_WORST      = 10
CM_PER_IN    = 2.54

COLUMNS = ["SEU","Sns","FrameNum","BB","X","Y","Z","Az","El","Ro"]
NUMERIC  = ["X","Y","Z","Az","El","Ro"]


# ══════════════════════════════════════════════════════════════════════════════
#  Math
# ══════════════════════════════════════════════════════════════════════════════

def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ma, mb = a.mean(), b.mean()
    num = ((a - ma) * (b - mb)).sum()
    den = math.sqrt(((a - ma)**2).sum() * ((b - mb)**2).sum())
    return float(num / den) if den > 1e-12 else float("nan")

def _ols_residuals(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """OLS residuals of y ~ [1, X]."""
    A = np.column_stack([np.ones(len(y)), X])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return y - A @ coef

def _r_squared(y: np.ndarray, X: np.ndarray) -> float:
    """R² of OLS y ~ X (no intercept needed; _ols_residuals adds one)."""
    res = _ols_residuals(y, X)
    ss_tot = float(((y - y.mean())**2).sum())
    ss_res = float((res**2).sum())
    return 1. - ss_res / ss_tot if ss_tot > 1e-12 else 0.

def _partial_r(y: np.ndarray, x: np.ndarray,
               controls: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Partial Pearson r(y, x | controls).

    Method: regress both y and x on controls (OLS), then correlate residuals.
    This removes the linear effect of blade XYZ from both variables.
    controls: (N, k) array — here blade mid_X, mid_Y, mid_Z.
    """
    ry = _ols_residuals(y, controls)
    rx = _ols_residuals(x, controls)
    return _pearson(ry, rx), ry, rx


# ══════════════════════════════════════════════════════════════════════════════
#  MT loader
# ══════════════════════════════════════════════════════════════════════════════

def load_mt(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", skiprows=1, names=COLUMNS,
                     header=None, engine="python")
    df["Sns"]      = df["Sns"].astype(int)
    df["FrameNum"] = df["FrameNum"].astype(int)
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["X","Y","Z"]).reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════════
#  Frame-indexed helpers
# ══════════════════════════════════════════════════════════════════════════════

def _xyz_by_frame(df: pd.DataFrame, sid: int) -> pd.DataFrame:
    return df[df["Sns"] == sid].set_index("FrameNum")[["X","Y","Z"]].astype(float)

def _centroid_by_frame(df: pd.DataFrame, sids: list[int]) -> pd.DataFrame:
    """Per-frame XYZ centroid; only frames where ALL sids are present."""
    tracks = [_xyz_by_frame(df, s) for s in sids]
    common = tracks[0].index
    for t in tracks[1:]:
        common = common.intersection(t.index)
    common = sorted(common)
    rows = []
    for fn in common:
        cx = float(np.mean([t.loc[fn,"X"] for t in tracks]))
        cy = float(np.mean([t.loc[fn,"Y"] for t in tracks]))
        cz = float(np.mean([t.loc[fn,"Z"] for t in tracks]))
        rows.append((fn, cx, cy, cz))
    return pd.DataFrame(rows, columns=["FrameNum","X","Y","Z"]).set_index("FrameNum")

def _dist3(a: tuple, b: tuple) -> float:
    return math.sqrt(sum((u - v)**2 for u, v in zip(a, b)))


# ══════════════════════════════════════════════════════════════════════════════
#  Build per-frame blade + proximity table
# ══════════════════════════════════════════════════════════════════════════════

def build_blade_table(df: pd.DataFrame, true_length: float) -> pd.DataFrame:
    s1 = _xyz_by_frame(df, SID1)
    s2 = _xyz_by_frame(df, SID2)
    common = sorted(s1.index.intersection(s2.index))
    rows = []
    for fn in common:
        x1,y1,z1 = s1.loc[fn,"X"], s1.loc[fn,"Y"], s1.loc[fn,"Z"]
        x2,y2,z2 = s2.loc[fn,"X"], s2.loc[fn,"Y"], s2.loc[fn,"Z"]
        d = _dist3((x1,y1,z1), (x2,y2,z2))
        rows.append(dict(
            frame    = fn,
            dist     = d,
            d_err    = abs(d - true_length),
            d_signed = d - true_length,
            mid_x    = (x1 + x2) / 2,
            mid_y    = (y1 + y2) / 2,
            mid_z    = (z1 + z2) / 2,
            s14_x=x1, s14_y=y1, s14_z=z1,
            s15_x=x2, s15_y=y2, s15_z=z2,
        ))
    return pd.DataFrame(rows).set_index("frame")


def add_prox_col(blade: pd.DataFrame, ref_df: pd.DataFrame,
                 col: str) -> pd.DataFrame:
    blade = blade.copy()
    blade[col] = np.nan
    for fn in blade.index.intersection(ref_df.index):
        blade.loc[fn, col] = _dist3(
            (blade.loc[fn,"mid_x"], blade.loc[fn,"mid_y"], blade.loc[fn,"mid_z"]),
            (float(ref_df.loc[fn,"X"]), float(ref_df.loc[fn,"Y"]), float(ref_df.loc[fn,"Z"])))
    return blade


# ══════════════════════════════════════════════════════════════════════════════
#  Formatting
# ══════════════════════════════════════════════════════════════════════════════

W = 76

def sep(c="═"): print(c * W)

def _sids(lst: list[int]) -> str:
    return ", ".join(f"S{s}" for s in lst)


# ══════════════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("mt_file", nargs="?", default="OMSNI 16 MT.txt")
    ap.add_argument("--true-length", type=float, default=TRUE_LENGTH, metavar="CM",
                    help=f"On-table true S{SID1}↔S{SID2} distance in cm (default {TRUE_LENGTH})")
    args = ap.parse_args()
    tl = args.true_length

    print(f"\n── Loading {args.mt_file} ──────────────────────────────────────────────────")
    try:
        df = load_mt(args.mt_file)
    except FileNotFoundError:
        print(f"  [!] File not found: {args.mt_file}"); sys.exit(1)

    present = sorted(df["Sns"].unique())
    print(f"  {len(df)} rows  |  sensors: {present}")

    manikin_present = [s for s in MANIKIN_SIDS if s in present]
    hand_present    = [s for s in HAND_SIDS    if s in present]

    # ── Build blade table ─────────────────────────────────────────────────────
    blade = build_blade_table(df, tl)
    if len(blade) == 0:
        print(f"  [!] No frames where both S{SID1} and S{SID2} are present."); sys.exit(1)

    # ── Add proximity columns ─────────────────────────────────────────────────
    if manikin_present:
        man_centroid = _centroid_by_frame(df, manikin_present)
        blade = add_prox_col(blade, man_centroid, "prox_manikin")
    else:
        blade["prox_manikin"] = np.nan

    if hand_present:
        hand_centroid = _centroid_by_frame(df, hand_present)
        blade = add_prox_col(blade, hand_centroid, "prox_hand")
        for s in hand_present:
            h_df = _xyz_by_frame(df, s)
            blade = add_prox_col(blade, h_df, f"prox_S{s}")
    else:
        blade["prox_hand"] = np.nan

    # ════════════════════════════════════════════════════════════════════════
    #  (0) SANITY CHECK
    # ════════════════════════════════════════════════════════════════════════
    print()
    sep()
    print(f"  SANITY CHECK — distance error = |measured − {tl:.2f} cm|")
    sep("-")
    d  = blade["dist"].values
    de = blade["d_err"].values
    ds = blade["d_signed"].values

    print(f"  TRUE_LENGTH          : {tl:.4f} cm")
    print(f"  N frames (both S{SID1}+S{SID2}): {len(blade)}")
    print(f"  Measured dist        : min={d.min():.4f}  max={d.max():.4f}  "
          f"mean={d.mean():.4f}  std={d.std():.4f} cm")
    print(f"  |d − {tl}|           : min={de.min():.4f}  max={de.max():.4f}  "
          f"mean={de.mean():.4f}  std={de.std():.4f} cm")
    print()
    print(f"  {N_WORST} frames with LARGEST |d − {tl}| cm:")
    worst = blade.nlargest(N_WORST, "d_err")
    hdr = (f"  {'Frame':>8}  {'Dist cm':>8}  {'|Err| cm':>9}  {'SignErr':>8}  "
           f"{'S14_X':>8} {'S14_Y':>8} {'S14_Z':>8}  "
           f"{'S15_X':>8} {'S15_Y':>8} {'S15_Z':>8}")
    print(hdr)
    print("  " + "─" * (len(hdr) - 2))
    for fn, row in worst.iterrows():
        print(f"  {int(fn):>8}  {row['dist']:>8.4f}  {row['d_err']:>9.4f}  "
              f"{row['d_signed']:>+8.4f}  "
              f"{row['s14_x']:>8.4f} {row['s14_y']:>8.4f} {row['s14_z']:>8.4f}  "
              f"{row['s15_x']:>8.4f} {row['s15_y']:>8.4f} {row['s15_z']:>8.4f}")

    # ════════════════════════════════════════════════════════════════════════
    #  (1) PARTIAL CORRELATION
    # ════════════════════════════════════════════════════════════════════════
    print()
    sep()
    print("  (1) PARTIAL CORRELATION  —  r(dist_error, manikin_prox | blade_XYZ)")
    print("      Method: OLS-residualize both variables on blade mid_X/Y/Z, then r.")
    sep("-")

    raw_r = part_r = r2_prox = None  # initialize for verdict

    sub_m = blade.dropna(subset=["d_err","prox_manikin"])
    if len(sub_m) < 20:
        print(f"  [!] Only {len(sub_m)} frames with manikin data — skipping.")
    else:
        y_m    = sub_m["d_err"].values
        x_m    = sub_m["prox_manikin"].values
        ctrl_m = sub_m[["mid_x","mid_y","mid_z"]].values

        raw_r  = _pearson(y_m, x_m)
        r2_prox = _r_squared(x_m, ctrl_m)
        part_r, ry_m, rx_m = _partial_r(y_m, x_m, ctrl_m)

        print(f"  N frames used (manikin centroid={_sids(manikin_present)}): {len(sub_m)}")
        print()
        print(f"  Raw   Pearson r(dist_error, manikin_prox)           = {raw_r:+.4f}")
        print(f"  Partial r     (controlling for blade mid_X/Y/Z)     = {part_r:+.4f}")
        print()
        print(f"  R²(manikin_prox ~ blade_XYZ) = {r2_prox:.4f}")
        print()

        if r2_prox > 0.95:
            print(f"  *** COLLINEARITY WARNING ***")
            print(f"      Manikin proximity is {r2_prox*100:.1f}% explained by blade position alone.")
            print(f"      The manikin is effectively stationary: 'near manikin' = 'at that")
            print(f"      location in space'. The partial r has near-zero residual variance")
            print(f"      to work with and is unreliable — see verdict.")
        elif r2_prox > 0.80:
            print(f"  Note: {r2_prox*100:.1f}% of proximity variation explained by blade XYZ.")
            print(f"        Moderate collinearity — interpret partial r with caution.")
            remaining_var_pct = (1 - r2_prox) * 100
            print(f"        Only {remaining_var_pct:.1f}% residual variance in proximity to work with.")
        else:
            remaining_var_pct = (1 - r2_prox) * 100
            print(f"  {remaining_var_pct:.1f}% of proximity variation is independent of blade XYZ.")
            print(f"  Partial r is well-identified from meaningful residual variance.")

        drop_abs = abs(raw_r) - abs(part_r)
        drop_pct = drop_abs / abs(raw_r) * 100 if abs(raw_r) > 1e-6 else 0.
        print()
        print(f"  |r| drop: {abs(raw_r):.4f} → {abs(part_r):.4f}  "
              f"({drop_pct:.1f}% reduction after controlling for spatial position)")

        if r2_prox <= 0.95:
            if abs(part_r) < 0.20:
                print(f"\n  → Partial r near zero. Correlation is EXPLAINED by spatial position.")
                print(f"    Once you know where the blade is, manikin proximity adds nothing.")
                print(f"    Consistent with FIELD DISTORTION at that location, not interference.")
            elif abs(part_r) > 0.50:
                print(f"\n  → Partial r remains strong. Proximity has an effect BEYOND blade position.")
                print(f"    Consistent with PROXIMITY-DRIVEN EM interference.")
            else:
                print(f"\n  → Partial r is moderate — mixed or collinearity-limited signal.")

    # ════════════════════════════════════════════════════════════════════════
    #  (2) REVERSE CHECK
    # ════════════════════════════════════════════════════════════════════════
    print()
    sep()
    print("  (2) REVERSE CHECK — r(dist_error, proximity) for all sensor clusters")
    sep("-")

    r_man_v  = float("nan")
    r_hand_v = float("nan")

    print(f"  {'Cluster':<26}  {'Sensors':<20}  {'N':>6}  {'Pearson r':>10}")
    print("  " + "─" * 68)

    sub_m2 = blade.dropna(subset=["d_err","prox_manikin"])
    if len(sub_m2) >= 10:
        r_man_v = _pearson(sub_m2["d_err"].values, sub_m2["prox_manikin"].values)
        print(f"  {'manikin centroid':<26}  {_sids(manikin_present):<20}  "
              f"{len(sub_m2):>6}  {r_man_v:>+10.4f}")

    sub_h = blade.dropna(subset=["d_err","prox_hand"])
    if len(sub_h) >= 10:
        r_hand_v = _pearson(sub_h["d_err"].values, sub_h["prox_hand"].values)
        print(f"  {'hand centroid':<26}  {_sids(hand_present):<20}  "
              f"{len(sub_h):>6}  {r_hand_v:>+10.4f}")

    for s in hand_present:
        col = f"prox_S{s}"
        sub_s = blade.dropna(subset=["d_err", col])
        if len(sub_s) >= 10:
            r_s = _pearson(sub_s["d_err"].values, sub_s[col].values)
            print(f"  {f'S{s} individual':<26}  {f'S{s}':<20}  "
                  f"{len(sub_s):>6}  {r_s:>+10.4f}")

    print()
    if not math.isnan(r_man_v) and not math.isnan(r_hand_v):
        if abs(r_hand_v) > 0.50 and abs(r_man_v) > 0.50:
            print(f"  → Both manikin ({r_man_v:+.3f}) and hands ({r_hand_v:+.3f}) correlate strongly.")
            print(f"    The pattern is not manikin-specific — consistent with EM interference")
            print(f"    from ANY nearby metal/sensor mass, OR from being in a certain region.")
        elif abs(r_man_v) > 0.50 and abs(r_hand_v) < 0.30:
            print(f"  → Only manikin correlates ({r_man_v:+.3f}); hands are weak ({r_hand_v:+.3f}).")
            print(f"    This is manikin-specific — proximity to THIS object OR its fixed location.")
        elif abs(r_man_v) < 0.30 and abs(r_hand_v) < 0.30:
            print(f"  → Neither cluster correlates strongly. Proximity is not a clean predictor.")
        else:
            print(f"  → Mixed pattern: manikin r={r_man_v:+.3f}, hand r={r_hand_v:+.3f}.")
    elif math.isnan(r_hand_v):
        print(f"  → No hand sensor data available for comparison.")

    # ════════════════════════════════════════════════════════════════════════
    #  (3) DIRECTION CHECK
    # ════════════════════════════════════════════════════════════════════════
    print()
    sep()
    print("  (3) DIRECTION CHECK — systematic shorter/longer or random?")
    print(f"      signed_error = measured − {tl:.2f} cm  (neg = shorter, pos = longer)")
    sep("-")

    n_neg = int((ds < 0).sum())
    n_pos = int((ds > 0).sum())
    print(f"  N = {len(ds)}  |  mean signed error = {ds.mean():+.4f} cm  (std {ds.std():.4f})")
    print(f"  Shorter (d < {tl}): {n_neg} frames ({100*n_neg/len(ds):.1f}%)")
    print(f"  Longer  (d > {tl}): {n_pos} frames ({100*n_pos/len(ds):.1f}%)")
    print()

    # Overall bias test: is mean signed error significantly different from zero?
    # Simple: |mean| / (std / sqrt(N)) — z-score (large-sample approximation)
    n_ds = len(ds)
    z_bias = abs(ds.mean()) / (ds.std() / math.sqrt(n_ds)) if ds.std() > 0 else 0.
    print(f"  Bias z-score: {z_bias:.2f}  "
          f"({'significant (z>3)' if z_bias > 3 else 'not significant (z<3)'})")

    # Quartile breakdown by manikin proximity
    sub_dir = blade.dropna(subset=["d_signed","prox_manikin"]).copy()
    if len(sub_dir) >= 40:
        sub_dir["q"] = pd.qcut(sub_dir["prox_manikin"], 4,
                               labels=["Q4 nearest","Q3","Q2","Q1 farthest"])
        print()
        print(f"  Quartile breakdown by manikin proximity (N={len(sub_dir)}):")
        print(f"  {'Quartile':<16}  {'N':>5}  {'Prox mean cm':>13}  "
              f"{'Mean signed err':>16}  {'%shorter':>9}  {'%longer':>8}")
        print("  " + "─" * 74)
        q_means = {}
        for q_lbl in ["Q1 farthest","Q2","Q3","Q4 nearest"]:
            gr = sub_dir[sub_dir["q"] == q_lbl]
            mp = gr["prox_manikin"].mean()
            me = gr["d_signed"].mean()
            ps = 100 * (gr["d_signed"] < 0).mean()
            pl = 100 * (gr["d_signed"] > 0).mean()
            q_means[q_lbl] = me
            print(f"  {q_lbl:<16}  {len(gr):>5}  {mp:>13.2f}  "
                  f"{me:>+16.4f}  {ps:>8.1f}%  {pl:>7.1f}%")
        print()
        delta = q_means.get("Q4 nearest", 0.) - q_means.get("Q1 farthest", 0.)
        print(f"  Nearest vs farthest mean signed error: {delta:+.4f} cm")
        if delta < -0.05:
            print(f"  → Nearer to manikin → MORE NEGATIVE error (sensors pulled together).")
            print(f"    Consistent with EM attraction / field compression near the manikin.")
        elif delta > 0.05:
            print(f"  → Nearer to manikin → MORE POSITIVE error (sensors pushed apart).")
        else:
            print(f"  → No monotonic direction shift with proximity.")
    else:
        print(f"  (Too few frames with manikin data for quartile split: {len(sub_dir)})")
        sub_dir2 = blade.dropna(subset=["d_signed","prox_manikin"])
        if len(sub_dir2) >= 10:
            med = sub_dir2["prox_manikin"].median()
            near = sub_dir2[sub_dir2["prox_manikin"] <  med]["d_signed"]
            far  = sub_dir2[sub_dir2["prox_manikin"] >= med]["d_signed"]
            print(f"  Near (prox < {med:.1f} cm): mean={near.mean():+.4f} cm  N={len(near)}")
            print(f"  Far  (prox ≥ {med:.1f} cm): mean={far.mean():+.4f} cm  N={len(far)}")

    # ════════════════════════════════════════════════════════════════════════
    #  VERDICT
    # ════════════════════════════════════════════════════════════════════════
    print()
    sep()
    print("  VERDICT")
    sep("-")

    findings = []

    # Evidence from partial correlation
    if raw_r is not None and part_r is not None and r2_prox is not None:
        findings.append(f"  Raw r = {raw_r:+.4f}   Partial r (|XYZ) = {part_r:+.4f}"
                        f"   R²(prox~XYZ) = {r2_prox:.3f}")
        print(findings[-1])
        print()

        if r2_prox > 0.95:
            print("  CONFOUNDED — cannot separate proximity from spatial location.")
            print("  The manikin is nearly stationary: 'being near the manikin' and")
            print("  'being at that region of space' are the same thing in these data.")
            print("  Additional experiments needed: move manikin between recording runs.")
        elif abs(part_r) < 0.20 and abs(raw_r) > 0.40:
            print("  SPATIAL REGION (field distortion) is the most likely driver.")
            print("  The raw correlation is real, but it is fully explained by where")
            print("  the blade IS in space — not by how far it is from the manikin body.")
            print("  The manikin just happens to sit in the high-distortion zone.")
        elif abs(part_r) > 0.50:
            print("  PROXIMITY (EM interference) is the most likely driver.")
            print("  The correlation survives controlling for blade spatial position,")
            print("  meaning it is not just 'being in that region' — the manikin's")
            print("  presence at a varying distance has an independent effect.")
        else:
            print("  UNCLEAR — partial r is moderate. Either mixed causality or the")
            print("  partial r estimate is noisy due to residual collinearity.")
    else:
        print("  Insufficient data to compute partial correlation.")
        print()

    # Evidence from reverse check
    if not math.isnan(r_man_v) and not math.isnan(r_hand_v):
        print()
        print(f"  Manikin r = {r_man_v:+.3f}   Hand r = {r_hand_v:+.3f}")
        if abs(r_hand_v) > 0.50:
            print("  Both object types correlate → not manikin-specific; could be any")
            print("  nearby metal OR both groups occupy the same spatial region.")
        elif abs(r_hand_v) < 0.20 and abs(r_man_v) > 0.50:
            print("  Manikin-specific: either manikin EM interference OR its fixed location.")

    # Evidence from direction
    print()
    if z_bias > 3:
        direction = "shorter" if ds.mean() < 0 else "longer"
        print(f"  Systematic bias: sensors consistently measure {direction} than truth")
        print(f"  (mean = {ds.mean():+.4f} cm, z={z_bias:.1f}).")
        if ds.mean() < 0:
            print("  EM field compression / pulling-together is a plausible mechanism.")
    else:
        print(f"  No significant overall bias (mean={ds.mean():+.4f} cm, z={z_bias:.1f}).")
        print("  Errors are roughly symmetric around the true length.")

    print()
    sep()


if __name__ == "__main__":
    main()
