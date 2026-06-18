#!/usr/bin/env python3
"""
ekf_all_sensors.py — Kalman filter for ALL MT sensors + S14↔S15 distortion comparison.

POSITION (constant-acceleration per axis)
  State : [p, v, a]
  F     : [[1, dt, dt²/2], [0, 1, dt], [0, 0, 1]]
  H     : [1, 0, 0]
  Q     : σ_a² · [[dt⁴/4, dt³/2, dt²/2], [dt³/2, dt², dt], [dt²/2, dt, 1]]
  R     : auto-estimated from low-motion frames (fallback: R_POS_FALLBACK)

ORIENTATION (error-state / multiplicative quaternion KF)
  Convention : Polhemus ZYX intrinsic — R_body = Rz(Az)·Ry(El)·Rx(Ro)
               Quaternion stored as [x, y, z, w].
               Round-trip verified at startup (prints max rotation-matrix error).
  Reference  : q_ref — current best-estimate quaternion
  Error state: x = [δθ(3), ω(3)] — tangent-space error + angular velocity (rad/s)
  Predict    : propagate q_ref by ω·dt; add process noise to P
  Update     : δθ_meas = 2·vec(q_ref⁻¹⊗q_meas); KF update; fold δθ into q_ref; reset δθ=0
  R_ori      : σ_ori² per axis (rad²)

Distortion comparison for S14↔S15 (raw vs filtered, side by side):
  • distance min/max/mean/std in cm and inches
  • between-region std ratio (5 cm bins)
  • proximity Pearson r with manikin centroid (S9/10/11)
  • still-frame distance std

Usage:
  python ekf_all_sensors.py "OMSNI 16 MT.txt"
  python ekf_all_sensors.py "OMSNI 16 MT.txt" --sigma-a 5 --sigma-ori 1.0
  python ekf_all_sensors.py "OMSNI 16 MT.txt" --save-filtered filtered.csv
"""

from __future__ import annotations
import argparse, sys, math, collections
import numpy as np
import pandas as pd

# ── Tuning (all exposed here) ─────────────────────────────────────────────────
MT_HZ           = 240.0
DT              = 1.0 / MT_HZ
SIGMA_A         = 10.0   # position process noise: acceleration std (cm/s²)
SIGMA_ORI_DEG   = 5.0    # orientation process noise: angular velocity std (°/s)
R_ORI_DEG       = 1.0    # orientation measurement std (°)
R_POS_FALLBACK  = 0.04   # position measurement variance (cm²) if auto-estimate fails
STILL_PCT_R     = 0.05   # fraction of lowest-motion frames used to estimate R

# distortion check params (match distortion_check.py)
BIN_CM          = 5.0
MIN_BIN_FRAMES  = 10
STILL_FRACTION  = 0.20
MANIKIN_SIDS    = [9, 10, 11]
SID1, SID2      = 14, 15
CM_PER_IN       = 2.54

COLUMNS = ["SEU","Sns","FrameNum","BB","X","Y","Z","Az","El","Ro"]
NUMERIC = ["X","Y","Z","Az","El","Ro"]


# ══════════════════════════════════════════════════════════════════════════════
#  Quaternion helpers  ([x, y, z, w] throughout)
# ══════════════════════════════════════════════════════════════════════════════

def _qmul(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    px, py, pz, pw = p
    qx, qy, qz, qw = q
    return np.array([
        pw*qx + px*qw + py*qz - pz*qy,
        pw*qy - px*qz + py*qw + pz*qx,
        pw*qz + px*qy - py*qx + pz*qw,
        pw*qw - px*qx - py*qy - pz*qz,
    ])

def _qconj(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]])

def _rv2q(rv: np.ndarray) -> np.ndarray:
    """Rotation vector (rad) → [x,y,z,w] unit quaternion."""
    angle = float(np.linalg.norm(rv))
    if angle < 1e-10:
        return np.array([0., 0., 0., 1.])
    return np.concatenate([np.sin(angle/2) * rv/angle, [np.cos(angle/2)]])

def euler_to_quat(az_deg: float, el_deg: float, ro_deg: float) -> np.ndarray:
    """
    Polhemus ZYX intrinsic Euler → [x,y,z,w] quaternion.
    Rotation applied body-fixed: first Rz(Az), then Ry(El), then Rx(Ro).
    Equivalent extrinsic: first Rx(Ro), then Ry(El), then Rz(Az).
    """
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    ro = math.radians(ro_deg)
    caz, saz = math.cos(az/2), math.sin(az/2)
    cel, sel = math.cos(el/2), math.sin(el/2)
    cro, sro = math.cos(ro/2), math.sin(ro/2)
    return np.array([
        caz*cel*sro - saz*sel*cro,   # x
        caz*sel*cro + saz*cel*sro,   # y
        saz*cel*cro - caz*sel*sro,   # z
        caz*cel*cro + saz*sel*sro,   # w
    ])

def quat_to_euler(q: np.ndarray) -> tuple[float, float, float]:
    """[x,y,z,w] → Polhemus ZYX Euler (Az, El, Ro) in degrees."""
    x, y, z, w = q
    ro = math.degrees(math.atan2(2*(w*x + y*z), 1 - 2*(x*x + y*y)))
    el = math.degrees(math.asin(max(-1., min(1., 2*(w*y - z*x)))))
    az = math.degrees(math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z)))
    return az, el, ro

def verify_euler_roundtrip(n: int = 1000) -> bool:
    """
    Confirm euler_to_quat ↔ quat_to_euler is loss-less by comparing
    rotation matrices (avoids ±180° wrap-around ambiguity in Euler space).
    Skips |El| > 88° to stay clear of gimbal lock.
    """
    rng = np.random.default_rng(42)
    max_err = 0.0
    for _ in range(n):
        az = rng.uniform(-180, 180)
        el = rng.uniform(-88, 88)
        ro = rng.uniform(-180, 180)
        q  = euler_to_quat(az, el, ro)
        q /= np.linalg.norm(q)
        az2, el2, ro2 = quat_to_euler(q)
        q2 = euler_to_quat(az2, el2, ro2)
        q2 /= np.linalg.norm(q2)
        # Compare rotation matrices built from both quaternions
        def _Rmat(qv):
            x,y,z,w = qv
            return np.array([
                [1-2*(y*y+z*z), 2*(x*y-z*w),   2*(x*z+y*w)  ],
                [2*(x*y+z*w),   1-2*(x*x+z*z), 2*(y*z-x*w)  ],
                [2*(x*z-y*w),   2*(y*z+x*w),   1-2*(x*x+y*y)]])
        err = float(np.abs(_Rmat(q) - _Rmat(q2)).max())
        if err > max_err:
            max_err = err
    ok = max_err < 1e-10
    print(f"  Euler↔Quat round-trip ({n} trials, |El|<88°): "
          f"max rotation-matrix error = {max_err:.2e}  {'✓' if ok else '✗ FAIL'}")
    print(f"  Convention: Polhemus ZYX intrinsic — R = Rz(Az)·Ry(El)·Rx(Ro)")
    return ok


# ══════════════════════════════════════════════════════════════════════════════
#  1-D constant-acceleration Kalman filter
# ══════════════════════════════════════════════════════════════════════════════

class AxisKF:
    """State [p, v, a]; observes position only; see docstring for matrix definitions."""
    __slots__ = ("F","H","Q","R","x","P")

    def __init__(self, p0: float, sigma_a: float, r: float) -> None:
        dt = DT
        self.F = np.array([[1, dt, 0.5*dt*dt],
                           [0,  1, dt       ],
                           [0,  0, 1        ]])
        self.H = np.array([[1., 0., 0.]])
        self.Q = sigma_a**2 * np.array([
            [dt**4/4, dt**3/2, dt**2/2],
            [dt**3/2, dt**2,   dt     ],
            [dt**2/2, dt,      1.     ],
        ])
        self.R = np.array([[r]])
        self.x = np.array([p0, 0., 0.])
        # Initial P: tight on position, loose on velocity/accel
        self.P = np.diag([r, (sigma_a * dt * 10)**2, sigma_a**2])

    def predict(self) -> None:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z: float) -> None:
        S  = float(self.H @ self.P @ self.H.T + self.R)
        K  = (self.P @ self.H.T) / S
        self.x = self.x + K.flatten() * (z - float(self.H @ self.x))
        self.P = (np.eye(3) - K @ self.H) @ self.P

    @property
    def position(self) -> float:
        return float(self.x[0])


# ══════════════════════════════════════════════════════════════════════════════
#  Error-state (multiplicative) quaternion Kalman filter
# ══════════════════════════════════════════════════════════════════════════════

class QuatKF:
    """
    State: x = [δθ(3), ω(3)]  —  tangent-space rotation error + angular velocity (rad/s).
    Reference quaternion q_ref holds the current best-estimate orientation.

    Predict
    -------
    1. Propagate q_ref by ω_est · dt.
    2. P += Q  (F = I since δθ was reset after last update).

    Update (when orientation measurement q_meas is available)
    ---------------------------------------------------------
    1. δθ_meas = 2·vec(q_ref⁻¹ ⊗ q_meas)   (small-angle error in tangent space)
    2. Standard KF update on x.
    3. Fold δθ_post back into q_ref;  reset δθ = 0.

    The small-angle approximation is valid at 240 Hz (< 0.5° per frame typical).
    """
    __slots__ = ("q_ref","x","P","R_ori","sigma_omega")

    def __init__(self, q0: np.ndarray, sigma_omega_rad: float,
                 r_ori_rad2: float) -> None:
        self.q_ref       = q0 / np.linalg.norm(q0)
        self.x           = np.zeros(6)
        self.P           = np.diag([1e-6]*3 + [sigma_omega_rad**2]*3)
        self.sigma_omega = sigma_omega_rad
        self.R_ori       = np.eye(3) * r_ori_rad2

    def predict(self) -> None:
        # Propagate reference quaternion by current angular velocity estimate
        rv = self.x[3:6] * DT
        if np.linalg.norm(rv) > 1e-10:
            self.q_ref = _qmul(self.q_ref, _rv2q(rv))
            self.q_ref /= np.linalg.norm(self.q_ref)
        # δθ stays 0 (was reset); ω constant → F = I; add process noise
        s = self.sigma_omega
        self.P += np.diag([(s*DT)**2]*3 + [s**2]*3)

    def update(self, q_meas: np.ndarray) -> None:
        q_meas = q_meas / np.linalg.norm(q_meas)
        # Ensure same hemisphere as q_ref (quaternion double-cover)
        if np.dot(self.q_ref, q_meas) < 0:
            q_meas = -q_meas
        # Error quaternion → tangent-space: δθ ≈ 2·vec(q_err) for small angles
        q_err = _qmul(_qconj(self.q_ref), q_meas)
        if q_err[3] < 0:
            q_err = -q_err
        dtheta_meas = 2.0 * q_err[:3]

        H = np.zeros((3, 6)); H[:, :3] = np.eye(3)
        S = H @ self.P @ H.T + self.R_ori
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x  = self.x + K @ (dtheta_meas - self.x[:3])
        self.P  = (np.eye(6) - K @ H) @ self.P

        # Fold δθ correction into q_ref and reset
        self.q_ref = _qmul(self.q_ref, _rv2q(self.x[:3]))
        self.q_ref /= np.linalg.norm(self.q_ref)
        self.x[:3] = 0.

    def get_euler(self) -> tuple[float, float, float]:
        return quat_to_euler(self.q_ref)


# ══════════════════════════════════════════════════════════════════════════════
#  Combined per-sensor filter
# ══════════════════════════════════════════════════════════════════════════════

class SensorFilter:
    __slots__ = ("kx","ky","kz","kori","last_frame")

    def __init__(self, p0: np.ndarray, q0: np.ndarray,
                 sigma_a: float, sigma_omega_rad: float,
                 r_pos: float, r_ori_rad2: float) -> None:
        self.kx   = AxisKF(p0[0], sigma_a, r_pos)
        self.ky   = AxisKF(p0[1], sigma_a, r_pos)
        self.kz   = AxisKF(p0[2], sigma_a, r_pos)
        self.kori = QuatKF(q0, sigma_omega_rad, r_ori_rad2)
        self.last_frame: int | None = None

    def step(self, fn: int,
             meas_xyz: np.ndarray | None = None,
             meas_q:   np.ndarray | None = None,
             n_steps: int = 1) -> None:
        for _ in range(n_steps):
            self.kx.predict(); self.ky.predict()
            self.kz.predict(); self.kori.predict()
        if meas_xyz is not None:
            self.kx.update(meas_xyz[0])
            self.ky.update(meas_xyz[1])
            self.kz.update(meas_xyz[2])
        if meas_q is not None:
            self.kori.update(meas_q)
        self.last_frame = fn

    def get_state(self) -> tuple:
        az, el, ro = self.kori.get_euler()
        return self.kx.position, self.ky.position, self.kz.position, az, el, ro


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
#  Auto-estimate position measurement variance R
# ══════════════════════════════════════════════════════════════════════════════

def auto_estimate_R(df: pd.DataFrame,
                    ref_sids: tuple = (SID1, SID2)) -> float:
    """
    Estimate position measurement variance from the lowest-motion frames of
    the reference sensors.  Uses the median positional variance across axes
    in the bottom STILL_PCT_R fraction of frame-to-frame movement.
    """
    variances = []
    for sid in ref_sids:
        sub = df[df["Sns"] == sid].sort_values("FrameNum")
        if len(sub) < 20:
            continue
        xyz  = sub[["X","Y","Z"]].values
        disp = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
        thresh = np.percentile(disp, STILL_PCT_R * 100)
        mask = np.concatenate([[False], disp <= thresh])
        still = xyz[mask]
        if len(still) >= 5:
            variances.append(float(np.var(still, axis=0).mean()))
    if variances:
        R = max(float(np.median(variances)), 1e-8)
        print(f"  Auto R_pos = {R:.6f} cm²  (std ≈ {math.sqrt(R):.4f} cm,  "
              f"from bottom {STILL_PCT_R*100:.0f}% frames of S{list(ref_sids)})")
        return R
    print(f"  Auto R estimation failed — using fallback {R_POS_FALLBACK} cm²")
    return R_POS_FALLBACK


# ══════════════════════════════════════════════════════════════════════════════
#  Filter all sensors
# ══════════════════════════════════════════════════════════════════════════════

def filter_all_sensors(df: pd.DataFrame,
                       sigma_a: float,
                       sigma_omega_rad: float,
                       r_pos: float,
                       r_ori_rad2: float) -> pd.DataFrame:
    """
    Run independent per-sensor KF on every sensor present in df.
    Returns DataFrame with filtered X/Y/Z/Az/El/Ro, same FrameNum/Sns index.
    Only rows where the sensor is present in raw data are output.
    """
    present_sids = sorted(df["Sns"].unique())
    all_frames   = sorted(df["FrameNum"].unique())
    n_frames     = len(all_frames)

    # Build per-frame lookup: fn → {sid: (x,y,z,az,el,ro)}
    by_frame: dict[int, dict] = {}
    for fn, grp in df.groupby("FrameNum"):
        by_frame[int(fn)] = {
            int(row["Sns"]): (row["X"], row["Y"], row["Z"],
                               row["Az"], row["El"], row["Ro"])
            for _, row in grp.iterrows()
        }

    filters: dict[int, SensorFilter] = {}
    out_rows: list[tuple] = []

    for i, fn in enumerate(all_frames):
        frame_data = by_frame.get(fn, {})

        for sid in present_sids:
            if sid not in frame_data and sid not in filters:
                continue

            # Initialise on first appearance
            if sid not in filters:
                x, y, z, az, el, ro = frame_data[sid]
                filters[sid] = SensorFilter(
                    p0=np.array([float(x), float(y), float(z)]),
                    q0=euler_to_quat(float(az), float(el), float(ro)),
                    sigma_a=sigma_a,
                    sigma_omega_rad=sigma_omega_rad,
                    r_pos=r_pos,
                    r_ori_rad2=r_ori_rad2,
                )
                filters[sid].last_frame = fn
                out_rows.append((fn, sid, x, y, z, az, el, ro))
                continue

            n_steps = max(1, fn - (filters[sid].last_frame or fn))

            if sid in frame_data:
                x, y, z, az, el, ro = frame_data[sid]
                filters[sid].step(
                    fn,
                    meas_xyz=np.array([float(x), float(y), float(z)]),
                    meas_q=euler_to_quat(float(az), float(el), float(ro)),
                    n_steps=n_steps)
                fx, fy, fz, faz, fel, fro = filters[sid].get_state()
                out_rows.append((fn, sid, fx, fy, fz, faz, fel, fro))
            else:
                filters[sid].step(fn, n_steps=n_steps)

        if (i + 1) % 5000 == 0:
            print(f"  ... {i+1}/{n_frames} frames", end="\r", flush=True)

    print(f"  Filtered {n_frames} frames × {len(present_sids)} sensors.       ")
    return pd.DataFrame(out_rows,
                        columns=["FrameNum","Sns","X","Y","Z","Az","El","Ro"])


# ══════════════════════════════════════════════════════════════════════════════
#  Distortion comparison helpers
# ══════════════════════════════════════════════════════════════════════════════

def _dist3(a, b) -> float:
    return math.sqrt(sum((u-v)**2 for u,v in zip(a,b)))

def _pearson(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    mx, my = x.mean(), y.mean()
    num = ((x-mx)*(y-my)).sum()
    den = math.sqrt(((x-mx)**2).sum() * ((y-my)**2).sum())
    return float(num/den) if den > 1e-12 else 0.

def _extract_blade(df: pd.DataFrame):
    """Return (frames, dist, mid_x, mid_y, mid_z) arrays for S14↔S15."""
    s1 = df[df["Sns"]==SID1].set_index("FrameNum")[["X","Y","Z"]]
    s2 = df[df["Sns"]==SID2].set_index("FrameNum")[["X","Y","Z"]]
    common = sorted(s1.index.intersection(s2.index))
    n = len(common)
    dist  = np.empty(n); mx = np.empty(n); my = np.empty(n); mz = np.empty(n)
    for i, fn in enumerate(common):
        x1,y1,z1 = float(s1.loc[fn,"X"]),float(s1.loc[fn,"Y"]),float(s1.loc[fn,"Z"])
        x2,y2,z2 = float(s2.loc[fn,"X"]),float(s2.loc[fn,"Y"]),float(s2.loc[fn,"Z"])
        dist[i] = _dist3((x1,y1,z1),(x2,y2,z2))
        mx[i]=(x1+x2)/2; my[i]=(y1+y2)/2; mz[i]=(z1+z2)/2
    return np.array(common), dist, mx, my, mz

def _bin_between_std(dist, mid_x, mid_y, mid_z):
    def _b(v): return round(float(v)/BIN_CM)*BIN_CM
    bins = collections.defaultdict(list)
    for i in range(len(dist)):
        bins[(_b(mid_x[i]),_b(mid_y[i]),_b(mid_z[i]))].append(dist[i])
    pop = [np.mean(v) for v in bins.values() if len(v) >= MIN_BIN_FRAMES]
    return (float(np.std(pop)), len(pop)) if len(pop) >= 2 else (None, 0)

def _prox_r(df_all: pd.DataFrame, frames, dist, mx, my, mz):
    """Pearson r(blade↔manikin distance, S14↔S15 distance)."""
    m_tracks = {}
    for ms in MANIKIN_SIDS:
        sub = df_all[df_all["Sns"]==ms].set_index("FrameNum")[["X","Y","Z"]]
        if not sub.empty: m_tracks[ms] = sub
    if not m_tracks: return None
    common_set = set(frames)
    for sub in m_tracks.values(): common_set &= set(sub.index)
    fidx = {fn:i for i,fn in enumerate(frames)}
    prox=[]; bd=[]
    for fn in sorted(common_set):
        cx=np.mean([float(m_tracks[ms].loc[fn,"X"]) for ms in m_tracks])
        cy=np.mean([float(m_tracks[ms].loc[fn,"Y"]) for ms in m_tracks])
        cz=np.mean([float(m_tracks[ms].loc[fn,"Z"]) for ms in m_tracks])
        i=fidx[fn]
        prox.append(_dist3((mx[i],my[i],mz[i]),(cx,cy,cz)))
        bd.append(dist[i])
    return _pearson(prox, bd) if len(prox) >= 10 else None

def _still_std(dist, mx, my, mz):
    n = len(dist)
    disp = np.full(n, np.nan)
    for i in range(1, n):
        disp[i] = _dist3((mx[i],my[i],mz[i]),(mx[i-1],my[i-1],mz[i-1]))
    valid = ~np.isnan(disp)
    if valid.sum() < 10: return None
    thresh = np.nanpercentile(disp, STILL_FRACTION*100)
    mask = valid & (disp <= thresh)
    return float(dist[mask].std())


# ══════════════════════════════════════════════════════════════════════════════
#  Side-by-side distortion report
# ══════════════════════════════════════════════════════════════════════════════

def distortion_compare(raw_df: pd.DataFrame, filt_df: pd.DataFrame) -> None:
    W = 70
    def sep(c="═"): print(c*W)
    def row(label, rv, fv, fmt=".4f"):
        print(f"  {label:<28}  {rv:>10{fmt}}  {rv/CM_PER_IN:>10{fmt}}  "
              f"{fv:>10{fmt}}  {fv/CM_PER_IN:>10{fmt}}")
    def row2(label, rv, fv):
        rv_s = f"{rv:+.4f}" if rv is not None else "  n/a    "
        fv_s = f"{fv:+.4f}" if fv is not None else "  n/a    "
        print(f"  {label:<28}  {rv_s:>10}             {fv_s:>10}")

    rf, rd, rmx, rmy, rmz = _extract_blade(raw_df)
    ff, fd, fmx, fmy, fmz = _extract_blade(filt_df)

    sep()
    print(f"  S{SID1}↔S{SID2} distance  —  raw vs filtered  ({len(rf)} / {len(ff)} frames)")
    sep()

    # ── Distance stats ────────────────────────────────────────────────────────
    print(f"  {'':28}  {'RAW cm':>10}  {'RAW in':>10}  {'FILT cm':>10}  {'FILT in':>10}")
    sep("-")
    for lbl, rv, fv in [("min", rd.min(),fd.min()),("max",rd.max(),fd.max()),
                         ("mean",rd.mean(),fd.mean()),("std",rd.std(),fd.std())]:
        row(lbl, rv, fv)
    rng_r=rd.max()-rd.min(); rng_f=fd.max()-fd.min()
    row("range (max-min)", rng_r, rng_f)
    sep("-")
    rs, fs = rd.std(), fd.std()
    pct = (1 - fs/rs)*100 if rs > 0 else 0.
    print(f"\n  Std: {rs:.4f} → {fs:.4f} cm  "
          f"({'↓' if fs<rs else '↑'} {abs(pct):.1f}%)")

    # ── (a) Region binning ────────────────────────────────────────────────────
    print(); sep()
    print("  (a) FIELD DISTORTION — between-region std of mean distances")
    sep("-")
    r_brsd, r_nbins = _bin_between_std(rd, rmx, rmy, rmz)
    f_brsd, f_nbins = _bin_between_std(fd, fmx, fmy, fmz)
    print(f"  {'':28}  {'RAW':>10}       {'FILTERED':>10}")
    sep("-")
    def _ratio(brsd, overall):
        return brsd/overall if (brsd and overall) else None
    r_rat = _ratio(r_brsd, rs); f_rat = _ratio(f_brsd, fs)
    for lbl, rv, fv in [
        ("Populated bins", r_nbins, f_nbins),
    ]:
        print(f"  {lbl:<28}  {rv:>10}       {fv:>10}")
    for lbl, rv, fv in [
        ("Between-region std (cm)", r_brsd, f_brsd),
        ("Overall std (cm)",        rs,     fs),
        ("Between/overall ratio",   r_rat,  f_rat),
    ]:
        if rv is None and fv is None:
            print(f"  {lbl:<28}  {'n/a':>10}       {'n/a':>10}")
        else:
            rvs = f"{rv:.4f}" if rv is not None else "n/a"
            fvs = f"{fv:.4f}" if fv is not None else "n/a"
            print(f"  {lbl:<28}  {rvs:>10}       {fvs:>10}")

    # ── (b) Proximity correlation ─────────────────────────────────────────────
    print(); sep()
    print("  (b) PROXIMITY — Pearson r (blade-manikin dist  vs  S14↔S15 dist)")
    sep("-")
    r_r = _prox_r(raw_df,  rf, rd, rmx, rmy, rmz)
    f_r = _prox_r(raw_df,  ff, fd, fmx, fmy, fmz)   # manikin ref = raw always
    print(f"  {'':28}  {'RAW':>10}       {'FILTERED':>10}")
    sep("-")
    row2("Pearson r", r_r, f_r)
    if r_r is not None and f_r is not None:
        print(f"\n  |r|: {abs(r_r):.4f} → {abs(f_r):.4f}  "
              f"({'↓ reduced' if abs(f_r) < abs(r_r) else '↑ unchanged/increased'})")

    # ── (c) Still frames ──────────────────────────────────────────────────────
    print(); sep()
    print(f"  (c) STILL FRAMES — dist std on {STILL_FRACTION*100:.0f}% most-still frames")
    sep("-")
    r_ss = _still_std(rd, rmx, rmy, rmz)
    f_ss = _still_std(fd, fmx, fmy, fmz)
    print(f"  {'':28}  {'RAW':>10}       {'FILTERED':>10}")
    sep("-")
    print(f"  {'Still-frame std (cm)':<28}  "
          f"  {r_ss:.4f}       {f_ss:.4f}" if (r_ss and f_ss)
          else "  n/a")
    if r_ss and rs > 0:
        print(f"  Still/all ratio:  raw={r_ss/rs:.3f}  "
              + (f"filt={f_ss/fs:.3f}" if (f_ss and fs > 0) else ""))

    # ── Key question ──────────────────────────────────────────────────────────
    print(); sep()
    print("  KEY QUESTION: did filtering reduce S14↔S15 std AND proximity r?")
    sep("-")
    std_ok = fs < rs
    r_ok   = (r_r is not None and f_r is not None and abs(f_r) < abs(r_r))
    print(f"  Std reduced    : {'YES' if std_ok else 'NO ':3}  "
          f"{rs:.4f} → {fs:.4f} cm  ({abs(pct):.1f}% {'↓' if std_ok else '↑'})")
    r_r_s  = f"{abs(r_r):.4f}" if r_r is not None else "n/a"
    f_r_s  = f"{abs(f_r):.4f}" if f_r is not None else "n/a"
    print(f"  |r| reduced    : {'YES' if r_ok else 'NO ':3}  {r_r_s} → {f_r_s}")
    print()
    if not std_ok and not r_ok:
        print("  → Filtering does NOT reduce the variation.")
        print("    S14↔S15 distance variation is real spatial non-uniformity,")
        print("    not measurement noise — consistent with EM field distortion.")
    elif std_ok and r_ok:
        print("  → Filtering reduces both std and |r|.")
        print("    Some variation was measurement noise, but spatial correlation")
        print("    likely persists — check if remaining |r| is still > 0.5.")
    elif std_ok:
        print("  → Std reduced but |r| unchanged: smoothing compressed noise")
        print("    without changing the spatial pattern.")
    else:
        print("  → Unexpected result — inspect raw vs filtered distance tracks.")
    sep()


# ══════════════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("mt_file", nargs="?", default="OMSNI 16 MT.txt")
    ap.add_argument("--sigma-a",   type=float, default=SIGMA_A,
                    metavar="CM_S2", help=f"Position process noise σ_a (cm/s²) [default {SIGMA_A}]")
    ap.add_argument("--sigma-ori", type=float, default=SIGMA_ORI_DEG,
                    metavar="DEG_S", help=f"Orientation process noise σ_ω (°/s) [default {SIGMA_ORI_DEG}]")
    ap.add_argument("--r-ori",     type=float, default=R_ORI_DEG,
                    metavar="DEG",   help=f"Orientation measurement std (°) [default {R_ORI_DEG}]")
    ap.add_argument("--r-pos",     type=float, default=None,
                    metavar="CM2",
                    help="Override auto-estimated position measurement variance (cm²)")
    ap.add_argument("--save-filtered", default=None, metavar="CSV",
                    help="Save filtered sensor data to this CSV file")
    args = ap.parse_args()

    # ── Verify round-trip ─────────────────────────────────────────────────────
    print("\n── Quaternion verification ──────────────────────────────────────────────")
    verify_euler_roundtrip()

    # ── Load ──────────────────────────────────────────────────────────────────
    print(f"\n── Loading {args.mt_file} ───────────────────────────────────────────────")
    try:
        df = load_mt(args.mt_file)
    except FileNotFoundError:
        print(f"  [!] File not found: {args.mt_file}"); sys.exit(1)
    present = sorted(df["Sns"].unique())
    frames  = sorted(df["FrameNum"].unique())
    print(f"  {len(df)} rows  |  {len(frames)} unique frames  |  "
          f"sensors: {present}")
    print(f"  Frame range: {frames[0]} – {frames[-1]}  "
          f"({(frames[-1]-frames[0])/MT_HZ:.1f} s at {MT_HZ:.0f} Hz)")

    # ── R estimation ──────────────────────────────────────────────────────────
    print("\n── Position noise estimation ────────────────────────────────────────────")
    r_pos = args.r_pos if args.r_pos is not None else auto_estimate_R(df)

    sigma_omega_rad = math.radians(args.sigma_ori)
    r_ori_rad2      = math.radians(args.r_ori) ** 2

    print(f"\n── Filter parameters ────────────────────────────────────────────────────")
    print(f"  σ_a          = {args.sigma_a:.1f} cm/s²")
    print(f"  R_pos        = {r_pos:.6f} cm²  (measurement std {math.sqrt(r_pos):.4f} cm)")
    print(f"  σ_ω          = {args.sigma_ori:.1f} °/s  ({math.degrees(sigma_omega_rad):.1f} °/s)")
    print(f"  R_ori        = {args.r_ori:.2f}°  ({math.sqrt(r_ori_rad2):.4f} rad std)")

    # ── Filter ────────────────────────────────────────────────────────────────
    print(f"\n── Filtering {len(present)} sensors × {len(frames)} frames ──────────────────────────────")
    filt_df = filter_all_sensors(df, args.sigma_a, sigma_omega_rad,
                                 r_pos, r_ori_rad2)

    if args.save_filtered:
        filt_df.to_csv(args.save_filtered, index=False)
        print(f"  Filtered data saved to {args.save_filtered}")

    # ── Check S14/S15 present ─────────────────────────────────────────────────
    for sid in (SID1, SID2):
        if sid not in present:
            print(f"\n  [!] S{sid} not in MT file — cannot run distortion comparison.")
            sys.exit(0)

    # ── Distortion comparison ─────────────────────────────────────────────────
    print(f"\n── Distortion comparison  (S{SID1}↔S{SID2})  raw vs filtered ──────────────")
    distortion_compare(df, filt_df)


if __name__ == "__main__":
    main()
