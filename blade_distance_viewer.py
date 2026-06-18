#!/usr/bin/env python3
"""
blade_distance_viewer.py — interactive S14↔S15 distance viewer synced to video.

Sync once: scrub to a known frame, press S, type the matching MT frame number.
Then navigate the video while the distance curve (raw + Kalman) scrolls in lock-step.
Bad frames (|d − 3.8 in| > 0.5 in) are shaded red on the curve.

Controls:
  A / D          ±1 frame
  [ / ]          ±10 frames
  Trackbar       jump anywhere
  Click on plot  jump to that frame
  Hover video    loupe magnifier (top-right corner)
  Q / Esc        quit

Usage:
  python blade_distance_viewer.py --video clip.mp4 --mt "OMSNI 16 MT.txt"
  python blade_distance_viewer.py --video clip.mp4 --mt "OMSNI 16 MT.txt" \\
      --redo-sync --true-in 3.8 --bad-tol 0.5
"""
from __future__ import annotations

import argparse, json, math, os, sys
import numpy as np
import cv2

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mt_loader import MTData
from video_handler import VideoHandler

# ── Tuning (all exposed as CLI flags too) ────────────────────────────────────
BLADE_SID1  = 14        # blade tip
BLADE_SID2  = 15        # handle tip
TRUE_IN     = 3.8       # on-table true blade length (inches)
BAD_TOL_IN  = 0.5       # |measured − TRUE_IN| threshold for red shading
MT_HZ       = 240.0
DT          = 1.0 / MT_HZ
SIGMA_A     = 0.02      # Kalman position process noise σ_a (cm/s²)  — very low → heavy lag/smoothing
R_POS       = 9.0       # Kalman position measurement variance (cm²)   — std ~3 cm → distrusts measurements
CM_PER_IN   = 2.54

# Display
TARGET_W    = 1400      # panel width in pixels
PLOT_H      = 1400      # plot panel height (4 subplots × ~350 px each)
DPI         = 100
C_LOUPE     = (0, 255, 120)  # loupe border / crosshair colour (matches main_ba3)

SESSION     = "session_bdv.json"


# ══════════════════════════════════════════════════════════════════════════════
#  1-D constant-acceleration Kalman filter (mirrors ekf_all_sensors.AxisKF)
# ══════════════════════════════════════════════════════════════════════════════

class _AxisKF:
    __slots__ = ("F", "H", "Q", "R", "x", "P")

    def __init__(self, p0: float, sigma_a: float, r: float) -> None:
        self.F = np.array([[1, DT, 0.5*DT*DT],
                           [0,  1, DT       ],
                           [0,  0, 1        ]])
        self.H = np.array([[1., 0., 0.]])
        self.Q = sigma_a**2 * np.array([
            [DT**4/4, DT**3/2, DT**2/2],
            [DT**3/2, DT**2,   DT     ],
            [DT**2/2, DT,      1.     ],
        ])
        self.R = np.array([[r]])
        self.x = np.array([p0, 0., 0.])
        self.P = np.diag([r, (sigma_a * DT * 10)**2, sigma_a**2])

    def predict(self) -> None:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z: float) -> None:
        S = float((self.H @ self.P @ self.H.T + self.R)[0, 0])   # extract scalar first
        K = (self.P @ self.H.T) / S
        innov = float((self.H @ self.x)[0])
        self.x = self.x + K.flatten() * (z - innov)
        self.P = (np.eye(3) - K @ self.H) @ self.P

    @property
    def pos(self) -> float:
        return float(self.x[0])


# ══════════════════════════════════════════════════════════════════════════════
#  Session helpers
# ══════════════════════════════════════════════════════════════════════════════

def _load_sess(path: str) -> dict:
    if os.path.exists(path):
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            pass
    return {}

def _save_sess(sess: dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump(sess, f, indent=2)


# ══════════════════════════════════════════════════════════════════════════════
#  Sync math
# ══════════════════════════════════════════════════════════════════════════════

def _mt_frame(vf: int, sync_vf: int, sync_mt: int, fps: float) -> int:
    return round(sync_mt + (vf + 0.5 - sync_vf) * MT_HZ / fps)


# ══════════════════════════════════════════════════════════════════════════════
#  Step 1 — ROI selection
# ══════════════════════════════════════════════════════════════════════════════

def step_roi(vh: VideoHandler, sess: dict, sess_path: str, redo: bool) -> tuple:
    if not redo and "roi" in sess:
        r = sess["roi"]
        print(f"  ROI loaded: x={r[0]} y={r[1]} w={r[2]} h={r[3]}")
        return tuple(r)

    if not redo:
        # No saved ROI and user didn't ask to select — use full frame
        info = vh.info()
        roi = (0, 0, info["width"], info["height"])
        print(f"  ROI: full frame ({info['width']}×{info['height']}) — use --redo-roi to select")
        return roi

    frame0 = vh.get_frame(0)
    if frame0 is None:
        raise RuntimeError("Cannot read first frame.")

    fh0, fw0 = frame0.shape[:2]
    scale = min(1.0, 1400 / fw0)
    dw = int(fw0 * scale); dh = int(fh0 * scale)
    base = cv2.resize(frame0, (dw, dh), interpolation=cv2.INTER_AREA) if scale < 1 \
           else frame0.copy()

    WIN = "Select ROI  [drag  |  SPACE/ENTER=confirm  |  R=reset  |  Q=full frame]"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, dw, dh)

    drag_s = [None]; drag_e = [None]; mxy = [None]

    def on_mouse(ev, x, y, flags, _):
        mxy[0] = (x, y)
        if ev == cv2.EVENT_LBUTTONDOWN:
            drag_s[0] = (x, y); drag_e[0] = (x, y)
        elif ev == cv2.EVENT_MOUSEMOVE and drag_s[0] is not None:
            drag_e[0] = (x, y)
        elif ev == cv2.EVENT_LBUTTONUP and drag_s[0] is not None:
            drag_e[0] = (x, y)

    cv2.setMouseCallback(WIN, on_mouse)
    result = [None]

    while True:
        disp = base.copy()
        if drag_s[0] and drag_e[0]:
            sx, sy = drag_s[0]; ex, ey = drag_e[0]
            x0d, y0d = min(sx, ex), min(sy, ey)
            x1d, y1d = max(sx, ex), max(sy, ey)
            cv2.rectangle(disp, (x0d, y0d), (x1d, y1d), C_LOUPE, 2)
            ww, hh = int((x1d - x0d) / scale), int((y1d - y0d) / scale)
            _put(disp, f"{ww}×{hh} px  SPACE/ENTER to confirm  R=reset",
                 (x0d, max(y0d - 6, 18)), 0.55, C_LOUPE)
        else:
            _put(disp, "Drag to select ROI  |  Q = use full frame",
                 (10, 28), 0.65, (200, 220, 255))
        # Loupe (full-frame, no ROI offset yet)
        if mxy[0]:
            _loupe_hires(disp, frame0, mxy[0][0], mxy[0][1],
                         scale, dw, dh, (0, 0))
        cv2.imshow(WIN, disp)

        key = cv2.waitKey(20) & 0xFF
        if key in (ord(' '), 13):            # SPACE / ENTER — confirm
            if drag_s[0] and drag_e[0]:
                sx, sy = drag_s[0]; ex, ey = drag_e[0]
                if abs(ex - sx) > 10 and abs(ey - sy) > 10:
                    result[0] = (int(min(sx,ex)/scale), int(min(sy,ey)/scale),
                                 int(abs(ex-sx)/scale), int(abs(ey-sy)/scale))
                    break
        elif key in (ord('r'), ord('R')):    # reset
            drag_s[0] = None; drag_e[0] = None
        elif key in (ord('q'), 27):          # full frame
            result[0] = (0, 0, fw0, fh0)
            break

    cv2.destroyWindow(WIN)
    rx, ry, rw, rh = result[0] if result[0] else (0, 0, fw0, fh0)
    roi = (rx, ry, rw, rh)
    sess["roi"] = list(roi)
    _save_sess(sess, sess_path)
    print(f"  ROI saved: x={rx} y={ry} w={rw} h={rh}")
    return roi


# ══════════════════════════════════════════════════════════════════════════════
#  Step 2 — Sync
# ══════════════════════════════════════════════════════════════════════════════

def step_sync(vh: VideoHandler, roi: tuple, sess: dict, sess_path: str,
              redo: bool) -> tuple[int, int]:
    if not redo and "sync_vf" in sess and "sync_mt" in sess:
        vf, mf = sess["sync_vf"], sess["sync_mt"]
        print(f"  Sync loaded: VF {vf} = MT frame {mf}")
        return vf, mf

    WIN   = "SYNC  [A/D=±1  [/]=±10  S or ENTER=mark frame  Q=cancel]"
    rx, ry, rw, rh = roi
    scale  = min(1.0, 1200 / rw)
    dw, dh = int(rw * scale), int(rh * scale)
    n      = vh.frame_count

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, dw, dh + 40)

    cur = [0]; mxy = [None]
    def on_tb(v): cur[0] = v
    cv2.createTrackbar("Frame", WIN, 0, n - 1, on_tb)

    def on_mouse(ev, x, y, flags, _):
        if ev == cv2.EVENT_MOUSEMOVE:
            mxy[0] = (x, y)
    cv2.setMouseCallback(WIN, on_mouse)

    result = [None]
    while True:
        frame = vh.get_frame(cur[0])
        if frame is not None:
            crop = frame[ry:ry+rh, rx:rx+rw]
            disp = cv2.resize(crop, (dw, dh))
            _put(disp, f"VF {cur[0]}  —  press S or ENTER to mark sync point",
                 (10, 28), 0.65, (0, 240, 128))
            if mxy[0]:
                _loupe_hires(disp, frame, mxy[0][0], mxy[0][1],
                             scale, dw, dh, (rx, ry))
            cv2.imshow(WIN, disp)

        key = cv2.waitKey(25) & 0xFF
        if key in (ord('q'), 27):
            break
        elif key in (ord('a'), ord('A'), 81):
            cur[0] = max(0, cur[0] - 1)
            cv2.setTrackbarPos("Frame", WIN, cur[0])
        elif key in (ord('d'), ord('D'), 83):
            cur[0] = min(n - 1, cur[0] + 1)
            cv2.setTrackbarPos("Frame", WIN, cur[0])
        elif key == ord('['):
            cur[0] = max(0, cur[0] - 10)
            cv2.setTrackbarPos("Frame", WIN, cur[0])
        elif key == ord(']'):
            cur[0] = min(n - 1, cur[0] + 10)
            cv2.setTrackbarPos("Frame", WIN, cur[0])
        elif key in (ord('s'), ord('S'), 13, 10):  # S or Enter
            sync_vf = cur[0]
            cv2.destroyWindow(WIN)
            try:
                mt_str = input(f"\n  MT frame number for video frame {sync_vf}: ").strip()
                result[0] = (sync_vf, int(mt_str))
            except (ValueError, EOFError):
                print("  Invalid — cancelled.")
            break

    cv2.destroyWindow(WIN)
    if result[0] is None:
        sys.exit("  Sync cancelled.")

    sync_vf, sync_mt = result[0]
    sess["sync_vf"] = sync_vf
    sess["sync_mt"] = sync_mt
    _save_sess(sess, sess_path)
    print(f"  Sync saved: VF {sync_vf} = MT frame {sync_mt}")
    return sync_vf, sync_mt


# ══════════════════════════════════════════════════════════════════════════════
#  Kalman filter one sensor track
# ══════════════════════════════════════════════════════════════════════════════

def _filter_track(raw: dict[int, tuple], sigma_a: float,
                  r_pos: float) -> dict[int, tuple]:
    """
    raw:    {mt_frame: (x, y, z)}
    Returns {mt_frame: (filtered_x, filtered_y, filtered_z)}.
    """
    if not raw:
        return {}
    frames = sorted(raw)
    x0, y0, z0 = raw[frames[0]]
    kx = _AxisKF(x0, sigma_a, r_pos)
    ky = _AxisKF(y0, sigma_a, r_pos)
    kz = _AxisKF(z0, sigma_a, r_pos)
    out = {frames[0]: (x0, y0, z0)}
    prev = frames[0]
    for fn in frames[1:]:
        n_steps = max(1, fn - prev)
        for _ in range(n_steps):
            kx.predict(); ky.predict(); kz.predict()
        x, y, z = raw[fn]
        kx.update(x); ky.update(y); kz.update(z)
        out[fn] = (kx.pos, ky.pos, kz.pos)
        prev = fn
    return out


# ══════════════════════════════════════════════════════════════════════════════
#  Pre-compute per-video-frame distance arrays
# ══════════════════════════════════════════════════════════════════════════════

def precompute(mt: MTData, n_vf: int, sync_vf: int, sync_mt: int,
               fps: float, sigma_a: float, r_pos: float
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t14 = mt.get_sensor_track(BLADE_SID1)
    t15 = mt.get_sensor_track(BLADE_SID2)
    raw14 = {fn: (float(r.X), float(r.Y), float(r.Z)) for fn, r in t14.iterrows()}
    raw15 = {fn: (float(r.X), float(r.Y), float(r.Z)) for fn, r in t15.iterrows()}
    print(f"  S{BLADE_SID1}: {len(raw14)} MT frames   S{BLADE_SID2}: {len(raw15)} MT frames")

    print("  Filtering S14 …", end=" ", flush=True)
    filt14 = _filter_track(raw14, sigma_a, r_pos)
    print("S15 …", end=" ", flush=True)
    filt15 = _filter_track(raw15, sigma_a, r_pos)
    print("done.")

    raw_in  = np.full(n_vf, np.nan)
    filt_in = np.full(n_vf, np.nan)
    raw_dx  = np.full(n_vf, np.nan)   # drop-X = sqrt(dY²+dZ²)
    raw_dy  = np.full(n_vf, np.nan)   # drop-Y = sqrt(dX²+dZ²)
    raw_dz  = np.full(n_vf, np.nan)   # drop-Z = sqrt(dX²+dY²)

    for vf in range(n_vf):
        mf = _mt_frame(vf, sync_vf, sync_mt, fps)
        if mf in raw14 and mf in raw15:
            x1, y1, z1 = raw14[mf]
            x2, y2, z2 = raw15[mf]
            dx, dy, dz = x1 - x2, y1 - y2, z1 - z2
            raw_in[vf] = math.sqrt(dx*dx + dy*dy + dz*dz) / CM_PER_IN
            raw_dx[vf] = math.sqrt(dy*dy + dz*dz)         / CM_PER_IN
            raw_dy[vf] = math.sqrt(dx*dx + dz*dz)         / CM_PER_IN
            raw_dz[vf] = math.sqrt(dx*dx + dy*dy)         / CM_PER_IN
        if mf in filt14 and mf in filt15:
            fx1, fy1, fz1 = filt14[mf]
            fx2, fy2, fz2 = filt15[mf]
            fdx, fdy, fdz = fx1 - fx2, fy1 - fy2, fz1 - fz2
            filt_in[vf] = math.sqrt(fdx*fdx + fdy*fdy + fdz*fdz) / CM_PER_IN

    covered = int(np.sum(~np.isnan(raw_in)))
    print(f"  MT coverage: {covered}/{n_vf} video frames  "
          f"({100*covered/max(1,n_vf):.1f}%)")

    # Kalman diagnostic
    both = ~np.isnan(raw_in) & ~np.isnan(filt_in)
    if both.sum() > 1:
        r_v = raw_in[both]; f_v = filt_in[both]
        mad_in = float(np.mean(np.abs(r_v - f_v)))
        mad_cm = mad_in * CM_PER_IN
        corr   = float(np.corrcoef(r_v, f_v)[0, 1])
        print(f"  Kalman diagnostic: mean|raw−filt| = {mad_in:.4f} in  "
              f"({mad_cm:.4f} cm)   corr = {corr:.5f}")
        if mad_cm < 0.05:
            print(f"  [!] Filter barely smoothing (mean diff {mad_cm:.4f} cm < 0.05 cm). "
                  f"Lower --sigma-a or raise --r-pos for visible effect.")
        else:
            print(f"  [ok] Filter is visibly changing the signal "
                  f"(mean diff {mad_cm:.4f} cm).")

    # Axis-dropout STDs
    print("\n  Axis-dropout STDs (lower std = axis carries less error):")
    for name, arr in [("Full-3D", raw_in), ("Drop-X", raw_dx),
                      ("Drop-Y", raw_dy),  ("Drop-Z", raw_dz)]:
        v = arr[~np.isnan(arr)]
        if len(v) > 1:
            print(f"  {name:8s}: std={float(v.std()):.4f}in "
                  f"({float(v.std())*CM_PER_IN:.4f}cm)  mean={float(v.mean()):.4f}in")

    return raw_in, filt_in, raw_dx, raw_dy, raw_dz


# ══════════════════════════════════════════════════════════════════════════════
#  Render distance plot → numpy BGR + axis pixel bounds
# ══════════════════════════════════════════════════════════════════════════════

def render_plot(raw_in: np.ndarray, filt_in: np.ndarray,
                raw_dx: np.ndarray, raw_dy: np.ndarray, raw_dz: np.ndarray,
                n_vf: int, pw: int, ph: int, true_in: float, bad_tol: float
                ) -> tuple[np.ndarray, dict]:
    """
    Returns (bgr_image [ph×pw×3], bounds_dict).
    bounds_dict: x0, x1 (shared left/right pixel bounds)
                 subplot_ybounds: list of 4 (y_top, y_bottom) tuples (top-down)
    """
    FS = 20
    fig, axes = plt.subplots(4, 1, figsize=(pw / DPI, ph / DPI), dpi=DPI,
                             sharex=True, gridspec_kw={"hspace": 0.70})
    fig.patch.set_facecolor("#0d1117")
    for ax in axes:
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#94a3b8", labelsize=FS - 2, width=1.5, length=6)
        for sp in ax.spines.values():
            sp.set_edgecolor("#334155")
        ax.grid(axis="y", color="#1e293b", lw=1.5)
        ax.grid(axis="x", color="#1e293b", lw=1.0, alpha=0.6)

    vf_arr   = np.arange(n_vf, dtype=float)
    has_data = ~np.isnan(raw_in)

    # ── Subplot 0: Full 3D  raw + Kalman ─────────────────────────────────────
    ax0 = axes[0]
    raw_safe  = np.where(has_data, raw_in, true_in)
    shade_bad = has_data & (np.abs(raw_safe - true_in) > bad_tol)
    ax0.fill_between(vf_arr, 0, 1, where=shade_bad,
                     transform=ax0.get_xaxis_transform(),
                     color="#ef4444", alpha=0.20, zorder=0, lw=0)
    ax0.axhspan(true_in - bad_tol, true_in + bad_tol,
                color="#fbbf24", alpha=0.07, zorder=0)
    ax0.axhline(true_in - bad_tol, color="#ca8a04", lw=0.8, ls=":", alpha=0.7)
    ax0.axhline(true_in + bad_tol, color="#ca8a04", lw=0.8, ls=":", alpha=0.7)
    h_true, = ax0.plot([], [], color="#ef4444", lw=2.5, ls="--",
                       label=f'True {true_in}"')
    ax0.axhline(true_in, color="#ef4444", lw=2.5, ls="--", zorder=3)
    h_raw,  = ax0.plot(vf_arr, raw_in,  color="#7dd3fc", lw=3.5,
                       alpha=0.70, zorder=2, label="Raw")
    h_filt, = ax0.plot(vf_arr, filt_in, color="#fb923c", lw=3.0,
                       alpha=1.00, zorder=4, label="Kalman")
    vals = np.concatenate([raw_in[has_data], filt_in[~np.isnan(filt_in)]])
    if len(vals):
        lo = float(min(np.percentile(vals, 0.2), true_in - bad_tol - 0.25))
        hi = float(max(np.percentile(vals, 99.8), true_in + bad_tol + 0.25))
    else:
        lo, hi = true_in - 1.5, true_in + 1.5
    ax0.set_ylim(lo - 0.05, hi + 0.05)
    bad_patch = plt.matplotlib.patches.Patch(facecolor="#ef4444", alpha=0.40,
                                              label=f'|err|>{bad_tol}"')
    ax0.legend(handles=[h_raw, h_filt, h_true, bad_patch],
               fontsize=FS, facecolor="#1e293b", labelcolor="#e2e8f0",
               edgecolor="#334155", loc="upper right", framealpha=0.85)
    ax0.set_ylabel("Full-3D  (in)", color="#cbd5e1", fontsize=FS, labelpad=10)

    # ── Subplot helpers ───────────────────────────────────────────────────────
    def _dropout_subplot(ax, arr, color, label):
        v = arr[~np.isnan(arr)]
        mn = float(v.mean()) if len(v) > 0 else 0.0
        std = float(v.std())  if len(v) > 1 else 0.0
        h_mn, = ax.plot([], [], color="#fbbf24", lw=2.0, ls="--",
                        label=f"mean {mn:.3f}\"")
        ax.axhline(mn, color="#fbbf24", lw=2.0, ls="--", zorder=3)
        h_d,  = ax.plot(vf_arr, arr, color=color, lw=3.0, zorder=2,
                        label=label)
        if len(v):
            lo2 = float(np.percentile(v, 0.2)) - 0.1
            hi2 = float(np.percentile(v, 99.8)) + 0.1
        else:
            lo2, hi2 = 0.0, true_in
        ax.set_ylim(lo2, hi2)
        ax.legend(handles=[h_d, h_mn],
                  fontsize=FS, facecolor="#1e293b", labelcolor="#e2e8f0",
                  edgecolor="#334155", loc="upper right", framealpha=0.85)
        ax.set_ylabel(f"{label}\nstd={std:.3f}\"", color="#cbd5e1",
                      fontsize=FS - 1, labelpad=10)

    _dropout_subplot(axes[1], raw_dx, "#a78bfa", "Drop-X √(dY²+dZ²)")
    _dropout_subplot(axes[2], raw_dy, "#34d399", "Drop-Y √(dX²+dZ²)")
    _dropout_subplot(axes[3], raw_dz, "#f472b6", "Drop-Z √(dX²+dY²)")

    axes[3].set_xlabel("Video frame", color="#cbd5e1", fontsize=FS, labelpad=10)
    axes[0].set_xlim(0, max(1, n_vf - 1))

    fig.tight_layout(pad=1.2)
    fig.canvas.draw()

    fw, fh = fig.canvas.get_width_height()

    # Axis pixel bounds for each subplot (matplotlib y: bottom-up → flip)
    def _ax_bounds(ax):
        pos = ax.get_position()
        x0f = int(pos.x0 * fw)
        x1f = int(pos.x1 * fw)
        y0f = int((1 - pos.y1) * fh)   # top in image
        y1f = int((1 - pos.y0) * fh)   # bottom in image
        return x0f, x1f, y0f, y1f

    ab = [_ax_bounds(ax) for ax in axes]

    # Render to numpy BGR
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(fh, fw, 4)
    img = cv2.cvtColor(buf, cv2.COLOR_RGBA2BGR)
    plt.close(fig)

    img = cv2.resize(img, (pw, ph))
    sx, sy = pw / fw, ph / fh

    # All subplots share the same x bounds — use subplot 0
    x0 = int(ab[0][0] * sx)
    x1 = int(ab[0][1] * sx)
    subplot_ybounds = [(int(b[2] * sy), int(b[3] * sy)) for b in ab]

    bounds = dict(x0=x0, x1=x1, subplot_ybounds=subplot_ybounds)
    return img, bounds


# ══════════════════════════════════════════════════════════════════════════════
#  Loupe — exact replica of main_ba3._loupe_hires
# ══════════════════════════════════════════════════════════════════════════════

def _loupe_hires(draw_img: np.ndarray, src_img: np.ndarray,
                 mx_d: int, my_d: int, dscale: float,
                 dw: int, dh: int,
                 roi_offset: tuple = (0, 0)) -> None:
    """
    Magnifier that matches main_ba3 style.

    draw_img:   display image modified in-place
    src_img:    full-resolution source frame
    mx_d/my_d:  mouse position in display coords
    dscale:     display_w / src_roi_w  (scale from source ROI to display)
    dw/dh:      display panel dimensions
    roi_offset: (rx, ry) top-left of the displayed ROI inside src_img

    Positions the loupe on the OPPOSITE side from the mouse (never occludes
    what you're pointing at).  Crosshair lands on the exact source pixel.
    """
    rx, ry = roi_offset
    r_src = max(8, int(30 / dscale))
    mx_s  = rx + int(mx_d / dscale)
    my_s  = ry + int(my_d / dscale)
    sh, sw = src_img.shape[:2]
    x0 = max(0, mx_s - r_src); x1 = min(sw, mx_s + r_src)
    y0 = max(0, my_s - r_src); y1 = min(sh, my_s + r_src)
    pw = x1 - x0; ph = y1 - y0
    if pw < 4 or ph < 4:
        return
    sc = min(4.0, (dw - 12) / pw, (dh - 12) / ph)
    if sc < 1.0:
        sc = 1.0
    lw = int(pw * sc); lh = int(ph * sc)
    lupe = cv2.resize(src_img[y0:y1, x0:x1], (lw, lh),
                      interpolation=cv2.INTER_LANCZOS4)
    lx = (dw - lw - 6) if mx_d < dw // 2 else 6
    ly = (dh - lh - 6) if my_d < dh // 2 else 6
    if lx < 0 or ly < 0 or lx + lw > dw or ly + lh > dh:
        return
    draw_img[ly:ly + lh, lx:lx + lw] = lupe
    cv2.rectangle(draw_img, (lx, ly), (lx + lw - 1, ly + lh - 1), C_LOUPE, 2)
    cx_l = lx + int((mx_s - x0) * sc)
    cy_l = ly + int((my_s - y0) * sc)
    cv2.line(draw_img, (cx_l - 14, cy_l), (cx_l + 14, cy_l), C_LOUPE, 1)
    cv2.line(draw_img, (cx_l, cy_l - 14), (cx_l, cy_l + 14), C_LOUPE, 1)


# ══════════════════════════════════════════════════════════════════════════════
#  Text helper (black outline + colored text for readability on any background)
# ══════════════════════════════════════════════════════════════════════════════

def _put(img, text, pt, scale=0.55, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, pt, cv2.FONT_HERSHEY_SIMPLEX,
                scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, pt, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thick, cv2.LINE_AA)


# ══════════════════════════════════════════════════════════════════════════════
#  Main viewer loop
# ══════════════════════════════════════════════════════════════════════════════

def run_viewer(vh: VideoHandler, roi: tuple, sync_vf: int, sync_mt: int,
               raw_in: np.ndarray, filt_in: np.ndarray,
               raw_dx: np.ndarray, raw_dy: np.ndarray, raw_dz: np.ndarray,
               base_plot: np.ndarray, bounds: dict,
               true_in: float, bad_tol: float) -> None:

    WIN = "Blade Viewer  [A/D ±1  [/] ±10  click plot  Q=quit]"
    rx, ry, rw, rh = roi
    n_vf  = vh.frame_count
    fps   = vh.fps

    # Shared height = plot height; video scaled to match
    ph = base_plot.shape[0]   # PLOT_H
    pw = base_plot.shape[1]
    vw = int(rw * ph / rh)    # video width keeping ROI aspect ratio

    # Axis pixel bounds (in plot-panel coords, 0-based)
    ax_x0, ax_x1    = bounds["x0"], bounds["x1"]
    subplot_ybounds  = bounds["subplot_ybounds"]
    ax_span = max(1, ax_x1 - ax_x0)

    def _vf2px(vf: int) -> int:
        frac = vf / max(1, n_vf - 1)
        return ax_x0 + int(frac * ax_span)

    def _px2vf(plot_px: int) -> int:
        frac = (plot_px - ax_x0) / ax_span
        return int(np.clip(round(frac * (n_vf - 1)), 0, n_vf - 1))

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, vw + pw, ph)

    cur = [0]
    mxy = [None]   # mouse position in combined canvas

    def on_tb(v): cur[0] = v
    cv2.createTrackbar("Frame", WIN, 0, n_vf - 1, on_tb)

    def on_mouse(ev, x, y, flags, _):
        mxy[0] = (x, y)
        if ev == cv2.EVENT_LBUTTONDOWN and x >= vw:
            plot_x = x - vw          # coord in plot panel
            if ax_x0 <= plot_x <= ax_x1:
                nv = _px2vf(plot_x)
                cur[0] = nv
                cv2.setTrackbarPos("Frame", WIN, nv)

    cv2.setMouseCallback(WIN, on_mouse)

    while True:
        vf   = cur[0]
        orig = vh.get_frame(vf)

        if orig is None:
            canvas = np.zeros((ph, vw + pw, 3), np.uint8)
        else:
            # ── Video panel (left) ────────────────────────────────────────
            crop      = orig[ry:ry + rh, rx:rx + rw]
            vid_panel = cv2.resize(crop, (vw, ph))

            mf    = _mt_frame(vf, sync_vf, sync_mt, fps)
            r_in  = raw_in[vf]  if 0 <= vf < len(raw_in)  else math.nan
            f_in  = filt_in[vf] if 0 <= vf < len(filt_in) else math.nan
            dx_v  = raw_dx[vf]  if 0 <= vf < len(raw_dx)  else math.nan
            dy_v  = raw_dy[vf]  if 0 <= vf < len(raw_dy)  else math.nan
            dz_v  = raw_dz[vf]  if 0 <= vf < len(raw_dz)  else math.nan
            has    = not math.isnan(r_in)
            is_bad = has and abs(r_in - true_in) > bad_tol

            # Semi-transparent top bar (3 lines)
            bar_h   = 70
            overlay = vid_panel.copy()
            cv2.rectangle(overlay, (0, 0), (vw, bar_h), (8, 8, 8), -1)
            cv2.addWeighted(overlay, 0.55, vid_panel, 0.45, 0, vid_panel)

            if has:
                f_err  = f_in  - true_in if not math.isnan(f_in) else math.nan
                line1  = f"VF {vf}   MT {mf}   {vf/fps:.2f}s"
                filt_s = f"{f_in:.3f}\"" if not math.isnan(f_in) else "—"
                err_s  = f"{f_err:+.3f}\"" if not math.isnan(f_err) else "—"
                line2  = (f"3D:{r_in:.3f}\"  Filt:{filt_s}  err:{err_s}"
                          + ("  ◀ BAD" if is_bad else ""))
                dx_s = f"{dx_v:.3f}\"" if not math.isnan(dx_v) else "—"
                dy_s = f"{dy_v:.3f}\"" if not math.isnan(dy_v) else "—"
                dz_s = f"{dz_v:.3f}\"" if not math.isnan(dz_v) else "—"
                line3  = f"dX:{dx_s}  dY:{dy_s}  dZ:{dz_s}"
                col1  = (255, 200, 200) if is_bad else (200, 220, 255)
                col2  = (80, 100, 240)  if is_bad else (100, 210, 140)
                col3  = (180, 200, 255)
            else:
                line1 = f"VF {vf}   MT {mf}   {vf/fps:.2f}s  [no MT data]"
                line2 = line3 = ""
                col1 = col2 = col3 = (180, 180, 180)

            _put(vid_panel, line1, (10, 22), 0.58, col1)
            if line2:
                _put(vid_panel, line2, (10, 44), 0.55, col2)
            if line3:
                _put(vid_panel, line3, (10, 64), 0.50, col3)

            # Loupe — only when mouse is over the video panel
            pos = mxy[0]
            if pos is not None:
                mx, my = pos
                if 0 <= mx < vw and 0 <= my < ph:
                    _loupe_hires(vid_panel, orig, mx, my,
                                 vw / rw, vw, ph, (rx, ry))

            # ── Plot panel (right) ────────────────────────────────────────
            plot_panel = base_plot.copy()
            cx = _vf2px(vf)

            for y0s, y1s in subplot_ybounds:
                cv2.line(plot_panel, (cx, y0s), (cx, y1s), (0, 220, 220), 2)
            top_y = subplot_ybounds[0][0]
            pts = np.array([[cx, top_y], [cx-5, top_y-8], [cx+5, top_y-8]], np.int32)
            cv2.fillPoly(plot_panel, [pts], (0, 220, 220))

            if has:
                label = f"{r_in:.2f}\""
                lx = min(cx + 5, pw - 55)
                ly = top_y + 22
                _put(plot_panel, label, (lx, ly), 0.44, (0, 220, 220))

            # Side-by-side: video left, plots right
            canvas = np.hstack([vid_panel, plot_panel])

        cv2.imshow(WIN, canvas)

        key = cv2.waitKey(20) & 0xFF
        if key in (ord('q'), 27):
            break
        elif key in (ord('a'), ord('A'), 81):    # A / left-arrow
            cur[0] = max(0, cur[0] - 1)
            cv2.setTrackbarPos("Frame", WIN, cur[0])
        elif key in (ord('d'), ord('D'), 83):    # D / right-arrow
            cur[0] = min(n_vf - 1, cur[0] + 1)
            cv2.setTrackbarPos("Frame", WIN, cur[0])
        elif key == ord('['):
            cur[0] = max(0, cur[0] - 10)
            cv2.setTrackbarPos("Frame", WIN, cur[0])
        elif key == ord(']'):
            cur[0] = min(n_vf - 1, cur[0] + 10)
            cv2.setTrackbarPos("Frame", WIN, cur[0])

    cv2.destroyAllWindows()


# ══════════════════════════════════════════════════════════════════════════════
#  Entry point
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--video",     required=True, metavar="FILE")
    ap.add_argument("--mt",        required=True, metavar="FILE")
    ap.add_argument("--session",   default=SESSION, metavar="JSON",
                    help=f"Session JSON (default {SESSION})")
    ap.add_argument("--redo-roi",  action="store_true")
    ap.add_argument("--redo-sync", action="store_true")
    ap.add_argument("--true-in",   type=float, default=TRUE_IN, metavar="IN",
                    help=f"True blade length in inches (default {TRUE_IN})")
    ap.add_argument("--bad-tol",   type=float, default=BAD_TOL_IN, metavar="IN",
                    help=f"Bad-frame threshold (default {BAD_TOL_IN} in)")
    ap.add_argument("--sigma-a",   type=float, default=SIGMA_A, metavar="CM_S2",
                    help=f"Kalman σ_a (default {SIGMA_A} cm/s²)")
    ap.add_argument("--r-pos",     type=float, default=R_POS, metavar="CM2",
                    help=f"Kalman R_pos (default {R_POS} cm²)")
    args = ap.parse_args()

    print(f"\n── Loading video: {args.video}")
    vh   = VideoHandler(args.video)
    info = vh.info()
    print(f"  {info['width']}×{info['height']}  {info['fps']:.3f} fps  "
          f"{info['frame_count']} frames  ({info['duration_s']:.1f} s)")

    print(f"\n── Loading MT: {args.mt}")
    mt = MTData.from_file(args.mt)
    print(f"  {mt.summary().splitlines()[0]}")
    present = mt.sensors_present()
    for s in (BLADE_SID1, BLADE_SID2):
        if s not in present:
            sys.exit(f"  [!] S{s} not found in MT file.")

    sess = _load_sess(args.session)

    roi = step_roi(vh, sess, args.session, args.redo_roi)

    print("\n── Sync")
    sync_vf, sync_mt = step_sync(vh, roi, sess, args.session, args.redo_sync)

    print("\n── Pre-computing distances")
    raw_in, filt_in, raw_dx, raw_dy, raw_dz = precompute(
        mt, vh.frame_count, sync_vf, sync_mt,
        vh.fps, args.sigma_a, args.r_pos)

    dw = TARGET_W
    print("\n── Rendering distance plot …")
    base_plot, bounds = render_plot(raw_in, filt_in, raw_dx, raw_dy, raw_dz,
                                    vh.frame_count, dw, PLOT_H,
                                    args.true_in, args.bad_tol)

    print(f"\n── Opening viewer  ({vh.frame_count} frames)")
    print("   A/D = ±1    [ / ] = ±10    click plot to jump    Q = quit")
    print("   Hover over video to see the loupe magnifier.\n")

    run_viewer(vh, roi, sync_vf, sync_mt, raw_in, filt_in, raw_dx, raw_dy, raw_dz,
               base_plot, bounds, args.true_in, args.bad_tol)

    vh.close()
    print("Done.")


if __name__ == "__main__":
    main()
