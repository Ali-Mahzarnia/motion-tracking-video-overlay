"""
stereo_ba_main.py — Stereo multi-frame bundle-adjustment overlay pipeline.

Two cameras, real per-camera grid-calibrated intrinsics, multi-frame
correspondences per camera, high-res loupe in every interactive step,
triangulation cross-check, then stereo playback overlay.

Usage:
    python stereo_ba_main.py --video clip.mp4 --mt data.txt
    python stereo_ba_main.py --video clip.mp4 --mt data.txt --redo pose_a
    python stereo_ba_main.py --video clip.mp4 --mt data.txt --redo intrinsics_a pose_b

Redo flags: roi  sync  intrinsics_a  intrinsics_b  pose_a  pose_b
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np

from mt_loader import MTData, SENSOR_LABELS
from video_handler import VideoHandler
import stereo_triangulate
import stereo_overlay

# ── constants ────────────────────────────────────────────────────────────────

GRID_SQUARE_CM  = 2.54
GRID_COLS       = 20
GRID_ROWS       = 29
MT_HZ           = 240.0
SESSION_FILE    = "session_stereo_ba.json"
TERM_SENSOR_IDS = {6, 7, 8}

# colour palette (BGR)
C_PROJ    = (0,   220, 255)
C_PLACED  = (255, 190,  60)
C_TEXT    = (220, 220, 220)
C_DIM     = (130, 130, 130)
C_SEL     = (80,  255, 130)
C_LOUPE   = (0,   255, 120)

# ── key codes (macOS cv2.waitKeyEx) ──────────────────────────────────────────

_KEY_LEFT  = 2424832
_KEY_RIGHT = 2555904
_KEY_UP    = 2490368
_KEY_DOWN  = 2621440


# ─────────────────────────────────────────────────────────────────────────────
#  Session helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_session(path: str) -> dict:
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def _save_session(sess: dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump(sess, f, indent=2)
    print(f"  [saved] {path}")


# ─────────────────────────────────────────────────────────────────────────────
#  Shared UI helpers
# ─────────────────────────────────────────────────────────────────────────────

def put(img, text, xy, scale=0.52, color=C_TEXT, thick=1):
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX,
                scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thick, cv2.LINE_AA)


def is_enter(key: int) -> bool:
    return key in (10, 13) or (key & 0xFF) in (10, 13)


def nav_keys(key: int, cur: int, total: int) -> int | None:
    k8 = key & 0xFF
    if key in (_KEY_LEFT,)  or k8 == ord('a'): return max(0, cur - 1)
    if key in (_KEY_RIGHT,) or k8 == ord('d'): return min(total - 1, cur + 1)
    if k8 == ord('['): return max(0, cur - 10)
    if k8 == ord(']'): return min(total - 1, cur + 10)
    if k8 == ord('-'): return max(0, cur - 100)
    if k8 == ord('='): return min(total - 1, cur + 100)
    return None


def crop_roi(frame, roi):
    if frame is None or roi is None:
        return frame
    return frame[roi["y1"]:roi["y2"], roi["x1"]:roi["x2"]]


def disp_scale(roi_w: int, roi_h: int, min_w: int = 1200):
    scale = max(1.0, min_w / roi_w)
    return int(roi_w * scale), int(roi_h * scale), scale


# ─────────────────────────────────────────────────────────────────────────────
#  High-res loupe
# ─────────────────────────────────────────────────────────────────────────────

def _loupe_hires(draw_img, src_img, mx_disp, my_disp, dscale, dw, dh):
    """
    Draw a native-quality magnifier on draw_img sampled from src_img.

    Returns (lx, ly, lw, lh, x0_src, y0_src, src_scale) for click mapping,
    or None if the loupe can't fit.

    Click mapping: src_x = x0_src + (click_x - lx) / src_scale
    """
    r_src = max(8, int(30 / dscale))
    mx_src = int(mx_disp / dscale)
    my_src = int(my_disp / dscale)
    sh, sw = src_img.shape[:2]
    x0 = max(0, mx_src - r_src); x1 = min(sw, mx_src + r_src)
    y0 = max(0, my_src - r_src); y1 = min(sh, my_src + r_src)
    pw = x1 - x0; ph = y1 - y0
    if pw < 4 or ph < 4:
        return None
    sc = min(4.0, (dw - 12) / pw, (dh - 12) / ph)
    if sc < 1.0:
        sc = 1.0
    lw = int(pw * sc); lh = int(ph * sc)
    lupe = cv2.resize(src_img[y0:y1, x0:x1], (lw, lh),
                      interpolation=cv2.INTER_LANCZOS4)
    lx = (dw - lw - 6) if mx_disp < dw // 2 else 6
    ly = (dh - lh - 6) if my_disp < dh // 2 else 6
    if lx < 0 or ly < 0 or lx + lw > dw or ly + lh > dh:
        return None
    draw_img[ly:ly + lh, lx:lx + lw] = lupe
    cv2.rectangle(draw_img, (lx, ly), (lx + lw - 1, ly + lh - 1), C_LOUPE, 2)
    cx_l = lx + int((mx_src - x0) * sc)
    cy_l = ly + int((my_src - y0) * sc)
    cv2.line(draw_img, (cx_l - 14, cy_l), (cx_l + 14, cy_l), C_LOUPE, 1)
    cv2.line(draw_img, (cx_l, cy_l - 14), (cx_l, cy_l + 14), C_LOUPE, 1)
    return lx, ly, lw, lh, x0, y0, sc


# ─────────────────────────────────────────────────────────────────────────────
#  Calibration grid helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_objpoints(cols: int, rows: int, sq_cm: float):
    """Return (cols-1)*(rows-1) inner-corner 3D points (z=0)."""
    pts = []
    for r in range(rows - 1):
        for c in range(cols - 1):
            pts.append([c * sq_cm, r * sq_cm, 0.0])
    return np.array(pts, dtype=np.float32)


def _find_corners(gray, cols: int, rows: int):
    """Return refined corners or None."""
    ic = cols - 1; ir = rows - 1
    ok, corners = cv2.findChessboardCorners(gray, (ic, ir),
        cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return corners.reshape(-1, 2)


def _draw_grid_overlay(img, corners, cols, rows, found: bool):
    ic = cols - 1; ir = rows - 1
    c = corners.reshape(-1, 1, 2).astype(np.float32) if found else None
    cv2.drawChessboardCorners(img, (ic, ir), c, found)


# ─────────────────────────────────────────────────────────────────────────────
#  Calibration solve
# ─────────────────────────────────────────────────────────────────────────────

def _do_calibrate(all_imgpts, rw: int, rh: int,
                  cols: int, rows: int, sq_cm: float):
    """
    Run cv2.calibrateCamera with CALIB_USE_INTRINSIC_GUESS.
    Returns (K, dist, rms) or None on failure.
    """
    obj = _make_objpoints(cols, rows, sq_cm)
    objpoints = [obj] * len(all_imgpts)
    imgpoints = [p.astype(np.float32) for p in all_imgpts]

    f_init = float(max(rw, rh))
    K_init = np.array([[f_init, 0., rw / 2.],
                        [0., f_init, rh / 2.],
                        [0., 0., 1.]], dtype=np.float64)
    dist_init = np.zeros(5, dtype=np.float64)

    try:
        rms, K, dist, _, _ = cv2.calibrateCamera(
            objpoints, imgpoints, (rw, rh),
            K_init.copy(), dist_init.copy(),
            flags=cv2.CALIB_USE_INTRINSIC_GUESS,
        )
    except cv2.error as e:
        print(f"  [!] calibrateCamera failed: {e}")
        return None
    return K, dist.flatten(), rms


# ─────────────────────────────────────────────────────────────────────────────
#  Sensor panel
# ─────────────────────────────────────────────────────────────────────────────

def _build_sensor_panel(mt: MTData, corrs: list[dict],
                        active_sid: int | None,
                        pw: int, ph: int) -> np.ndarray:
    """
    Right-hand panel listing all sensors available in MT data.
    Yellow = has corr(s).  Cyan = active selection.
    Footer shows frame count and point count for current corrs.
    """
    panel = np.full((ph, pw, 3), (35, 35, 35), dtype=np.uint8)
    put(panel, "Sensors", (6, 18), scale=0.45, color=(200, 200, 200))

    sids = [s for s in mt.sensors_present() if s not in TERM_SENSOR_IDS]
    corr_sids = {c["sensor_id"] for c in corrs}
    n_frames_used = len({c["video_frame"] for c in corrs})

    y = 38
    for sid in sids:
        label = SENSOR_LABELS.get(sid, f"S{sid}")
        cnt = sum(1 for c in corrs if c["sensor_id"] == sid)
        txt = f"S{sid:02d} {label[:16]}"
        if cnt:
            txt += f" ({cnt})"
        if sid == active_sid:
            color = C_SEL
        elif sid in corr_sids:
            color = C_PLACED
        else:
            color = C_DIM
        put(panel, txt, (6, y), scale=0.36, color=color)
        y += 16
        if y > ph - 40:
            break

    n_pts = len(corrs)
    put(panel, f"{n_pts} pts / {n_frames_used} frames",
        (6, ph - 14), scale=0.36, color=(160, 160, 160))
    return panel


# ─────────────────────────────────────────────────────────────────────────────
#  PnP + projection + annotation
# ─────────────────────────────────────────────────────────────────────────────

def _pnp_once(p3: np.ndarray, p2: np.ndarray,
              K: np.ndarray, dist: np.ndarray):
    """
    Solve PnP + LM refinement.
    Returns (rv, tv, mean_err, residuals_list) or None.
    residuals_list: list of float, one per point, in same order as p3/p2.
    """
    if len(p3) < 4:
        return None
    ok, rv, tv = cv2.solvePnP(p3, p2, K, dist, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        return None
    try:
        rv, tv = cv2.solvePnPRefineLM(p3, p2, K, dist, rv, tv)
    except cv2.error:
        pass
    proj, _ = cv2.projectPoints(p3, rv, tv, K, dist)
    proj2 = proj.reshape(-1, 2)
    diffs = np.linalg.norm(proj2 - p2, axis=1)
    residuals = diffs.tolist()
    mean_err = float(np.mean(diffs))
    return rv, tv, mean_err, residuals


def _project_all(poses: dict, K, dist, rvec, tvec) -> dict:
    """Return {sensor_id: (px, py)} in ROI-native coords."""
    out = {}
    rv = np.array(rvec, dtype=np.float64).reshape(3, 1)
    tv = np.array(tvec, dtype=np.float64).reshape(3, 1)
    K_ = np.array(K, dtype=np.float64)
    d_ = np.array(dist, dtype=np.float64).flatten()
    for sid, pose in poses.items():
        if sid in TERM_SENSOR_IDS:
            continue
        pt = np.array([[[pose.x, pose.y, pose.z]]], dtype=np.float64)
        p2, _ = cv2.projectPoints(pt, rv, tv, K_, d_)
        out[sid] = (int(round(p2[0, 0, 0])), int(round(p2[0, 0, 1])))
    return out


def _annotate(frame, corrs: list[dict], projected: dict | None,
              scale: float, show_labels: bool = True) -> np.ndarray:
    img = frame.copy()
    ih, iw = img.shape[:2]
    DOT_R = 4
    _boxes: list = []

    def _place_label(txt, ax, ay, color, sc=0.38):
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, sc, 1)
        PAD = 2; off = DOT_R + 4
        def box(lx, ly): return (lx - PAD, ly - th - PAD, lx + tw + PAD, ly + PAD)
        def clashes(b): return any(not (b[2] < p[0] or b[0] > p[2] or
                                        b[3] < p[1] or b[1] > p[3]) for p in _boxes)
        def ok(lx, ly): return 0 <= lx and lx + tw < iw and ly - th >= 0 and ly < ih
        candidates = [
            (ax + off,      ay),          (ax + off,      ay + th + 4),
            (ax + off,      ay - th - 4), (ax - tw - off, ay),
            (ax - tw - off, ay + th + 4), (ax - tw - off, ay - th - 4),
            (ax + off + 18, ay),          (ax - tw - off - 18, ay),
        ]
        chosen = next(((lx, ly) for lx, ly in candidates
                       if ok(lx, ly) and not clashes(box(lx, ly))), candidates[0])
        lx, ly = chosen
        _boxes.append(box(lx, ly))
        d0x, d0y = candidates[0]
        if abs(lx - d0x) > 8 or abs(ly - d0y) > 8:
            cv2.line(img, (ax, ay), (lx, ly + th // 2), color, 1)
        put(img, txt, (lx, ly), scale=sc, color=color)

    proj_for_corr = {}
    if projected and corrs:
        for c in corrs:
            sid = c["sensor_id"]
            if sid in projected:
                proj_for_corr[sid] = projected[sid]

    if projected:
        for sid, (px, py) in projected.items():
            dpx, dpy = int(px * scale), int(py * scale)
            if 0 <= dpx < iw and 0 <= dpy < ih:
                cv2.circle(img, (dpx, dpy), DOT_R, C_PROJ, 2)
                if show_labels:
                    _place_label(f"S{sid}", dpx, dpy, C_PROJ, sc=0.38)

    for c in corrs:
        sid  = c["sensor_id"]
        ydpx = int(c["px"] * scale)
        ydpy = int(c["py"] * scale)
        if sid in proj_for_corr:
            proj_rx, proj_ry = proj_for_corr[sid]
            cdpx, cdpy = int(proj_rx * scale), int(proj_ry * scale)
            err_px = float(np.linalg.norm([c["px"] - proj_rx, c["py"] - proj_ry]))
            cv2.line(img, (ydpx, ydpy), (cdpx, cdpy), (0, 80, 200), 1)
            if show_labels:
                _place_label(f"{err_px:.1f}px",
                             (ydpx + cdpx) // 2, (ydpy + cdpy) // 2,
                             (100, 180, 255), sc=0.35)

    for c in corrs:
        dpx, dpy = int(c["px"] * scale), int(c["py"] * scale)
        cv2.circle(img, (dpx, dpy), DOT_R, C_PLACED, -1)
        cv2.circle(img, (dpx, dpy), DOT_R, (255, 255, 255), 1)
        if show_labels:
            _place_label(f"S{c['sensor_id']}", dpx, dpy, C_PLACED, sc=0.42)

    return img


# ─────────────────────────────────────────────────────────────────────────────
#  Spread report + residual table
# ─────────────────────────────────────────────────────────────────────────────

def _spread_report(corrs: list[dict]) -> None:
    if not corrs:
        return
    pts = np.array([[c["mt_x"], c["mt_y"], c["mt_z"]] for c in corrs],
                   dtype=np.float64)
    n_frames = len({c["video_frame"] for c in corrs})
    x_range = float(pts[:, 0].max() - pts[:, 0].min())
    y_range = float(pts[:, 1].max() - pts[:, 1].min())
    z_range = float(pts[:, 2].max() - pts[:, 2].min())

    print(f"\n── 3D Spread Report ─────────────────────────────────────────────────")
    print(f"  Correspondences: {len(corrs)}  across {n_frames} video frame(s)")
    print(f"  MT point cloud range — X: {x_range:.2f} cm  Y: {y_range:.2f} cm  Z: {z_range:.2f} cm")

    if len(pts) >= 3:
        cov = np.cov(pts.T)
        eigvals = np.sort(np.abs(np.linalg.eigvalsh(cov)))[::-1]
        ratio = float(eigvals[-1] / eigvals[0]) if eigvals[0] > 1e-12 else 0.0
        print(f"  Eigenvalues: {eigvals[0]:.4f}  {eigvals[1]:.4f}  {eigvals[2]:.4f}")
        print(f"  Min/Max ratio: {ratio:.4f}", end="")
        if ratio < 0.01:
            print("  [!] Near-coplanar — Z depth poorly constrained")
        else:
            print()
    else:
        print("  (need ≥3 points for spread analysis)")


def _print_residuals(corrs: list[dict]) -> None:
    """Print per-correspondence residuals sorted chronologically."""
    rows = [c for c in corrs if "residual_px" in c]
    if not rows:
        print("  (no residuals — solve not yet run)")
        return
    rows_sorted = sorted(rows, key=lambda c: (c["video_frame"], c["sensor_id"]))
    mean_res = float(np.mean([r["residual_px"] for r in rows_sorted]))
    high_thr = mean_res * 2.5

    print(f"\n── Per-correspondence Residuals ─────────────────────────────────────")
    print(f"  {'VF':>6}  {'MF':>7}  {'Sensor':<28}  {'Px':>8}  {'Py':>8}  {'Err':>7}  {'':>4}")
    print(f"  {'-'*6}  {'-'*7}  {'-'*28}  {'-'*8}  {'-'*8}  {'-'*7}")
    for c in rows_sorted:
        sid   = c["sensor_id"]
        label = SENSOR_LABELS.get(sid, f"S{sid}")
        name  = f"S{sid:02d} {label}"
        flag  = "HIGH" if c["residual_px"] > high_thr else ""
        print(f"  {c['video_frame']:>6}  {c.get('mt_frame', 0):>7}  "
              f"{name:<28}  {c['px']:>8.1f}  {c['py']:>8.1f}  "
              f"{c['residual_px']:>6.2f}px  {flag}")
    print(f"\n  Mean: {mean_res:.2f} px   High threshold (2.5×mean): {high_thr:.2f} px")


# ─────────────────────────────────────────────────────────────────────────────
#  Triangulation adapter
# ─────────────────────────────────────────────────────────────────────────────

def _collapse_for_tri(corrs: list[dict]) -> list[dict]:
    """
    Take the last click per sensor_id, rename mt_x/y/z → X/Y/Z.
    Returns list suitable for stereo_triangulate.check_all.
    """
    last: dict[int, dict] = {}
    for c in corrs:
        last[c["sensor_id"]] = c
    out = []
    for c in last.values():
        out.append({
            "sensor_id": c["sensor_id"],
            "px": c["px"],
            "py": c["py"],
            "X":  c["mt_x"],
            "Y":  c["mt_y"],
            "Z":  c["mt_z"],
        })
    return out


def _build_cam(intrinsics: dict, pose: dict) -> dict:
    """Merge intrinsics + pose into a cam dict for triangulate/overlay."""
    return {
        "camera_matrix":       intrinsics["camera_matrix"],
        "dist_coeffs":         intrinsics["dist_coeffs"],
        "rvec":                pose["rvec"],
        "tvec":                pose["tvec"],
        "reprojection_error_px": pose.get("reprojection_error", 0.0),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  MT lookup helper
# ─────────────────────────────────────────────────────────────────────────────

def _mt_frame_for(vf: int, sync: dict, fps: float) -> int:
    ratio = MT_HZ / fps
    return int(round(sync["mt_frame"] + (vf - sync["video_frame"]) * ratio))


def _closest_mt_frame(mt: MTData, raw_mf: int) -> int:
    return min(mt.frames, key=lambda f: abs(f - raw_mf))


# ─────────────────────────────────────────────────────────────────────────────
#  Step 1: ROI selection for both cameras
# ─────────────────────────────────────────────────────────────────────────────

def step_roi_two(video_path: str) -> tuple[dict, dict]:
    """
    Draw two ROIs on a single reference frame.
    Returns (roi_a, roi_b) as {"x1","y1","x2","y2"}.
    Keys: drag to draw ROI.  ENTER = confirm.  R = redo current ROI.
    """
    print("\n── ROI Selection ──────────────────────────────────────────────────────")
    print("  Draw ROI for Camera A, press ENTER.  Then Camera B, press ENTER.")

    vh = VideoHandler(video_path)
    raw = vh.get_frame(0)
    if raw is None:
        raw = np.zeros((480, 640, 3), dtype=np.uint8)
    vh.close()

    fh, fw = raw.shape[:2]
    max_disp = 1400
    pre = min(1.0, max_disp / fw)
    dw = int(fw * pre); dh = int(fh * pre)

    results = []
    for cam_label in ("Camera A", "Camera B"):
        WINDOW = f"ROI — {cam_label}  (drag to draw, ENTER to confirm, R to redo)"
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, dw, dh)

        rect  = [None]  # [x1,y1,x2,y2] in display coords
        drag  = [False]
        sx    = [0]; sy = [0]

        def on_mouse(event, x, y, flags, _):
            if event == cv2.EVENT_LBUTTONDOWN:
                drag[0] = True; sx[0] = x; sy[0] = y
                rect[0] = [x, y, x, y]
            elif event == cv2.EVENT_MOUSEMOVE and drag[0]:
                rect[0] = [sx[0], sy[0], x, y]; redraw_flag[0] = True
            elif event == cv2.EVENT_LBUTTONUP:
                drag[0] = False
                rect[0] = [sx[0], sy[0], x, y]; redraw_flag[0] = True

        redraw_flag = [True]
        cv2.setMouseCallback(WINDOW, on_mouse)

        while True:
            if redraw_flag[0]:
                disp = cv2.resize(raw, (dw, dh), interpolation=cv2.INTER_LINEAR)
                # show previously confirmed ROIs
                for i, prev in enumerate(results):
                    px1 = int(prev["x1"] * pre); py1 = int(prev["y1"] * pre)
                    px2 = int(prev["x2"] * pre); py2 = int(prev["y2"] * pre)
                    cv2.rectangle(disp, (px1, py1), (px2, py2), C_PLACED, 2)
                    put(disp, f"Cam {'AB'[i]}", (px1 + 4, py1 + 18), scale=0.45,
                        color=C_PLACED)
                if rect[0]:
                    x1d, y1d, x2d, y2d = rect[0]
                    cv2.rectangle(disp, (min(x1d, x2d), min(y1d, y2d)),
                                  (max(x1d, x2d), max(y1d, y2d)), C_SEL, 2)
                put(disp, f"Draw ROI for {cam_label} — ENTER to confirm  R=redo",
                    (10, dh - 12), scale=0.42, color=(200, 200, 200))
                cv2.imshow(WINDOW, disp)
                redraw_flag[0] = False

            key = cv2.waitKeyEx(30)
            if key == -1:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    sys.exit(0)
                continue
            if is_enter(key) and rect[0]:
                x1d, y1d, x2d, y2d = rect[0]
                x1s = int(min(x1d, x2d) / pre); y1s = int(min(y1d, y2d) / pre)
                x2s = int(max(x1d, x2d) / pre); y2s = int(max(y1d, y2d) / pre)
                x1s = max(0, x1s); y1s = max(0, y1s)
                x2s = min(fw, x2s); y2s = min(fh, y2s)
                if x2s - x1s > 8 and y2s - y1s > 8:
                    results.append({"x1": x1s, "y1": y1s, "x2": x2s, "y2": y2s})
                    break
            if (key & 0xFF) == ord('r'):
                rect[0] = None; redraw_flag[0] = True

        cv2.destroyWindow(WINDOW)

    print(f"  ROI A: {results[0]}")
    print(f"  ROI B: {results[1]}")
    return results[0], results[1]


# ─────────────────────────────────────────────────────────────────────────────
#  Step 2: Sync
# ─────────────────────────────────────────────────────────────────────────────

def step_sync(video_path: str, mt_path: str,
              roi_a: dict, roi_b: dict) -> dict:
    """
    Full-frame sync step with both ROIs highlighted and a hi-res loupe.
    Navigate to the sync frame and press ENTER to confirm.
    After the window closes, type the corresponding MT frame number in the terminal.
    Returns {"video_frame": int, "mt_frame": int}.
    Keys: A/D/[/]/-/= navigate.  ENTER = confirm current frame.  Q = abort.
    """
    print("\n── Sync ───────────────────────────────────────────────────────────────")
    print("  Navigate to the sync moment, then press ENTER to confirm the frame.")
    print("  Then type the matching MT frame number in the terminal.")
    print("  A/D=±1   [/]=±10   -/==±100   ENTER=confirm   Q=abort")

    mt = MTData.from_file(mt_path)
    vh = VideoHandler(video_path)
    fps = vh.fps
    total = vh.frame_count

    raw0 = vh.get_frame(0)
    if raw0 is None:
        raw0 = np.zeros((480, 640, 3), dtype=np.uint8)
    fh, fw = raw0.shape[:2]

    max_disp = 1400
    pre = min(1.0, max_disp / fw)
    dw = int(fw * pre); dh = int(fh * pre)

    cur        = [0]
    confirmed  = [False]
    redraw_    = [True]
    mx         = [dw // 2]; my = [dh // 2]
    loupe_     = [None]

    WINDOW = "Sync — navigate to sync event, press ENTER to confirm frame"
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, dw, dh + 60)
    cv2.createTrackbar("Frame", WINDOW, 0, total - 1,
                       lambda v: (cur.__setitem__(0, v),
                                  redraw_.__setitem__(0, True)))

    _cf = [None]

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_MOUSEMOVE:
            mx[0] = x; my[0] = y; redraw_[0] = True

    cv2.setMouseCallback(WINDOW, on_mouse)

    while True:
        if redraw_[0]:
            raw = vh.get_frame(cur[0])
            if raw is None:
                raw = raw0
            _cf[0] = raw  # full native frame as loupe source
            disp = cv2.resize(raw, (dw, dh), interpolation=cv2.INTER_LINEAR)

            # highlight both ROIs
            for roi, label in ((roi_a, "A"), (roi_b, "B")):
                rx1 = int(roi["x1"] * pre); ry1 = int(roi["y1"] * pre)
                rx2 = int(roi["x2"] * pre); ry2 = int(roi["y2"] * pre)
                cv2.rectangle(disp, (rx1, ry1), (rx2, ry2), C_SEL, 2)
                put(disp, f"Cam {label}", (rx1 + 4, ry1 + 18), scale=0.5,
                    color=C_SEL)

            # draw loupe FIRST from native
            if 0 <= mx[0] < dw and 0 <= my[0] < dh:
                loupe_[0] = _loupe_hires(disp, _cf[0], mx[0], my[0], pre, dw, dh)
            else:
                loupe_[0] = None

            ts = cur[0] / fps
            mm, ss = divmod(ts, 60)
            put(disp, f"vf={cur[0]}  {int(mm):02d}:{ss:05.2f}",
                (10, 22), scale=0.48, color=(200, 200, 200))
            put(disp, "A/D ±1   [/] ±10   -/= ±100   ENTER=confirm frame   Q=abort",
                (10, dh - 10), scale=0.38, color=C_DIM)
            cv2.imshow(WINDOW, disp)
            cv2.setTrackbarPos("Frame", WINDOW, cur[0])
            redraw_[0] = False

        key = cv2.waitKeyEx(30)
        if key == -1:
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            continue

        if is_enter(key):
            confirmed[0] = True
            break

        nf = nav_keys(key, cur[0], total)
        if nf is not None:
            cur[0] = nf; redraw_[0] = True
            cv2.setTrackbarPos("Frame", WINDOW, cur[0])
            continue

        if (key & 0xFF) == ord('q'):
            break

    vf = cur[0]
    cv2.destroyWindow(WINDOW)
    vh.close()

    if not confirmed[0]:
        raise RuntimeError("Sync step aborted — press ENTER on the sync frame next time.")

    # Ask for MT frame in the terminal after the window closes
    mf_lo, mf_hi = mt.frames[0], mt.frames[-1]
    print(f"\n  Video sync frame confirmed: vf={vf}")
    print(f"  MT data range: {mf_lo} – {mf_hi}  ({len(mt.frames)} frames @ {MT_HZ:.0f} Hz)")
    print(f"  Enter the MT frame number that corresponds to vf={vf}:")
    while True:
        raw_in = input("  MT frame > ").strip()
        if raw_in.lstrip("-").isdigit():
            mf = int(raw_in)
            if mf_lo <= mf <= mf_hi:
                break
            print(f"  [!] {mf} is outside MT range {mf_lo}–{mf_hi}, try again.")
        else:
            print("  [!] Enter an integer.")

    print(f"  Sync: vf={vf}  mt_frame={mf}")
    return {"video_frame": vf, "mt_frame": mf}


# ─────────────────────────────────────────────────────────────────────────────
#  Step 3 & 4: Grid calibration per camera
# ─────────────────────────────────────────────────────────────────────────────

_SGRID_PANEL_W = 300
_SGRID_M   = 12
_SGRID_HDR = 46
_SGRID_FTR = 36


def _draw_sgrid_panel(h: int, ic: int, ir: int,
                      placed_set: set, selected) -> tuple:
    """Left panel for P-mode: ic×ir inner-corner grid."""
    M   = _SGRID_M
    img = np.full((h, _SGRID_PANEL_W, 3), (45, 45, 45), dtype=np.uint8)
    put(img, "GRID — select a corner", (M, 22), scale=0.44, color=C_SEL)
    put(img, "then click it in the video", (M, 36), scale=0.28, color=C_DIM)
    cv2.line(img, (0, _SGRID_HDR - 2), (_SGRID_PANEL_W, _SGRID_HDR - 2),
             (55, 55, 55), 1)
    avail_w = _SGRID_PANEL_W - 2 * M
    avail_h = h - _SGRID_HDR - M - _SGRID_FTR
    if avail_w < ic or avail_h < ir:
        return img, 1.0, 1.0, M, _SGRID_HDR
    cell_w = avail_w / ic
    cell_h = avail_h / ir
    ox, oy = M, _SGRID_HDR
    for c in range(ic + 1):
        x = int(ox + c * cell_w)
        cv2.line(img, (x, oy), (x, oy + int(avail_h)), (62, 62, 62), 1)
    for r in range(ir + 1):
        y = int(oy + r * cell_h)
        cv2.line(img, (ox, y), (ox + int(avail_w), y), (62, 62, 62), 1)
    for c in range(0, ic, 5):
        put(img, str(c), (int(ox + c * cell_w) - 4, oy - 3),
            scale=0.24, color=C_DIM)
    for r in range(0, ir, 5):
        put(img, str(r), (2, int(oy + r * cell_h) + 4),
            scale=0.24, color=C_DIM)
    for c in range(ic):
        for r in range(ir):
            px_ = int(ox + c * cell_w); py_ = int(oy + r * cell_h)
            if selected == (c, r):
                cv2.circle(img, (px_, py_), 5, C_SEL, -1)
                cv2.circle(img, (px_, py_), 6, (255, 255, 255), 1)
            elif (c, r) in placed_set:
                cv2.circle(img, (px_, py_), 4, C_PLACED, -1)
            else:
                cv2.circle(img, (px_, py_), 2, C_DIM, -1)
    # corner orientation labels
    _co = [(0, 0, "TL", 4, 10), (ic-1, 0, "TR", -28, 10),
           (0, ir-1, "BL", 4, -4), (ic-1, ir-1, "BR", -28, -4)]
    for _cc, _cr, _cl, _dx, _dy in _co:
        _cpx = int(ox + _cc * cell_w); _cpy = int(oy + _cr * cell_h)
        put(img, _cl, (_cpx + _dx, _cpy + _dy), scale=0.28, color=(180, 180, 60))
    n = len(placed_set); rdy = n >= 4
    fy = h - _SGRID_FTR + 10
    put(img,
        f"{n} pts  ({'ENTER=calibrate' if rdy else f'need {max(0, 4-n)} more'})",
        (M, fy), scale=0.34, color=C_SEL if rdy else (200, 200, 60))
    put(img, "U=undo  R=clear  ESC=back to nav",
        (M, fy + 16), scale=0.28, color=C_DIM)
    return img, cell_w, cell_h, ox, oy


def _sgrid_panel_hit(px: int, py: int, cell_w: float, cell_h: float,
                     ox: int, oy: int, ic: int, ir: int):
    col = int(round((px - ox) / cell_w))
    row = int(round((py - oy) / cell_h))
    col = max(0, min(ic - 1, col))
    row = max(0, min(ir - 1, row))
    if (abs(px - int(ox + col * cell_w)) > cell_w * 0.55 or
            abs(py - int(oy + row * cell_h)) > cell_h * 0.55):
        return None
    return col, row


def step_grid_cal(video_path: str, roi: dict, cam_label: str) -> dict:
    """
    Grid calibration.

    Navigate with A/D/[/]/-/=.  Auto-detect shows green overlay → ENTER.

    P — Panel mode (board partially outside the frame):
      Grid panel on the left shows all inner corners.
      Click a corner in the panel → it highlights.
      Click that corner's position in the video → places it.
      Repeat for ≥8 corners.
      ENTER → preview full projected dot-sheet.
      ENTER again → calibrate.  ESC → back to placement.
    """
    print(f"\n── Grid Calibration — {cam_label} ─────────────────────────────────────")
    print(f"  Board: {GRID_COLS}×{GRID_ROWS} squares, {GRID_SQUARE_CM} cm/square")
    print(f"  P=panel mode   A/D navigate   Q=abort")

    vh = VideoHandler(video_path)
    total = vh.frame_count

    roi_h = roi["y2"] - roi["y1"]; roi_w = roi["x2"] - roi["x1"]
    dw, dh, dscale = disp_scale(roi_w, roi_h)

    cols = GRID_COLS; rows = GRID_ROWS
    ic = cols - 1; ir = rows - 1
    sq = GRID_SQUARE_CM

    _MIN_PTS = 8   # need >15 residuals for 14-param calibration (FIX_K3)

    cur          = [0]
    mode         = ["nav"]      # "nav" | "panel"
    panel_phase_ = ["place"]    # "place" | "confirm"
    auto_c_      = [None]
    redraw_      = [True]
    mx           = [dw // 2]; my = [dh // 2]
    loupe_       = [None]
    _cf          = [None]
    lock_vf      = [0]
    lock_crop    = [None]
    result       = [None]

    panel_sel_   = [None]   # (col, row) selected in grid panel
    panel_corrs_ = []       # [{"col", "row", "px", "py"}, ...]
    panel_geo_   = [None]   # (cell_w, cell_h, ox, oy)
    panel_proj_  = [None]   # projected corners for confirm phase

    WINDOW = f"Grid Cal {cam_label} — P=panel  ENTER=preview  Q=abort"
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, dw, dh + 60)
    cv2.createTrackbar("Frame", WINDOW, 0, total - 1,
                       lambda v: (cur.__setitem__(0, v),
                                  redraw_.__setitem__(0, True)))

    def _compute_proj():
        if len(panel_corrs_) < 4:
            return None
        src = np.array([[c["col"]*sq, c["row"]*sq] for c in panel_corrs_],
                       dtype=np.float32)
        dst = np.array([[c["px"], c["py"]] for c in panel_corrs_],
                       dtype=np.float32)
        H, _ = cv2.findHomography(src, dst)
        if H is None:
            return None
        all_pts = np.array([[_c*sq, _r*sq]
                            for _r in range(ir) for _c in range(ic)],
                           dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(all_pts, H).reshape(-1, 2)

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_MOUSEMOVE:
            mx[0] = x; my[0] = y; redraw_[0] = True

        if event != cv2.EVENT_LBUTTONDOWN:
            return

        if mode[0] != "panel" or panel_phase_[0] != "place":
            return

        if x < _SGRID_PANEL_W:
            if panel_geo_[0] is None:
                return
            cw, ch, ox, oy = panel_geo_[0]
            rc = _sgrid_panel_hit(x, y, cw, ch, ox, oy, ic, ir)
            if rc is None:
                return
            panel_sel_[0] = rc
            print(f"  Selected col={rc[0]} row={rc[1]} — click it in the video →")
            redraw_[0] = True
        else:
            if panel_sel_[0] is None:
                print("  Select a corner in the LEFT PANEL first.")
                return
            vx_d = float(x - _SGRID_PANEL_W); vy_d = float(y)
            linfo = loupe_[0]
            if linfo is not None:
                lx, ly, lw, lh, x0s, y0s, sc = linfo
                if lx <= vx_d < lx + lw and ly <= vy_d < ly + lh:
                    roi_x = x0s + (vx_d - lx) / sc
                    roi_y = y0s + (vy_d - ly) / sc
                else:
                    roi_x = vx_d / dscale; roi_y = vy_d / dscale
            else:
                roi_x = vx_d / dscale; roi_y = vy_d / dscale
            gray = cv2.cvtColor(lock_crop[0], cv2.COLOR_BGR2GRAY)
            pt   = np.array([[[roi_x, roi_y]]], dtype=np.float32)
            crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
            try:
                ref = cv2.cornerSubPix(gray, pt, (3, 3), (-1, -1), crit)
                rx, ry = float(ref[0, 0, 0]), float(ref[0, 0, 1])
                if (rx - roi_x)**2 + (ry - roi_y)**2 > 4.0**2:
                    rx, ry = roi_x, roi_y
            except cv2.error:
                rx, ry = roi_x, roi_y
            col, row = panel_sel_[0]
            panel_corrs_[:] = [c for c in panel_corrs_
                               if not (c["col"] == col and c["row"] == row)]
            panel_corrs_.append({"col": col, "row": row, "px": rx, "py": ry})
            print(f"  Placed col={col} row={row} → ({rx:.1f},{ry:.1f})")
            nc = col + 1
            panel_sel_[0] = (nc, row) if nc < ic else None
            redraw_[0] = True

    cv2.setMouseCallback(WINDOW, on_mouse)

    while True:
        if redraw_[0]:
            if mode[0] == "nav":
                raw = vh.get_frame(cur[0])
                if raw is None:
                    raw = np.zeros((roi_h, roi_w, 3), dtype=np.uint8)
                crop = crop_roi(raw, roi)
                if crop is None:
                    crop = np.zeros((roi_h, roi_w, 3), dtype=np.uint8)
                _cf[0] = crop.copy()
                lock_vf[0] = cur[0]; lock_crop[0] = crop.copy()
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                auto_c_[0] = _find_corners(gray, cols, rows)
                disp = cv2.resize(crop, (dw, dh), interpolation=cv2.INTER_LANCZOS4)
                if auto_c_[0] is not None:
                    dc = (auto_c_[0] * dscale).astype(np.float32)
                    _draw_grid_overlay(disp, dc, cols, rows, True)
                    put(disp, "Auto-detected — ENTER=mark manually   A=calibrate from auto",
                        (10, 22), scale=0.45, color=(0, 220, 100))
                else:
                    put(disp, "ENTER=mark corners manually   A/D  [/]  -/=  navigate",
                        (10, 22), scale=0.45, color=(200, 200, 200))
                put(disp, f"vf={cur[0]}   ENTER=panel mode   A=auto-cal   Q=abort",
                    (10, dh - 10), scale=0.38, color=C_DIM)
                if 0 <= mx[0] < dw and 0 <= my[0] < dh:
                    loupe_[0] = _loupe_hires(disp, _cf[0], mx[0], my[0], dscale, dw, dh)
                else:
                    loupe_[0] = None
                cv2.imshow(WINDOW, disp)
                cv2.resizeWindow(WINDOW, dw, dh + 60)
                cv2.setTrackbarPos("Frame", WINDOW, cur[0])

            elif mode[0] == "panel" and panel_phase_[0] == "place":
                video = cv2.resize(lock_crop[0], (dw, dh),
                                   interpolation=cv2.INTER_LANCZOS4)
                # live projection overlay when ≥4 pts
                proj = _compute_proj()
                if proj is not None:
                    for (_px, _py) in proj:
                        _dpx = int(round(_px * dscale)); _dpy = int(round(_py * dscale))
                        if 0 <= _dpx < dw and 0 <= _dpy < dh:
                            cv2.circle(video, (_dpx, _dpy), 2, C_PROJ, -1)
                # placed dots on top
                for c in panel_corrs_:
                    dpx = int(round(c["px"] * dscale)); dpy = int(round(c["py"] * dscale))
                    cv2.circle(video, (dpx, dpy), 5, C_PLACED, -1)
                    cv2.circle(video, (dpx, dpy), 5, (255, 255, 255), 1)
                    put(video, f"{c['col']},{c['row']}", (dpx + 6, dpy - 3),
                        scale=0.30, color=(220, 220, 80))
                vmx = mx[0] - _SGRID_PANEL_W
                if 0 <= vmx < dw and 0 <= my[0] < dh:
                    loupe_[0] = _loupe_hires(video, lock_crop[0],
                                             vmx, my[0], dscale, dw, dh)
                else:
                    loupe_[0] = None
                n = len(panel_corrs_); rdy = n >= _MIN_PTS
                sel_txt = (f"col={panel_sel_[0][0]} row={panel_sel_[0][1]}"
                           if panel_sel_[0] else "← click a dot in the grid panel")
                put(video, f"vf={lock_vf[0]}  {n} pts  selected: {sel_txt}",
                    (8, 22), scale=0.42, color=(255, 255, 255))
                hint = ("ENTER=preview projection" if rdy
                        else f"place {_MIN_PTS - n} more pts then ENTER")
                put(video, f"{hint}   U=undo  R=clear  ESC=nav",
                    (8, dh - 10), scale=0.38, color=C_DIM)
                placed = {(c["col"], c["row"]) for c in panel_corrs_}
                panel_img, cw, ch, ox, oy = _draw_sgrid_panel(
                    dh, ic, ir, placed, panel_sel_[0])
                panel_geo_[0] = (cw, ch, ox, oy)
                cv2.imshow(WINDOW, np.hstack([panel_img, video]))
                cv2.resizeWindow(WINDOW, _SGRID_PANEL_W + dw, dh + 60)

            elif mode[0] == "panel" and panel_phase_[0] == "confirm":
                # full-width video with prominent projected grid
                video = cv2.resize(lock_crop[0], (dw, dh),
                                   interpolation=cv2.INTER_LANCZOS4)
                proj = panel_proj_[0]
                if proj is not None:
                    # grid lines between adjacent inner corners
                    for _r in range(ir):
                        for _c in range(ic):
                            idx = _r * ic + _c
                            p0x = int(round(proj[idx][0] * dscale))
                            p0y = int(round(proj[idx][1] * dscale))
                            if _c < ic - 1:
                                p1x = int(round(proj[idx + 1][0] * dscale))
                                p1y = int(round(proj[idx + 1][1] * dscale))
                                if (0 <= p0x < dw and 0 <= p0y < dh and
                                        0 <= p1x < dw and 0 <= p1y < dh):
                                    cv2.line(video, (p0x, p0y), (p1x, p1y),
                                             C_PROJ, 1)
                            if _r < ir - 1:
                                p2x = int(round(proj[idx + ic][0] * dscale))
                                p2y = int(round(proj[idx + ic][1] * dscale))
                                if (0 <= p0x < dw and 0 <= p0y < dh and
                                        0 <= p2x < dw and 0 <= p2y < dh):
                                    cv2.line(video, (p0x, p0y), (p2x, p2y),
                                             C_PROJ, 1)
                # user-placed corners on top of grid lines
                for c in panel_corrs_:
                    dpx = int(round(c["px"] * dscale)); dpy = int(round(c["py"] * dscale))
                    cv2.circle(video, (dpx, dpy), 6, C_PLACED, -1)
                    cv2.circle(video, (dpx, dpy), 7, (255, 255, 255), 1)
                n_lines = (sum(1 for p in proj
                               if 0 <= int(round(p[0]*dscale)) < dw
                               and 0 <= int(round(p[1]*dscale)) < dh)
                           if proj is not None else 0)
                put(video, f"Projected grid: {n_lines} corners in frame",
                    (10, 22), scale=0.48, color=(0, 220, 100))
                # two centred banners stacked
                for _msg, _col, _yoff in [
                    ("ENTER = CALIBRATE",   (0, 220, 100), -34),
                    ("ESC   = BACK TO ADJUST", (180, 180, 60), 8),
                ]:
                    (_tw, _th), _ = cv2.getTextSize(
                        _msg, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
                    _cx = (dw - _tw) // 2
                    _cy = dh // 2 + _yoff
                    cv2.rectangle(video, (_cx - 12, _cy - _th - 8),
                                  (_cx + _tw + 12, _cy + 10), (0, 0, 0), -1)
                    cv2.putText(video, _msg, (_cx, _cy),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, _col, 2,
                                cv2.LINE_AA)
                loupe_[0] = None
                cv2.imshow(WINDOW, video)
                cv2.resizeWindow(WINDOW, dw, dh + 60)

            redraw_[0] = False

        key = cv2.waitKeyEx(30)
        if key == -1:
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            continue

        k8 = key & 0xFF

        if k8 == ord('q'):
            break

        if k8 == 27:  # ESC
            if mode[0] == "panel":
                if panel_phase_[0] == "confirm":
                    panel_phase_[0] = "place"
                    print("  Back to placement.")
                else:
                    mode[0] = "nav"
                    print("  Back to nav mode.")
                redraw_[0] = True; continue
            break

        if k8 == ord('r') and mode[0] == "panel" and panel_phase_[0] == "place":
            panel_corrs_.clear(); panel_sel_[0] = None
            print("  Cleared all placed points.")
            redraw_[0] = True; continue

        if k8 == ord('u') and mode[0] == "panel" and panel_phase_[0] == "place":
            if panel_corrs_:
                c = panel_corrs_.pop()
                panel_sel_[0] = (c["col"], c["row"])
                print(f"  Undo: removed col={c['col']} row={c['row']}")
                redraw_[0] = True
            continue

        # A: auto-calibrate from detected corners (nav only)
        if k8 == ord('a') and mode[0] == "nav" and auto_c_[0] is not None:
            vf_used = cur[0]
            img_pts = auto_c_[0]
            obj = np.array([[c*sq, r*sq, 0.0]
                            for r in range(ir) for c in range(ic)],
                           dtype=np.float32)
            f_init = float(max(roi_w, roi_h))
            K_init = np.array([[f_init, 0., roi_w/2.],
                               [0., f_init, roi_h/2.],
                               [0., 0., 1.]], dtype=np.float64)
            dist_init = np.zeros(5, dtype=np.float64)
            try:
                rms, K, dist, _, _ = cv2.calibrateCamera(
                    [obj], [img_pts.astype(np.float32)], (roi_w, roi_h),
                    K_init.copy(), dist_init.copy(),
                    flags=cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K3,
                )
                dist = dist.flatten()
                fx = float(K[0, 0])
                fov_h = float(np.degrees(2.0 * np.arctan(roi_w / (2.0 * fx))))
                print(f"\n  RMS reprojection error: {rms:.3f} px")
                print(f"  fx={fx:.1f} px   FOV_H={fov_h:.1f}°")
                result[0] = {
                    "camera_matrix": K.tolist(),
                    "dist_coeffs":   dist.tolist(),
                    "reprojection_error": float(rms),
                    "fx": fx, "fov_horizontal_deg": fov_h,
                    "image_size": [roi_w, roi_h],
                    "n_points_used": len(img_pts),
                    "frames_used": [vf_used],
                }
                break
            except cv2.error as e:
                print(f"  [!] calibrateCamera failed: {e}")
            continue

        if is_enter(key):
            img_pts = None; obj = None; vf_used = lock_vf[0]

            if mode[0] == "nav":
                # ENTER always enters panel mode from nav
                lock_vf[0] = cur[0]
                raw = vh.get_frame(cur[0])
                crop = crop_roi(raw, roi) if raw is not None else None
                lock_crop[0] = (crop.copy() if crop is not None
                                else np.zeros((roi_h, roi_w, 3), dtype=np.uint8))
                panel_corrs_.clear(); panel_sel_[0] = None
                panel_geo_[0] = None; panel_proj_[0] = None
                mode[0] = "panel"; panel_phase_[0] = "place"; redraw_[0] = True
                print(f"\n  Panel mode — locked vf={lock_vf[0]}")
                print(f"  1. Click a dot in the LEFT GRID PANEL to select which corner")
                print(f"  2. Click that corner's exact position in the VIDEO (right side)")
                print(f"  Repeat for ≥{_MIN_PTS} corners, then ENTER to preview projection.")
                continue

            elif mode[0] == "panel" and panel_phase_[0] == "place":
                if len(panel_corrs_) < _MIN_PTS:
                    print(f"  Need ≥{_MIN_PTS} points, have {len(panel_corrs_)}")
                    continue
                proj = _compute_proj()
                if proj is None:
                    print("  [!] Projection failed — check placed corners.")
                    continue
                panel_proj_[0] = proj
                panel_phase_[0] = "confirm"
                n_vis = sum(1 for p in proj
                            if 0 <= int(round(p[0]*dscale)) < dw
                            and 0 <= int(round(p[1]*dscale)) < dh)
                print(f"  Projection: {n_vis} dots in frame — ENTER to calibrate, ESC to adjust")
                redraw_[0] = True; continue

            elif mode[0] == "panel" and panel_phase_[0] == "confirm":
                img_pts = np.array([[c["px"], c["py"]] for c in panel_corrs_],
                                   dtype=np.float32)
                obj = np.array([[c["col"]*sq, c["row"]*sq, 0.0]
                                for c in panel_corrs_], dtype=np.float32)
            else:
                continue

            if len(obj) != len(img_pts):
                print(f"  [!] Mismatch: {len(obj)} obj vs {len(img_pts)} img")
                continue

            f_init = float(max(roi_w, roi_h))
            K_init = np.array([[f_init, 0., roi_w/2.],
                               [0., f_init, roi_h/2.],
                               [0., 0., 1.]], dtype=np.float64)
            dist_init = np.zeros(5, dtype=np.float64)
            try:
                rms, K, dist, _, _ = cv2.calibrateCamera(
                    [obj], [img_pts.astype(np.float32)], (roi_w, roi_h),
                    K_init.copy(), dist_init.copy(),
                    flags=cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K3,
                )
            except cv2.error as e:
                print(f"  [!] calibrateCamera failed: {e}")
                continue

            dist = dist.flatten()
            fx = float(K[0, 0])
            fov_h = float(np.degrees(2.0 * np.arctan(roi_w / (2.0 * fx))))
            print(f"\n  RMS reprojection error: {rms:.3f} px")
            print(f"  fx={fx:.1f} px   FOV_H={fov_h:.1f}°")
            print(f"  dist: {dist}")
            result[0] = {
                "camera_matrix": K.tolist(),
                "dist_coeffs":   dist.tolist(),
                "reprojection_error": float(rms),
                "fx":  fx,
                "fov_horizontal_deg": fov_h,
                "image_size": [roi_w, roi_h],
                "n_points_used": len(img_pts),
                "frames_used": [vf_used],
            }
            break

        if mode[0] == "nav":
            nf = nav_keys(key, cur[0], total)
            if nf is not None:
                cur[0] = nf; redraw_[0] = True
                cv2.setTrackbarPos("Frame", WINDOW, cur[0])

    cv2.destroyWindow(WINDOW)
    vh.close()

    if result[0] is None:
        raise RuntimeError(f"Grid calibration for {cam_label} was not completed.")
    return result[0]


# ─────────────────────────────────────────────────────────────────────────────
#  Step 5 & 6: Multi-frame pose BA per camera
# ─────────────────────────────────────────────────────────────────────────────

def step_pose_ba(video_path: str, mt_path: str,
                 roi: dict, sync: dict, intrinsics: dict,
                 cam_label: str) -> dict:
    """
    Multi-frame correspondence collection + PnP solve.

    Modes:
      nav  — navigate freely
      pick — click to place a correspondence for the selected sensor
      review — show reprojected dots, inspect residuals

    Keys (nav/pick):
      A/D/[/]/-/= navigate
      F = lock current frame and enter pick mode
      (in pick mode) click sensor position → auto-advances to next sensor
      ENTER (in nav) = solve with current corrs
      D (sensor panel) = delete last corr for sensor
      R = redo all corrs (clear and restart)
      L = toggle labels
      Q/ESC = quit

    Returns pose dict:
    {rvec, tvec, reprojection_error, n_points, n_frames, correspondences}
    """
    print(f"\n── Pose BA — {cam_label} ─────────────────────────────────────────────")
    print("  F=lock frame.  Click sensor in panel to select, then click in image.")
    print("  U=undo last.  R=clear all.  ENTER=solve.  L=labels.  Q=quit.")

    mt   = MTData.from_file(mt_path)
    vh   = VideoHandler(video_path)
    fps  = vh.fps
    total = vh.frame_count

    K    = np.array(intrinsics["camera_matrix"], dtype=np.float64)
    dist = np.array(intrinsics["dist_coeffs"],   dtype=np.float64).flatten()

    roi_h = roi["y2"] - roi["y1"]; roi_w = roi["x2"] - roi["x1"]
    dw, dh, dscale = disp_scale(roi_w, roi_h)

    # panel on the right
    PANEL_W = 260
    total_w = dw + PANEL_W

    WINDOW = f"Pose BA {cam_label} — F=lock  ENTER=solve  L=labels  Q=quit"
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, total_w, dh + 60)

    cur       = [max(0, sync.get("video_frame", 0))]
    mode      = ["nav"]    # nav / pick / review
    locked_vf = [cur[0]]

    corrs       : list[dict] = []
    active_sid  = [None]    # sensor currently selected for placement
    show_labels = [True]
    redraw_     = [True]
    mx          = [dw // 2]; my = [dh // 2]
    loupe_      = [None]
    _cf         = [None]
    pose_res    = [None]
    _r_armed_   = [False]   # True after first R press; second R confirms clear-all

    panel_scroll = [0]          # rows scrolled in sensor panel
    _panel_rows  = [{}]         # {sid: (y_top, y_bot)} in composite image coords

    ROW_H = 18
    sids_available = [s for s in mt.sensors_present() if s not in TERM_SENSOR_IDS]

    cv2.createTrackbar("Frame", WINDOW, cur[0], total - 1,
                       lambda v: (cur.__setitem__(0, v),
                                  redraw_.__setitem__(0, True)))

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_MOUSEMOVE:
            mx[0] = x; my[0] = y; redraw_[0] = True

        # panel scroll via mouse wheel anywhere in panel column
        if event == cv2.EVENT_MOUSEWHEEL and x >= dw:
            panel_scroll[0] = max(0, panel_scroll[0] + (-1 if flags > 0 else 1))
            redraw_[0] = True; return

        if event == cv2.EVENT_LBUTTONDOWN:
            # panel click → select sensor
            if x >= dw:
                for sid, (yt, yb) in _panel_rows[0].items():
                    if yt <= y < yb:
                        active_sid[0] = sid
                        if mode[0] == "nav":
                            locked_vf[0] = cur[0]
                            mode[0] = "pick"
                        redraw_[0] = True
                        return
                return
            # image click → place active sensor
            if mode[0] == "pick" and active_sid[0] is not None:
                linfo = loupe_[0]
                if linfo is not None:
                    lx, ly, lw, lh, x0s, y0s, sc = linfo
                    if lx <= x < lx + lw and ly <= y < ly + lh:
                        _place_corr(x0s + (x - lx) / sc, y0s + (y - ly) / sc)
                        return
                _place_corr(x / dscale, y / dscale)

    def _place_corr(src_x: float, src_y: float):
        sid = active_sid[0]
        vf  = locked_vf[0]
        mf_raw = _mt_frame_for(vf, sync, fps)
        mf = _closest_mt_frame(mt, mf_raw)
        frame_poses = mt.get_frame(mf)
        if sid not in frame_poses:
            print(f"  [!] S{sid} not in MT frame {mf}")
            return
        pose = frame_poses[sid]
        corrs.append({
            "sensor_id": sid,
            "px": float(src_x),
            "py": float(src_y),
            "video_frame": vf,
            "mt_frame": mf,
            "mt_x": float(pose.x),
            "mt_y": float(pose.y),
            "mt_z": float(pose.z),
        })
        print(f"  [+] S{sid} vf={vf} mf={mf}  pos=({src_x:.1f},{src_y:.1f})")
        active_sid[0] = None   # wait for next panel click
        redraw_[0] = True

    cv2.setMouseCallback(WINDOW, on_mouse)

    def _get_proj():
        if pose_res[0] is None:
            return None, None
        rv, tv, _, _ = pose_res[0]
        vf = cur[0]
        mf_raw = _mt_frame_for(vf, sync, fps)
        mf = _closest_mt_frame(mt, mf_raw)
        try:
            all_poses = mt.get_frame(mf)
        except KeyError:
            return None, None
        return _project_all(all_poses, K, dist, rv, tv), mf

    while True:
        if redraw_[0]:
            raw = vh.get_frame(cur[0])
            if raw is None:
                raw = vh.get_frame(0)
            if raw is None:
                raw = np.zeros((roi_h, roi_w, 3), dtype=np.uint8)
            crop = crop_roi(raw, roi)
            if crop is None:
                crop = np.zeros((roi_h, roi_w, 3), dtype=np.uint8)
            _cf[0] = crop.copy()

            proj, mf_cur = _get_proj()
            # draw loupe FIRST (native source)
            if mode[0] in ("nav", "pick"):
                disp = cv2.resize(crop, (dw, dh), interpolation=cv2.INTER_LINEAR)
                if 0 <= mx[0] < dw and 0 <= my[0] < dh:
                    loupe_[0] = _loupe_hires(disp, _cf[0], mx[0], my[0],
                                             dscale, dw, dh)
                else:
                    loupe_[0] = None
            elif mode[0] == "review":
                disp = cv2.resize(crop, (dw, dh), interpolation=cv2.INTER_LINEAR)
                if 0 <= mx[0] < dw and 0 <= my[0] < dh:
                    loupe_[0] = _loupe_hires(disp, _cf[0], mx[0], my[0],
                                             dscale, dw, dh)
                else:
                    loupe_[0] = None

            # annotate dots ON TOP of loupe
            cur_vf_corrs = [c for c in corrs if c["video_frame"] == cur[0]]
            disp = _annotate(disp, cur_vf_corrs, proj, dscale, show_labels[0])

            # mode header
            ts = cur[0] / fps
            mm, ss = divmod(ts, 60); mm = int(mm)
            if mode[0] == "nav":
                hdr = f"NAV  vf={cur[0]}  {mm:02d}:{ss:05.2f}  " \
                      f"corrs={len(corrs)}  F=lock  ENTER=solve"
            elif mode[0] == "pick":
                sid_txt = (f"S{active_sid[0]} {SENSOR_LABELS.get(active_sid[0],'')} — click in image"
                           if active_sid[0] else "← select sensor in panel")
                hdr = f"PICK  vf={locked_vf[0]}   {sid_txt}"
            else:
                err = pose_res[0][2] if pose_res[0] else 0
                hdr = f"REVIEW  err={err:.2f}px  L=labels  ENTER=done"
            put(disp, hdr, (10, 22), scale=0.45, color=C_SEL
                if mode[0] == "pick" else (200, 200, 200))

            if mode[0] == "pick":
                # warn when trackbar has drifted away from locked frame
                if cur[0] != locked_vf[0]:
                    put(disp, f"[LOCKED to vf={locked_vf[0]} — scroll drift ignored]",
                        (10, 46), scale=0.38, color=(0, 120, 255))
                foot = ("U=undo  R=clear-all(x2)  ESC=back to nav  ENTER=solve"
                        if not active_sid[0]
                        else "U=undo  R=clear-all(x2)  ESC=cancel  ENTER=solve")
                put(disp, foot, (10, dh - 12), scale=0.40, color=C_DIM)

            # build sensor panel with scroll + clickable rows
            panel = np.full((dh, PANEL_W, 3), (35, 35, 35), dtype=np.uint8)
            put(panel, "Sensors — click to select", (6, 16),
                scale=0.36, color=(190, 190, 190))
            corr_sids = {c["sensor_id"] for c in corrs}
            n_frames_used = len({c["video_frame"] for c in corrs})
            hdr_h = 22
            max_vis = (dh - hdr_h - 20) // ROW_H
            max_scroll = max(0, len(sids_available) - max_vis)
            panel_scroll[0] = max(0, min(panel_scroll[0], max_scroll))
            visible = sids_available[panel_scroll[0]: panel_scroll[0] + max_vis]
            row_map = {}
            y_row = hdr_h + ROW_H
            for sid in visible:
                cnt = sum(1 for c in corrs if c["sensor_id"] == sid)
                lbl = SENSOR_LABELS.get(sid, f"S{sid}")
                txt = f"S{sid:02d} {lbl[:22]}"
                if cnt:
                    txt += f" ({cnt})"
                yt = y_row - ROW_H + 2; yb = y_row + 2
                if sid == active_sid[0]:
                    cv2.rectangle(panel, (2, yt), (PANEL_W - 2, yb),
                                  (40, 80, 40), -1)
                    color = C_SEL
                elif sid in corr_sids:
                    color = C_PLACED
                else:
                    color = C_DIM
                put(panel, txt, (6, y_row), scale=0.36, color=color)
                row_map[sid] = (dh - dh + yt, dh - dh + yb)  # panel-local
                y_row += ROW_H
            # store in composite coords (panel starts at x=dw, y same)
            _panel_rows[0] = row_map
            if panel_scroll[0] > 0:
                put(panel, "^ scroll", (6, hdr_h + 4), scale=0.30, color=C_DIM)
            if panel_scroll[0] < max_scroll:
                put(panel, "v scroll", (6, dh - 20), scale=0.30, color=C_DIM)
            put(panel, f"{len(corrs)} pts / {n_frames_used} fr",
                (6, dh - 8), scale=0.34, color=(140, 140, 140))
            full = np.hstack([disp, panel])
            cv2.imshow(WINDOW, full)
            cv2.setTrackbarPos("Frame", WINDOW, cur[0])
            redraw_[0] = False

        key = cv2.waitKeyEx(30)
        if key == -1:
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            continue

        k8 = key & 0xFF

        # quit
        if k8 in (ord('q'), 27):
            break

        # toggle labels
        if k8 == ord('l'):
            show_labels[0] = not show_labels[0]; redraw_[0] = True; continue

        # R: clear all — requires two consecutive presses to avoid accidents
        if k8 == ord('r') and mode[0] in ("nav", "pick"):
            if _r_armed_[0]:
                corrs.clear(); pose_res[0] = None
                mode[0] = "nav"; _r_armed_[0] = False; redraw_[0] = True
                print("  [clear] All correspondences cleared.")
            else:
                _r_armed_[0] = True
                print("  [clear] Press R again to clear ALL correspondences.")
            continue
        _r_armed_[0] = False   # any other key disarms

        # navigation
        nf = nav_keys(key, cur[0], total)
        if nf is not None and mode[0] in ("nav", "review"):
            cur[0] = nf; redraw_[0] = True
            cv2.setTrackbarPos("Frame", WINDOW, cur[0])
            continue

        # F = lock frame and enter pick mode (panel click selects which sensor)
        if k8 == ord('f') and mode[0] == "nav":
            locked_vf[0] = cur[0]
            mode[0] = "pick"; active_sid[0] = None
            redraw_[0] = True
            print(f"  Locked to vf={locked_vf[0]} — click a sensor in the panel.")
            continue

        # ESC/backspace in pick mode = back to nav
        if mode[0] == "pick" and k8 in (27, 8):
            mode[0] = "nav"; active_sid[0] = None
            redraw_[0] = True; continue

        # U = undo last correspondence
        if k8 == ord('u') and corrs:
            removed = corrs.pop()
            pose_res[0] = None
            print(f"  [undo] Removed S{removed['sensor_id']} "
                  f"vf={removed['video_frame']} ({removed['px']:.1f},{removed['py']:.1f})")
            redraw_[0] = True; continue

        # ENTER = solve (nav or pick mode) or done (review mode)
        if is_enter(key):
            if mode[0] == "review":
                mode[0] = "nav"; redraw_[0] = True; continue
            if mode[0] in ("nav", "pick"):
                if len(corrs) < 4:
                    print(f"  [!] Need ≥4 correspondences, have {len(corrs)}")
                    continue
                p3 = np.array([[c["mt_x"], c["mt_y"], c["mt_z"]] for c in corrs],
                               dtype=np.float32)
                p2 = np.array([[c["px"],   c["py"]]   for c in corrs],
                               dtype=np.float32)
                res = _pnp_once(p3, p2, K, dist)
                if res is None:
                    print("  [!] PnP solve failed.")
                    continue
                rv, tv, mean_err, residuals = res
                pose_res[0] = (rv, tv, mean_err, residuals)
                # attach residuals back to corrs
                for i, c in enumerate(corrs):
                    c["residual_px"] = residuals[i]
                print(f"\n  PnP solved: mean reprojection = {mean_err:.3f} px")
                _spread_report(corrs)
                _print_residuals(corrs)
                mode[0] = "review"; redraw_[0] = True
                continue

    cv2.destroyWindow(WINDOW)
    vh.close()

    if pose_res[0] is None:
        raise RuntimeError(f"Pose BA for {cam_label} was not completed.")

    rv, tv, mean_err, residuals = pose_res[0]
    return {
        "rvec": rv.flatten().tolist(),
        "tvec": tv.flatten().tolist(),
        "reprojection_error": float(mean_err),
        "n_points": len(corrs),
        "n_frames": len({c["video_frame"] for c in corrs}),
        "correspondences": corrs,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Main orchestrator
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--video", required=True, help="Path to video file")
    parser.add_argument("--mt",    required=True, help="Path to MT .txt file")
    parser.add_argument("--session", default=SESSION_FILE,
                        help=f"Session file (default: {SESSION_FILE})")
    parser.add_argument("--redo", nargs="*", default=[],
                        choices=["roi", "sync", "intrinsics_a", "intrinsics_b",
                                 "pose_a", "pose_b"],
                        help="Redo specific steps")
    args = parser.parse_args()

    redo = set(args.redo or [])
    sess_path = args.session
    sess = _load_session(sess_path)

    # If a non-empty session exists and no --redo was given, ask what to do
    if sess and not redo:
        done = [k for k in ["roi", "sync", "intrinsics_a", "intrinsics_b",
                             "pose_a", "pose_b"] if k in sess]
        print(f"\n  Found existing session: {sess_path}")
        print(f"  Completed steps: {', '.join(done) if done else '(none)'}")
        print(f"  Options:")
        print(f"    ENTER  — continue from where you left off")
        print(f"    r      — start completely fresh (deletes session)")
        print(f"    q      — quit")
        while True:
            choice = input("  > ").strip().lower()
            if choice in ("", "\r", "\n"):
                print("  Continuing from last progress.")
                break
            if choice == "r":
                sess.clear()
                print("  Starting fresh.")
                break
            if choice == "q":
                sys.exit(0)

    def _needs(key: str) -> bool:
        return key in redo or key not in sess

    def _cascade_from(key: str):
        """When key is redone, invalidate all downstream steps."""
        order = ["roi", "sync", "intrinsics_a", "intrinsics_b", "pose_a", "pose_b"]
        idx = order.index(key) if key in order else -1
        for k in order[idx + 1:]:
            sess.pop(k, None)

    # ── Step 1: ROI ──────────────────────────────────────────────────────────
    if _needs("roi"):
        roi_a, roi_b = step_roi_two(args.video)
        sess["roi"] = {"a": roi_a, "b": roi_b}
        _cascade_from("roi")
        _save_session(sess, sess_path)
    else:
        roi_a = sess["roi"]["a"]
        roi_b = sess["roi"]["b"]
        print(f"  [skip] ROI A: {roi_a}")
        print(f"  [skip] ROI B: {roi_b}")

    # ── Step 2: Sync ─────────────────────────────────────────────────────────
    if _needs("sync"):
        sync = step_sync(args.video, args.mt, roi_a, roi_b)
        sess["sync"] = sync
        _cascade_from("sync")
        _save_session(sess, sess_path)
    else:
        sync = sess["sync"]
        print(f"  [skip] Sync vf={sync['video_frame']}  mf={sync['mt_frame']}")

    # ── Step 3: Grid calibration Camera A ────────────────────────────────────
    if _needs("intrinsics_a"):
        intrinsics_a = step_grid_cal(args.video, roi_a, "Camera A")
        sess["intrinsics_a"] = intrinsics_a
        _cascade_from("intrinsics_a")
        _save_session(sess, sess_path)
    else:
        intrinsics_a = sess["intrinsics_a"]
        print(f"  [skip] Intrinsics A: fx={intrinsics_a['fx']:.1f} px  "
              f"err={intrinsics_a['reprojection_error']:.3f} px")

    # ── Step 4: Grid calibration Camera B ────────────────────────────────────
    if _needs("intrinsics_b"):
        intrinsics_b = step_grid_cal(args.video, roi_b, "Camera B")
        sess["intrinsics_b"] = intrinsics_b
        _cascade_from("intrinsics_b")
        _save_session(sess, sess_path)
    else:
        intrinsics_b = sess["intrinsics_b"]
        print(f"  [skip] Intrinsics B: fx={intrinsics_b['fx']:.1f} px  "
              f"err={intrinsics_b['reprojection_error']:.3f} px")

    # ── Step 5: Pose BA Camera A ──────────────────────────────────────────────
    if _needs("pose_a"):
        pose_a = step_pose_ba(args.video, args.mt,
                              roi_a, sync, intrinsics_a, "Camera A")
        sess["pose_a"] = pose_a
        _cascade_from("pose_a")
        _save_session(sess, sess_path)
    else:
        pose_a = sess["pose_a"]
        print(f"  [skip] Pose A: err={pose_a['reprojection_error']:.3f} px  "
              f"n={pose_a['n_points']} pts / {pose_a['n_frames']} frames")

    # ── Step 6: Pose BA Camera B ──────────────────────────────────────────────
    if _needs("pose_b"):
        pose_b = step_pose_ba(args.video, args.mt,
                              roi_b, sync, intrinsics_b, "Camera B")
        sess["pose_b"] = pose_b
        _cascade_from("pose_b")
        _save_session(sess, sess_path)
    else:
        pose_b = sess["pose_b"]
        print(f"  [skip] Pose B: err={pose_b['reprojection_error']:.3f} px  "
              f"n={pose_b['n_points']} pts / {pose_b['n_frames']} frames")

    # ── Triangulation cross-check ────────────────────────────────────────────
    cam_a = _build_cam(intrinsics_a, pose_a)
    cam_b = _build_cam(intrinsics_b, pose_b)

    corrs_a_tri = _collapse_for_tri(pose_a["correspondences"])
    corrs_b_tri = _collapse_for_tri(pose_b["correspondences"])

    try:
        tri_results = stereo_triangulate.check_all(corrs_a_tri, corrs_b_tri,
                                                    cam_a, cam_b)
        stereo_triangulate.print_report(tri_results, cam_a, cam_b)
    except Exception as e:
        print(f"\n  [!] Triangulation check failed: {e}")

    # ── Stereo playback overlay ──────────────────────────────────────────────
    try:
        stereo_overlay.run_playback(
            video_path=args.video,
            mt_path=args.mt,
            roi_a=roi_a,
            roi_b=roi_b,
            sync=sync,
            cam_a=cam_a,
            cam_b=cam_b,
        )
    except Exception as e:
        print(f"\n  [!] Overlay failed: {e}")
        raise


if __name__ == "__main__":
    main()
