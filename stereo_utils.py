"""
stereo_utils.py — Shared UI and math helpers for the stereo overlay pipeline.

Imported by stereo_calibrate.py and stereo_overlay.py.
Not intended for direct use.
"""

from __future__ import annotations

import cv2
import numpy as np
from mt_loader import SENSOR_LABELS

# ── display geometry ───────────────────────────────────────────────────────────

MIN_DISP_W = 1200
FOV_MIN_DEG = 20.0
FOV_MAX_DEG = 130.0

# ── key codes (macOS cv2.waitKeyEx) ───────────────────────────────────────────

_KEY_LEFT  = 2424832
_KEY_RIGHT = 2555904
_KEY_UP    = 2490368
_KEY_DOWN  = 2621440

# ── palette ───────────────────────────────────────────────────────────────────

C_BG_PANEL  = (45,  45,  45)
C_BG_SEL    = (25,  85,  45)
C_BG_PLACED = (20,  50,  80)
C_SEL       = (80,  255, 130)
C_PLACED    = (255, 190,  60)
C_PROJ      = (0,   220, 255)
C_TEXT      = (220, 220, 220)
C_DIM       = (130, 130, 130)

# Term manikin sensors excluded from overlay and calibration picker
TERM_SENSOR_IDS = {6, 7, 8}


# ── text helper ───────────────────────────────────────────────────────────────

def put(img, text, xy, scale=0.52, color=C_TEXT, thick=1):
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX,
                scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thick, cv2.LINE_AA)


def is_enter(key: int) -> bool:
    return key in (10, 13) or (key & 0xFF) in (10, 13)


def nav_keys(key: int, cur: int, total: int) -> int | None:
    """Return new frame index if a nav key was pressed, else None."""
    k8 = key & 0xFF
    if key in (_KEY_LEFT,)  or k8 == ord('a'): return max(0, cur - 1)
    if key in (_KEY_RIGHT,) or k8 == ord('d'): return min(total - 1, cur + 1)
    if k8 == ord('['): return max(0, cur - 10)
    if k8 == ord(']'): return min(total - 1, cur + 10)
    if k8 == ord('-'): return max(0, cur - 100)
    if k8 == ord('='): return min(total - 1, cur + 100)
    return None


# ── ROI / display helpers ─────────────────────────────────────────────────────

def crop_roi(frame: np.ndarray | None, roi: dict | None) -> np.ndarray | None:
    if frame is None or roi is None:
        return frame
    return frame[roi["y1"]:roi["y2"], roi["x1"]:roi["x2"]]


def disp_scale_for(roi_w: int, roi_h: int,
                   min_w: int = MIN_DISP_W) -> tuple[int, int, float]:
    """Return (display_w, display_h, scale) so display is at least min_w wide."""
    scale = max(1.0, min_w / roi_w)
    return int(roi_w * scale), int(roi_h * scale), scale


# ── estimated intrinsics ──────────────────────────────────────────────────────

def estimate_K(rw: int, rh: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Estimate camera intrinsics from ROI size.  fx = fy = max(rw, rh),
    principal point at centre, zero distortion.

    Warns if the implied horizontal FOV falls outside [FOV_MIN, FOV_MAX].
    """
    f = float(max(rw, rh))
    K = np.array([[f,   0., rw / 2.],
                  [0.,  f,  rh / 2.],
                  [0.,  0., 1.     ]], dtype=np.float64)
    dist = np.zeros(5, dtype=np.float64)
    fov_h = float(np.degrees(2.0 * np.arctan(rw / (2.0 * f))))
    if not (FOV_MIN_DEG <= fov_h <= FOV_MAX_DEG):
        print(f"  [!] Estimated horizontal FOV = {fov_h:.1f}° is outside "
              f"[{FOV_MIN_DEG:.0f}°–{FOV_MAX_DEG:.0f}°].")
        print("      Intrinsics may be unreliable for triangulation accuracy.")
    return K, dist


# ── PnP helper ────────────────────────────────────────────────────────────────

def _pnp_once(p3: np.ndarray, p2: np.ndarray,
              K: np.ndarray, dist: np.ndarray):
    """Solve PnP + LM refinement. Returns (rv, tv, mean_reprojection_err) or None."""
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
    err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - p2, axis=1)))
    return rv, tv, err


# ── sensor projection ─────────────────────────────────────────────────────────

def _project_all(poses: dict, K, dist, rvec, tvec) -> dict:
    """
    Project all non-Term sensors from a pose dict.
    Returns {sensor_id: (px, py)} in ROI-native pixel coordinates.
    """
    out = {}
    for sid, pose in poses.items():
        if sid in TERM_SENSOR_IDS:
            continue
        pt = np.array([[[pose.x, pose.y, pose.z]]], dtype=np.float64)
        p2, _ = cv2.projectPoints(pt, rvec, tvec, K, dist)
        out[sid] = (int(round(p2[0, 0, 0])), int(round(p2[0, 0, 1])))
    return out


# ── frame annotator ───────────────────────────────────────────────────────────

def _annotate(frame: np.ndarray, corrs: list[dict], projected: dict | None,
              scale: float, show_labels: bool = True) -> np.ndarray:
    """
    Draw projected (cyan) dots and clicked (yellow) dots with error lines.
    Labels use overlap-aware placement.

    corrs    — list of {"sensor_id", "px", "py"} in ROI-native coords
    projected — {sensor_id: (px, py)} in ROI-native coords
    scale     — display scale factor (ROI-native → display pixels)
    """
    img    = frame.copy()
    ih, iw = img.shape[:2]
    DOT_R  = 4

    _boxes: list[tuple] = []

    def _place_label(txt, ax, ay, color, sc=0.38):
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, sc, 1)
        PAD = 2
        off = DOT_R + 4

        def box(lx, ly):
            return (lx - PAD, ly - th - PAD, lx + tw + PAD, ly + PAD)

        def clashes(b):
            return any(not (b[2] < p[0] or b[0] > p[2] or
                            b[3] < p[1] or b[1] > p[3]) for p in _boxes)

        def ok(lx, ly):
            return 0 <= lx and lx + tw < iw and ly - th >= 0 and ly < ih

        candidates = [
            (ax + off,           ay),
            (ax + off,           ay + th + 4),
            (ax + off,           ay - th - 4),
            (ax - tw - off,      ay),
            (ax - tw - off,      ay + th + 4),
            (ax - tw - off,      ay - th - 4),
            (ax + off + 18,      ay),
            (ax - tw - off - 18, ay),
        ]
        chosen = next(((lx, ly) for lx, ly in candidates
                       if ok(lx, ly) and not clashes(box(lx, ly))), candidates[0])
        lx, ly = chosen
        _boxes.append(box(lx, ly))
        def_lx, def_ly = candidates[0]
        if abs(lx - def_lx) > 8 or abs(ly - def_ly) > 8:
            cv2.line(img, (ax, ay), (lx, ly + th // 2), color, 1)
        put(img, txt, (lx, ly), scale=sc, color=color)

    # build per-corr projected lookup for error lines
    proj_for_corr = {}
    if projected and corrs:
        for c in corrs:
            sid = c["sensor_id"]
            if sid in projected:
                proj_for_corr[sid] = projected[sid]

    # cyan projected dots
    if projected:
        for sid, (px, py) in projected.items():
            dpx, dpy = int(px * scale), int(py * scale)
            if 0 <= dpx < iw and 0 <= dpy < ih:
                cv2.circle(img, (dpx, dpy), DOT_R, C_PROJ, 2)
                if show_labels:
                    _place_label(f"S{sid}", dpx, dpy, C_PROJ, sc=0.38)

    # error lines + per-point error text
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

    # yellow clicked dots
    for c in corrs:
        dpx, dpy = int(c["px"] * scale), int(c["py"] * scale)
        cv2.circle(img, (dpx, dpy), DOT_R, C_PLACED, -1)
        cv2.circle(img, (dpx, dpy), DOT_R, (255, 255, 255), 1)
        if show_labels:
            _place_label(f"S{c['sensor_id']}", dpx, dpy, C_PLACED, sc=0.42)

    return img


# ── magnifier loupe ───────────────────────────────────────────────────────────

def _draw_loupe(img: np.ndarray, mx: int, my: int, dw: int, dh: int):
    """Draw a 4× magnifier inset at the opposite corner from the cursor."""
    r  = 55
    x0, y0 = max(0, mx - r), max(0, my - r)
    x1, y1 = min(dw, mx + r), min(dh, my + r)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return
    patch = img[y0:y1, x0:x1]
    lupe  = cv2.resize(patch, ((x1 - x0) * 4, (y1 - y0) * 4),
                       interpolation=cv2.INTER_LINEAR)
    lh, lw = lupe.shape[:2]
    lx = (dw - lw - 6) if mx < dw // 2 else 6
    ly = (dh - lh - 6) if my < dh // 2 else 6
    if lx < 0 or ly < 0 or lx + lw > dw or ly + lh > dh:
        return
    img[ly:ly + lh, lx:lx + lw] = lupe
    cv2.rectangle(img, (lx, ly), (lx + lw - 1, ly + lh - 1), (0, 255, 120), 2)
    cx_l = lx + (mx - x0) * 4
    cy_l = ly + (my - y0) * 4
    cv2.line(img, (cx_l - 12, cy_l), (cx_l + 12, cy_l), (0, 255, 120), 1)
    cv2.line(img, (cx_l, cy_l - 12), (cx_l, cy_l + 12), (0, 255, 120), 1)
