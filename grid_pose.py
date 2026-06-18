#!/usr/bin/env python3
"""
grid_pose.py — Use printed grid intersections as PnP correspondences (CPU-only).

Requires:
  intrinsics.json   (from intrinsics_from_grid.py)
  session.json      (ROI + sync from main.py steps 1–2)

Workflow:
  nav    — scroll to calibration frame; click video to lock
  seed   — click 4+ grid intersections on video, assign each via grid panel
  detect — auto-detect all corners; ENTER to solve PnP
  ab     — compare grid-pose (cyan) vs hand-clicked (orange) overlays; ENTER accept
  nudge  — per-sensor 3D anatomy offset; Y to save

Usage:
  python3 grid_pose.py test.mp4 "OMSNI 24 MT.txt" --session session.json
"""

import argparse, json, random, sys, traceback
import numpy as np
import cv2
from pathlib import Path

from video_handler import VideoHandler
from mt_loader     import MTData, SENSOR_LABELS

# ─────────────────────────────────────────────────────────────────────────────
WINDOW   = "GridPose"
MAX_W    = 1220
PANEL_W  = 320
GRID_PAD = 16
DOT_R    = 6
TERM_IDS = {6, 7, 8}

# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def _put(img, text, pos, scale=0.45, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thick, cv2.LINE_AA)


def _crop_roi(frame, roi):
    return frame[roi["y1"]:roi["y2"], roi["x1"]:roi["x2"]]


def _to_disp(frame, max_w=MAX_W):
    h, w = frame.shape[:2]
    if w > max_w:
        s = max_w / w
        frame = cv2.resize(frame, (max_w, int(h * s)), interpolation=cv2.INTER_AREA)
    return frame


def _is_enter(key):
    return (key & 0xFF) in (13, 10)


def _nav_delta(key, cur, total):
    k8  = key & 0xFF
    k32 = key & 0xFFFF
    if k8  in (ord('a'), ord('A')) or k32 == 0xFF51: return max(0, cur - 1)
    if k8  in (ord('d'), ord('D')) or k32 == 0xFF53: return min(total - 1, cur + 1)
    if k8  == ord('['):  return max(0, cur - 10)
    if k8  == ord(']'):  return min(total - 1, cur + 10)
    if k8  == ord('-'):  return max(0, cur - 100)
    if k8  in (ord('='), ord('+')): return min(total - 1, cur + 100)
    return None


def _load_session(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else {}


def _save_session(path, data):
    Path(path).write_text(json.dumps(data, indent=2))
    print(f"  Saved → {Path(path).resolve()}")


# ─────────────────────────────────────────────────────────────────────────────
# PnP helpers
# ─────────────────────────────────────────────────────────────────────────────

def _pnp_once(p3, p2, K, dist):
    if len(p3) < 4:
        return None
    flags = cv2.SOLVEPNP_SQPNP if len(p3) < 6 else cv2.SOLVEPNP_ITERATIVE
    ok, rv, tv = cv2.solvePnP(p3, p2, K, dist, flags=flags)
    if not ok:
        return None
    rv, tv = cv2.solvePnPRefineLM(p3, p2, K, dist, rv, tv)
    proj, _ = cv2.projectPoints(p3, rv, tv, K, dist)
    err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - p2, axis=1)))
    return rv, tv, err


def _solve_grid_pose(corrs, K, dist, sq_cm):
    """corrs: list of {"col","row","px","py"}. Returns result dict or None."""
    n = len(corrs)
    if n < 4:
        return None
    p3 = np.array([[c["col"] * sq_cm, c["row"] * sq_cm, 0.0] for c in corrs], np.float64)
    p2 = np.array([[c["px"], c["py"]] for c in corrs], np.float64)

    n_test = max(1, round(n * 0.30))
    te_idx = sorted(random.sample(range(n), n_test))
    tr_idx = [i for i in range(n) if i not in set(te_idx)]

    res_tr = _pnp_once(p3[tr_idx], p2[tr_idx], K, dist)
    if res_tr is None:
        return None
    rv_tr, tv_tr, _ = res_tr

    proj_te, _ = cv2.projectPoints(p3[te_idx], rv_tr, tv_tr, K, dist)
    te_err = float(np.mean(np.linalg.norm(
        proj_te.reshape(-1, 2) - p2[te_idx], axis=1)))

    res_all = _pnp_once(p3, p2, K, dist)
    if res_all is None:
        return None
    rv, tv, fit_err = res_all
    return {"rvec": rv, "tvec": tv, "fit_err": fit_err, "held_out_err": te_err, "n": n}


def _project_sensors(mt_data, K, dist, rvec, tvec, offsets_cm):
    """Returns {sid: (px_float, py_float)} for all non-TERM sensors."""
    out = {}
    for sid, pose in mt_data.items():
        if sid in TERM_IDS:
            continue
        off = offsets_cm.get(sid, [0.0, 0.0, 0.0])
        p3 = np.array([[[pose.x + off[0], pose.y + off[1], pose.z + off[2]]]], np.float64)
        proj, _ = cv2.projectPoints(p3, rvec, tvec, K, dist)
        out[sid] = (float(proj[0, 0, 0]), float(proj[0, 0, 1]))
    return out


def _project_grid_lines(K, dist, rvec, tvec, n_cols, n_rows, sq_cm, frame_hw):
    """Returns list of ((x0,y0),(x1,y1)) line segments clipped to frame."""
    h, w = frame_hw
    border = 60

    def proj(c, r):
        p3 = np.array([[[c * sq_cm, r * sq_cm, 0.0]]], np.float64)
        p2, _ = cv2.projectPoints(p3, rvec, tvec, K, dist)
        return int(round(float(p2[0, 0, 0]))), int(round(float(p2[0, 0, 1])))

    def visible(x, y):
        return -border <= x <= w + border and -border <= y <= h + border

    lines = []
    for c in range(n_cols + 1):
        a, b = proj(c, 0), proj(c, n_rows)
        if visible(*a) or visible(*b):
            lines.append((a, b))
    for r in range(n_rows + 1):
        a, b = proj(0, r), proj(n_cols, r)
        if visible(*a) or visible(*b):
            lines.append((a, b))
    return lines


# ─────────────────────────────────────────────────────────────────────────────
# Corner detection
# ─────────────────────────────────────────────────────────────────────────────

def _detect_grid_corners(gray, seeds, n_cols, n_rows):
    """
    seeds: list of {"col","row","img_px","img_py"}
    Returns list of {"col","row","px","py"} with sub-pixel refined corners.
    """
    src = np.array([[float(s["col"]), float(s["row"])] for s in seeds], np.float32)
    dst = np.array([[float(s["img_px"]), float(s["img_py"])] for s in seeds], np.float32)
    method = cv2.RANSAC if len(src) > 4 else 0
    H, _ = cv2.findHomography(src, dst, method, 3.0)
    if H is None:
        raise RuntimeError("Homography failed — need 4+ non-collinear seed points.")

    # Detect all strong corners globally
    corners_raw = cv2.goodFeaturesToTrack(
        gray, maxCorners=3000, qualityLevel=0.001, minDistance=5, blockSize=5)
    if corners_raw is None or len(corners_raw) == 0:
        raise RuntimeError("No corners detected — check frame quality.")
    corners = corners_raw.reshape(-1, 2)  # (N, 2)

    h_img, w_img = gray.shape
    margin = 10
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
    results = []

    for r in range(n_rows + 1):
        for c in range(n_cols + 1):
            pt = np.array([[[float(c), float(r)]]], np.float32)
            pred = cv2.perspectiveTransform(pt, H)[0, 0]
            px, py = float(pred[0]), float(pred[1])

            if px < margin or py < margin or px > w_img - margin or py > h_img - margin:
                continue

            dists = np.linalg.norm(corners - np.array([px, py]), axis=1)
            best = int(np.argmin(dists))
            if dists[best] > 10.0:
                continue  # no strong corner nearby — occluded or smooth area

            cx, cy = float(corners[best, 0]), float(corners[best, 1])
            refined = cv2.cornerSubPix(
                gray, np.array([[cx, cy]], np.float32), (7, 7), (-1, -1), criteria)
            rx, ry = float(refined[0, 0]), float(refined[0, 1])
            results.append({"col": c, "row": r, "px": rx, "py": ry})

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Grid panel (seed assignment)
# ─────────────────────────────────────────────────────────────────────────────

def _build_grid_panel(h, n_cols, n_rows, seeds, pending, hover_cell, mode):
    """
    seeds:      list of {"col","row","img_px","img_py"}
    pending:    True if a video point is waiting for grid assignment
    hover_cell: (col, row) under mouse, or None
    Returns (img, cell_px, ox, oy)
    """
    img = np.zeros((h, PANEL_W, 3), np.uint8)
    img[:] = (28, 28, 28)

    info_h = 80
    aw = PANEL_W - 2 * GRID_PAD
    ah = h - 2 * GRID_PAD - info_h
    cell = max(min(aw / n_cols, ah / n_rows), 3.5)
    gw = cell * n_cols
    gh = cell * n_rows
    ox = int(GRID_PAD + (aw - gw) / 2)
    oy = GRID_PAD

    # Grid lines
    for c in range(n_cols + 1):
        x = int(ox + c * cell)
        cv2.line(img, (x, oy), (x, int(oy + gh)), (55, 55, 55), 1)
    for r in range(n_rows + 1):
        y = int(oy + r * cell)
        cv2.line(img, (ox, y), (int(ox + gw), y), (55, 55, 55), 1)

    assigned = {(s["col"], s["row"]) for s in seeds}

    for c in range(n_cols + 1):
        for r in range(n_rows + 1):
            ix = int(ox + c * cell)
            iy = int(oy + r * cell)
            is_asgn = (c, r) in assigned
            is_hov  = hover_cell == (c, r)
            if is_asgn:
                cv2.circle(img, (ix, iy), 4, (0, 210, 210), -1)
            elif is_hov and pending:
                cv2.circle(img, (ix, iy), 5, (0, 255, 100), -1)
            elif is_hov:
                cv2.circle(img, (ix, iy), 3, (150, 150, 150), -1)
            else:
                cv2.circle(img, (ix, iy), 1, (65, 65, 65), -1)

    # Hover label
    if hover_cell is not None:
        hc, hr = hover_cell
        if 0 <= hc <= n_cols and 0 <= hr <= n_rows:
            hx = int(ox + hc * cell)
            hy = int(oy + hr * cell)
            lx = min(hx + 7, PANEL_W - 55)
            ly = max(hy - 4, 12)
            _put(img, f"({hc},{hr})", (lx, ly), scale=0.38, color=(200, 200, 100))

    # Info area
    y0 = int(oy + gh) + 10
    n_s = len(seeds)
    if mode == "seed":
        if pending:
            _put(img, "Click grid to assign", (GRID_PAD, y0 + 16),
                 scale=0.40, color=(0, 255, 128))
            _put(img, "or U to cancel point", (GRID_PAD, y0 + 32),
                 scale=0.38, color=(120, 150, 120))
        elif n_s >= 4:
            _put(img, f"{n_s} seeds  |  ENTER detect",
                 (GRID_PAD, y0 + 16), scale=0.40, color=(0, 210, 210))
            _put(img, "U undo  R reset all",
                 (GRID_PAD, y0 + 32), scale=0.38, color=(120, 120, 120))
        else:
            _put(img, f"{n_s}/4 seeds — click video first",
                 (GRID_PAD, y0 + 16), scale=0.40, color=(180, 180, 100))
            _put(img, "U undo  R reset",
                 (GRID_PAD, y0 + 32), scale=0.38, color=(120, 120, 120))
    elif mode in ("detect", "ab"):
        _put(img, "ENTER solve PnP",
             (GRID_PAD, y0 + 16), scale=0.40, color=(0, 210, 210))
        _put(img, "R re-seed  ESC back",
             (GRID_PAD, y0 + 32), scale=0.38, color=(120, 120, 120))

    _put(img, "(0,0)=top-left  col,row", (GRID_PAD, h - 10),
         scale=0.34, color=(80, 80, 80))
    return img, cell, ox, oy


# ─────────────────────────────────────────────────────────────────────────────
# Sensor panel (nudge mode)
# ─────────────────────────────────────────────────────────────────────────────

def _build_sensor_panel(h, available, selected, offsets_cm, step_cm):
    img = np.zeros((h, PANEL_W, 3), np.uint8)
    img[:] = (28, 28, 28)

    HDR_H = 52
    ROW_H = 36
    _put(img, "Sensor Offsets (tracker cm)", (8, 22), scale=0.44, color=(200, 200, 200))
    _put(img, f"Step: {step_cm:.2f}cm  F=fine  C=coarse",
         (8, 40), scale=0.36, color=(120, 120, 120))

    for i, sid in enumerate(available):
        y = HDR_H + i * ROW_H
        if y + ROW_H > h - 95:
            break
        is_sel = sid == selected
        bg = (45, 70, 45) if is_sel else (35, 35, 35)
        cv2.rectangle(img, (4, y), (PANEL_W - 4, y + ROW_H - 2), bg, -1)

        off = offsets_cm.get(sid, [0.0, 0.0, 0.0])
        has_off = any(abs(v) > 0.001 for v in off)
        c_lbl = (0, 255, 128) if is_sel else ((0, 200, 200) if has_off else (170, 170, 170))

        hint = f" [{i+1}]" if i < 9 else ""
        _put(img, f"S{sid:02d} {SENSOR_LABELS.get(sid,'?')}{hint}",
             (10, y + 16), scale=0.37, color=c_lbl)
        if has_off or is_sel:
            _put(img, f"dX{off[0]:+.2f} dY{off[1]:+.2f} dZ{off[2]:+.2f}",
                 (10, y + 29), scale=0.33, color=(100, 180, 100))

    y0 = h - 95
    cv2.line(img, (8, y0 - 4), (PANEL_W - 8, y0 - 4), (60, 60, 60), 1)
    _put(img, "←→ / A-D : horizontal",     (8, y0 + 14), scale=0.38, color=(150, 150, 150))
    _put(img, "↑↓ / W-S : vertical",       (8, y0 + 30), scale=0.38, color=(150, 150, 150))
    _put(img, "[/] : depth   Z: reset",    (8, y0 + 46), scale=0.38, color=(130, 130, 130))
    _put(img, "Y: save & exit   Q: quit",  (8, y0 + 64), scale=0.40, color=(0, 210, 210))
    return img


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def run(args):
    session = _load_session(args.session)
    roi  = session.get("roi")
    sync = session.get("sync")
    if roi  is None: sys.exit("  No ROI in session — run main.py first (Step 1).")
    if sync is None: sys.exit("  No sync in session — run main.py first (Step 2).")

    # Intrinsics
    intr_path = Path("intrinsics.json")
    if not intr_path.exists():
        sys.exit("  intrinsics.json not found — run intrinsics_from_grid.py first.")
    _d   = json.loads(intr_path.read_text())
    K    = np.array(_d["camera_matrix"], np.float64)
    dist = np.array(_d["dist_coeffs"],   np.float64)
    print(f"  Intrinsics: fx={_d['fx']:.0f}px  FOV={_d['fov_horizontal_deg']:.0f}°  "
          f"k1={_d.get('k1', 0):.4f}")

    sq_cm  = args.square_inch * 2.54
    n_cols = args.cols
    n_rows = args.rows

    # Old calibration for A/B
    old_calib = session.get("calibration")
    if old_calib and all(k in old_calib for k in ("camera_matrix", "rvec", "tvec")):
        old_K    = np.array(old_calib["camera_matrix"], np.float64)
        old_dist = np.array(old_calib["dist_coeffs"],   np.float64)
        old_rv   = np.array(old_calib["rvec"],          np.float64)
        old_tv   = np.array(old_calib["tvec"],          np.float64)
        old_hout = old_calib.get("held_out_reprojection_error",
                   old_calib.get("reprojection_error", "?"))
        print(f"  Old calibration: held-out={old_hout}px")
    else:
        old_K = old_dist = old_rv = old_tv = None
        print("  No previous calibration — A/B comparison will be skipped.")

    # Existing sensor offsets (allow incremental refinement)
    offsets_cm = {int(k): list(v)
                  for k, v in session.get("sensor_offsets_cm", {}).items()}

    # Load data
    mt = MTData.from_file(args.mt_file)
    vh = VideoHandler(args.video)
    fps   = float(sync["video_fps"])
    ratio = float(sync["mt_hz"]) / fps

    start_fr = int(sync["video_frame"])
    total_fr = vh.frame_count

    roi_w = roi["x2"] - roi["x1"]
    roi_h = roi["y2"] - roi["y1"]
    dscale = min(MAX_W, roi_w) / roi_w
    dw = int(roi_w * dscale)
    dh = int(roi_h * dscale)

    # Available sensors (have data + have a label, exclude TERM)
    sample_frame = mt.get_frame(mt.frames[0])
    available = sorted(
        [s for s in sample_frame if s not in TERM_IDS and s in SENSOR_LABELS])

    # ── State ─────────────────────────────────────────────────────────────────
    mode       = ["nav"]     # nav / seed / detect / ab / nudge
    cur        = [start_fr]
    locked_fr  = [start_fr]

    seeds      = []          # {"col","row","img_px","img_py"}
    pending_pt = [None]      # {"img_px","img_py"} or None
    detected   = [[]]        # {"col","row","px","py"}
    grid_res   = [None]      # dict from _solve_grid_pose

    hover_cell = [None]      # (col,row) under mouse in panel
    panel_nfo  = [None]      # (cell, ox, oy) for click→cell conversion
    selected   = [available[0] if available else None]
    step_cm    = [0.10]
    redraw_    = [True]

    # ── OpenCV window ──────────────────────────────────────────────────────────
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    def _on_trackbar(val):
        if mode[0] == "nav":
            cur[0] = int(val); redraw_[0] = True

    cv2.createTrackbar("Frame", WINDOW, start_fr, max(1, total_fr - 1), _on_trackbar)

    # ── Helpers ────────────────────────────────────────────────────────────────
    def _roi_frame(idx):
        f = vh.get_frame(idx)
        if f is None:
            f = np.zeros((roi_h, roi_w, 3), np.uint8)
        return _crop_roi(f, roi)

    def _mt_at_locked():
        mt_fn   = sync["mt_frame"] + round((locked_fr[0] - sync["video_frame"]) * ratio)
        nearest = min(mt.frames, key=lambda f: abs(f - mt_fn))
        return mt.get_frame(nearest), nearest

    # ── Annotation ────────────────────────────────────────────────────────────
    def _annotate(base):
        img = base.copy()

        # Committed seed dots (cyan ring + label)
        for s in seeds:
            px = int(s["img_px"] * dscale)
            py = int(s["img_py"] * dscale)
            cv2.circle(img, (px, py), DOT_R, (0, 200, 200), 2)
            _put(img, f"({s['col']},{s['row']})", (px + 8, py - 4),
                 scale=0.35, color=(0, 200, 200))

        # Pending dot (green)
        if pending_pt[0]:
            px = int(pending_pt[0]["img_px"] * dscale)
            py = int(pending_pt[0]["img_py"] * dscale)
            cv2.circle(img, (px, py), DOT_R, (0, 230, 100), 2)
            cv2.circle(img, (px, py), 3,     (0, 230, 100), -1)

        if grid_res[0] and mode[0] in ("detect", "ab", "nudge"):
            rv = grid_res[0]["rvec"]
            tv = grid_res[0]["tvec"]

            # Grid line overlay (subtle)
            lines = _project_grid_lines(K, dist, rv, tv, n_cols, n_rows, sq_cm, (dh, dw))
            for (x0, y0), (x1, y1) in lines:
                cv2.line(img, (x0, y0), (x1, y1), (0, 90, 70), 1)

            mt_data, _ = _mt_at_locked()

            if mode[0] == "detect":
                # Show detected corners (small green dots)
                for corner in detected[0]:
                    cx = int(round(corner["px"] * dscale))
                    cy = int(round(corner["py"] * dscale))
                    if 0 <= cx < dw and 0 <= cy < dh:
                        cv2.circle(img, (cx, cy), 3, (0, 255, 100), -1)
                # Sensor projection (cyan)
                proj = _project_sensors(mt_data, K, dist, rv, tv, offsets_cm)
                for sid, (px, py) in proj.items():
                    ix, iy = int(px * dscale), int(py * dscale)
                    if 0 <= ix < dw and 0 <= iy < dh:
                        cv2.circle(img, (ix, iy), DOT_R, (0, 220, 220), -1)
                        _put(img, f"S{sid}", (ix + 7, iy - 5), scale=0.36, color=(0, 220, 220))

            elif mode[0] == "ab" and old_rv is not None:
                # Grid-pose (cyan, large) + old hand-clicked (orange, small)
                old_proj = _project_sensors(mt_data, old_K, old_dist, old_rv, old_tv, {})
                gp_proj  = _project_sensors(mt_data, K, dist, rv, tv, offsets_cm)
                for sid, (px, py) in old_proj.items():
                    ix, iy = int(px * dscale), int(py * dscale)
                    if 0 <= ix < dw and 0 <= iy < dh:
                        cv2.circle(img, (ix, iy), 4, (0, 100, 255), -1)
                        _put(img, f"S{sid}", (ix + 5, iy - 3), scale=0.32, color=(0, 100, 255))
                for sid, (px, py) in gp_proj.items():
                    ix, iy = int(px * dscale), int(py * dscale)
                    if 0 <= ix < dw and 0 <= iy < dh:
                        cv2.circle(img, (ix, iy), DOT_R, (0, 220, 220), -1)
                        _put(img, f"S{sid}", (ix + 7, iy - 5), scale=0.36, color=(0, 220, 220))
                _put(img, "CYAN=grid-pose  ORANGE=hand-clicked",
                     (8, dh - 14), scale=0.40, color=(220, 220, 220))

            elif mode[0] == "nudge":
                proj = _project_sensors(mt_data, K, dist, rv, tv, offsets_cm)
                for sid, (px, py) in proj.items():
                    ix, iy = int(px * dscale), int(py * dscale)
                    if 0 <= ix < dw and 0 <= iy < dh:
                        is_sel = sid == selected[0]
                        col = (0, 255, 128) if is_sel else (0, 220, 220)
                        r   = DOT_R + 3 if is_sel else DOT_R
                        cv2.circle(img, (ix, iy), r, col, -1)
                        _put(img, f"S{sid}", (ix + 7, iy - 5), scale=0.36, color=col)
        return img

    # ── Redraw ─────────────────────────────────────────────────────────────────
    def redraw():
        show_idx = cur[0] if mode[0] == "nav" else locked_fr[0]
        roi_frame = _roi_frame(show_idx)
        base = _to_disp(roi_frame)

        ts = show_idx / fps
        mm, ss = divmod(ts, 60)

        if mode[0] == "nav":
            mstr = "NAV — click video to lock frame"
        elif mode[0] == "seed":
            ns = len(seeds)
            mstr = (f"SEED [{ns}/4+ pts] — click video then panel to assign  "
                    f"| {'ENTER detect' if ns >= 4 else f'need {4-ns} more'}")
        elif mode[0] == "detect":
            nd = len(detected[0])
            mstr = (f"DETECTED {nd} corners — "
                    f"{'ENTER solve PnP' if nd >= 4 else 'too few, R to re-seed'}")
        elif mode[0] == "ab":
            r = grid_res[0]
            mstr = (f"A/B — grid={r['held_out_err']:.1f}px held-out "
                    f"vs old={old_hout}px — ENTER accept grid  Q quit")
        elif mode[0] == "nudge":
            mstr = "NUDGE — select sensor, arrow keys | Y save+exit | Q quit"
        else:
            mstr = mode[0]

        _put(base, f"Fr {show_idx}  {int(mm):02d}:{ss:05.2f}  |  {mstr}",
             (8, 22), color=(255, 255, 255))

        base = _annotate(base)

        if mode[0] in ("nav", "seed", "detect", "ab"):
            panel, cell, ox, oy = _build_grid_panel(
                dh, n_cols, n_rows, seeds,
                pending_pt[0] is not None, hover_cell[0], mode[0])
            panel_nfo[0] = (cell, ox, oy)
            combined = np.hstack([base, panel])
            cv2.resizeWindow(WINDOW, min(dw + PANEL_W, 1600), dh + 40)
        elif mode[0] == "nudge":
            panel = _build_sensor_panel(dh, available, selected[0], offsets_cm, step_cm[0])
            panel_nfo[0] = None
            combined = np.hstack([base, panel])
            cv2.resizeWindow(WINDOW, min(dw + PANEL_W, 1600), dh + 40)
        else:
            combined = base
            panel_nfo[0] = None
            cv2.resizeWindow(WINDOW, min(dw, 1400), dh + 40)

        cv2.imshow(WINDOW, combined)
        if mode[0] == "nav":
            cv2.setTrackbarPos("Frame", WINDOW, cur[0])

    # ── Mouse callback ─────────────────────────────────────────────────────────
    def on_mouse(event, x, y, flags, _):
        # Track hover cell in grid panel
        if x >= dw and panel_nfo[0] is not None:
            cell, ox, oy = panel_nfo[0]
            px = x - dw
            c  = max(0, min(n_cols, int(round((px - ox) / cell))))
            r  = max(0, min(n_rows, int(round((y  - oy) / cell))))
            new_cell = (c, r)
            if hover_cell[0] != new_cell:
                hover_cell[0] = new_cell; redraw_[0] = True
        else:
            if hover_cell[0] is not None:
                hover_cell[0] = None; redraw_[0] = True

        if event == cv2.EVENT_MOUSEWHEEL:
            if mode[0] == "nav":
                delta = 10 if flags > 0 else -10
                cur[0] = max(0, min(total_fr - 1, cur[0] + delta))
                redraw_[0] = True
            return

        if event != cv2.EVENT_LBUTTONDOWN:
            return

        # NAV → lock frame
        if mode[0] == "nav" and x < dw:
            locked_fr[0] = cur[0]
            mode[0] = "seed"
            seeds.clear(); pending_pt[0] = None
            detected[0] = []; grid_res[0] = None
            print(f"\n  Frame {locked_fr[0]} locked for grid calibration.")
            print("  Step 1: click a grid intersection on the VIDEO (left).")
            print("  Step 2: click the matching cell on the PANEL (right).")
            print("  Repeat for ≥4 corners, then press ENTER to auto-detect all corners.")
            redraw_[0] = True
            return

        if mode[0] == "nav":
            return

        # SEED: click video → place pending; click panel → assign
        if mode[0] == "seed":
            if x < dw:
                img_px = int(x / dscale)
                img_py = int(y / dscale)
                pending_pt[0] = {"img_px": img_px, "img_py": img_py}
                print(f"  Video point at ({img_px},{img_py}) — now click its grid cell in the panel.")
                redraw_[0] = True
            elif hover_cell[0] is not None:
                if pending_pt[0] is None:
                    print("  Click a video point first."); return
                col, row = hover_cell[0]
                # Replace if same cell already assigned
                seeds[:] = [s for s in seeds if not (s["col"] == col and s["row"] == row)]
                seeds.append({"col": col, "row": row,
                               "img_px": pending_pt[0]["img_px"],
                               "img_py": pending_pt[0]["img_py"]})
                print(f"  Seed ({col},{row}) — {len(seeds)} total.")
                pending_pt[0] = None
                redraw_[0] = True
            return

        # NUDGE: click sensor panel row to select
        if mode[0] == "nudge" and x >= dw:
            HDR_H, ROW_H = 52, 36
            row = (y - HDR_H) // ROW_H
            if 0 <= row < len(available):
                selected[0] = available[row]
                print(f"  Selected S{selected[0]:02d} {SENSOR_LABELS.get(selected[0],'?')}")
                redraw_[0] = True

    cv2.setMouseCallback(WINDOW, on_mouse)

    # ── Key loop ───────────────────────────────────────────────────────────────
    print("\n── Grid Pose Calibration ───────────────────────────────────────────")
    print(f"  Grid: {n_cols}×{n_rows} squares, {args.square_inch}\" each = {sq_cm:.2f}cm")
    print(f"  Navigate to a frame where grid corners are clearly visible.")
    print(f"  A/D or ←/→  step 1     [/]  step 10     -/=  step 100     trackbar\n")

    while True:
        if redraw_[0]:
            redraw(); redraw_[0] = False

        key = cv2.waitKeyEx(30)
        if key == -1:
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            continue

        k8  = key & 0xFF
        k32 = key & 0xFFFF

        # Navigation in nav mode
        if mode[0] == "nav":
            nf = _nav_delta(key, cur[0], total_fr)
            if nf is not None:
                cur[0] = nf; redraw_[0] = True; continue

        # 1–9 sensor select in nudge
        if mode[0] == "nudge" and ord('1') <= k8 <= ord('9'):
            row = k8 - ord('1')
            if row < len(available):
                selected[0] = available[row]
                print(f"  Selected S{selected[0]:02d}")
                redraw_[0] = True
            continue

        # ── U: undo ───────────────────────────────────────────────────────────
        if k8 == ord('u') and mode[0] == "seed":
            if pending_pt[0]:
                pending_pt[0] = None
                print("  Pending point cancelled.")
            elif seeds:
                s = seeds.pop()
                print(f"  Removed seed ({s['col']},{s['row']}) — {len(seeds)} remaining.")
            redraw_[0] = True

        # ── R: reset seeds ────────────────────────────────────────────────────
        elif k8 == ord('r') and mode[0] in ("seed", "detect", "ab"):
            seeds.clear(); pending_pt[0] = None
            detected[0] = []; grid_res[0] = None
            mode[0] = "seed"
            print("  Seeds reset — click video to start over.")
            redraw_[0] = True

        # ── ENTER: detect corners ─────────────────────────────────────────────
        elif _is_enter(key) and mode[0] == "seed":
            if len(seeds) < 4:
                print(f"  Need ≥4 seeds (have {len(seeds)})."); continue
            print(f"  Detecting corners from {len(seeds)} seeds …")
            try:
                roi_frame = _roi_frame(locked_fr[0])
                gray = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2GRAY)
                corrs = _detect_grid_corners(gray, seeds, n_cols, n_rows)
                detected[0] = corrs
                mode[0] = "detect"
                print(f"  Found {len(corrs)} corners. "
                      f"Press ENTER to solve PnP, or R to re-seed.")
            except Exception as e:
                print(f"  Detection error: {e}")
                traceback.print_exc()
            redraw_[0] = True

        # ── ENTER: solve PnP ──────────────────────────────────────────────────
        elif _is_enter(key) and mode[0] == "detect":
            if len(detected[0]) < 4:
                print("  Too few corners — press R to re-seed."); continue
            print(f"  Solving PnP with {len(detected[0])} grid corners …")
            try:
                res = _solve_grid_pose(detected[0], K, dist, sq_cm)
                if res is None:
                    print("  PnP failed — try better-spread seeds.")
                else:
                    grid_res[0] = res
                    print(f"  fit={res['fit_err']:.2f}px  held-out={res['held_out_err']:.2f}px  "
                          f"n={res['n']} corners")
                    if old_rv is not None:
                        mode[0] = "ab"
                        print(f"  A/B comparison: CYAN=grid-pose  ORANGE=hand-clicked")
                        print(f"  ENTER: accept grid-pose → nudge   Q: quit without saving")
                    else:
                        mode[0] = "nudge"
                        print("  No old calibration. Proceeding to sensor nudge.")
                        print("  Y save+exit  Q quit")
            except Exception as e:
                print(f"  Solver error: {e}")
                traceback.print_exc()
            redraw_[0] = True

        # ── ENTER: accept grid-pose from A/B ─────────────────────────────────
        elif _is_enter(key) and mode[0] == "ab":
            mode[0] = "nudge"
            print("  Grid-pose accepted. Select a sensor and use arrow keys to nudge.")
            print("  F=fine(0.1cm)  C=coarse(0.5cm)  Z=reset sensor  Y=save")
            redraw_[0] = True

        # ── ESC: step back ────────────────────────────────────────────────────
        elif k8 == 27:
            if mode[0] == "nudge":
                mode[0] = "ab" if old_rv is not None else "detect"
            elif mode[0] == "ab":
                mode[0] = "detect"
            elif mode[0] == "detect":
                mode[0] = "seed"
            elif mode[0] == "seed":
                mode[0] = "nav"
                seeds.clear(); pending_pt[0] = None
                detected[0] = []; grid_res[0] = None
            redraw_[0] = True

        # ── F / C: nudge step size ────────────────────────────────────────────
        elif k8 == ord('f') and mode[0] == "nudge":
            step_cm[0] = 0.10
            print("  Fine step: 0.10 cm per keypress.")
            redraw_[0] = True

        elif k8 == ord('c') and mode[0] == "nudge":
            step_cm[0] = 0.50
            print("  Coarse step: 0.50 cm per keypress.")
            redraw_[0] = True

        # ── Z: reset selected sensor ──────────────────────────────────────────
        elif k8 == ord('z') and mode[0] == "nudge" and selected[0] is not None:
            offsets_cm.pop(selected[0], None)
            print(f"  S{selected[0]:02d} offset reset to zero.")
            redraw_[0] = True

        # ── Arrow keys: nudge offset ──────────────────────────────────────────
        elif mode[0] == "nudge" and selected[0] is not None and grid_res[0] is not None:
            R, _ = cv2.Rodrigues(grid_res[0]["rvec"])
            # World-space directions aligned to camera image axes
            cam_right = R.T @ np.array([1.0,  0.0, 0.0])  # image +X
            cam_up    = R.T @ np.array([0.0, -1.0, 0.0])  # image +Y is down, so -Y = up
            cam_depth = R.T @ np.array([0.0,  0.0, 1.0])  # into scene

            sid  = selected[0]
            off  = np.array(offsets_cm.get(sid, [0.0, 0.0, 0.0]))
            step = step_cm[0]
            moved = True

            # Horizontal: ←/→ or A/D
            if k32 in (0xFF51,) or k8 in (ord('a'), ord('A')):
                off -= step * cam_right
            elif k32 in (0xFF53,) or k8 in (ord('d'), ord('D')):
                off += step * cam_right
            # Vertical: ↑/↓ or W/S
            elif k32 == 0xFF52 or k8 == ord('w'):
                off += step * cam_up
            elif k32 == 0xFF54 or k8 == ord('s'):
                off -= step * cam_up
            # Depth: [/]
            elif k8 == ord('['):
                off -= step * cam_depth
            elif k8 == ord(']'):
                off += step * cam_depth
            else:
                moved = False

            if moved:
                offsets_cm[sid] = off.tolist()
                redraw_[0] = True

        # ── Y: save ───────────────────────────────────────────────────────────
        elif k8 == ord('y') and mode[0] in ("nudge", "ab"):
            if grid_res[0] is None:
                print("  No grid pose to save."); continue

            rv = grid_res[0]["rvec"]
            tv = grid_res[0]["tvec"]

            # Focal info for compatibility
            fx  = float(K[0, 0])
            fov = float(np.degrees(2.0 * np.arctan(float(K[0, 2]) / fx)))
            k1  = float(dist.ravel()[0]) if dist.size >= 1 else 0.0

            # Write to session["calibration"] (compatible with main.py overlay)
            session["calibration"] = {
                "camera_matrix": K.tolist(),
                "dist_coeffs":   dist.tolist(),
                "rvec":          rv.tolist(),
                "tvec":          tv.tolist(),
                "calibration_frame": locked_fr[0],
                "mt_frame": int(sync["mt_frame"] + round(
                    (locked_fr[0] - sync["video_frame"]) * ratio)),
                "fit_reprojection_error":      round(grid_res[0]["fit_err"], 3),
                "held_out_reprojection_error": round(grid_res[0]["held_out_err"], 3),
                "focal_length_px":   round(fx, 1),
                "fov_horizontal_deg": round(fov, 1),
                "k1":  round(k1, 5),
                "intrinsics_source": "intrinsics.json",
                "n_grid_points": grid_res[0]["n"],
                "correspondences": [],   # grid-pose uses no manual correspondences
            }
            # Also store full grid-pose detail
            session["grid_pose"] = session["calibration"].copy()
            # Sensor offsets
            session["sensor_offsets_cm"] = {str(k): v for k, v in offsets_cm.items()}

            _save_session(args.session, session)
            print(f"\n  Grid-pose saved:")
            print(f"    fit={grid_res[0]['fit_err']:.2f}px  "
                  f"held-out={grid_res[0]['held_out_err']:.2f}px  "
                  f"n={grid_res[0]['n']} corners")
            if offsets_cm:
                print(f"    {len(offsets_cm)} sensors nudged")
            print(f"  Now run main.py for the full video overlay.")
            break

        # ── Q: quit ───────────────────────────────────────────────────────────
        elif k8 == ord('q'):
            print("  Exiting without saving.")
            break

    cv2.destroyAllWindows()
    vh.close()


def main():
    ap = argparse.ArgumentParser(
        description="Grid-based camera pose calibration using sub-pixel corner detection.")
    ap.add_argument("video")
    ap.add_argument("mt_file")
    ap.add_argument("--session",      default="session.json")
    ap.add_argument("--square-inch",  type=float, default=1.0,
                    help="Grid square size in inches (default 1.0 = 2.54 cm)")
    ap.add_argument("--cols",         type=int,   default=20,
                    help="Number of grid squares wide (default 20)")
    ap.add_argument("--rows",         type=int,   default=29,
                    help="Number of grid squares tall (default 29)")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
