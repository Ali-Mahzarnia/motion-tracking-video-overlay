#!/usr/bin/env python3
"""
main_ba3.py — Vanishing-point calibration + RANSAC pose pipeline (v3)

Replaces checkerboard corner-clicking with line-drawing: drag lines along two
perpendicular grid directions → vanishing points → focal length / FOV / orientation.
The original corner-click method is still available via --cal-method corner.

Steps (cached in session_ba3.json):
  roi    — draw ROI rectangle
  sync   — align video frame ↔ MT frame
  vpcal  — draw grid lines → VP calibration  (or --cal-method corner)
  pose   — sensor clicks + RANSAC PnP

Usage:
  python main_ba3.py --video test.mp4 --mt "OMSNI 16 MT.txt"
  python main_ba3.py --video test.mp4 --mt "OMSNI 16 MT.txt" --cal-method corner
  python main_ba3.py --video test.mp4 --mt "OMSNI 16 MT.txt" --redo vpcal
"""

from __future__ import annotations
import argparse, json, os, sys, time
import cv2
import numpy as np
from mt_loader import MTData, SENSOR_LABELS
from video_handler import VideoHandler

# ── Constants ─────────────────────────────────────────────────────────────────
SESSION_FILE    = "session_ba7.json"
CLICKS_XLSX     = "clicks_ba7.xlsx"
GRID_COLS       = 20
GRID_ROWS       = 29
GRID_SQ_CM      = 2.54
MT_HZ           = 240.0
RANSAC_REPR_ERR = 8.0
VP_INF_THRESH   = 15.0   # warn if VP > this × image_diagonal from center
HARD_FOV_LO     = 40.0
HARD_FOV_HI     = 85.0

# Colours (BGR)
C_SEL     = (80,  255, 130)
C_PLACED  = (255, 190,  60)
C_PROJ    = (0,   220, 255)
C_DIM     = (130, 130, 130)
C_TEXT    = (220, 220, 220)
C_LOUPE   = (0,   255, 120)
C_INLIER  = (60,  220,  60)
C_OUTLIER = (30,   30, 220)
C_LINE_A  = (0,   200, 255)   # direction-A lines
C_LINE_B  = (80,  255, 120)   # direction-B lines
C_GRID    = (255, 200,  30)   # projected grid overlay
C_ANCHOR  = (255,   0, 200)   # anchor points

# macOS arrow key codes
_KEY_LEFT  = 2424832
_KEY_RIGHT = 2555904
_KEY_UP    = 2490368
_KEY_DOWN  = 2621440
_KEY_PGUP  = 2162688
_KEY_PGDN  = 2228224
_KEY_HOME  = 2359296
_KEY_END   = 2293760

# grid panel geometry (corner-click fallback)
_GP_W   = 300
_GP_M   = 12
_GP_HDR = 46
_GP_FTR = 36

# sensor panel geometry
_SP_W   = 290
_SP_ROW = 22
_SP_HDR = 28

# ── Display helpers ────────────────────────────────────────────────────────────

def put(img, text, xy, scale=0.52, color=C_TEXT, thick=1):
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, thick, cv2.LINE_AA)

def is_enter(key):
    return key in (10, 13) or (key & 0xFF) in (10, 13)

def nav_keys(key, cur, total):
    k8 = key & 0xFF
    if key in (_KEY_LEFT,)  or k8 == ord('a'): return max(0, cur - 1)
    if key in (_KEY_RIGHT,) or k8 == ord('d'): return min(total - 1, cur + 1)
    if k8 == ord('['):  return max(0, cur - 10)
    if k8 == ord(']'):  return min(total - 1, cur + 10)
    if k8 == ord('-'):  return max(0, cur - 100)
    if k8 == ord('='):  return min(total - 1, cur + 100)
    return None

def crop_roi(frame, roi):
    if frame is None or roi is None: return frame
    return frame[roi["y1"]:roi["y2"], roi["x1"]:roi["x2"]]

def disp_scale(roi_w, roi_h, min_w=1200):
    scale = max(1.0, min_w / roi_w)
    return int(roi_w * scale), int(roi_h * scale), scale

def _loupe_hires(draw_img, src_img, mx_d, my_d, dscale, dw, dh):
    r_src = max(8, int(30 / dscale))
    mx_s  = int(mx_d / dscale); my_s = int(my_d / dscale)
    sh, sw = src_img.shape[:2]
    x0 = max(0, mx_s - r_src); x1 = min(sw, mx_s + r_src)
    y0 = max(0, my_s - r_src); y1 = min(sh, my_s + r_src)
    pw = x1 - x0; ph = y1 - y0
    if pw < 4 or ph < 4: return None
    sc = min(4.0, (dw - 12) / pw, (dh - 12) / ph)
    if sc < 1.0: sc = 1.0
    lw = int(pw * sc); lh = int(ph * sc)
    lupe = cv2.resize(src_img[y0:y1, x0:x1], (lw, lh), interpolation=cv2.INTER_LANCZOS4)
    lx = (dw - lw - 6) if mx_d < dw // 2 else 6
    ly = (dh - lh - 6) if my_d < dh // 2 else 6
    if lx < 0 or ly < 0 or lx + lw > dw or ly + lh > dh: return None
    draw_img[ly:ly + lh, lx:lx + lw] = lupe
    cv2.rectangle(draw_img, (lx, ly), (lx + lw - 1, ly + lh - 1), C_LOUPE, 2)
    cx_l = lx + int((mx_s - x0) * sc); cy_l = ly + int((my_s - y0) * sc)
    cv2.line(draw_img, (cx_l - 14, cy_l), (cx_l + 14, cy_l), C_LOUPE, 1)
    cv2.line(draw_img, (cx_l, cy_l - 14), (cx_l, cy_l + 14), C_LOUPE, 1)
    return lx, ly, lw, lh, x0, y0, sc

# ── Vanishing-point calibration helpers ───────────────────────────────────────

def _vp_from_lines(lines):
    """Least-squares vanishing point from list of ((x1,y1),(x2,y2)) segments."""
    hlines = []
    for (p1, p2) in lines:
        l = np.cross([p1[0], p1[1], 1.0], [p2[0], p2[1], 1.0])
        n = np.linalg.norm(l[:2])
        if n > 1e-8:
            hlines.append(l / n)
    if len(hlines) < 2:
        return None
    _, _, Vt = np.linalg.svd(np.array(hlines))
    v = Vt[-1]
    if abs(v[2]) < 1e-10:
        return None
    v = v / v[2]
    return np.array([v[0], v[1]])

def _mean_line_angle(lines, fallback=0.0):
    vals = []
    for p1, p2 in lines:
        dx = float(p2[0] - p1[0]); dy = float(p2[1] - p1[1])
        if dx * dx + dy * dy < 1e-6:
            continue
        a = np.arctan2(dy, dx)
        vals.append([np.cos(2.0 * a), np.sin(2.0 * a)])
    if not vals:
        return float(fallback)
    v = np.mean(np.array(vals), axis=0)
    return float(0.5 * np.arctan2(v[1], v[0]))

def _compute_vp_calib(lines_A, lines_B, roi_w, roi_h):
    """
    Compute VP calibration from two perpendicular line sets.
    Returns dict or None.

    Math:
      f = sqrt( -(vp_A - c) · (vp_B - c) )
      d_i = normalize( K^{-1} @ [vp_i, 1] )  — camera-frame world-axis directions
      R = [d_A | d_B' | d_N]  orthogonalised via SVD
    """
    vp_a = _vp_from_lines(lines_A)
    vp_b = _vp_from_lines(lines_B)
    if vp_a is None or vp_b is None:
        print("  [!] Not enough valid lines.")
        return None

    c    = np.array([roi_w / 2.0, roi_h / 2.0])
    diag = float(np.sqrt(roi_w ** 2 + roi_h ** 2))

    da = float(np.linalg.norm(vp_a - c))
    db = float(np.linalg.norm(vp_b - c))
    if da > VP_INF_THRESH * diag:
        print(f"  [WARN] VP-A very far ({da/diag:.0f}× diag) — direction-A lines barely converge.")
    if db > VP_INF_THRESH * diag:
        print(f"  [WARN] VP-B very far ({db/diag:.0f}× diag) — direction-B lines barely converge.")

    dv_a = vp_a - c
    dv_b = vp_b - c
    dot  = float(np.dot(dv_a, dv_b))

    print(f"\n  VP-A: ({vp_a[0]:.1f}, {vp_a[1]:.1f})  dist={da:.0f}px")
    print(f"  VP-B: ({vp_b[0]:.1f}, {vp_b[1]:.1f})  dist={db:.0f}px")
    print(f"  Dot product (must be < 0 for real f): {dot:.1f}")

    visual_only = False
    if dot >= 0:
        print(f"  [VISUAL FIT] dot ≥ 0, so VP focal estimate is unstable.")
        print(f"               Continuing with a conservative initial mesh.")
        visual_only = True
        f = float(max(roi_w, roi_h) * 1.35)
    else:
        f = float(np.sqrt(-dot))
    fov_h = float(np.degrees(2.0 * np.arctan(roi_w / (2.0 * f))))
    fov_v = float(np.degrees(2.0 * np.arctan(roi_h / (2.0 * f))))
    print(f"  f = {f:.1f} px   FOV_H = {fov_h:.1f}°   FOV_V = {fov_v:.1f}°")

    if not (HARD_FOV_LO <= fov_h <= HARD_FOV_HI):
        print(f"  [VISUAL FIT] FOV_H {fov_h:.1f}° is outside the old numeric range.")
        print(f"               Continuing anyway; align the mesh in VISUAL GRID FIT.")

    K    = np.array([[f, 0., roi_w / 2.],
                     [0., f, roi_h / 2.],
                     [0., 0., 1.]], dtype=np.float64)
    Kinv = np.linalg.inv(K)

    if visual_only:
        ang = _mean_line_angle(lines_A)
        cang = float(np.cos(ang)); sang = float(np.sin(ang))
        R = np.array([[cang, -sang, 0.0],
                      [sang,  cang, 0.0],
                      [0.0,   0.0,  1.0]], dtype=np.float64)
        return {"vp_a": vp_a, "vp_b": vp_b, "f": f, "K": K, "R": R,
                "fov_h": fov_h, "fov_v": fov_v, "visual_only": True}

    d_a = Kinv @ np.array([vp_a[0], vp_a[1], 1.0])
    d_b = Kinv @ np.array([vp_b[0], vp_b[1], 1.0])
    d_a /= np.linalg.norm(d_a)
    d_b /= np.linalg.norm(d_b)
    if d_a[2] < 0: d_a = -d_a
    if d_b[2] < 0: d_b = -d_b

    d_n = np.cross(d_a, d_b)
    d_n /= np.linalg.norm(d_n)
    d_b = np.cross(d_n, d_a)          # re-derive for strict orthogonality
    d_b /= np.linalg.norm(d_b)

    R_raw = np.column_stack([d_a, d_b, d_n])
    U, _, Vt = np.linalg.svd(R_raw)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, 2] *= -1
        R = U @ Vt

    return {"vp_a": vp_a, "vp_b": vp_b, "f": f, "K": K, "R": R,
            "fov_h": fov_h, "fov_v": fov_v}

def _update_fov_fields(vc, roi_w, roi_h):
    f = float(vc["K"][0, 0])
    vc["f"] = f
    vc["fov_h"] = float(np.degrees(2.0 * np.arctan(roi_w / (2.0 * f))))
    vc["fov_v"] = float(np.degrees(2.0 * np.arctan(roi_h / (2.0 * f))))

def _rx(theta):
    c = float(np.cos(theta)); s = float(np.sin(theta))
    return np.array([[1.0, 0.0, 0.0],
                     [0.0,  c,  -s ],
                     [0.0,  s,   c ]], dtype=np.float64)

def _ry(theta):
    c = float(np.cos(theta)); s = float(np.sin(theta))
    return np.array([[ c,  0.0,  s ],
                     [0.0, 1.0, 0.0],
                     [-s,  0.0,  c ]], dtype=np.float64)

def _rz(theta):
    c = float(np.cos(theta)); s = float(np.sin(theta))
    return np.array([[c, -s, 0.0],
                     [s,  c, 0.0],
                     [0.0, 0.0, 1.0]], dtype=np.float64)

def _compute_translation(vc, p0, p1):
    """
    Compute translation from two anchor clicks.
    p0 = pixel of world (0, 0, 0)          — the origin
    p1 = pixel of world (GRID_SQ_CM, 0, 0) — one square along direction A

    Solves:  s1·q1 - s0·q0 = d_A · GRID_SQ_CM   (first two components)
    Returns t = s0·q0  or None.
    """
    K    = vc["K"]
    d_a  = vc["R"][:, 0]
    Kinv = np.linalg.inv(K)

    q0 = Kinv @ np.array([p0[0], p0[1], 1.0])
    q1 = Kinv @ np.array([p1[0], p1[1], 1.0])

    A = np.column_stack([q1[:2], -q0[:2]])
    b = d_a[:2] * GRID_SQ_CM
    try:
        s1, s0 = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        print("  [!] Translation solve failed — anchors may be collinear with VP.")
        return None

    if s0 <= 0:
        print(f"  [WARN] s0 = {s0:.3f} ≤ 0 — anchor-1 may be on the wrong side of anchor-0.")
        print(f"         In VISUAL GRID FIT, if the grid looks backwards, swap the anchors.")
    t = s0 * q0
    print(f"  Camera depth to anchor: {t[2]:.1f} cm   "
          f"t = [{t[0]:.1f}, {t[1]:.1f}, {t[2]:.1f}]")
    return t

def _project_full_grid(K, R, t, sq_cm, n_cols, n_rows, margin=2):
    """Project grid corners to image. Returns array (nr_total, nc_total, 2)."""
    rvec, _ = cv2.Rodrigues(R.astype(np.float64))
    r0 = -margin; r1 = n_rows + 1 + margin
    c0 = -margin; c1 = n_cols + 1 + margin
    pts_world = np.array(
        [[i * sq_cm, j * sq_cm, 0.0]
         for j in range(r0, r1) for i in range(c0, c1)],
        dtype=np.float32).reshape(-1, 1, 3)
    pts_img, _ = cv2.projectPoints(pts_world, rvec, t.astype(np.float64),
                                    K.astype(np.float64), np.zeros(5))
    pts_img = pts_img.reshape(-1, 2)
    nr_total = r1 - r0
    nc_total = c1 - c0
    return pts_img.reshape(nr_total, nc_total, 2)

def _draw_grid_lines(disp, grid_pts, dscale, dw, dh,
                     color=(255, 200, 30), thickness=1):
    nr, nc = grid_pts.shape[:2]
    clip = 2000

    def dp(pt):
        return (int(round(float(pt[0]) * dscale)),
                int(round(float(pt[1]) * dscale)))

    def vis(p):
        return -clip < p[0] < dw + clip and -clip < p[1] < dh + clip

    for j in range(nr):
        for i in range(nc - 1):
            p1 = dp(grid_pts[j, i]); p2 = dp(grid_pts[j, i + 1])
            if vis(p1) or vis(p2):
                cv2.line(disp, p1, p2, color, thickness)
    for i in range(nc):
        for j in range(nr - 1):
            p1 = dp(grid_pts[j, i]); p2 = dp(grid_pts[j + 1, i])
            if vis(p1) or vis(p2):
                cv2.line(disp, p1, p2, color, thickness)

# ── Checkerboard helpers (corner-click fallback) ──────────────────────────────

def _find_corners(gray, cols, rows):
    ic = cols - 1; ir = rows - 1
    ok, corners = cv2.findChessboardCorners(
        gray, (ic, ir),
        cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok: return None
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)
    return corners.reshape(-1, 2)

def _draw_cb_overlay(img, corners, cols, rows, found):
    ic = cols - 1; ir = rows - 1
    c = corners.reshape(-1, 1, 2).astype(np.float32) if found else None
    cv2.drawChessboardCorners(img, (ic, ir), c, found)

def _draw_sgrid_panel(h, ic, ir, placed_set, selected):
    M = _GP_M
    img = np.full((h, _GP_W, 3), (45, 45, 45), dtype=np.uint8)
    put(img, "GRID — select a corner", (M, 22), scale=0.44, color=C_SEL)
    put(img, "then click it in the video", (M, 36), scale=0.28, color=C_DIM)
    cv2.line(img, (0, _GP_HDR - 2), (_GP_W, _GP_HDR - 2), (55, 55, 55), 1)
    avail_w = _GP_W - 2 * M
    avail_h = h - _GP_HDR - M - _GP_FTR
    if avail_w < ic or avail_h < ir:
        return img, 1.0, 1.0, M, _GP_HDR
    cw = avail_w / ic; ch = avail_h / ir
    ox, oy = M, _GP_HDR
    for c in range(ic + 1):
        x = int(ox + c * cw)
        cv2.line(img, (x, oy), (x, oy + int(avail_h)), (62, 62, 62), 1)
    for r in range(ir + 1):
        y = int(oy + r * ch)
        cv2.line(img, (ox, y), (ox + int(avail_w), y), (62, 62, 62), 1)
    for c in range(0, ic, 5):
        put(img, str(c), (int(ox + c * cw) - 4, oy - 3), scale=0.24, color=C_DIM)
    for r in range(0, ir, 5):
        put(img, str(r), (2, int(oy + r * ch) + 4), scale=0.24, color=C_DIM)
    for c in range(ic):
        for r in range(ir):
            px_ = int(ox + c * cw); py_ = int(oy + r * ch)
            if selected == (c, r):
                cv2.circle(img, (px_, py_), 5, C_SEL, -1)
                cv2.circle(img, (px_, py_), 6, (255, 255, 255), 1)
            elif (c, r) in placed_set:
                cv2.circle(img, (px_, py_), 4, C_PLACED, -1)
            else:
                cv2.circle(img, (px_, py_), 2, C_DIM, -1)
    for _cc, _cr, _cl, _dx, _dy in [
        (0, 0, "TL", 4, 10), (ic-1, 0, "TR", -28, 10),
        (0, ir-1, "BL", 4, -4), (ic-1, ir-1, "BR", -28, -4)
    ]:
        _cpx = int(ox + _cc * cw); _cpy = int(oy + _cr * ch)
        put(img, _cl, (_cpx + _dx, _cpy + _dy), scale=0.28, color=(180, 180, 60))
    n = len(placed_set); rdy = n >= 8
    fy = h - _GP_FTR + 10
    put(img, f"{n} pts  ({'ENTER=preview' if rdy else f'need {max(0,8-n)} more'})",
        (M, fy), scale=0.34, color=C_SEL if rdy else (200, 200, 60))
    put(img, "U=undo  R=clear  ESC=back to nav",
        (M, fy + 16), scale=0.28, color=C_DIM)
    return img, cw, ch, ox, oy

def _sgrid_panel_hit(px, py, cw, ch, ox, oy, ic, ir):
    col = int(round((px - ox) / cw)); row = int(round((py - oy) / ch))
    col = max(0, min(ic - 1, col)); row = max(0, min(ir - 1, row))
    if (abs(px - int(ox + col * cw)) > cw * 0.55 or
            abs(py - int(oy + row * ch)) > ch * 0.55):
        return None
    return col, row

# ── MT / session helpers ──────────────────────────────────────────────────────

def _mt_frame_for(vf, sync, fps):
    return int(round(sync["mt_frame"] + (vf + 0.5 - sync["video_frame"]) * MT_HZ / fps))

def _closest_mt_frame(mt, raw_mf):
    return min(mt.frames, key=lambda f: abs(f - raw_mf))

def _load_session(path):
    return json.load(open(path)) if os.path.exists(path) else {}

def _save_session(sess, path):
    json.dump(sess, open(path, "w"), indent=2)
    print(f"  [saved] {path}")

def _write_clicks_xlsx(raw_clicks, path=CLICKS_XLSX):
    """Write all raw clicks to Excel (ALL clicks, never filtered by RANSAC)."""
    import pandas as pd
    rows = []
    for c in raw_clicks:
        rows.append({
            "sensor_id":   c["sensor_id"],
            "sensor_name": SENSOR_LABELS.get(c["sensor_id"], f"S{c['sensor_id']}"),
            "video_frame": c["video_frame"],
            "mt_frame":    c["mt_frame"],
            "pixel_x":     c["px"],
            "pixel_y":     c["py"],
            "mt_x":        c["mt_x"],
            "mt_y":        c["mt_y"],
            "mt_z":        c["mt_z"],
        })
    pd.DataFrame(rows).to_excel(path, index=False, engine="openpyxl")

# ── RANSAC / PnP helpers ──────────────────────────────────────────────────────

def _solve_pnp_ransac(pool, K, dist, threshold=RANSAC_REPR_ERR):
    if len(pool) < 6:
        print(f"  [!] Need >=6 correspondences, have {len(pool)}")
        return None
    obj = np.array([[c["mt_x"], c["mt_y"], c["mt_z"]] for c in pool], dtype=np.float32)
    img = np.array([[c["px"],   c["py"]]               for c in pool], dtype=np.float32)
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        obj, img, K, dist,
        iterationsCount=2000, reprojectionError=float(threshold),
        confidence=0.99, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or inliers is None or len(inliers) == 0:
        print("  [!] solvePnPRansac failed — need more / better-spread correspondences")
        return None
    inl_idx = inliers.flatten()
    out_set = set(range(len(pool))) - set(inl_idx.tolist())
    out_idx = np.array(sorted(out_set), dtype=int)
    cv2.solvePnP(obj[inl_idx], img[inl_idx], K, dist,
                 rvec=rvec, tvec=tvec, useExtrinsicGuess=True,
                 flags=cv2.SOLVEPNP_ITERATIVE)
    proj, _ = cv2.projectPoints(
        obj.reshape(-1, 1, 3).astype(np.float64), rvec, tvec, K, dist)
    proj2 = proj.reshape(-1, 2)
    resid = np.linalg.norm(img.astype(np.float64) - proj2, axis=1)
    inl_rms  = float(np.sqrt(np.mean(resid[inl_idx] ** 2)))
    n_inl    = len(inl_idx)
    n_out    = len(out_idx)
    return {"rvec": rvec, "tvec": tvec, "inl_rms": inl_rms,
            "inl_idx": inl_idx, "out_idx": out_idx, "resid": resid,
            "n_total": len(pool), "n_inl": n_inl, "n_out": n_out,
            "frac_out": n_out / len(pool), "threshold": float(threshold)}

def _print_ransac_report(pool, result):
    n     = result["n_total"]; n_inl = result["n_inl"]; n_out = result["n_out"]
    frac  = result["frac_out"]; rms = result["inl_rms"]; thr = result["threshold"]
    resid = result["resid"]
    inl_set = set(result["inl_idx"].tolist())
    print(f"\n{'='*70}")
    print(f"  RANSAC PnP Solve  (threshold = {thr:.1f} px)")
    print(f"{'='*70}")
    print(f"  Total:    {n} correspondences")
    print(f"  Inliers:  {n_inl}  ({100*(1-frac):.0f}%)")
    print(f"  Outliers: {n_out}  ({100*frac:.0f}%)")
    print(f"  Inlier RMS: {rms:.2f} px")
    if frac > 0.40:
        bar = "!" * 66
        print(f"\n  {bar}")
        print(f"  !  WARNING: {100*frac:.0f}% of points rejected by RANSAC!")
        print(f"  !  Verify before trusting. Consider more/better-spread clicks.")
        print(f"  {bar}")
    print(f"\n  {'VF':>6}  {'MF':>7}  {'Sensor':<26}  {'Residual':>9}  Status")
    print(f"  {'-'*6}  {'-'*7}  {'-'*26}  {'-'*9}  {'-'*8}")
    for i, c in enumerate(pool):
        sid  = c["sensor_id"]
        name = f"S{sid:02d} {SENSOR_LABELS.get(sid, f'S{sid}')}"
        r    = float(resid[i])
        if i in inl_set:
            status = "OK"; flag = "  (high)" if r > rms * 2.5 else ""
        else:
            status = "OUTLIER"; flag = " <=="
        print(f"  {c['video_frame']:>6}  {c['mt_frame']:>7}  "
              f"{name:<26}  {r:>8.2f} px  {status}{flag}")
    print(f"\n  rvec: {result['rvec'].flatten().round(4).tolist()}")
    print(f"  tvec: {result['tvec'].flatten().round(4).tolist()}")
    print(f"{'='*70}\n")

def _spread_report(pool):
    if len(pool) < 2: return
    pts  = np.array([[c["mt_x"], c["mt_y"], c["mt_z"]] for c in pool])
    n_fr = len({c["video_frame"] for c in pool})
    xr = pts[:, 0].max() - pts[:, 0].min()
    yr = pts[:, 1].max() - pts[:, 1].min()
    zr = pts[:, 2].max() - pts[:, 2].min()
    print(f"\n  3D spread — X:{xr:.2f}cm  Y:{yr:.2f}cm  Z:{zr:.2f}cm  "
          f"across {n_fr} frame(s)")
    if len(pts) >= 3:
        cov = np.cov(pts.T)
        ev  = np.sort(np.abs(np.linalg.eigvalsh(cov)))[::-1]
        rat = float(ev[-1] / ev[0]) if ev[0] > 1e-12 else 0.0
        if rat < 0.01:
            print(f"  [!] Near-coplanar (ratio={rat:.4f}) — "
                  "Z depth poorly constrained")

# ── Step 1: ROI ───────────────────────────────────────────────────────────────

def step_roi(video_path):
    print("\n── Step 1: ROI Selection ────────────────────────────────────────────────")
    vh  = VideoHandler(video_path)
    raw = vh.get_frame(0); vh.close()
    if raw is None: raw = np.zeros((480, 640, 3), dtype=np.uint8)
    fh, fw = raw.shape[:2]
    pre = min(1.0, 1400 / fw)
    dw, dh = int(fw * pre), int(fh * pre)
    WIN = "ROI — drag to draw, ENTER to confirm, R to redo"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, dw, dh)
    rect = [None]; drag = [False]; sx = [0]; sy = [0]; redraw = [True]
    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            drag[0] = True; sx[0] = x; sy[0] = y; rect[0] = [x, y, x, y]
        elif event == cv2.EVENT_MOUSEMOVE and drag[0]:
            rect[0] = [sx[0], sy[0], x, y]; redraw[0] = True
        elif event == cv2.EVENT_LBUTTONUP:
            drag[0] = False; rect[0] = [sx[0], sy[0], x, y]; redraw[0] = True
    cv2.setMouseCallback(WIN, on_mouse)
    result = {}
    while True:
        if redraw[0]:
            d = cv2.resize(raw, (dw, dh), interpolation=cv2.INTER_LINEAR)
            if rect[0]:
                x1, y1, x2, y2 = rect[0]
                cv2.rectangle(d, (min(x1,x2), min(y1,y2)),
                              (max(x1,x2), max(y1,y2)), C_SEL, 2)
            put(d, "Drag ROI — ENTER to confirm, R to redo",
                (10, dh - 12), scale=0.42, color=C_DIM)
            cv2.imshow(WIN, d); redraw[0] = False
        key = cv2.waitKeyEx(30)
        if key == -1:
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1: sys.exit(0)
            continue
        if is_enter(key) and rect[0]:
            x1d, y1d, x2d, y2d = rect[0]
            x1s = max(0, int(min(x1d, x2d) / pre)); y1s = max(0, int(min(y1d, y2d) / pre))
            x2s = min(fw, int(max(x1d, x2d) / pre)); y2s = min(fh, int(max(y1d, y2d) / pre))
            if x2s - x1s > 8 and y2s - y1s > 8:
                result = {"x1": x1s, "y1": y1s, "x2": x2s, "y2": y2s}; break
        if (key & 0xFF) == ord('r'):
            rect[0] = None; redraw[0] = True
    cv2.destroyWindow(WIN)
    print(f"  ROI: {result}")
    return result

# ── Step 2: Sync ──────────────────────────────────────────────────────────────

def step_sync(video_path, mt_path, roi):
    print("\n── Step 2: Sync ─────────────────────────────────────────────────────────")
    mt  = MTData.from_file(mt_path)
    vh  = VideoHandler(video_path)
    fps = vh.fps; total = vh.frame_count
    raw0 = vh.get_frame(0)
    if raw0 is None: raw0 = np.zeros((480, 640, 3), dtype=np.uint8)
    fh, fw = raw0.shape[:2]
    pre = min(1.0, 1400 / fw)
    dw, dh = int(fw * pre), int(fh * pre)
    cur = [0]; confirmed = [False]; redraw = [True]
    mx = [dw // 2]; my = [dh // 2]; cf = [None]
    WIN = "Sync — navigate to event, ENTER to confirm"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, dw, dh + 60)
    cv2.createTrackbar("Frame", WIN, 0, total - 1,
                       lambda v: (cur.__setitem__(0, v), redraw.__setitem__(0, True)))
    def on_mouse(e, x, y, f, _):
        if e == cv2.EVENT_MOUSEMOVE:
            mx[0] = x; my[0] = y; redraw[0] = True
    cv2.setMouseCallback(WIN, on_mouse)
    while True:
        if redraw[0]:
            raw = vh.get_frame(cur[0])
            if raw is None: raw = raw0
            cf[0] = raw
            d = cv2.resize(raw, (dw, dh), interpolation=cv2.INTER_LINEAR)
            rx1 = int(roi["x1"]*pre); ry1 = int(roi["y1"]*pre)
            rx2 = int(roi["x2"]*pre); ry2 = int(roi["y2"]*pre)
            cv2.rectangle(d, (rx1, ry1), (rx2, ry2), C_SEL, 2)
            if 0 <= mx[0] < dw and 0 <= my[0] < dh:
                _loupe_hires(d, cf[0], mx[0], my[0], pre, dw, dh)
            ts = cur[0] / fps; mm, ss = divmod(ts, 60)
            put(d, f"vf={cur[0]}  {int(mm):02d}:{ss:05.2f}", (10, 22), scale=0.48)
            put(d, "A/D +-1   [/] +-10   -/= +-100   ENTER=confirm   Q=abort",
                (10, dh - 10), scale=0.38, color=C_DIM)
            cv2.imshow(WIN, d)
            cv2.setTrackbarPos("Frame", WIN, cur[0])
            redraw[0] = False
        key = cv2.waitKeyEx(30)
        if key == -1:
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1: break
            continue
        if is_enter(key): confirmed[0] = True; break
        nf = nav_keys(key, cur[0], total)
        if nf is not None:
            cur[0] = nf; redraw[0] = True
            cv2.setTrackbarPos("Frame", WIN, cur[0]); continue
        if (key & 0xFF) == ord('q'): break
    vf = cur[0]
    cv2.destroyWindow(WIN); vh.close()
    if not confirmed[0]:
        raise RuntimeError("Sync aborted.")
    mf_lo, mf_hi = mt.frames[0], mt.frames[-1]
    print(f"  Video sync frame: vf={vf}")
    print(f"  MT range: {mf_lo}–{mf_hi}  ({len(mt.frames)} frames @ {MT_HZ:.0f} Hz)")
    print(f"  Enter MT frame number corresponding to vf={vf}:")
    while True:
        raw_in = input("  MT frame > ").strip()
        if raw_in.lstrip("-").isdigit():
            mf = int(raw_in)
            if mf_lo <= mf <= mf_hi: break
            print(f"  [!] {mf} outside {mf_lo}–{mf_hi}")
        else:
            print("  [!] Enter an integer.")
    print(f"  Sync: vf={vf}  mt_frame={mf}")
    return {"video_frame": vf, "mt_frame": mf}

# ── Step 3a: Ruler calibration ───────────────────────────────────────────────

def step_rulercal(video_path, roi):
    """
    Ruler-based grid calibration.

    Phases:
      nav             — navigate to frame, ENTER/SPACE to lock
      ruler_p1        — click first point on yellow ruler
      ruler_p2        — click second point; terminal asks inch distance
      draw_A          — drag 2+ lines along ruler direction A
      draw_B          — drag 2+ lines along perpendicular direction B
      anchor_0        — click the grid origin intersection
      fit             — live 3D visual fit; ENTER to accept
    """
    print(f"\n── Step 3: Ruler Calibration ────────────────────────────────────────────")
    print(f"  1. Two ruler clicks → scale  2. Lines A+B → perspective/orientation")
    print(f"  3. Click origin  4. Fit mesh (drag/arrows)  5. ENTER to accept")

    vh    = VideoHandler(video_path)
    total = vh.frame_count; fps = vh.fps
    roi_h = roi["y2"] - roi["y1"]; roi_w = roi["x2"] - roi["x1"]
    dw, dh, dscale = disp_scale(roi_w, roi_h)

    cur        = [0]
    phase      = ["nav"]
    ruler_pt1  = [None]
    ruler_pt2  = [None]
    ruler_ppc  = [None]   # pixels per cm
    lines_A    : list = []
    lines_B    : list = []
    anchor_0   = [None]
    drag_start = [None]
    fit_drag   = [None]
    vp_calib   = [None]
    grid_cache = [None]
    pivot_world = [np.array([0.0, 0.0, 0.0])]   # rotation pivot in world coords
    lock_crop  = [None]
    lock_vf    = [0]
    mx         = [dw // 2]; my = [dh // 2]
    loupe_     = [None]
    redraw_    = [True]
    result     = [None]

    WIN = "RulerCal — ruler-based calibration"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, dw, dh + 60)
    _tb_upd = [False]

    def _on_tb(v):
        if not _tb_upd[0]:
            cur[0] = v; redraw_[0] = True

    cv2.createTrackbar("Frame", WIN, 0, total - 1, _on_tb)

    def _orig(x, y):
        linfo = loupe_[0]
        if linfo is not None:
            lx, ly, lw, lh, x0s, y0s, sc = linfo
            if lx <= x < lx + lw and ly <= y < ly + lh:
                return x0s + (x - lx) / sc, y0s + (y - ly) / sc
        return x / dscale, y / dscale

    def _draw_line_d(disp, p1_o, p2_o, color, thick=2):
        d1 = (int(round(p1_o[0] * dscale)), int(round(p1_o[1] * dscale)))
        d2 = (int(round(p2_o[0] * dscale)), int(round(p2_o[1] * dscale)))
        cv2.line(disp, d1, d2, color, thick, cv2.LINE_AA)
        cv2.circle(disp, d1, 4, color, -1)
        cv2.circle(disp, d2, 4, color, -1)

    def _bar(disp, lines_text):
        bar_h = len(lines_text) * 22 + 10
        ys    = max(0, dh - bar_h)
        ov    = disp.copy()
        cv2.rectangle(ov, (0, ys), (dw, dh), (0, 0, 0), -1)
        cv2.addWeighted(ov, 0.60, disp, 0.40, 0, disp)
        for i, (txt, col) in enumerate(lines_text):
            put(disp, txt, (8, ys + 18 + i * 22), scale=0.40, color=col)

    def _origin_pixel(vc):
        if vc is None or "t" not in vc:
            return anchor_0[0]
        rvec, _ = cv2.Rodrigues(vc["R"].astype(np.float64))
        p, _ = cv2.projectPoints(np.array([[[0.0, 0.0, 0.0]]], dtype=np.float64),
                                  rvec, vc["t"].astype(np.float64),
                                  vc["K"].astype(np.float64), np.zeros(5))
        return float(p[0, 0, 0]), float(p[0, 0, 1])

    def _set_initial_pose(vc, anchor_px, ppc):
        f = float(vc["K"][0, 0])
        z = max(1.0, f / max(0.001, float(ppc)))
        q = np.linalg.inv(vc["K"]) @ np.array([float(anchor_px[0]),
                                                float(anchor_px[1]), 1.0])
        if abs(q[2]) < 1e-8:
            return
        vc["t"] = q * (z / q[2])
        print(f"  Initial depth: {vc['t'][2]:.1f} cm  "
              f"(f={f:.0f} px  {ppc:.2f} px/cm)")

    def _translate_mesh(vc, dx_d, dy_d):
        if vc is None or "t" not in vc: return
        f = max(1.0, float(vc["K"][0, 0]))
        z = max(1.0, float(vc["t"][2]))
        vc["t"][0] += float(dx_d) / dscale * z / f
        vc["t"][1] += float(dy_d) / dscale * z / f
        grid_cache[0] = None

    def _scale_mesh(vc, factor):
        if vc is None or "t" not in vc: return
        factor = float(np.clip(factor, 0.20, 5.0))
        px0 = _origin_pixel(vc)
        if px0 is None: return
        old_z = max(1.0, float(vc["t"][2]))
        q = np.linalg.inv(vc["K"]) @ np.array([float(px0[0]), float(px0[1]), 1.0])
        if abs(q[2]) < 1e-8: return
        vc["t"] = q * ((old_z / factor) / q[2])
        grid_cache[0] = None

    def _unproject_to_grid_plane(vc, px_d, py_d):
        """Return world XYZ (Z=0) under display pixel, or None."""
        if vc is None or "t" not in vc: return None
        u, v = px_d / dscale, py_d / dscale
        d_cam = np.linalg.inv(vc["K"]) @ np.array([u, v, 1.0])
        RT = vc["R"].T
        C = -RT @ vc["t"]
        d_world = RT @ d_cam
        if abs(d_world[2]) < 1e-8: return None
        s = -C[2] / d_world[2]
        if s < 0: return None
        return C + s * d_world

    def _rotate_3d_mesh(vc, dx_d, dy_d):
        """3D rotation via drag: horizontal→Ry, vertical→Rx; pivots at pivot_world."""
        if vc is None or "t" not in vc: return
        theta_y = -float(dx_d) * 0.004
        theta_x =  float(dy_d) * 0.004
        dR = _rx(theta_x) @ _ry(theta_y)
        p = pivot_world[0]
        p_cam = vc["R"] @ p + vc["t"]
        vc["R"] = dR @ vc["R"]
        vc["t"] = p_cam - vc["R"] @ p
        grid_cache[0] = None

    def _translate_world_y(vc, dy_world):
        """Translate grid along world Y axis (physical height)."""
        if vc is None or "t" not in vc: return
        vc["t"] = vc["t"] + vc["R"] @ np.array([0.0, float(dy_world), 0.0])
        grid_cache[0] = None

    def _tilt_mesh(vc, theta):
        """Pitch the grid (Rx) pivoting around pivot_world."""
        if vc is None or "t" not in vc: return
        dR = _rx(theta)
        p = pivot_world[0]
        p_cam = vc["R"] @ p + vc["t"]
        vc["R"] = dR @ vc["R"]
        vc["t"] = p_cam - vc["R"] @ p
        grid_cache[0] = None

    def _rotate_z_mesh(vc, theta):
        if vc is None or "t" not in vc: return
        vc["R"] = vc["R"] @ _rz(theta)
        grid_cache[0] = None

    def _focal_mesh(vc, factor):
        if vc is None or "t" not in vc: return
        px0 = _origin_pixel(vc)
        if px0 is None: return
        old_z = float(vc["t"][2])
        f = float(np.clip(vc["K"][0, 0] * factor, 50.0, 20000.0))
        vc["K"][0, 0] = f; vc["K"][1, 1] = f
        _update_fov_fields(vc, roi_w, roi_h)
        q = np.linalg.inv(vc["K"]) @ np.array([float(px0[0]), float(px0[1]), 1.0])
        if abs(q[2]) > 1e-8:
            vc["t"] = q * (old_z / q[2])
        grid_cache[0] = None

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_MOUSEMOVE:
            mx[0] = x; my[0] = y
            if phase[0] == "fit" and fit_drag[0] is not None:
                mode, lx, ly = fit_drag[0]
                vc = vp_calib[0]
                if vc is not None:
                    if mode == "rotate":
                        _rotate_3d_mesh(vc, x - lx, y - ly)
                    elif mode == "scale":
                        _scale_mesh(vc, np.exp((ly - y) * 0.010))
                    fit_drag[0] = (mode, x, y)
            redraw_[0] = True; return

        ph = phase[0]
        if ph == "nav": return
        ox, oy = _orig(x, y)

        if ph in ("ruler_p1", "ruler_p2"):
            if event == cv2.EVENT_LBUTTONDOWN:
                if ph == "ruler_p1":
                    ruler_pt1[0] = (ox, oy)
                    phase[0] = "ruler_p2"
                    print(f"  Ruler pt1: ({ox:.1f},{oy:.1f})  "
                          f"Now click the second ruler mark.")
                else:
                    ruler_pt2[0] = (ox, oy)
                    phase[0] = "ruler_ask_inches"
                    print(f"  Ruler pt2: ({ox:.1f},{oy:.1f})")
                redraw_[0] = True

        elif ph in ("draw_A", "draw_B"):
            if event == cv2.EVENT_LBUTTONDOWN:
                drag_start[0] = (ox, oy)
            elif event == cv2.EVENT_LBUTTONUP and drag_start[0] is not None:
                p1 = drag_start[0]; p2 = (ox, oy)
                drag_start[0] = None
                dx_ = p2[0] - p1[0]; dy_ = p2[1] - p1[1]
                if dx_ * dx_ + dy_ * dy_ >= (30.0 / dscale) ** 2:
                    target = lines_A if ph == "draw_A" else lines_B
                    target.append((p1, p2))
                    d_name = "A" if ph == "draw_A" else "B"
                    print(f"  [Line {d_name}{len(target)}] "
                          f"({p1[0]:.0f},{p1[1]:.0f})"
                          f"→({p2[0]:.0f},{p2[1]:.0f})")
                redraw_[0] = True

        elif ph == "anchor_0":
            if event == cv2.EVENT_LBUTTONDOWN:
                anchor_0[0] = (ox, oy)
                print(f"  Origin (world 0,0,0): ({ox:.1f},{oy:.1f})")
                vc = vp_calib[0]
                if vc is not None and ruler_ppc[0] is not None:
                    _set_initial_pose(vc, anchor_0[0], ruler_ppc[0])
                    grid_cache[0] = None
                    phase[0] = "fit"
                else:
                    print("  [!] Missing calibration data; redo lines.")
                redraw_[0] = True

        elif ph == "fit":
            if event == cv2.EVENT_MOUSEWHEEL:
                vc = vp_calib[0]
                if vc is not None:
                    _scale_mesh(vc, 1.08 if flags > 0 else 1.0 / 1.08)
                    redraw_[0] = True
            elif event == cv2.EVENT_LBUTTONDOWN:
                if flags & cv2.EVENT_FLAG_CTRLKEY:
                    P = _unproject_to_grid_plane(vp_calib[0], x, y)
                    if P is not None:
                        pivot_world[0] = P
                        print(f"  Pivot → ({P[0]:.1f}, {P[1]:.1f}) cm")
                    redraw_[0] = True
                else:
                    mode = "scale" if (flags & cv2.EVENT_FLAG_SHIFTKEY) else "rotate"
                    fit_drag[0] = (mode, x, y)
                    redraw_[0] = True
            elif event == cv2.EVENT_RBUTTONDOWN:
                fit_drag[0] = ("scale", x, y)
                redraw_[0] = True
            elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
                fit_drag[0] = None
                redraw_[0] = True

    cv2.setMouseCallback(WIN, on_mouse)

    while True:
        if phase[0] == "ruler_ask_inches":
            d = float(np.linalg.norm(
                np.array(ruler_pt2[0]) - np.array(ruler_pt1[0])))
            print(f"\n  Ruler span: {d:.1f} px between the two clicks.")
            print(f"  How many INCHES apart are those two ruler marks?")
            while True:
                raw = input("  Inches > ").strip()
                try:
                    ni = float(raw)
                    if ni > 0: break
                    print("  Must be positive.")
                except ValueError:
                    print("  Enter a number (e.g. 4 or 2.5).")
            ppc = d / (ni * 2.54)
            ruler_ppc[0] = ppc
            print(f"  Scale: {ppc:.2f} px/cm  "
                  f"({d:.1f} px = {ni:.2f} in = {ni * 2.54:.2f} cm)")
            phase[0] = "draw_A"
            redraw_[0] = True

        if redraw_[0]:
            ph = phase[0]

            if ph == "nav":
                raw  = vh.get_frame(cur[0])
                if raw is None: raw = np.zeros((roi_h, roi_w, 3), dtype=np.uint8)
                crop = crop_roi(raw, roi)
                if crop is None: crop = np.zeros((roi_h, roi_w, 3), dtype=np.uint8)
                disp = cv2.resize(crop, (dw, dh), interpolation=cv2.INTER_LANCZOS4)
                if 0 <= mx[0] < dw and 0 <= my[0] < dh:
                    loupe_[0] = _loupe_hires(disp, crop, mx[0], my[0], dscale, dw, dh)
                ts = cur[0] / fps; mm, ss = divmod(ts, 60)
                put(disp, f"vf={cur[0]}  {int(mm):02d}:{ss:05.2f}",
                    (10, 22), scale=0.50)
                _bar(disp, [
                    ("Navigate to a clear view of the yellow ruler grid, "
                     "then press ENTER.", (0, 200, 255)),
                    ("A/D or arrows = ±1   [/] = ±10   -/= = ±100   Q = abort",
                     C_DIM),
                ])
                cv2.imshow(WIN, disp)
                _tb_upd[0] = True
                cv2.setTrackbarPos("Frame", WIN, cur[0])
                _tb_upd[0] = False

            else:
                base = cv2.resize(lock_crop[0], (dw, dh),
                                  interpolation=cv2.INTER_LANCZOS4)

                if ph in ("ruler_p1", "ruler_p2"):
                    disp = base.copy()
                    if ruler_pt1[0] is not None:
                        p1d = (int(round(ruler_pt1[0][0] * dscale)),
                               int(round(ruler_pt1[0][1] * dscale)))
                        cv2.drawMarker(disp, p1d, (0, 220, 255),
                                       cv2.MARKER_CROSS, 20, 2, cv2.LINE_AA)
                        put(disp, "R1", (p1d[0] + 6, p1d[1] - 6),
                            color=(0, 220, 255), scale=0.42)
                        if 0 <= mx[0] < dw and 0 <= my[0] < dh:
                            cv2.line(disp, p1d, (mx[0], my[0]),
                                     (0, 180, 255), 1, cv2.LINE_AA)
                    if 0 <= mx[0] < dw and 0 <= my[0] < dh:
                        loupe_[0] = _loupe_hires(disp, lock_crop[0],
                                                  mx[0], my[0], dscale, dw, dh)
                    if ph == "ruler_p1":
                        put(disp, "RULER: Click point 1 on the yellow ruler",
                            (8, 22), scale=0.52, color=(0, 220, 255))
                        _bar(disp, [
                            ("Click a clear ruler mark (point 1 of 2)."
                             "  Use the loupe for precision.",
                             (0, 220, 255)),
                            ("ESC = back to nav.", C_DIM),
                        ])
                    else:
                        put(disp,
                            "RULER: Click point 2 — then type inch distance in terminal",
                            (8, 22), scale=0.52, color=(0, 200, 255))
                        _bar(disp, [
                            ("Click the second ruler mark; "
                             "the terminal will ask for the inch distance.",
                             (0, 200, 255)),
                            ("ESC = back to point 1.", C_DIM),
                        ])

                elif ph in ("draw_A", "draw_B"):
                    disp = base.copy()
                    for p1, p2 in lines_A:
                        col = C_LINE_A if ph == "draw_A" else (40, 90, 70)
                        _draw_line_d(disp, p1, p2, col,
                                     2 if ph == "draw_A" else 1)
                    for p1, p2 in lines_B:
                        _draw_line_d(disp, p1, p2, C_LINE_B, 2)
                    if drag_start[0] and 0 <= mx[0] < dw and 0 <= my[0] < dh:
                        ds_d = (int(round(drag_start[0][0] * dscale)),
                                int(round(drag_start[0][1] * dscale)))
                        col = C_LINE_A if ph == "draw_A" else C_LINE_B
                        cv2.line(disp, ds_d, (mx[0], my[0]), col, 1, cv2.LINE_AA)
                    if ruler_ppc[0] is not None:
                        put(disp, f"Scale: {ruler_ppc[0]:.2f} px/cm",
                            (8, 44), scale=0.40, color=(180, 220, 80))
                    if 0 <= mx[0] < dw and 0 <= my[0] < dh:
                        loupe_[0] = _loupe_hires(disp, lock_crop[0],
                                                  mx[0], my[0], dscale, dw, dh)
                    n_a = len(lines_A); n_b = len(lines_B)
                    if ph == "draw_A":
                        put(disp, f"SET A — {n_a} line(s)  (need ≥2)", (8, 22),
                            scale=0.52,
                            color=(0, 220, 100) if n_a >= 2 else C_LINE_A)
                        _bar(disp, [
                            ("SET A: drag along one ruler direction (across the board).",
                             C_LINE_A),
                            ("SPACE/ENTER = done (need ≥2).  BKSP = undo.  "
                             "ESC = re-do ruler scale.", C_DIM),
                        ])
                    else:
                        put(disp,
                            f"SET B — {n_b} line(s)  (need ≥2)   [Set A: {n_a} ✓]",
                            (8, 22), scale=0.52,
                            color=(0, 220, 100) if n_b >= 2 else C_LINE_B)
                        _bar(disp, [
                            ("SET B: drag along the PERPENDICULAR ruler direction.",
                             C_LINE_B),
                            ("SPACE/ENTER = done (need ≥2).  BKSP = undo.  "
                             "ESC = back to Set A.", C_DIM),
                        ])

                elif ph == "anchor_0":
                    disp = base.copy()
                    for p1, p2 in lines_A:
                        _draw_line_d(disp, p1, p2, (30, 70, 50), 1)
                    for p1, p2 in lines_B:
                        _draw_line_d(disp, p1, p2, (30, 60, 50), 1)
                    vc = vp_calib[0]
                    if vc and ruler_ppc[0]:
                        put(disp,
                            f"f={vc['f']:.0f}px  FOV_H={vc['fov_h']:.1f}°"
                            f"  scale={ruler_ppc[0]:.2f} px/cm",
                            (8, 22), scale=0.48, color=(180, 220, 80))
                    if 0 <= mx[0] < dw and 0 <= my[0] < dh:
                        loupe_[0] = _loupe_hires(disp, lock_crop[0],
                                                  mx[0], my[0], dscale, dw, dh)
                    put(disp, "CLICK: Grid origin intersection (world 0,0,0)",
                        (8, 44), scale=0.52, color=C_ANCHOR)
                    _bar(disp, [
                        ("Click any clear grid INTERSECTION — becomes world origin (0,0,0).",
                         C_ANCHOR),
                        ("Use the loupe for precision.  ESC = back to Set B.", C_DIM),
                    ])

                elif ph == "fit":
                    disp = base.copy()
                    vc   = vp_calib[0]
                    if grid_cache[0] is None and vc and "t" in vc:
                        grid_cache[0] = _project_full_grid(
                            vc["K"], vc["R"], vc["t"],
                            GRID_SQ_CM, GRID_COLS, GRID_ROWS, margin=2)
                    if grid_cache[0] is not None:
                        _draw_grid_lines(disp, grid_cache[0], dscale, dw, dh,
                                         color=C_GRID, thickness=1)
                    if anchor_0[0]:
                        ax = (int(round(anchor_0[0][0] * dscale)),
                              int(round(anchor_0[0][1] * dscale)))
                        cv2.drawMarker(disp, ax, C_ANCHOR,
                                       cv2.MARKER_CROSS, 20, 2, cv2.LINE_AA)
                        put(disp, "origin", (ax[0] + 6, ax[1] - 6),
                            color=C_ANCHOR, scale=0.34)
                    if vc and "t" in vc:
                        rvec_pv, _ = cv2.Rodrigues(vc["R"].astype(np.float64))
                        pv_proj, _ = cv2.projectPoints(
                            pivot_world[0].reshape(1, 1, 3).astype(np.float64),
                            rvec_pv, vc["t"].astype(np.float64),
                            vc["K"].astype(np.float64), np.zeros(5))
                        pvx = int(round(float(pv_proj[0, 0, 0]) * dscale))
                        pvy = int(round(float(pv_proj[0, 0, 1]) * dscale))
                        if 0 <= pvx < dw and 0 <= pvy < dh:
                            cv2.drawMarker(disp, (pvx, pvy), (0, 200, 255),
                                           cv2.MARKER_DIAMOND, 14, 2, cv2.LINE_AA)
                            put(disp, "pivot", (pvx + 6, pvy - 4),
                                color=(0, 200, 255), scale=0.32)
                        put(disp,
                            f"f={vc['f']:.0f}px  FOV_H={vc['fov_h']:.1f}°"
                            f"  depth={vc['t'][2]:.1f}cm",
                            (8, 22), scale=0.50, color=(0, 220, 100))
                    if 0 <= mx[0] < dw and 0 <= my[0] < dh:
                        loupe_[0] = _loupe_hires(disp, lock_crop[0],
                                                  mx[0], my[0], dscale, dw, dh)
                    _bar(disp, [
                        ("drag=rotate  shift+drag=scale  wheel=scale  "
                         "ctrl+click=set pivot  pgup/dn=height  {/}=tilt", (0, 220, 100)),
                        ("arrows=translate  [/]=z-rotate  </>=focal  "
                         "R=redo-origin  ESC=redo-lines  ENTER=accept", C_DIM),
                    ])

                cv2.imshow(WIN, disp)

            redraw_[0] = False

        key = cv2.waitKeyEx(30)
        if key == -1:
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1: break
            continue
        k8  = key & 0xFF
        ph  = phase[0]

        if k8 == ord('q'): break

        if ph == "nav":
            nf = nav_keys(key, cur[0], total)
            if nf is not None:
                cur[0] = nf; redraw_[0] = True
                _tb_upd[0] = True
                cv2.setTrackbarPos("Frame", WIN, cur[0])
                _tb_upd[0] = False; continue
            if is_enter(key) or k8 == ord(' '):
                raw = vh.get_frame(cur[0])
                if raw is None: raw = np.zeros((roi_h, roi_w, 3), dtype=np.uint8)
                lc = crop_roi(raw, roi)
                lock_crop[0] = (np.zeros((roi_h, roi_w, 3), dtype=np.uint8)
                                if lc is None else lc)
                lock_vf[0]   = cur[0]
                lines_A.clear(); lines_B.clear()
                ruler_pt1[0] = None; ruler_pt2[0] = None; ruler_ppc[0] = None
                anchor_0[0]  = None; fit_drag[0]  = None
                vp_calib[0]  = None; grid_cache[0] = None
                phase[0] = "ruler_p1"; redraw_[0] = True
                print(f"\n  vf={lock_vf[0]} locked. "
                      f"Click two points on the yellow ruler.")

        elif ph == "ruler_p1":
            if k8 == 27:
                phase[0] = "nav"; ruler_pt1[0] = None; redraw_[0] = True

        elif ph == "ruler_p2":
            if k8 == 27:
                phase[0] = "ruler_p1"; ruler_pt2[0] = None; redraw_[0] = True

        elif ph == "draw_A":
            if k8 == 27:
                phase[0] = "ruler_p1"
                lines_A.clear(); lines_B.clear()
                ruler_pt1[0] = None; ruler_pt2[0] = None; ruler_ppc[0] = None
                redraw_[0] = True
            elif is_enter(key) or k8 == ord(' '):
                if len(lines_A) >= 2:
                    phase[0] = "draw_B"; redraw_[0] = True
                    print(f"  Set A done ({len(lines_A)} lines). "
                          f"Now draw Set B (perpendicular).")
                else:
                    print(f"  Need ≥2 lines, have {len(lines_A)}.")
            elif k8 in (8, 127):
                if lines_A: lines_A.pop(); print(f"  Undo. {len(lines_A)} remain.")
                redraw_[0] = True

        elif ph == "draw_B":
            if k8 == 27:
                phase[0] = "draw_A"; lines_B.clear(); redraw_[0] = True
            elif is_enter(key) or k8 == ord(' '):
                if len(lines_B) >= 2:
                    vc = _compute_vp_calib(lines_A, lines_B, roi_w, roi_h)
                    if vc is not None:
                        vp_calib[0] = vc
                        phase[0] = "anchor_0"; redraw_[0] = True
                        print(f"  Orientation computed. "
                              f"Click the grid origin intersection.")
                    else:
                        print("  VP computation failed. Re-draw lines.")
                        redraw_[0] = True
                else:
                    print(f"  Need ≥2 lines, have {len(lines_B)}.")
            elif k8 in (8, 127):
                if lines_B: lines_B.pop(); print(f"  Undo. {len(lines_B)} remain.")
                redraw_[0] = True

        elif ph == "anchor_0":
            if k8 == 27:
                phase[0] = "draw_B"; anchor_0[0] = None; redraw_[0] = True

        elif ph == "fit":
            if is_enter(key):
                vc = vp_calib[0]
                if vc and "t" in vc:
                    rvec_g, _ = cv2.Rodrigues(vc["R"].astype(np.float64))
                    result[0] = {
                        "camera_matrix":      vc["K"].tolist(),
                        "dist_coeffs":        [0.0, 0.0, 0.0, 0.0, 0.0],
                        "fov_horizontal_deg": vc["fov_h"],
                        "fx":                 vc["f"],
                        "image_size":         [roi_w, roi_h],
                        "method":             "ruler",
                        "pixels_per_cm":      float(ruler_ppc[0]) if ruler_ppc[0] else None,
                        "video_frame_used":   lock_vf[0],
                        "rvec_grid":          rvec_g.flatten().tolist(),
                        "tvec_grid":          vc["t"].flatten().tolist(),
                    }
                    break
            elif k8 == ord('['):
                _rotate_z_mesh(vp_calib[0], np.deg2rad(-0.5))
                redraw_[0] = True
            elif k8 == ord(']'):
                _rotate_z_mesh(vp_calib[0], np.deg2rad(0.5))
                redraw_[0] = True
            elif k8 in (ord(','), ord('<')):
                _focal_mesh(vp_calib[0], 1.0 / 1.02)
                redraw_[0] = True
            elif k8 in (ord('.'), ord('>')):
                _focal_mesh(vp_calib[0], 1.02)
                redraw_[0] = True
            elif key in (_KEY_LEFT,  65361, 63234) or k8 == ord('a'):
                _translate_mesh(vp_calib[0], -8.0, 0.0)
                redraw_[0] = True
            elif key in (_KEY_RIGHT, 65363, 63235) or k8 == ord('d'):
                _translate_mesh(vp_calib[0], 8.0, 0.0)
                redraw_[0] = True
            elif key in (_KEY_UP,   65362, 63232) or k8 == ord('w'):
                _translate_mesh(vp_calib[0], 0.0, -8.0)
                redraw_[0] = True
            elif key in (_KEY_DOWN, 65364, 63233) or k8 == ord('s'):
                _translate_mesh(vp_calib[0], 0.0, 8.0)
                redraw_[0] = True
            elif key in (_KEY_PGUP, 63276):
                _translate_world_y(vp_calib[0], -GRID_SQ_CM)
                redraw_[0] = True
            elif key in (_KEY_PGDN, 63277):
                _translate_world_y(vp_calib[0], GRID_SQ_CM)
                redraw_[0] = True
            elif k8 == ord('{'):
                _tilt_mesh(vp_calib[0], np.deg2rad(-1.0))
                redraw_[0] = True
            elif k8 == ord('}'):
                _tilt_mesh(vp_calib[0], np.deg2rad(1.0))
                redraw_[0] = True
            elif k8 in (ord('r'), ord('R')):
                phase[0] = "anchor_0"
                anchor_0[0] = None; fit_drag[0] = None; grid_cache[0] = None
                pivot_world[0] = np.array([0.0, 0.0, 0.0])
                if vp_calib[0] is not None:
                    vp_calib[0].pop("t", None)
                redraw_[0] = True; print("  Redoing origin click.")
            elif k8 == 27:
                phase[0] = "draw_A"
                lines_A.clear(); lines_B.clear()
                anchor_0[0] = None; fit_drag[0] = None
                vp_calib[0] = None; grid_cache[0] = None
                redraw_[0] = True; print("  Redoing lines from scratch.")

    cv2.destroyWindow(WIN); vh.close()
    if result[0] is None:
        print("  Ruler calibration not completed.")
        return None
    vc = vp_calib[0]
    print(f"\n  Accepted: f={vc['f']:.1f}px  FOV_H={vc['fov_h']:.1f}°  "
          f"depth={vc['t'][2]:.1f}cm")
    return result[0]

# ── Step 3b: Corner-click calibration (fallback) ──────────────────────────────

def step_gridcal(video_path, roi):
    print(f"\n── Step 3: Grid Calibration (corner-click) ──────────────────────────────")
    print(f"  Board: {GRID_COLS}x{GRID_ROWS} squares, {GRID_SQ_CM} cm/square")

    vh    = VideoHandler(video_path)
    total = vh.frame_count; fps = vh.fps
    roi_h = roi["y2"] - roi["y1"]; roi_w = roi["x2"] - roi["x1"]
    dw, dh, dscale = disp_scale(roi_w, roi_h)

    cols = GRID_COLS; rows = GRID_ROWS
    ic = cols - 1; ir = rows - 1; sq = GRID_SQ_CM
    _MIN_PTS = 8

    cur        = [0]; mode  = ["nav"]; phase = ["place"]
    auto_c_    = [None]; redraw_ = [True]
    mx         = [dw//2]; my = [dh//2]; loupe_ = [None]; cf_ = [None]
    lock_vf    = [0]; lock_crop = [None]
    panel_sel_ = [None]; panel_corrs_ = []; panel_geo_ = [None]; panel_proj_ = [None]
    result     = [None]

    WIN = "Grid Calibration — ENTER=panel mode  A=auto-cal  Q=abort"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, dw, dh + 60)
    _win_w  = [dw]; _tb_upd = [False]

    def _on_tb(v):
        if not _tb_upd[0]: cur[0] = v; redraw_[0] = True

    cv2.createTrackbar("Frame", WIN, 0, total - 1, _on_tb)

    def _compute_proj():
        if len(panel_corrs_) < 4: return None
        src = np.array([[c["col"]*sq, c["row"]*sq] for c in panel_corrs_], dtype=np.float32)
        dst = np.array([[c["px"], c["py"]]          for c in panel_corrs_], dtype=np.float32)
        H, _ = cv2.findHomography(src, dst)
        if H is None: return None
        all_pts = np.array([[_c*sq, _r*sq] for _r in range(ir) for _c in range(ic)],
                            dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(all_pts, H).reshape(-1, 2)

    def _do_cal(img_pts, obj_pts, vf_used):
        f_init = float(max(roi_w, roi_h))
        K_init = np.array([[f_init, 0., roi_w/2.], [0., f_init, roi_h/2.],
                            [0., 0., 1.]], dtype=np.float64)
        d_init = np.zeros(5, dtype=np.float64)
        try:
            rms, K, dist, _, _ = cv2.calibrateCamera(
                [obj_pts], [img_pts.astype(np.float32)], (roi_w, roi_h),
                K_init.copy(), d_init.copy(),
                flags=cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K3)
        except cv2.error as e:
            print(f"  [!] calibrateCamera failed: {e}"); return False
        dist = dist.flatten()
        fx   = float(K[0, 0])
        fov_h = float(np.degrees(2.0 * np.arctan(roi_w / (2.0 * fx))))
        print(f"\n  RMS: {rms:.3f} px   fx={fx:.1f}   FOV_H={fov_h:.1f}deg")
        _RMS_HARD = 3.0; _FOV_LO = 40.0; _FOV_HI = 85.0
        failures = []
        if rms > _RMS_HARD: failures.append(f"RMS {rms:.2f}px > {_RMS_HARD}px limit")
        if not (_FOV_LO <= fov_h <= _FOV_HI):
            failures.append(f"FOV_H {fov_h:.1f}deg outside [{_FOV_LO}-{_FOV_HI}deg]")
        if failures:
            print(f"\n  +-------------------------------------------------------------+")
            print(f"  |  CALIBRATION REJECTED — result NOT saved                    |")
            for f in failures: print(f"  |  x  {f:<56}|")
            print(f"  |  Go back (ESC), re-select corners, and try again.           |")
            print(f"  +-------------------------------------------------------------+")
            return False
        result[0] = {"camera_matrix": K.tolist(), "dist_coeffs": dist.tolist(),
                     "reprojection_error": float(rms), "fx": fx,
                     "fov_horizontal_deg": fov_h, "image_size": [roi_w, roi_h],
                     "n_points_used": len(img_pts), "video_frame_used": vf_used,
                     "method": "corner_click"}
        print(f"  Calibration accepted.")
        return True

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_MOUSEMOVE:
            mx[0] = x; my[0] = y; redraw_[0] = True
        if event != cv2.EVENT_LBUTTONDOWN: return
        if mode[0] != "panel" or phase[0] != "place": return
        if x < _GP_W:
            if panel_geo_[0] is None: return
            cw, ch, ox, oy = panel_geo_[0]
            rc = _sgrid_panel_hit(x, y, cw, ch, ox, oy, ic, ir)
            if rc is None: return
            panel_sel_[0] = rc
            print(f"  Selected col={rc[0]} row={rc[1]} — click it in the video")
            redraw_[0] = True
        else:
            if panel_sel_[0] is None:
                print("  Select a corner in the LEFT PANEL first."); return
            vx = float(x - _GP_W); vy = float(y)
            linfo = loupe_[0]
            if linfo is not None:
                lx, ly, lw, lh, x0s, y0s, sc = linfo
                if lx <= vx < lx + lw and ly <= vy < ly + lh:
                    roi_x = x0s + (vx - lx) / sc; roi_y = y0s + (vy - ly) / sc
                else:
                    roi_x = vx / dscale; roi_y = vy / dscale
            else:
                roi_x = vx / dscale; roi_y = vy / dscale
            gray = cv2.cvtColor(lock_crop[0], cv2.COLOR_BGR2GRAY)
            pt   = np.array([[[roi_x, roi_y]]], dtype=np.float32)
            crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
            try:
                ref = cv2.cornerSubPix(gray, pt, (3, 3), (-1, -1), crit)
                rx, ry = float(ref[0,0,0]), float(ref[0,0,1])
                if (rx-roi_x)**2+(ry-roi_y)**2 > 4.0**2: rx, ry = roi_x, roi_y
            except cv2.error:
                rx, ry = roi_x, roi_y
            col, row = panel_sel_[0]
            panel_corrs_[:] = [c for c in panel_corrs_
                               if not (c["col"]==col and c["row"]==row)]
            panel_corrs_.append({"col": col, "row": row, "px": rx, "py": ry})
            print(f"  Placed col={col} row={row} -> ({rx:.1f},{ry:.1f})")
            nc = col + 1
            panel_sel_[0] = (nc, row) if nc < ic else None
            redraw_[0] = True

    cv2.setMouseCallback(WIN, on_mouse)
    _t_open = time.time()

    while True:
        if redraw_[0]:
            if mode[0] == "nav":
                raw  = vh.get_frame(cur[0])
                if raw is None: raw = np.zeros((roi_h, roi_w, 3), dtype=np.uint8)
                crop = crop_roi(raw, roi)
                if crop is None: crop = np.zeros((roi_h, roi_w, 3), dtype=np.uint8)
                cf_[0] = crop.copy()
                gray   = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                auto_c_[0] = _find_corners(gray, cols, rows)
                disp = cv2.resize(crop, (dw, dh), interpolation=cv2.INTER_LANCZOS4)
                _ready = (time.time() - _t_open) > 0.5
                if auto_c_[0] is not None:
                    dc = (auto_c_[0] * dscale).astype(np.float32)
                    _draw_cb_overlay(disp, dc, cols, rows, True)
                    put(disp, "Auto-detected — ENTER=panel  A=auto-calibrate",
                        (10, 22), scale=0.45, color=(0, 220, 100))
                elif _ready:
                    put(disp, "ENTER=panel mode   navigate with A/D [/] -/=   A=auto-cal",
                        (10, 22), scale=0.45)
                else:
                    put(disp, "Navigate to checkerboard frame then press ENTER",
                        (10, 22), scale=0.50, color=(0, 200, 255))
                put(disp, f"vf={cur[0]}   ENTER=panel mode   A=auto-cal   Q=abort",
                    (10, dh-10), scale=0.38, color=C_DIM)
                if 0 <= mx[0] < dw and 0 <= my[0] < dh:
                    loupe_[0] = _loupe_hires(disp, cf_[0], mx[0], my[0], dscale, dw, dh)
                else:
                    loupe_[0] = None
                cv2.imshow(WIN, disp)
                if _win_w[0] != dw:
                    cv2.resizeWindow(WIN, dw, dh + 60); _win_w[0] = dw
                _tb_upd[0] = True
                cv2.setTrackbarPos("Frame", WIN, cur[0])
                _tb_upd[0] = False

            elif mode[0] == "panel" and phase[0] == "place":
                video = cv2.resize(lock_crop[0], (dw, dh), interpolation=cv2.INTER_LANCZOS4)
                proj  = _compute_proj()
                if proj is not None:
                    for _px, _py in proj:
                        _dpx = int(round(_px*dscale)); _dpy = int(round(_py*dscale))
                        if 0<=_dpx<dw and 0<=_dpy<dh:
                            cv2.circle(video, (_dpx, _dpy), 2, C_PROJ, -1)
                for c in panel_corrs_:
                    dpx = int(round(c["px"]*dscale)); dpy = int(round(c["py"]*dscale))
                    cv2.circle(video, (dpx, dpy), 5, C_PLACED, -1)
                    cv2.circle(video, (dpx, dpy), 5, (255,255,255), 1)
                    put(video, f"{c['col']},{c['row']}", (dpx+6, dpy-3),
                        scale=0.30, color=(220,220,80))
                vmx = mx[0] - _GP_W
                if 0 <= vmx < dw and 0 <= my[0] < dh:
                    loupe_[0] = _loupe_hires(video, lock_crop[0],
                                             vmx, my[0], dscale, dw, dh)
                else:
                    loupe_[0] = None
                n   = len(panel_corrs_); rdy = n >= _MIN_PTS
                sel_txt = (f"col={panel_sel_[0][0]} row={panel_sel_[0][1]}"
                           if panel_sel_[0] else "<- click dot in grid panel")
                put(video, f"LOCKED vf={lock_vf[0]}  {n} pts  selected: {sel_txt}",
                    (8, 22), scale=0.42, color=(255,255,255))
                hint = ("ENTER=preview" if rdy else f"place {_MIN_PTS-n} more pts then ENTER")
                put(video, f"{hint}   U=undo  R=clear  ESC=nav",
                    (8, dh-10), scale=0.38, color=C_DIM)
                placed = {(c["col"], c["row"]) for c in panel_corrs_}
                panel_img, cw, ch, ox, oy = _draw_sgrid_panel(dh, ic, ir, placed, panel_sel_[0])
                panel_geo_[0] = (cw, ch, ox, oy)
                cv2.imshow(WIN, np.hstack([panel_img, video]))
                if _win_w[0] != _GP_W + dw:
                    cv2.resizeWindow(WIN, _GP_W+dw, dh+60); _win_w[0] = _GP_W+dw

            elif mode[0] == "panel" and phase[0] == "confirm":
                video = cv2.resize(lock_crop[0], (dw, dh), interpolation=cv2.INTER_LANCZOS4)
                proj  = panel_proj_[0]
                if proj is not None:
                    for _r in range(ir):
                        for _c in range(ic):
                            idx  = _r*ic+_c
                            p0x  = int(round(proj[idx][0]*dscale))
                            p0y  = int(round(proj[idx][1]*dscale))
                            if _c < ic-1:
                                p1x = int(round(proj[idx+1][0]*dscale))
                                p1y = int(round(proj[idx+1][1]*dscale))
                                if 0<=p0x<dw and 0<=p0y<dh and 0<=p1x<dw and 0<=p1y<dh:
                                    cv2.line(video,(p0x,p0y),(p1x,p1y),C_PROJ,1)
                            if _r < ir-1:
                                p2x = int(round(proj[idx+ic][0]*dscale))
                                p2y = int(round(proj[idx+ic][1]*dscale))
                                if 0<=p0x<dw and 0<=p0y<dh and 0<=p2x<dw and 0<=p2y<dh:
                                    cv2.line(video,(p0x,p0y),(p2x,p2y),C_PROJ,1)
                for c in panel_corrs_:
                    dpx = int(round(c["px"]*dscale)); dpy = int(round(c["py"]*dscale))
                    cv2.circle(video,(dpx,dpy),6,C_PLACED,-1)
                    cv2.circle(video,(dpx,dpy),7,(255,255,255),1)
                for _msg, _col, _yoff in [
                    ("ENTER = CALIBRATE",    (0,220,100), -34),
                    ("ESC   = BACK TO ADJUST",(180,180,60), 8),
                ]:
                    (_tw,_th),_ = cv2.getTextSize(_msg,cv2.FONT_HERSHEY_SIMPLEX,0.9,2)
                    _cx=(dw-_tw)//2; _cy=dh//2+_yoff
                    cv2.rectangle(video,(_cx-12,_cy-_th-8),(_cx+_tw+12,_cy+10),(0,0,0),-1)
                    cv2.putText(video,_msg,(_cx,_cy),cv2.FONT_HERSHEY_SIMPLEX,0.9,_col,2,cv2.LINE_AA)
                loupe_[0] = None
                cv2.imshow(WIN, video)
                if _win_w[0] != dw:
                    cv2.resizeWindow(WIN, dw, dh+60); _win_w[0] = dw

            redraw_[0] = False

        key = cv2.waitKeyEx(30)
        if key == -1:
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1: break
            continue
        k8 = key & 0xFF
        if k8 == ord('q'): break
        if k8 == 27:
            if mode[0] == "panel":
                if phase[0] == "confirm":
                    phase[0] = "place"; print("  Back to placement.")
                else:
                    mode[0]  = "nav";   print("  Back to nav.")
                redraw_[0] = True; continue
            break
        if k8 == ord('r') and mode[0] == "panel" and phase[0] == "place":
            panel_corrs_.clear(); panel_sel_[0] = None
            print("  Cleared."); redraw_[0] = True; continue
        if k8 == ord('u') and mode[0] == "panel" and phase[0] == "place":
            if panel_corrs_:
                c = panel_corrs_.pop(); panel_sel_[0] = (c["col"], c["row"])
                print(f"  Undo: removed col={c['col']} row={c['row']}")
                redraw_[0] = True
            continue
        if k8 == ord('a') and mode[0] == "nav" and auto_c_[0] is not None:
            img_pts = auto_c_[0]
            obj_pts = np.array([[_c*sq, _r*sq, 0.0]
                                for _r in range(ir) for _c in range(ic)], dtype=np.float32)
            if _do_cal(img_pts, obj_pts, cur[0]): break
            continue
        if is_enter(key):
            if mode[0] == "nav":
                if (time.time() - _t_open) < 0.5: continue
                lock_vf[0] = cur[0]
                raw  = vh.get_frame(cur[0])
                crop = crop_roi(raw, roi) if raw is not None else None
                lock_crop[0] = (crop.copy() if crop is not None
                                else np.zeros((roi_h, roi_w, 3), dtype=np.uint8))
                panel_corrs_.clear(); panel_sel_[0] = None
                panel_geo_[0] = None; panel_proj_[0] = None
                mode[0] = "panel"; phase[0] = "place"; redraw_[0] = True
                print(f"\n  Panel mode — LOCKED to vf={lock_vf[0]}")
                print(f"  Click a dot in the LEFT GRID PANEL, then click that corner in the video.")
                continue
            elif mode[0] == "panel" and phase[0] == "place":
                if len(panel_corrs_) < _MIN_PTS:
                    print(f"  Need >={_MIN_PTS} pts, have {len(panel_corrs_)}"); continue
                proj = _compute_proj()
                if proj is None:
                    print("  [!] Projection failed (need 4+ spread pts)."); continue
                panel_proj_[0] = proj; phase[0] = "confirm"
                n_vis = sum(1 for p in proj
                            if 0<=int(round(p[0]*dscale))<dw
                            and 0<=int(round(p[1]*dscale))<dh)
                print(f"  Grid preview: {n_vis} corners visible — ENTER=calibrate, ESC=adjust")
                redraw_[0] = True; continue
            elif mode[0] == "panel" and phase[0] == "confirm":
                img_pts = np.array([[c["px"], c["py"]] for c in panel_corrs_], dtype=np.float32)
                obj_pts = np.array([[c["col"]*sq, c["row"]*sq, 0.0]
                                    for c in panel_corrs_], dtype=np.float32)
                if _do_cal(img_pts, obj_pts, lock_vf[0]): break
                continue
        nf = nav_keys(key, cur[0], total)
        if nf is not None:
            cur[0] = nf; redraw_[0] = True
            _tb_upd[0] = True
            cv2.setTrackbarPos("Frame", WIN, cur[0])
            _tb_upd[0] = False

    cv2.destroyWindow(WIN); vh.close()
    if result[0] is None:
        print("  Grid calibration not completed.")
        return None
    return result[0]

# ── Step 4: Sensor correspondences + RANSAC pose ──────────────────────────────

def step_sensor_click(video_path, mt_path, roi, sync, intrinsics,
                      allowed_sids=None, ransac_threshold=RANSAC_REPR_ERR):
    print(f"\n── Step 4: Sensor Correspondences + RANSAC Pose ─────────────────────────")
    print(f"  Click sensor in panel, then click its position in video (click = saved).")
    print(f"  RANSAC auto-solves after each click once ≥6 pts.  Shift+D=delete selected.")
    print(f"  E=edit selected  O/I=next outlier/inlier  X=delete outliers  T=sort residuals")
    print(f"  RANSAC threshold: {ransac_threshold:.1f} px")

    mt  = MTData.from_file(mt_path)
    vh  = VideoHandler(video_path)
    fps = vh.fps; total = vh.frame_count

    K    = np.array(intrinsics["camera_matrix"], dtype=np.float64)
    dist = np.array(intrinsics["dist_coeffs"],   dtype=np.float64).flatten()

    roi_h = roi["y2"] - roi["y1"]; roi_w = roi["x2"] - roi["x1"]
    dw, dh, dscale = disp_scale(roi_w, roi_h)

    if allowed_sids is not None:
        sids = sorted(s for s in mt.sensors_present() if s in set(allowed_sids))
    else:
        sids = sorted(mt.sensors_present())
    if not sids:
        raise RuntimeError("No sensors found matching --sensors filter.")
    print(f"  Showing {len(sids)} sensors: {sids}")

    PANEL_W  = 560
    total_w  = dw + PANEL_W
    cur      = [max(0, sync.get("video_frame", 0))]
    sel_sid  = [None]
    pool      : list[dict] = []
    raw_clicks: list[dict] = []   # every click ever made, never pruned
    pose_res = [None]
    show_lbl = [True]
    _r_armed = [False]
    redraw_  = [True]
    mx       = [dw // 2]; my = [dh // 2]; loupe_ = [None]; cf_ = [None]
    panel_rows = [{}]
    corr_rows  = [{}]
    sensor_region = [(0, 0)]
    corr_region   = [(0, 0)]
    p_scroll   = [0]; max_scroll = [0]
    c_scroll   = [0]; max_c_scroll = [0]
    sensor_dn_btn = [None]   # (y0, y1) of "v more sensors" click target
    corr_dn_btn   = [None]   # (y0, y1) of "v more pts" click target
    corr_order = [[]]
    corr_page  = [1]
    last_added = [None]
    selected_corr = [None]
    edit_corr = [None]
    sort_by_resid = [True]

    WIN = "Pose — auto-solve + correspondence list"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, total_w, dh + 60)
    cv2.createTrackbar("Frame", WIN, cur[0], total - 1,
                       lambda v: (cur.__setitem__(0, v), redraw_.__setitem__(0, True)))

    def _get_proj_frame():
        if pose_res[0] is None: return None
        rv = pose_res[0]["rvec"]; tv = pose_res[0]["tvec"]
        mf_raw = _mt_frame_for(cur[0], sync, fps)
        mf     = _closest_mt_frame(mt, mf_raw)
        try: frame_poses = mt.get_frame(mf)
        except KeyError: return None
        out = {}
        for sid, pose in frame_poses.items():
            if sid not in set(sids): continue
            pt = np.array([[[pose.x, pose.y, pose.z]]], dtype=np.float64)
            p2, _ = cv2.projectPoints(pt, rv, tv, K, dist)
            out[sid] = (float(p2[0,0,0]), float(p2[0,0,1]))
        return out

    def _project_corr(c):
        if pose_res[0] is None:
            return None
        rv = pose_res[0]["rvec"]; tv = pose_res[0]["tvec"]
        pt = np.array([[[c["mt_x"], c["mt_y"], c["mt_z"]]]], dtype=np.float64)
        p2, _ = cv2.projectPoints(pt, rv, tv, K, dist)
        return float(p2[0,0,0]), float(p2[0,0,1])

    def _ordered_corr_indices():
        idxs = list(range(len(pool)))
        if sort_by_resid[0]:
            idxs.sort(key=lambda i: (pool[i].get("residual_px", -1.0), i), reverse=True)
        return idxs

    def _ensure_corr_visible(idx=None):
        if idx is None:
            idx = selected_corr[0]
        order = corr_order[0] or _ordered_corr_indices()
        if idx is None or idx not in order:
            return
        pos = order.index(idx)
        page = max(1, corr_page[0])
        if pos < c_scroll[0]:
            c_scroll[0] = pos
        elif pos >= c_scroll[0] + page:
            c_scroll[0] = pos - page + 1
        c_scroll[0] = max(0, min(c_scroll[0], max(0, len(order) - page)))

    def _select_corr(idx):
        if idx is None or not (0 <= idx < len(pool)):
            selected_corr[0] = None
            return
        selected_corr[0] = idx
        last_added[0] = None
        cur[0] = pool[idx]["video_frame"]
        cv2.setTrackbarPos("Frame", WIN, cur[0])
        _ensure_corr_visible(idx)

    def _move_selected(delta):
        order = corr_order[0] or _ordered_corr_indices()
        if not order:
            return
        idx = selected_corr[0]
        pos = order.index(idx) if idx in order else 0
        pos = max(0, min(len(order) - 1, pos + delta))
        _select_corr(order[pos])

    def _jump_class(want_inlier):
        if pose_res[0] is None:
            print("  Solve first; no inlier/outlier labels yet.")
            return
        order = corr_order[0] or _ordered_corr_indices()
        candidates = [i for i in order if pool[i].get("inlier") is want_inlier]
        if not candidates:
            print("  No matching points.")
            return
        start = -1
        if selected_corr[0] in order:
            start = order.index(selected_corr[0])
        for idx in candidates:
            if order.index(idx) > start:
                _select_corr(idx); return
        _select_corr(candidates[0])

    def _delete_indices(indices):
        if not indices:
            return
        removed = []
        for idx in sorted(indices, reverse=True):
            if 0 <= idx < len(pool):
                removed.append(pool.pop(idx))
        selected_corr[0] = min(selected_corr[0] or 0, len(pool) - 1) if pool else None
        last_added[0] = None
        edit_corr[0] = None
        _refresh_pose(verbose=False)
        _ensure_corr_visible()
        if selected_corr[0] is not None:
            cur[0] = pool[selected_corr[0]]["video_frame"]
            cv2.setTrackbarPos("Frame", WIN, cur[0])
        print(f"  [delete] removed {len(removed)} point(s).")

    def _replace_or_add_corr(entry, replace_idx=None):
        # Always record in raw log first (never pruned, includes re-clicks)
        raw_clicks.append(dict(entry))
        try:
            _write_clicks_xlsx(raw_clicks)
        except Exception as e:
            print(f"  [xlsx] write failed: {e}")

        if replace_idx is None:
            for i, c in enumerate(pool):
                if c["sensor_id"] == entry["sensor_id"] and c["video_frame"] == entry["video_frame"]:
                    replace_idx = i
                    break
        if replace_idx is not None and 0 <= replace_idx < len(pool):
            pool[replace_idx].update(entry)
            selected_corr[0] = replace_idx
            last_added[0] = None
            print(f"  [replace] S{entry['sensor_id']} vf={entry['video_frame']} "
                  f"({entry['px']:.1f},{entry['py']:.1f})")
        else:
            pool.append(entry)
            selected_corr[0] = len(pool) - 1
            last_added[0] = selected_corr[0]
            print(f"  [+] S{entry['sensor_id']} ({SENSOR_LABELS.get(entry['sensor_id'],'')}) "
                  f"vf={entry['video_frame']} ({entry['px']:.1f},{entry['py']:.1f})  "
                  f"[{len(pool)} pts]")
        edit_corr[0] = None
        _refresh_pose(verbose=False)
        _ensure_corr_visible()

    def _sensor_summary_lines():
        by_sid = {}
        for c in pool:
            by_sid.setdefault(c["sensor_id"], []).append(c)
        lines = []
        for sid in sorted(by_sid):
            items = by_sid[sid]
            n = len(items)
            nin = sum(1 for c in items if c.get("inlier"))
            vals = [c.get("residual_px") for c in items if c.get("residual_px") is not None]
            worst = max(vals) if vals else None
            rtxt = "--" if worst is None else f"{worst:.1f}px"
            lines.append((sid, f"S{sid:02d}: {nin}/{n} inlier, residual {rtxt}"))
        return lines

    def _refresh_pose(verbose=False):
        if len(pool) < 6:
            pose_res[0] = None
            for c in pool:
                c.pop("residual_px", None)
                c.pop("inlier", None)
            return False
        if verbose:
            print(f"\n  Solving with {len(pool)} correspondences ...")
            _spread_report(pool)
        res = _solve_pnp_ransac(pool, K, dist, threshold=ransac_threshold)
        if res is None:
            pose_res[0] = None
            for c in pool:
                c.pop("residual_px", None)
                c.pop("inlier", None)
            return False
        inl_set = set(res["inl_idx"].tolist())
        for i, c in enumerate(pool):
            c["residual_px"] = float(res["resid"][i])
            c["inlier"] = (i in inl_set)
        pose_res[0] = res
        if verbose:
            _print_ransac_report(pool, res)
        return True

    def _draw_sensor_panel():
        panel   = np.full((dh, PANEL_W, 3), (35,35,35), dtype=np.uint8)
        put(panel, "Sensors", (6, 18), scale=0.40)
        cv2.line(panel, (0,_SP_HDR+2), (PANEL_W,_SP_HDR+2), (55,55,55), 1)
        n_pts  = len(pool); n_frs = len({c["video_frame"] for c in pool})
        solved = pose_res[0] is not None
        if solved:
            rms=pose_res[0]["inl_rms"]; ni=pose_res[0]["n_inl"]; nt=pose_res[0]["n_total"]
            put(panel, f"SOLVED  RMS={rms:.2f}px  {ni}/{nt}",
                (6,dh-20), scale=0.34, color=C_INLIER)
        put(panel, f"{n_pts} pts / {n_frs} frames", (6,dh-6), scale=0.34, color=C_DIM)
        max_vis = max(4, min(8, max(4, (dh - 250) // _SP_ROW)))
        ms = max(0, len(sids) - max_vis)
        max_scroll[0] = ms
        p_scroll[0]   = max(0, min(p_scroll[0], ms))
        vis = sids[p_scroll[0]: p_scroll[0] + max_vis]
        corr_counts = {}
        for c in pool: corr_counts[c["sensor_id"]] = corr_counts.get(c["sensor_id"],0)+1
        inl_counts = {}
        worst_resid = {}
        for c in pool:
            r = c.get("residual_px")
            if r is not None:
                sid = c["sensor_id"]
                worst_resid[sid] = max(worst_resid.get(sid, 0.0), float(r))
        if solved:
            inl_set = set(pose_res[0]["inl_idx"].tolist())
            for i, c in enumerate(pool):
                if i in inl_set:
                    inl_counts[c["sensor_id"]] = inl_counts.get(c["sensor_id"],0)+1
        row_map = {}; y = _SP_HDR + _SP_ROW
        sensor_region[0] = (_SP_HDR + 2, _SP_HDR + max_vis * _SP_ROW + 8)
        for sid in vis:
            lbl = SENSOR_LABELS.get(sid, f"S{sid}"); cnt = corr_counts.get(sid,0)
            lbl_short = lbl[:18]
            txt = f"S{sid:02d} {lbl_short}"
            if cnt > 0:
                if solved:
                    rtxt = "--" if sid not in worst_resid else f"{worst_resid[sid]:.1f}px"
                    txt += f"  {inl_counts.get(sid,0)}/{cnt}  {rtxt}"
                else:
                    txt += f"  {cnt} pts"
            yt = y-_SP_ROW+2; yb = y+2
            if sid == sel_sid[0]:
                cv2.rectangle(panel,(2,yt),(PANEL_W-2,yb),(40,80,40),-1); color=C_SEL
            elif cnt>0:
                color = C_PLACED if not solved else (
                    C_INLIER if inl_counts.get(sid,0)==cnt else C_OUTLIER)
            else:
                color = C_DIM
            put(panel, txt, (6, y), scale=0.34, color=color)
            row_map[sid] = (yt, yb); y += _SP_ROW
        panel_rows[0] = row_map
        if p_scroll[0]>0: put(panel,"^ scroll",(6,_SP_HDR+6),scale=0.28,color=C_DIM)
        if p_scroll[0]<ms:
            put(panel,"v more sensors",(6,y+2),scale=0.28,color=(0,180,255))
            sensor_dn_btn[0] = (y - 4, y + 16)
        else:
            sensor_dn_btn[0] = None

        sum_y = y + 10
        cv2.line(panel, (0, sum_y - 4), (PANEL_W, sum_y - 4), (55,55,55), 1)
        put(panel, "Sensor residual summary", (6, sum_y + 14), scale=0.34, color=C_TEXT)
        sy = sum_y + 32
        for sid, txt in _sensor_summary_lines()[:3]:
            items = [c for c in pool if c["sensor_id"] == sid]
            bad = any(c.get("inlier") is False for c in items)
            color = C_OUTLIER if bad else (C_INLIER if solved else C_PLACED)
            put(panel, txt, (6, sy), scale=0.30, color=color)
            sy += 16
        list_y = sy + 10
        cv2.line(panel, (0, list_y - 4), (PANEL_W, list_y - 4), (55,55,55), 1)
        sort_txt = "worst first" if sort_by_resid[0] else "click order"
        put(panel, f"Correspondences ({sort_txt})", (6, list_y + 14),
            scale=0.38, color=C_TEXT)
        put(panel, "#  sensor/name              vf       residual", (6, list_y + 31),
            scale=0.30, color=C_DIM)
        row_y = list_y + 51
        max_corr_vis = max(1, (dh - row_y - 28) // _SP_ROW)
        corr_page[0] = max_corr_vis
        order = _ordered_corr_indices()
        corr_order[0] = order
        _ensure_corr_visible()
        mc = max(0, len(order) - max_corr_vis)
        max_c_scroll[0] = mc
        c_scroll[0] = max(0, min(c_scroll[0], mc))
        corr_map = {}
        corr_region[0] = (list_y, dh - 26)
        for i in order[c_scroll[0]: c_scroll[0] + max_corr_vis]:
            c = pool[i]
            yt = row_y - _SP_ROW + 4; yb = row_y + 3
            if i == selected_corr[0]:
                cv2.rectangle(panel, (2, yt), (PANEL_W - 2, yb), (55, 70, 95), -1)
                color = (255, 170, 70)
            elif solved and "inlier" in c:
                color = C_INLIER if c["inlier"] else C_OUTLIER
            else:
                color = C_PLACED
            resid = c.get("residual_px")
            rtxt = "--" if resid is None else f"{resid:5.1f}px"
            status = "" if "inlier" not in c else (" ok" if c["inlier"] else " out")
            name = SENSOR_LABELS.get(c["sensor_id"], f"S{c['sensor_id']}")[:18]
            put(panel, f"{i+1:02d} S{c['sensor_id']:02d} {name:<18} {c['video_frame']:6d}  {rtxt}{status}",
                (6, row_y), scale=0.32, color=color)
            corr_map[i] = (yt, yb)
            row_y += _SP_ROW
        corr_rows[0] = corr_map
        if c_scroll[0] > 0:
            put(panel, "^ more pts", (PANEL_W - 82, list_y + 14), scale=0.28, color=(0,180,255))
        if c_scroll[0] < mc:
            put(panel, "v more pts", (PANEL_W - 82, dh - 30), scale=0.28, color=(0,180,255))
            corr_dn_btn[0] = (dh - 44, dh - 6)
        else:
            corr_dn_btn[0] = None
        return panel

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_MOUSEMOVE:
            mx[0]=x; my[0]=y; redraw_[0]=True; return
        if event == cv2.EVENT_MOUSEWHEEL and x >= dw:
            sy0, sy1 = sensor_region[0]
            cy0, cy1 = corr_region[0]
            if cy0 <= y < cy1:
                c_scroll[0] = max(0, min(max_c_scroll[0],
                                          c_scroll[0] + (-1 if flags > 0 else 1)))
                order = corr_order[0] or _ordered_corr_indices()
                if order:
                    selected_corr[0] = order[min(c_scroll[0], len(order) - 1)]
                    cur[0] = pool[selected_corr[0]]["video_frame"]
                    cv2.setTrackbarPos("Frame", WIN, cur[0])
            elif sy0 <= y < sy1:
                p_scroll[0] = max(0,min(max_scroll[0], p_scroll[0]+(-1 if flags>0 else 1)))
            redraw_[0]=True; return
        if event != cv2.EVENT_LBUTTONDOWN: return
        if x >= dw:
            for sid,(yt,yb) in panel_rows[0].items():
                if yt <= y < yb:
                    sel_sid[0]=sid
                    print(f"  -> S{sid} {SENSOR_LABELS.get(sid,'')} selected")
                    redraw_[0]=True; return
            for idx,(yt,yb) in corr_rows[0].items():
                if yt <= y < yb:
                    _select_corr(idx)
                    print(f"  -> selected point {idx+1}: S{pool[idx]['sensor_id']} vf={cur[0]}")
                    redraw_[0]=True; return
            # scroll sensor list
            sdn = sensor_dn_btn[0]
            sy0, sy1 = sensor_region[0]
            if sdn and sdn[0] <= y < sdn[1]:
                p_scroll[0] = min(max_scroll[0], p_scroll[0] + 1)
                redraw_[0] = True; return
            if y < sy0 and p_scroll[0] > 0:
                p_scroll[0] = max(0, p_scroll[0] - 1)
                redraw_[0] = True; return
            # scroll corr list
            cdn = corr_dn_btn[0]
            if cdn and cdn[0] <= y < cdn[1]:
                c_scroll[0] = min(max_c_scroll[0], c_scroll[0] + 1)
                redraw_[0] = True; return
            cy0, cy1 = corr_region[0]
            if cy0 <= y < cy0 + _SP_ROW and c_scroll[0] > 0:
                c_scroll[0] = max(0, c_scroll[0] - 1)
                redraw_[0] = True; return
            return
        replace_idx = edit_corr[0]
        if replace_idx is not None and 0 <= replace_idx < len(pool):
            sel_sid[0] = pool[replace_idx]["sensor_id"]
        if sel_sid[0] is None:
            print("  Select a sensor in the right panel first."); return
        linfo = loupe_[0]
        if linfo is not None:
            lx,ly,lw,lh,x0s,y0s,sc = linfo
            if lx<=x<lx+lw and ly<=y<ly+lh:
                roi_x=x0s+(x-lx)/sc; roi_y=y0s+(y-ly)/sc
            else:
                roi_x=x/dscale; roi_y=y/dscale
        else:
            roi_x=x/dscale; roi_y=y/dscale
        sid=sel_sid[0]; vf=cur[0]
        mf_raw=_mt_frame_for(vf,sync,fps); mf=_closest_mt_frame(mt,mf_raw)
        try:
            frame_poses=mt.get_frame(mf)
            if sid not in frame_poses:
                print(f"  [!] S{sid} not in MT frame {mf} (vf={vf})"); return
            pose=frame_poses[sid]
        except KeyError:
            print(f"  [!] MT frame {mf} not found"); return
        entry={"sensor_id":sid,"px":float(roi_x),"py":float(roi_y),
               "video_frame":vf,"mt_frame":mf,
               "mt_x":float(pose.x),"mt_y":float(pose.y),"mt_z":float(pose.z)}
        _replace_or_add_corr(entry, replace_idx=replace_idx)
        redraw_[0]=True

    cv2.setMouseCallback(WIN, on_mouse)

    while True:
        if redraw_[0]:
            raw  = vh.get_frame(cur[0])
            if raw is None: raw = np.zeros((roi_h, roi_w, 3), dtype=np.uint8)
            crop = crop_roi(raw, roi)
            if crop is None: crop = np.zeros((roi_h, roi_w, 3), dtype=np.uint8)
            cf_[0] = crop.copy()
            disp = cv2.resize(crop, (dw, dh), interpolation=cv2.INTER_LANCZOS4)
            if 0 <= mx[0] < dw and 0 <= my[0] < dh:
                loupe_[0] = _loupe_hires(disp, cf_[0], mx[0], my[0], dscale, dw, dh)
            else:
                loupe_[0] = None
            proj = _get_proj_frame()
            if proj:
                for sid,(px_,py_) in proj.items():
                    dpx=int(round(px_*dscale)); dpy=int(round(py_*dscale))
                    if 0<=dpx<dw and 0<=dpy<dh:
                        cv2.circle(disp,(dpx,dpy),6,C_PROJ,2)
                        if show_lbl[0]:
                            put(disp,f"S{sid}",(dpx+9,dpy-5),scale=0.36,color=C_PROJ)
            solved = pose_res[0] is not None
            sel_proj = None
            if (selected_corr[0] is not None and 0 <= selected_corr[0] < len(pool)
                    and pool[selected_corr[0]]["video_frame"] == cur[0]):
                sc = pool[selected_corr[0]]
                sx = int(round(sc["px"] * dscale)); sy = int(round(sc["py"] * dscale))
                cv2.circle(disp, (sx, sy), 4, (255, 0, 0), -1)
                cv2.circle(disp, (sx, sy), 5, (255, 255, 255), 1)
                put(disp, f"S{sc['sensor_id']} click", (sx + 10, sy - 8),
                    scale=0.38, color=(255, 0, 0))
                sel_proj = _project_corr(sc)
                if sel_proj is not None:
                    pxp = int(round(sel_proj[0] * dscale))
                    pyp = int(round(sel_proj[1] * dscale))
                    pcol = C_INLIER if sc.get("inlier") else C_PROJ
                    cv2.line(disp, (sx, sy), (pxp, pyp), pcol, 2, cv2.LINE_AA)
                    cv2.circle(disp, (pxp, pyp), 8, pcol, 2)
                    put(disp, "proj", (pxp + 10, pyp - 8), scale=0.38, color=pcol)
                    resid = sc.get("residual_px")
                    if resid is not None:
                        status = "INLIER" if sc.get("inlier") else "OUTLIER"
                        put(disp, f"S{sc['sensor_id']} {status} residual {resid:.1f}px",
                            (10, 54), scale=0.78, color=pcol, thick=2)
            for i,c in enumerate(pool):
                if c["video_frame"]!=cur[0]: continue
                dpx=int(round(c["px"]*dscale)); dpy=int(round(c["py"]*dscale))
                if i == selected_corr[0]:
                    dot_col=(255, 0, 0)
                elif i==last_added[0]:
                    dot_col=(0,220,255)
                elif solved and "inlier" in c:
                    dot_col=C_INLIER if c["inlier"] else C_OUTLIER
                else:
                    dot_col=C_PLACED
                cv2.circle(disp,(dpx,dpy),3,dot_col,-1)
                cv2.circle(disp,(dpx,dpy),3,(255,255,255),1)
                if show_lbl[0]:
                    sid=c["sensor_id"]
                    put(disp,f"S{sid}",(dpx+7,dpy-4),scale=0.36,color=dot_col)
            ts=cur[0]/fps; mm,ss=divmod(ts,60); n=len(pool)
            if solved:
                rms=pose_res[0]["inl_rms"]; ni=pose_res[0]["n_inl"]; nt=pose_res[0]["n_total"]
                hdr=f"SOLVED  RMS={rms:.2f}px  {ni}/{nt} inliers  Q=save/quit"
                hdr_col=(0,220,100)
            else:
                sel_txt=(f"S{sel_sid[0]} {SENSOR_LABELS.get(sel_sid[0],'')}"
                         if sel_sid[0] is not None else "<- select sensor in panel")
                hdr=f"vf={cur[0]}  {int(mm):02d}:{ss:05.2f}  {n} pts  active: {sel_txt}"
                hdr_col=C_SEL if sel_sid[0] is not None else C_TEXT
            put(disp, hdr, (10, 22), scale=0.44, color=hdr_col)
            if n >= 6:
                put(disp,"auto-solve live  click list=inspect  Shift+D=delete  U=undo  L=labels",
                    (10,dh-10),scale=0.38,color=C_DIM)
            else:
                put(disp,f"Need {6-n} more pts for live solve.  Shift+D=delete  U=undo",
                    (10,dh-10),scale=0.38,color=C_DIM)
            panel = _draw_sensor_panel()
            cv2.imshow(WIN, np.hstack([disp, panel]))
            cv2.setTrackbarPos("Frame", WIN, cur[0])
            redraw_[0] = False

        key = cv2.waitKeyEx(30)
        if key == -1:
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1: break
            continue
        k8 = key & 0xFF

        if k8 == ord('q'): break
        if k8 == 27:       break
        if k8 == ord('l'):
            show_lbl[0] = not show_lbl[0]; redraw_[0] = True; continue
        if k8 in (ord('t'), ord('T')):
            sort_by_resid[0] = not sort_by_resid[0]
            _ensure_corr_visible()
            print(f"  Correspondence sort: {'worst residual first' if sort_by_resid[0] else 'click order'}")
            redraw_[0] = True; continue
        if key in (_KEY_UP,) or k8 == 82:
            _move_selected(-1); redraw_[0] = True; continue
        if key in (_KEY_DOWN,) or k8 == 84:
            _move_selected(1); redraw_[0] = True; continue
        if key in (_KEY_PGUP,) or k8 == 85:
            c_scroll[0] = max(0, c_scroll[0] - max(1, corr_page[0]))
            order = corr_order[0] or _ordered_corr_indices()
            if order: _select_corr(order[min(c_scroll[0], len(order) - 1)])
            redraw_[0] = True; continue
        if key in (_KEY_PGDN,) or k8 == 86:
            c_scroll[0] = min(max_c_scroll[0], c_scroll[0] + max(1, corr_page[0]))
            order = corr_order[0] or _ordered_corr_indices()
            if order: _select_corr(order[min(c_scroll[0], len(order) - 1)])
            redraw_[0] = True; continue
        if key in (_KEY_HOME,) or k8 == 80:
            order = corr_order[0] or _ordered_corr_indices()
            if order: _select_corr(order[0])
            redraw_[0] = True; continue
        if key in (_KEY_END,) or k8 == 87:
            order = corr_order[0] or _ordered_corr_indices()
            if order: _select_corr(order[-1])
            redraw_[0] = True; continue
        if k8 in (ord('e'), ord('E')):
            if selected_corr[0] is not None and 0 <= selected_corr[0] < len(pool):
                edit_corr[0] = selected_corr[0]
                c = pool[edit_corr[0]]
                sel_sid[0] = c["sensor_id"]
                cur[0] = c["video_frame"]
                cv2.setTrackbarPos("Frame", WIN, cur[0])
                print(f"  [edit] Next video click replaces point {edit_corr[0]+1} "
                      f"S{c['sensor_id']} vf={c['video_frame']}.")
                redraw_[0] = True
            else:
                print("  Select a correspondence first.")
            continue
        if k8 in (ord('o'), ord('O')):
            _jump_class(False); redraw_[0] = True; continue
        if k8 in (ord('i'), ord('I')):
            _jump_class(True); redraw_[0] = True; continue
        if k8 in (ord('x'), ord('X')):
            if pose_res[0] is None:
                print("  No solve yet; no outliers to delete.")
                continue
            outliers = [i for i, c in enumerate(pool) if c.get("inlier") is False]
            if not outliers:
                print("  No current outliers.")
                continue
            _delete_indices(outliers)
            redraw_[0] = True
            continue
        if k8 == ord('r'):
            if _r_armed[0]:
                pool.clear(); pose_res[0]=None; last_added[0]=None; selected_corr[0]=None
                edit_corr[0]=None; c_scroll[0]=0
                _r_armed[0]=False; print("  [clear] All cleared."); redraw_[0]=True
            else:
                _r_armed[0]=True; print("  Press R again to clear all.")
            continue
        _r_armed[0] = False
        if k8 == ord('u'):
            if pool:
                c=pool.pop()
                last_added[0]=len(pool)-1 if pool else None
                selected_corr[0]=last_added[0]
                _refresh_pose(verbose=False)
                print(f"  [undo] S{c['sensor_id']} vf={c['video_frame']} removed. "
                      f"({len(pool)} pts remain)")
                redraw_[0]=True
            continue
        if k8 == ord('D'):
            idx = selected_corr[0]
            if idx is not None and 0 <= idx < len(pool):
                _delete_indices([idx])
                redraw_[0]=True
            else:
                print("  Select a point in the correspondence list first.")
            continue
        nf = nav_keys(key, cur[0], total)
        if nf is not None:
            cur[0]=nf; redraw_[0]=True
            cv2.setTrackbarPos("Frame", WIN, cur[0]); continue
        if is_enter(key):
            if len(pool) < 6:
                print(f"  Need >=6 correspondences, have {len(pool)}"); continue
            if not _refresh_pose(verbose=True):
                print("  [!] Solve failed — try more / better-spread correspondences"); continue
            redraw_[0]=True
            print(f"  Live solve refreshed.  Q=quit & save")

    cv2.destroyWindow(WIN); vh.close()
    if pose_res[0] is None:
        print(f"  [!] Pose step quit without a solve ({len(pool)} pts).")
        return None
    res = pose_res[0]
    return {"rvec": res["rvec"].flatten().tolist(),
            "tvec": res["tvec"].flatten().tolist(),
            "reprojection_error": res["inl_rms"],
            "n_total": res["n_total"], "n_inliers": res["n_inl"],
            "n_outliers": res["n_out"], "frac_rejected": res["frac_out"],
            "ransac_threshold": res["threshold"], "correspondences": pool}

# ── Orchestrator ──────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--video",   required=True)
    ap.add_argument("--mt",      required=True)
    ap.add_argument("--session", default=SESSION_FILE)
    ap.add_argument("--redo",    nargs="*", default=[], metavar="STEP",
                    help="Steps to redo: roi  sync  vpcal  pose")
    ap.add_argument("--sensors", nargs="*", type=int, default=None, metavar="SID")
    ap.add_argument("--ransac-threshold", type=float, default=RANSAC_REPR_ERR,
                    dest="ransac_threshold", metavar="PX")
    ap.add_argument("--cal-method", choices=["ruler", "corner"], default="ruler",
                    dest="cal_method",
                    help="ruler = ruler-based (default)  corner = checkerboard corner-click")
    args = ap.parse_args()

    redo = set(args.redo or [])
    sess = _load_session(args.session)

    _STEPS = ["roi", "sync", "vpcal", "pose"]
    _STEP_LABELS = {
        "roi":   lambda d: f"roi:   {d}",
        "sync":  lambda d: f"sync:  vf={d['video_frame']}  mt_frame={d['mt_frame']}",
        "vpcal": lambda d: (
            f"vpcal: FOV_H={d['fov_horizontal_deg']:.1f}°  f={d['fx']:.0f}px"
            f"  [{d.get('method','?')}]"
            + (f"  RMS={d['reprojection_error']:.3f}px"
               if "reprojection_error" in d else "")),
        "pose":  lambda d: (f"pose:  RMS={d['reprojection_error']:.2f}px  "
                            f"inliers={d['n_inliers']}/{d['n_total']}"),
    }

    _saved = [s for s in _STEPS if s in sess]
    if _saved and not redo:
        print(f"\n  Saved session: {args.session}")
        for s in _saved:
            print(f"    {_STEP_LABELS[s](sess[s])}")
        print(f"\n  Which steps to redo?")
        print(f"  Options: {' / '.join(_STEPS)}  |  all  |  none")
        raw = input("  > ").strip().lower()
        if raw in ("", "none"):   redo = set()
        elif raw == "all":        redo = set(_saved)
        else:                     redo = {t for t in raw.split() if t in _STEPS}
        if redo:
            print(f"  Redoing: {', '.join(sorted(redo, key=_STEPS.index))}")
        else:
            print(f"  Keeping all saved steps.")

    if "roi" in redo or "roi" not in sess:
        sess["roi"] = step_roi(args.video)
        _save_session(sess, args.session)
    else:
        print(f"  [skip] roi: {sess['roi']}")
    roi = sess["roi"]

    if "sync" in redo or "sync" not in sess:
        sess["sync"] = step_sync(args.video, args.mt, roi)
        _save_session(sess, args.session)
    else:
        s = sess["sync"]
        print(f"  [skip] sync: vf={s['video_frame']}  mt={s['mt_frame']}")
    sync = sess["sync"]

    if "vpcal" in redo or "vpcal" not in sess:
        if args.cal_method == "ruler":
            cal_result = step_rulercal(args.video, roi)
        else:
            cal_result = step_gridcal(args.video, roi)
        if cal_result is None:
            print("  Calibration not saved.  Re-run with --redo vpcal when ready.")
            return
        sess["vpcal"] = cal_result
        _save_session(sess, args.session)
    else:
        gc = sess["vpcal"]
        print(f"  [skip] vpcal: FOV_H={gc['fov_horizontal_deg']:.1f}°  "
              f"f={gc['fx']:.0f}px  [{gc.get('method','?')}]")
    intrinsics = sess["vpcal"]

    if "pose" in redo or "pose" not in sess:
        pose_result = step_sensor_click(
            args.video, args.mt, roi, sync, intrinsics,
            allowed_sids=args.sensors,
            ransac_threshold=args.ransac_threshold)
        if pose_result is not None:
            sess["pose"] = pose_result
            _save_session(sess, args.session)
        else:
            print("  Pose not saved.  Re-run with --redo pose when ready.")
            return
    else:
        p = sess["pose"]
        print(f"  [skip] pose: RMS={p['reprojection_error']:.2f}px  "
              f"inliers={p['n_inliers']}/{p['n_total']}")

    print("\n── Result ───────────────────────────────────────────────────────────────")
    gc = sess["vpcal"]; ps = sess["pose"]
    K  = np.array(gc["camera_matrix"])
    print(f"  fx={K[0,0]:.1f}  fy={K[1,1]:.1f}  cx={K[0,2]:.1f}  cy={K[1,2]:.1f}")
    print(f"  FOV_H:  {gc['fov_horizontal_deg']:.1f}°")
    print(f"  Method: {gc.get('method','?')}")
    print(f"  Pose RMS:   {ps['reprojection_error']:.2f} px")
    print(f"  Inliers:    {ps['n_inliers']}/{ps['n_total']}  "
          f"({100*(1-ps['frac_rejected']):.0f}%)")
    print(f"  Session: {args.session}")


if __name__ == "__main__":
    main()
