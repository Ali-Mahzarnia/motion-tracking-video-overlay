#!/usr/bin/env python3
"""
main_ba2.py — Single-camera intrinsic + pose calibration (v2)

Steps (each cached in session_ba2.json, re-run with --redo <step>):
  roi      — draw ROI rectangle on the video
  sync     — align one video frame to one MT frame
  gridcal  — checkerboard intrinsic calibration (panel + click-corner)
  pose     — sensor correspondence collection + RANSAC PnP solve

Usage:
  python main_ba2.py --video test.mp4 --mt "OMSNI 16 MT.txt"
  python main_ba2.py --video test.mp4 --mt "OMSNI 16 MT.txt" --redo pose
  python main_ba2.py --video test.mp4 --mt "OMSNI 16 MT.txt" --sensors 9 10 11
  python main_ba2.py --video test.mp4 --mt "OMSNI 16 MT.txt" --ransac-threshold 6.0
"""

from __future__ import annotations
import argparse, json, math, os, sys, time
import cv2
import numpy as np
from mt_loader import MTData, SENSOR_LABELS
from video_handler import VideoHandler

# ─── constants ────────────────────────────────────────────────────────────────

SESSION_FILE    = "session_ba2.json"
GRID_COLS       = 20
GRID_ROWS       = 29
GRID_SQ_CM      = 2.54
MT_HZ           = 240.0
RANSAC_REPR_ERR = 8.0    # px default
FOV_WARN_LO     = 45.0   # degrees
FOV_WARN_HI     = 80.0   # degrees

# colours (BGR)
C_SEL    = (80,  255, 130)
C_PLACED = (255, 190,  60)
C_PROJ   = (0,   220, 255)
C_DIM    = (130, 130, 130)
C_TEXT   = (220, 220, 220)
C_LOUPE  = (0,   255, 120)
C_PEND   = (0,   220, 255)   # pending dot (yellow-white)
C_INLIER = (60,  220,  60)
C_OUTLIER= (30,   30, 220)

# macOS arrow key codes from waitKeyEx
_KEY_LEFT  = 2424832
_KEY_RIGHT = 2555904
_KEY_UP    = 2490368
_KEY_DOWN  = 2621440

# grid panel geometry
_GP_W   = 300
_GP_M   = 12
_GP_HDR = 46
_GP_FTR = 36

# sensor panel geometry
_SP_W   = 290
_SP_ROW = 22
_SP_HDR = 28

# ─── display helpers ──────────────────────────────────────────────────────────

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

# ─── loupe ────────────────────────────────────────────────────────────────────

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
    lupe = cv2.resize(src_img[y0:y1, x0:x1], (lw, lh),
                      interpolation=cv2.INTER_LANCZOS4)
    lx = (dw - lw - 6) if mx_d < dw // 2 else 6
    ly = (dh - lh - 6) if my_d < dh // 2 else 6
    if lx < 0 or ly < 0 or lx + lw > dw or ly + lh > dh: return None
    draw_img[ly:ly + lh, lx:lx + lw] = lupe
    cv2.rectangle(draw_img, (lx, ly), (lx + lw - 1, ly + lh - 1), C_LOUPE, 2)
    cx_l = lx + int((mx_s - x0) * sc); cy_l = ly + int((my_s - y0) * sc)
    cv2.line(draw_img, (cx_l - 14, cy_l), (cx_l + 14, cy_l), C_LOUPE, 1)
    cv2.line(draw_img, (cx_l, cy_l - 14), (cx_l, cy_l + 14), C_LOUPE, 1)
    return lx, ly, lw, lh, x0, y0, sc

# ─── checkerboard helpers ─────────────────────────────────────────────────────

def _find_corners(gray, cols, rows):
    ic = cols - 1; ir = rows - 1
    ok, corners = cv2.findChessboardCorners(
        gray, (ic, ir),
        cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok: return None
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)
    return corners.reshape(-1, 2)

def _draw_grid_overlay(img, corners, cols, rows, found):
    ic = cols - 1; ir = rows - 1
    c = corners.reshape(-1, 1, 2).astype(np.float32) if found else None
    cv2.drawChessboardCorners(img, (ic, ir), c, found)

# ─── grid panel (checkerboard calibration) ───────────────────────────────────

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
        put(img, str(c), (int(ox + c * cw) - 4, oy - 3),
            scale=0.24, color=C_DIM)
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
    put(img,
        f"{n} pts  ({'ENTER=preview' if rdy else f'need {max(0, 8-n)} more'})",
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

# ─── MT helpers ───────────────────────────────────────────────────────────────

def _mt_frame_for(vf, sync, fps):
    ratio = MT_HZ / fps
    return int(round(sync["mt_frame"] + (vf - sync["video_frame"]) * ratio))

def _closest_mt_frame(mt, raw_mf):
    return min(mt.frames, key=lambda f: abs(f - raw_mf))

# ─── session helpers ──────────────────────────────────────────────────────────

def _load_session(path):
    return json.load(open(path)) if os.path.exists(path) else {}

def _save_session(sess, path):
    json.dump(sess, open(path, "w"), indent=2)
    print(f"  [saved] {path}")

# ─── RANSAC solve ─────────────────────────────────────────────────────────────

def _solve_pnp_ransac(pool, K, dist, threshold=RANSAC_REPR_ERR):
    if len(pool) < 6:
        print(f"  [!] Need >=6 correspondences, have {len(pool)}")
        return None

    obj = np.array([[c["mt_x"], c["mt_y"], c["mt_z"]] for c in pool],
                   dtype=np.float32)
    img = np.array([[c["px"],   c["py"]]               for c in pool],
                   dtype=np.float32)

    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        obj, img, K, dist,
        iterationsCount=2000,
        reprojectionError=float(threshold),
        confidence=0.99,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok or inliers is None or len(inliers) == 0:
        print("  [!] solvePnPRansac failed — need more / better-spread correspondences")
        return None

    inl_idx = inliers.flatten()
    out_set = set(range(len(pool))) - set(inl_idx.tolist())
    out_idx = np.array(sorted(out_set), dtype=int)

    # LM refinement on inliers only
    cv2.solvePnP(
        obj[inl_idx], img[inl_idx], K, dist,
        rvec=rvec, tvec=tvec,
        useExtrinsicGuess=True,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )

    # per-point residuals against refined pose (all N points)
    proj, _ = cv2.projectPoints(
        obj.reshape(-1, 1, 3).astype(np.float64), rvec, tvec, K, dist)
    proj2  = proj.reshape(-1, 2)
    resid  = np.linalg.norm(img.astype(np.float64) - proj2, axis=1)

    inl_rms  = float(np.sqrt(np.mean(resid[inl_idx] ** 2)))
    n_inl    = len(inl_idx)
    n_out    = len(out_idx)
    frac_out = n_out / len(pool)

    return {
        "rvec":     rvec,
        "tvec":     tvec,
        "inl_rms":  inl_rms,
        "inl_idx":  inl_idx,
        "out_idx":  out_idx,
        "resid":    resid,
        "n_total":  len(pool),
        "n_inl":    n_inl,
        "n_out":    n_out,
        "frac_out": frac_out,
        "threshold":float(threshold),
    }

def _print_ransac_report(pool, result):
    n     = result["n_total"]
    n_inl = result["n_inl"]
    n_out = result["n_out"]
    frac  = result["frac_out"]
    rms   = result["inl_rms"]
    thr   = result["threshold"]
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
        print(f"  !  This may mean most clicks were inaccurate, OR RANSAC")
        print(f"  !  locked onto a wrong majority.  Verify before trusting.")
        print(f"  {bar}")

    print(f"\n  {'VF':>6}  {'MF':>7}  {'Sensor':<26}  {'Residual':>9}  Status")
    print(f"  {'-'*6}  {'-'*7}  {'-'*26}  {'-'*9}  {'-'*8}")
    for i, c in enumerate(pool):
        sid  = c["sensor_id"]
        name = f"S{sid:02d} {SENSOR_LABELS.get(sid, f'S{sid}')}"
        r    = float(resid[i])
        if i in inl_set:
            status = "OK"
            flag   = "  (high)" if r > rms * 2.5 else ""
        else:
            status = "OUTLIER"
            flag   = " <=="
        print(f"  {c['video_frame']:>6}  {c['mt_frame']:>7}  "
              f"{name:<26}  {r:>8.2f} px  {status}{flag}")

    print(f"\n  rvec: {result['rvec'].flatten().round(4).tolist()}")
    print(f"  tvec: {result['tvec'].flatten().round(4).tolist()}")
    print(f"{'='*70}\n")

# ─── spread report ────────────────────────────────────────────────────────────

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
                  f"Z depth poorly constrained, pose may be unreliable")

# ─── Step 1: ROI ──────────────────────────────────────────────────────────────

def step_roi(video_path):
    print("\n── Step 1: ROI Selection ────────────────────────────────────────────────")
    print("  Drag to draw ROI, ENTER to confirm, R to redo.")

    vh  = VideoHandler(video_path)
    raw = vh.get_frame(0)
    vh.close()
    if raw is None: raw = np.zeros((480, 640, 3), dtype=np.uint8)
    fh, fw = raw.shape[:2]
    pre = min(1.0, 1400 / fw)
    dw, dh = int(fw * pre), int(fh * pre)

    WINDOW = "ROI — drag to draw, ENTER to confirm, R to redo"
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, dw, dh)

    rect = [None]; drag = [False]; sx = [0]; sy = [0]; redraw = [True]

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            drag[0] = True; sx[0] = x; sy[0] = y; rect[0] = [x, y, x, y]
        elif event == cv2.EVENT_MOUSEMOVE and drag[0]:
            rect[0] = [sx[0], sy[0], x, y]; redraw[0] = True
        elif event == cv2.EVENT_LBUTTONUP:
            drag[0] = False; rect[0] = [sx[0], sy[0], x, y]; redraw[0] = True

    cv2.setMouseCallback(WINDOW, on_mouse)
    result = {}

    while True:
        if redraw[0]:
            d = cv2.resize(raw, (dw, dh), interpolation=cv2.INTER_LINEAR)
            if rect[0]:
                x1, y1, x2, y2 = rect[0]
                cv2.rectangle(d, (min(x1,x2), min(y1,y2)),
                              (max(x1,x2), max(y1,y2)), C_SEL, 2)
            put(d, "Drag to draw ROI — ENTER to confirm, R to redo",
                (10, dh - 12), scale=0.42, color=C_DIM)
            cv2.imshow(WINDOW, d); redraw[0] = False
        key = cv2.waitKeyEx(30)
        if key == -1:
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                sys.exit(0)
            continue
        if is_enter(key) and rect[0]:
            x1d, y1d, x2d, y2d = rect[0]
            x1s = max(0, int(min(x1d, x2d) / pre))
            y1s = max(0, int(min(y1d, y2d) / pre))
            x2s = min(fw, int(max(x1d, x2d) / pre))
            y2s = min(fh, int(max(y1d, y2d) / pre))
            if x2s - x1s > 8 and y2s - y1s > 8:
                result = {"x1": x1s, "y1": y1s, "x2": x2s, "y2": y2s}
                break
        if (key & 0xFF) == ord('r'):
            rect[0] = None; redraw[0] = True

    cv2.destroyWindow(WINDOW)
    print(f"  ROI: {result}")
    return result

# ─── Step 2: Sync ─────────────────────────────────────────────────────────────

def step_sync(video_path, mt_path, roi):
    print("\n── Step 2: Sync ─────────────────────────────────────────────────────────")
    print("  Navigate to the sync event, ENTER to confirm, then type MT frame.")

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

    WINDOW = "Sync — navigate to event, ENTER to confirm"
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, dw, dh + 60)
    cv2.createTrackbar("Frame", WINDOW, 0, total - 1,
                       lambda v: (cur.__setitem__(0, v),
                                  redraw.__setitem__(0, True)))

    def on_mouse(e, x, y, f, _):
        if e == cv2.EVENT_MOUSEMOVE:
            mx[0] = x; my[0] = y; redraw[0] = True
    cv2.setMouseCallback(WINDOW, on_mouse)

    while True:
        if redraw[0]:
            raw = vh.get_frame(cur[0])
            if raw is None: raw = raw0
            cf[0] = raw
            d = cv2.resize(raw, (dw, dh), interpolation=cv2.INTER_LINEAR)
            rx1 = int(roi["x1"] * pre); ry1 = int(roi["y1"] * pre)
            rx2 = int(roi["x2"] * pre); ry2 = int(roi["y2"] * pre)
            cv2.rectangle(d, (rx1, ry1), (rx2, ry2), C_SEL, 2)
            if 0 <= mx[0] < dw and 0 <= my[0] < dh:
                _loupe_hires(d, cf[0], mx[0], my[0], pre, dw, dh)
            ts = cur[0] / fps; mm, ss = divmod(ts, 60)
            put(d, f"vf={cur[0]}  {int(mm):02d}:{ss:05.2f}",
                (10, 22), scale=0.48, color=C_TEXT)
            put(d, "A/D +-1   [/] +-10   -/= +-100   ENTER=confirm   Q=abort",
                (10, dh - 10), scale=0.38, color=C_DIM)
            cv2.imshow(WINDOW, d)
            cv2.setTrackbarPos("Frame", WINDOW, cur[0])
            redraw[0] = False
        key = cv2.waitKeyEx(30)
        if key == -1:
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1: break
            continue
        if is_enter(key): confirmed[0] = True; break
        nf = nav_keys(key, cur[0], total)
        if nf is not None:
            cur[0] = nf; redraw[0] = True
            cv2.setTrackbarPos("Frame", WINDOW, cur[0]); continue
        if (key & 0xFF) == ord('q'): break

    vf = cur[0]
    cv2.destroyWindow(WINDOW); vh.close()
    if not confirmed[0]:
        raise RuntimeError("Sync aborted.")

    mf_lo, mf_hi = mt.frames[0], mt.frames[-1]
    print(f"\n  Video sync frame: vf={vf}")
    print(f"  MT range: {mf_lo}–{mf_hi}  ({len(mt.frames)} frames @ {MT_HZ:.0f} Hz)")
    print(f"  Enter MT frame number corresponding to vf={vf}:")
    while True:
        raw_in = input("  MT frame > ").strip()
        if raw_in.lstrip("-").isdigit():
            mf = int(raw_in)
            if mf_lo <= mf <= mf_hi: break
            print(f"  [!] {mf} outside {mf_lo}–{mf_hi}, try again.")
        else:
            print("  [!] Enter an integer.")

    print(f"  Sync: vf={vf}  mt_frame={mf}")
    return {"video_frame": vf, "mt_frame": mf}

# ─── Step 3: Grid calibration ─────────────────────────────────────────────────

def step_gridcal(video_path, roi):
    print(f"\n── Step 3: Grid Calibration ─────────────────────────────────────────────")
    print(f"  Board: {GRID_COLS}x{GRID_ROWS} squares, {GRID_SQ_CM} cm/square")
    print(f"  Navigate to a frame with partial/full board visibility.")
    print(f"  ENTER=panel mode   A=auto-detect & calibrate   Q=abort")

    vh    = VideoHandler(video_path)
    total = vh.frame_count; fps = vh.fps
    roi_h = roi["y2"] - roi["y1"]; roi_w = roi["x2"] - roi["x1"]
    dw, dh, dscale = disp_scale(roi_w, roi_h)

    cols = GRID_COLS; rows = GRID_ROWS
    ic = cols - 1; ir = rows - 1
    sq = GRID_SQ_CM
    _MIN_PTS = 8

    cur        = [0]
    mode       = ["nav"]       # "nav" | "panel"
    phase      = ["place"]     # "place" | "confirm"
    auto_c_    = [None]
    redraw_    = [True]
    mx         = [dw // 2]; my = [dh // 2]; loupe_ = [None]; cf_ = [None]
    lock_vf    = [0]; lock_crop = [None]
    panel_sel_ = [None]; panel_corrs_ = []; panel_geo_ = [None]; panel_proj_ = [None]
    result     = [None]

    WINDOW = "Grid Calibration — ENTER=panel mode  A=auto-detect  Q=abort"
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, dw, dh + 60)
    _win_w  = [dw]          # track current window width; only resize on actual change
    _tb_upd = [False]       # suppress trackbar callback during programmatic setPos

    def _on_tb(v):
        if not _tb_upd[0]:
            cur[0] = v
            redraw_[0] = True

    cv2.createTrackbar("Frame", WINDOW, 0, total - 1, _on_tb)

    def _compute_proj():
        if len(panel_corrs_) < 4: return None
        src = np.array([[c["col"] * sq, c["row"] * sq]
                        for c in panel_corrs_], dtype=np.float32)
        dst = np.array([[c["px"], c["py"]]
                        for c in panel_corrs_], dtype=np.float32)
        H, _ = cv2.findHomography(src, dst)
        if H is None: return None
        all_pts = np.array([[_c * sq, _r * sq]
                            for _r in range(ir)
                            for _c in range(ic)],
                           dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(all_pts, H).reshape(-1, 2)

    def _do_calibrate_and_finish(img_pts, obj_pts, vf_used):
        f_init = float(max(roi_w, roi_h))
        K_init = np.array([[f_init, 0., roi_w / 2.],
                            [0., f_init, roi_h / 2.],
                            [0., 0., 1.]], dtype=np.float64)
        d_init = np.zeros(5, dtype=np.float64)
        try:
            rms, K, dist, _, _ = cv2.calibrateCamera(
                [obj_pts], [img_pts.astype(np.float32)],
                (roi_w, roi_h),
                K_init.copy(), d_init.copy(),
                flags=cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K3,
            )
        except cv2.error as e:
            print(f"  [!] calibrateCamera failed: {e}"); return False
        dist  = dist.flatten()
        fx    = float(K[0, 0])
        fov_h = float(np.degrees(2.0 * np.arctan(roi_w / (2.0 * fx))))
        print(f"\n  RMS: {rms:.3f} px   fx={fx:.1f}   FOV_H={fov_h:.1f}deg")
        # ── Hard quality guard ───────────────────────────────────────────────
        _RMS_HARD = 3.0
        _FOV_LO   = 40.0
        _FOV_HI   = 85.0
        failures = []
        if rms > _RMS_HARD:
            failures.append(f"RMS {rms:.2f} px > {_RMS_HARD} px limit")
        if not (_FOV_LO <= fov_h <= _FOV_HI):
            failures.append(f"FOV_H {fov_h:.1f}deg outside [{_FOV_LO}-{_FOV_HI}deg]")
        if failures:
            print(f"\n  +-------------------------------------------------------------+")
            print(f"  |  CALIBRATION REJECTED — result NOT saved                    |")
            for f in failures:
                print(f"  |  x  {f:<56}|")
            print(f"  |  Go back (ESC), re-select corners, and try again.           |")
            print(f"  +-------------------------------------------------------------+")
            return False
        # ── Accept ──────────────────────────────────────────────────────────
        result[0] = {
            "camera_matrix":      K.tolist(),
            "dist_coeffs":        dist.tolist(),
            "reprojection_error": float(rms),
            "fx":                 fx,
            "fov_horizontal_deg": fov_h,
            "image_size":         [roi_w, roi_h],
            "n_points_used":      len(img_pts),
            "video_frame_used":   vf_used,
        }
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
                    roi_x = x0s + (vx - lx) / sc
                    roi_y = y0s + (vy - ly) / sc
                else:
                    roi_x = vx / dscale; roi_y = vy / dscale
            else:
                roi_x = vx / dscale; roi_y = vy / dscale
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
            print(f"  Placed col={col} row={row} -> ({rx:.1f},{ry:.1f})")
            nc = col + 1
            panel_sel_[0] = (nc, row) if nc < ic else None
            redraw_[0] = True

    cv2.setMouseCallback(WINDOW, on_mouse)
    _t_open = time.time()   # used to reject stale ENTER from previous step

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
                    _draw_grid_overlay(disp, dc, cols, rows, True)
                    put(disp, "Auto-detected — ENTER=panel  A=auto-calibrate",
                        (10, 22), scale=0.45, color=(0, 220, 100))
                elif _ready:
                    put(disp, "ENTER=panel mode   A/D [/] -/= navigate   A=auto-cal",
                        (10, 22), scale=0.45, color=C_TEXT)
                else:
                    put(disp, "Navigate to checkerboard frame first, then press ENTER",
                        (10, 22), scale=0.50, color=(0, 200, 255))
                put(disp, f"vf={cur[0]}   ENTER=panel mode   A=auto-cal   Q=abort",
                    (10, dh - 10), scale=0.38, color=C_DIM)
                if 0 <= mx[0] < dw and 0 <= my[0] < dh:
                    loupe_[0] = _loupe_hires(disp, cf_[0], mx[0], my[0], dscale, dw, dh)
                else:
                    loupe_[0] = None
                cv2.imshow(WINDOW, disp)
                if _win_w[0] != dw:
                    cv2.resizeWindow(WINDOW, dw, dh + 60)
                    _win_w[0] = dw
                _tb_upd[0] = True
                cv2.setTrackbarPos("Frame", WINDOW, cur[0])
                _tb_upd[0] = False

            elif mode[0] == "panel" and phase[0] == "place":
                video = cv2.resize(lock_crop[0], (dw, dh),
                                   interpolation=cv2.INTER_LANCZOS4)
                proj = _compute_proj()
                if proj is not None:
                    for _px, _py in proj:
                        _dpx = int(round(_px * dscale))
                        _dpy = int(round(_py * dscale))
                        if 0 <= _dpx < dw and 0 <= _dpy < dh:
                            cv2.circle(video, (_dpx, _dpy), 2, C_PROJ, -1)
                for c in panel_corrs_:
                    dpx = int(round(c["px"] * dscale))
                    dpy = int(round(c["py"] * dscale))
                    cv2.circle(video, (dpx, dpy), 5, C_PLACED, -1)
                    cv2.circle(video, (dpx, dpy), 5, (255, 255, 255), 1)
                    put(video, f"{c['col']},{c['row']}",
                        (dpx + 6, dpy - 3), scale=0.30, color=(220, 220, 80))
                vmx = mx[0] - _GP_W
                if 0 <= vmx < dw and 0 <= my[0] < dh:
                    loupe_[0] = _loupe_hires(video, lock_crop[0],
                                             vmx, my[0], dscale, dw, dh)
                else:
                    loupe_[0] = None
                n = len(panel_corrs_); rdy = n >= _MIN_PTS
                sel_txt = (f"col={panel_sel_[0][0]} row={panel_sel_[0][1]}"
                           if panel_sel_[0] else "<- click a dot in the grid panel")
                put(video, f"LOCKED vf={lock_vf[0]}  {n} pts  selected: {sel_txt}",
                    (8, 22), scale=0.42, color=(255, 255, 255))
                hint = ("ENTER=preview" if rdy
                        else f"place {_MIN_PTS - n} more pts then ENTER")
                put(video, f"{hint}   U=undo  R=clear  ESC=nav",
                    (8, dh - 10), scale=0.38, color=C_DIM)
                placed = {(c["col"], c["row"]) for c in panel_corrs_}
                panel_img, cw, ch, ox, oy = _draw_sgrid_panel(
                    dh, ic, ir, placed, panel_sel_[0])
                panel_geo_[0] = (cw, ch, ox, oy)
                cv2.imshow(WINDOW, np.hstack([panel_img, video]))
                if _win_w[0] != _GP_W + dw:
                    cv2.resizeWindow(WINDOW, _GP_W + dw, dh + 60)
                    _win_w[0] = _GP_W + dw

            elif mode[0] == "panel" and phase[0] == "confirm":
                video = cv2.resize(lock_crop[0], (dw, dh),
                                   interpolation=cv2.INTER_LANCZOS4)
                proj = panel_proj_[0]
                if proj is not None:
                    for _r in range(ir):
                        for _c in range(ic):
                            idx = _r * ic + _c
                            p0x = int(round(proj[idx][0] * dscale))
                            p0y = int(round(proj[idx][1] * dscale))
                            if _c < ic - 1:
                                p1x = int(round(proj[idx + 1][0] * dscale))
                                p1y = int(round(proj[idx + 1][1] * dscale))
                                if (0<=p0x<dw and 0<=p0y<dh
                                        and 0<=p1x<dw and 0<=p1y<dh):
                                    cv2.line(video, (p0x,p0y),(p1x,p1y), C_PROJ, 1)
                            if _r < ir - 1:
                                p2x = int(round(proj[idx + ic][0] * dscale))
                                p2y = int(round(proj[idx + ic][1] * dscale))
                                if (0<=p0x<dw and 0<=p0y<dh
                                        and 0<=p2x<dw and 0<=p2y<dh):
                                    cv2.line(video, (p0x,p0y),(p2x,p2y), C_PROJ, 1)
                for c in panel_corrs_:
                    dpx = int(round(c["px"] * dscale))
                    dpy = int(round(c["py"] * dscale))
                    cv2.circle(video, (dpx, dpy), 6, C_PLACED, -1)
                    cv2.circle(video, (dpx, dpy), 7, (255, 255, 255), 1)
                for _msg, _col, _yoff in [
                    ("ENTER = CALIBRATE",    (0, 220, 100), -34),
                    ("ESC   = BACK TO ADJUST", (180, 180, 60),  8),
                ]:
                    (_tw, _th), _ = cv2.getTextSize(
                        _msg, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
                    _cx = (dw - _tw) // 2; _cy = dh // 2 + _yoff
                    cv2.rectangle(video,
                                  (_cx - 12, _cy - _th - 8),
                                  (_cx + _tw + 12, _cy + 10), (0, 0, 0), -1)
                    cv2.putText(video, _msg, (_cx, _cy),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, _col, 2, cv2.LINE_AA)
                loupe_[0] = None
                cv2.imshow(WINDOW, video)
                if _win_w[0] != dw:
                    cv2.resizeWindow(WINDOW, dw, dh + 60)
                    _win_w[0] = dw

            redraw_[0] = False

        key = cv2.waitKeyEx(30)
        if key == -1:
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1: break
            continue
        k8 = key & 0xFF
        if k8 == ord('q'): break

        if k8 == 27:
            if mode[0] == "panel":
                if phase[0] == "confirm":
                    phase[0] = "place"; print("  Back to placement.")
                else:
                    mode[0] = "nav"; print("  Back to nav.")
                redraw_[0] = True; continue
            break

        if k8 == ord('r') and mode[0] == "panel" and phase[0] == "place":
            panel_corrs_.clear(); panel_sel_[0] = None
            print("  Cleared."); redraw_[0] = True; continue

        if k8 == ord('u') and mode[0] == "panel" and phase[0] == "place":
            if panel_corrs_:
                c = panel_corrs_.pop()
                panel_sel_[0] = (c["col"], c["row"])
                print(f"  Undo: removed col={c['col']} row={c['row']}")
                redraw_[0] = True
            continue

        # A — auto-calibrate from auto-detected corners
        if k8 == ord('a') and mode[0] == "nav" and auto_c_[0] is not None:
            img_pts = auto_c_[0]
            obj_pts = np.array([[_c * sq, _r * sq, 0.0]
                                for _r in range(ir) for _c in range(ic)],
                               dtype=np.float32)
            if _do_calibrate_and_finish(img_pts, obj_pts, cur[0]): break
            continue

        if is_enter(key):
            if mode[0] == "nav":
                if (time.time() - _t_open) < 0.5:
                    # Stale ENTER from previous step — ignore silently
                    continue
                lock_vf[0] = cur[0]
                raw  = vh.get_frame(cur[0])
                crop = crop_roi(raw, roi) if raw is not None else None
                lock_crop[0] = (crop.copy() if crop is not None
                                else np.zeros((roi_h, roi_w, 3), dtype=np.uint8))
                panel_corrs_.clear(); panel_sel_[0] = None
                panel_geo_[0] = None; panel_proj_[0] = None
                mode[0] = "panel"; phase[0] = "place"; redraw_[0] = True
                print(f"\n  Panel mode — LOCKED to vf={lock_vf[0]}")
                print(f"  1. Click a dot in the LEFT GRID PANEL to select a corner.")
                print(f"  2. Click that corner in the VIDEO (exact pixel position).")
                print(f"  Repeat for >={_MIN_PTS} corners, then ENTER to preview.")
                continue

            elif mode[0] == "panel" and phase[0] == "place":
                if len(panel_corrs_) < _MIN_PTS:
                    print(f"  Need >={_MIN_PTS} points, have {len(panel_corrs_)}")
                    continue
                proj = _compute_proj()
                if proj is None:
                    print("  [!] Projection failed (need 4+ spread pts)."); continue
                panel_proj_[0] = proj; phase[0] = "confirm"
                n_vis = sum(1 for p in proj
                            if 0 <= int(round(p[0]*dscale)) < dw
                            and 0 <= int(round(p[1]*dscale)) < dh)
                print(f"  Grid preview: {n_vis} corners visible — "
                      f"ENTER to calibrate, ESC to adjust")
                redraw_[0] = True; continue

            elif mode[0] == "panel" and phase[0] == "confirm":
                img_pts = np.array([[c["px"], c["py"]]
                                    for c in panel_corrs_], dtype=np.float32)
                obj_pts = np.array([[c["col"]*sq, c["row"]*sq, 0.0]
                                    for c in panel_corrs_], dtype=np.float32)
                if _do_calibrate_and_finish(img_pts, obj_pts, lock_vf[0]):
                    break
                continue

        if mode[0] == "nav":
            nf = nav_keys(key, cur[0], total)
            if nf is not None:
                cur[0] = nf; redraw_[0] = True
                _tb_upd[0] = True
                cv2.setTrackbarPos("Frame", WINDOW, cur[0])
                _tb_upd[0] = False

    cv2.destroyWindow(WINDOW); vh.close()
    if result[0] is None:
        raise RuntimeError("Grid calibration was not completed.")
    return result[0]

# ─── Step 4: Sensor correspondences + RANSAC solve ───────────────────────────

def step_sensor_click(video_path, mt_path, roi, sync, intrinsics,
                      allowed_sids=None, ransac_threshold=RANSAC_REPR_ERR):
    print(f"\n── Step 4: Sensor Correspondences + RANSAC Pose ─────────────────────────")
    print(f"  Click a sensor in the panel (right), then click its position in the video.")
    print(f"  Each click is saved immediately.  ENTER to solve when you have >=6 pts.")
    print(f"  RANSAC threshold: {ransac_threshold:.1f} px   U=undo last   R R=clear all   Q=quit")

    mt  = MTData.from_file(mt_path)
    vh  = VideoHandler(video_path)
    fps = vh.fps; total = vh.frame_count

    K    = np.array(intrinsics["camera_matrix"], dtype=np.float64)
    dist = np.array(intrinsics["dist_coeffs"],   dtype=np.float64).flatten()

    roi_h = roi["y2"] - roi["y1"]; roi_w = roi["x2"] - roi["x1"]
    dw, dh, dscale = disp_scale(roi_w, roi_h)

    # sensors to show — all present by default, filtered by --sensors if given
    if allowed_sids is not None:
        sids = sorted(s for s in mt.sensors_present() if s in set(allowed_sids))
    else:
        sids = sorted(mt.sensors_present())
    if not sids:
        raise RuntimeError("No sensors found in MT file matching --sensors filter.")
    print(f"  Showing {len(sids)} sensors: {sids}")

    PANEL_W = _SP_W
    total_w = dw + PANEL_W

    cur       = [max(0, sync.get("video_frame", 0))]
    sel_sid   = [None]
    pool      : list[dict] = [] # confirmed correspondences (click = immediate confirm)
    pose_res  = [None]          # latest solve result (numpy arrays)
    show_lbl  = [True]
    _r_armed_ = [False]
    redraw_   = [True]
    mx        = [dw // 2]; my = [dh // 2]; loupe_ = [None]; cf_ = [None]
    panel_rows= [{}]            # {sid: (yt, yb)} — panel-local y bounds
    p_scroll  = [0]
    max_scroll= [0]
    last_added= [None]          # index of most-recently added pool entry (flash highlight)

    WINDOW = "Pose — click sensor then click video (click = saved).  ENTER = solve"
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, total_w, dh + 60)
    cv2.createTrackbar("Frame", WINDOW, cur[0], total - 1,
                       lambda v: (cur.__setitem__(0, v),
                                  redraw_.__setitem__(0, True)))

    def _get_proj_frame():
        if pose_res[0] is None: return None
        rv = pose_res[0]["rvec"]
        tv = pose_res[0]["tvec"]
        mf_raw = _mt_frame_for(cur[0], sync, fps)
        mf     = _closest_mt_frame(mt, mf_raw)
        try: frame_poses = mt.get_frame(mf)
        except KeyError: return None
        out = {}
        for sid, pose in frame_poses.items():
            if sid not in set(sids): continue
            pt = np.array([[[pose.x, pose.y, pose.z]]], dtype=np.float64)
            p2, _ = cv2.projectPoints(pt, rv, tv, K, dist)
            out[sid] = (float(p2[0, 0, 0]), float(p2[0, 0, 1]))
        return out

    def _draw_sensor_panel():
        panel = np.full((dh, PANEL_W, 3), (35, 35, 35), dtype=np.uint8)
        put(panel, "Sensors — click to select", (6, 18), scale=0.40, color=C_TEXT)
        cv2.line(panel, (0, _SP_HDR + 2), (PANEL_W, _SP_HDR + 2), (55, 55, 55), 1)

        n_pts  = len(pool)
        n_frs  = len({c["video_frame"] for c in pool})
        solved = pose_res[0] is not None
        if solved:
            rms = pose_res[0]["inl_rms"]
            ni  = pose_res[0]["n_inl"]
            nt  = pose_res[0]["n_total"]
            put(panel, f"SOLVED  RMS={rms:.2f}px  {ni}/{nt}",
                (6, dh - 20), scale=0.34, color=C_INLIER)
        put(panel, f"{n_pts} pts / {n_frs} frames",
            (6, dh - 6), scale=0.34, color=C_DIM)

        max_vis = (dh - _SP_HDR - 30) // _SP_ROW
        ms = max(0, len(sids) - max_vis)
        max_scroll[0] = ms
        p_scroll[0] = max(0, min(p_scroll[0], ms))
        vis = sids[p_scroll[0]: p_scroll[0] + max_vis]

        corr_counts = {}
        for c in pool:
            corr_counts[c["sensor_id"]] = corr_counts.get(c["sensor_id"], 0) + 1
        inl_counts = {}
        if solved:
            inl_set = set(pose_res[0]["inl_idx"].tolist())
            for i, c in enumerate(pool):
                if i in inl_set:
                    inl_counts[c["sensor_id"]] = inl_counts.get(c["sensor_id"], 0) + 1

        row_map = {}
        y = _SP_HDR + _SP_ROW
        for sid in vis:
            lbl  = SENSOR_LABELS.get(sid, f"S{sid}")
            cnt  = corr_counts.get(sid, 0)
            txt  = f"S{sid:02d} {lbl}"
            if cnt > 0:
                if solved:
                    ni_s = inl_counts.get(sid, 0)
                    txt += f" ({ni_s}/{cnt})"
                else:
                    txt += f" ({cnt})"
            yt = y - _SP_ROW + 2; yb = y + 2
            if sid == sel_sid[0]:
                cv2.rectangle(panel, (2, yt), (PANEL_W - 2, yb), (40, 80, 40), -1)
                color = C_SEL
            elif cnt > 0:
                color = C_PLACED if not solved else (
                    C_INLIER if inl_counts.get(sid, 0) == cnt else C_OUTLIER)
            else:
                color = C_DIM
            put(panel, txt, (6, y), scale=0.34, color=color)
            row_map[sid] = (yt, yb)
            y += _SP_ROW
        panel_rows[0] = row_map
        if p_scroll[0] > 0:
            put(panel, "^ scroll", (6, _SP_HDR + 6), scale=0.28, color=C_DIM)
        if p_scroll[0] < ms:
            put(panel, "v scroll", (6, dh - 30), scale=0.28, color=C_DIM)
        return panel

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_MOUSEMOVE:
            mx[0] = x; my[0] = y; redraw_[0] = True; return
        # scroll sensor panel
        if event == cv2.EVENT_MOUSEWHEEL and x >= dw:
            p_scroll[0] = max(0, min(max_scroll[0],
                                     p_scroll[0] + (-1 if flags > 0 else 1)))
            redraw_[0] = True; return
        if event != cv2.EVENT_LBUTTONDOWN: return

        if x >= dw:
            # click in sensor panel → select sensor
            for sid, (yt, yb) in panel_rows[0].items():
                if yt <= y < yb:
                    sel_sid[0] = sid
                    print(f"  -> S{sid} {SENSOR_LABELS.get(sid, '')} selected")
                    redraw_[0] = True; return
            return

        # click in video → immediately add correspondence
        if sel_sid[0] is None:
            print("  Select a sensor in the right panel first."); return
        linfo = loupe_[0]
        if linfo is not None:
            lx, ly, lw, lh, x0s, y0s, sc = linfo
            if lx <= x < lx + lw and ly <= y < ly + lh:
                roi_x = x0s + (x - lx) / sc
                roi_y = y0s + (y - ly) / sc
            else:
                roi_x = x / dscale; roi_y = y / dscale
        else:
            roi_x = x / dscale; roi_y = y / dscale

        sid    = sel_sid[0]; vf = cur[0]
        mf_raw = _mt_frame_for(vf, sync, fps)
        mf     = _closest_mt_frame(mt, mf_raw)
        try:
            frame_poses = mt.get_frame(mf)
            if sid not in frame_poses:
                print(f"  [!] S{sid} not in MT frame {mf} (vf={vf})"); return
            pose = frame_poses[sid]
        except KeyError:
            print(f"  [!] MT frame {mf} not found"); return

        entry = {
            "sensor_id":   sid,
            "px":          float(roi_x),
            "py":          float(roi_y),
            "video_frame": vf,
            "mt_frame":    mf,
            "mt_x":        float(pose.x),
            "mt_y":        float(pose.y),
            "mt_z":        float(pose.z),
        }
        pool.append(entry)
        last_added[0] = len(pool) - 1
        pose_res[0] = None  # invalidate previous solve when new point added
        print(f"  [+] S{sid} ({SENSOR_LABELS.get(sid, '')}) "
              f"vf={vf} ({roi_x:.1f},{roi_y:.1f})  [{len(pool)} pts total]")
        redraw_[0] = True

    cv2.setMouseCallback(WINDOW, on_mouse)

    while True:
        if redraw_[0]:
            raw  = vh.get_frame(cur[0])
            if raw is None: raw = np.zeros((roi_h, roi_w, 3), dtype=np.uint8)
            crop = crop_roi(raw, roi)
            if crop is None: crop = np.zeros((roi_h, roi_w, 3), dtype=np.uint8)
            cf_[0] = crop.copy()

            disp = cv2.resize(crop, (dw, dh), interpolation=cv2.INTER_LANCZOS4)

            # loupe (before dots so dots render on top)
            if 0 <= mx[0] < dw and 0 <= my[0] < dh:
                loupe_[0] = _loupe_hires(disp, cf_[0], mx[0], my[0], dscale, dw, dh)
            else:
                loupe_[0] = None

            # projected sensors (if solved)
            proj = _get_proj_frame()
            if proj:
                for sid, (px_, py_) in proj.items():
                    dpx = int(round(px_ * dscale))
                    dpy = int(round(py_ * dscale))
                    if 0 <= dpx < dw and 0 <= dpy < dh:
                        cv2.circle(disp, (dpx, dpy), 6, C_PROJ, 2)
                        if show_lbl[0]:
                            put(disp, f"S{sid}", (dpx + 9, dpy - 5),
                                scale=0.36, color=C_PROJ)

            # confirmed correspondences for this frame
            solved = pose_res[0] is not None
            for i, c in enumerate(pool):
                if c["video_frame"] != cur[0]: continue
                dpx = int(round(c["px"] * dscale))
                dpy = int(round(c["py"] * dscale))
                if i == last_added[0]:
                    dot_col = (0, 220, 255)   # bright cyan = newest click
                elif solved and "inlier" in c:
                    dot_col = C_INLIER if c["inlier"] else C_OUTLIER
                else:
                    dot_col = C_PLACED
                cv2.circle(disp, (dpx, dpy), 5, dot_col, -1)
                cv2.circle(disp, (dpx, dpy), 5, (255, 255, 255), 1)
                if show_lbl[0]:
                    sid = c["sensor_id"]
                    put(disp, f"S{sid}", (dpx + 7, dpy - 4),
                        scale=0.36, color=dot_col)

            # header
            ts = cur[0] / fps; mm, ss = divmod(ts, 60)
            n = len(pool)
            if solved:
                rms = pose_res[0]["inl_rms"]
                ni  = pose_res[0]["n_inl"]
                nt  = pose_res[0]["n_total"]
                hdr = (f"SOLVED  RMS={rms:.2f}px  {ni}/{nt} inliers  "
                       f"ENTER=re-solve  Q=quit & save")
                hdr_col = (0, 220, 100)
            else:
                sel_txt = (f"S{sel_sid[0]} {SENSOR_LABELS.get(sel_sid[0],'')}"
                           if sel_sid[0] is not None else "<- select sensor in panel")
                hdr = (f"vf={cur[0]}  {int(mm):02d}:{ss:05.2f}  "
                       f"{n} pts  active: {sel_txt}")
                hdr_col = C_SEL if sel_sid[0] is not None else C_TEXT
            put(disp, hdr, (10, 22), scale=0.44, color=hdr_col)

            # footer
            if n >= 6:
                put(disp, "ENTER=solve   U=undo last   R R=clear all   L=labels   Q=quit",
                    (10, dh - 10), scale=0.38, color=C_DIM)
            else:
                put(disp, f"Need {6 - n} more pts then ENTER to solve.  "
                          "U=undo  R R=clear",
                    (10, dh - 10), scale=0.38, color=C_DIM)

            panel = _draw_sensor_panel()
            cv2.imshow(WINDOW, np.hstack([disp, panel]))
            cv2.setTrackbarPos("Frame", WINDOW, cur[0])
            redraw_[0] = False

        key = cv2.waitKeyEx(30)
        if key == -1:
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1: break
            continue
        k8 = key & 0xFF

        if k8 == ord('q'): break
        if k8 == 27: break   # ESC = quit (same as Q here)

        if k8 == ord('l'):
            show_lbl[0] = not show_lbl[0]; redraw_[0] = True; continue

        # R — double-press to clear all
        if k8 == ord('r'):
            if _r_armed_[0]:
                pool.clear(); pose_res[0] = None; last_added[0] = None
                _r_armed_[0] = False
                print("  [clear] All correspondences cleared.")
                redraw_[0] = True
            else:
                _r_armed_[0] = True
                print("  [clear] Press R again to confirm clear ALL correspondences.")
            continue
        _r_armed_[0] = False

        # U — undo last click
        if k8 == ord('u'):
            if pool:
                c = pool.pop(); pose_res[0] = None
                last_added[0] = len(pool) - 1 if pool else None
                print(f"  [undo] S{c['sensor_id']} vf={c['video_frame']} removed. "
                      f"({len(pool)} pts remain)")
                redraw_[0] = True
            continue

        # navigation
        nf = nav_keys(key, cur[0], total)
        if nf is not None:
            cur[0] = nf; redraw_[0] = True
            cv2.setTrackbarPos("Frame", WINDOW, cur[0]); continue

        # ENTER — solve
        if is_enter(key):
            # ENTER = solve
            if len(pool) < 6:
                print(f"  Need >=6 correspondences, have {len(pool)}"); continue

            print(f"\n  Solving with {len(pool)} correspondences ...")
            _spread_report(pool)
            res = _solve_pnp_ransac(pool, K, dist, threshold=ransac_threshold)
            if res is None:
                print("  [!] Solve failed — try more / better-spread correspondences")
                continue

            # tag each pool entry with residual + inlier status
            inl_set = set(res["inl_idx"].tolist())
            for i, c in enumerate(pool):
                c["residual_px"] = float(res["resid"][i])
                c["inlier"]      = (i in inl_set)

            _print_ransac_report(pool, res)
            pose_res[0] = res
            redraw_[0]  = True
            print(f"  Navigate to inspect projection.  ENTER=re-solve  Q=quit & save")
            continue

    cv2.destroyWindow(WINDOW); vh.close()

    if pose_res[0] is None:
        print(f"  [!] Pose step quit without a solve ({len(pool)} pts collected).")
        print(f"  Run again with --redo pose to retry.")
        return None

    res = pose_res[0]
    return {
        "rvec":             res["rvec"].flatten().tolist(),
        "tvec":             res["tvec"].flatten().tolist(),
        "reprojection_error": res["inl_rms"],
        "n_total":          res["n_total"],
        "n_inliers":        res["n_inl"],
        "n_outliers":       res["n_out"],
        "frac_rejected":    res["frac_out"],
        "ransac_threshold": res["threshold"],
        "correspondences":  pool,
    }

# ─── Orchestrator ─────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--video",  required=True,
                    help="Path to video file")
    ap.add_argument("--mt",     required=True,
                    help="Path to MT .txt file")
    ap.add_argument("--session", default=SESSION_FILE,
                    help=f"Session JSON path (default: {SESSION_FILE})")
    ap.add_argument("--redo",   nargs="*", default=[],
                    metavar="STEP",
                    help="Steps to redo: roi  sync  gridcal  pose")
    ap.add_argument("--sensors", nargs="*", type=int, default=None,
                    metavar="SID",
                    help="Show only these sensor IDs in pose step (default: all)")
    ap.add_argument("--ransac-threshold", type=float, default=RANSAC_REPR_ERR,
                    dest="ransac_threshold",
                    metavar="PX",
                    help=f"RANSAC reprojection error threshold in px "
                         f"(default {RANSAC_REPR_ERR})")
    args = ap.parse_args()

    redo = set(args.redo or [])
    sess = _load_session(args.session)

    # ── Interactive redo prompt (only when session exists and --redo not given) ─
    _STEPS = ["roi", "sync", "gridcal", "pose"]
    _STEP_LABELS = {
        "roi":     lambda d: f"roi:     {d}",
        "sync":    lambda d: f"sync:    vf={d['video_frame']}  mt_frame={d['mt_frame']}",
        "gridcal": lambda d: (f"gridcal: RMS={d['reprojection_error']:.3f}px  "
                              f"FOV_H={d['fov_horizontal_deg']:.1f}deg"),
        "pose":    lambda d: (f"pose:    RMS={d['reprojection_error']:.2f}px  "
                              f"inliers={d['n_inliers']}/{d['n_total']}"),
    }
    _saved = [s for s in _STEPS if s in sess]
    if _saved and not redo:
        print(f"\n  Saved session: {args.session}")
        for s in _saved:
            print(f"    {_STEP_LABELS[s](sess[s])}")
        print(f"\n  Which steps to redo?")
        print(f"  Options: {' / '.join(_STEPS)}  |  all  |  none (keep all)")
        raw = input("  > ").strip().lower()
        if raw in ("", "none"):
            redo = set()
        elif raw == "all":
            redo = set(_saved)
        else:
            redo = {t for t in raw.split() if t in _STEPS}
        if redo:
            print(f"  Redoing: {', '.join(sorted(redo, key=_STEPS.index))}")
        else:
            print(f"  Keeping all saved steps.")

    # ── Step 1: ROI ──────────────────────────────────────────────────────────
    if "roi" in redo or "roi" not in sess:
        sess["roi"] = step_roi(args.video)
        _save_session(sess, args.session)
    else:
        print(f"  [skip] roi: {sess['roi']}")
    roi = sess["roi"]

    # ── Step 2: Sync ─────────────────────────────────────────────────────────
    if "sync" in redo or "sync" not in sess:
        sess["sync"] = step_sync(args.video, args.mt, roi)
        _save_session(sess, args.session)
    else:
        s = sess["sync"]
        print(f"  [skip] sync: vf={s['video_frame']}  mt={s['mt_frame']}")
    sync = sess["sync"]

    # ── Step 3: Grid calibration ──────────────────────────────────────────────
    if "gridcal" in redo or "gridcal" not in sess:
        sess["gridcal"] = step_gridcal(args.video, roi)
        _save_session(sess, args.session)
    else:
        gc = sess["gridcal"]
        print(f"  [skip] gridcal: RMS={gc['reprojection_error']:.3f}px  "
              f"FOV_H={gc['fov_horizontal_deg']:.1f}deg")
    intrinsics = sess["gridcal"]

    # ── Step 4: Pose ──────────────────────────────────────────────────────────
    if "pose" in redo or "pose" not in sess:
        pose_result = step_sensor_click(
            args.video, args.mt, roi, sync, intrinsics,
            allowed_sids=args.sensors,
            ransac_threshold=args.ransac_threshold,
        )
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

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n── Result ───────────────────────────────────────────────────────────────")
    gc = sess["gridcal"]; ps = sess["pose"]
    K  = np.array(gc["camera_matrix"])
    print(f"  fx={K[0,0]:.1f}  fy={K[1,1]:.1f}  "
          f"cx={K[0,2]:.1f}  cy={K[1,2]:.1f}")
    print(f"  dist: {np.array(gc['dist_coeffs']).round(5).tolist()}")
    print(f"  FOV_H:  {gc['fov_horizontal_deg']:.1f} deg")
    print(f"  Grid RMS:  {gc['reprojection_error']:.3f} px")
    print(f"  Pose RMS:  {ps['reprojection_error']:.2f} px")
    print(f"  Inliers:   {ps['n_inliers']}/{ps['n_total']}  "
          f"({100*(1-ps['frac_rejected']):.0f}%)")
    print(f"  Session: {args.session}")


if __name__ == "__main__":
    main()
