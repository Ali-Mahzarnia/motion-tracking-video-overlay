"""
intrinsics_from_grid.py — Camera intrinsics calibration from a fixed flat grid.

Steps:
  A  ROI      — drag a rectangle (skipped if session.json already has roi)
  B  Sync     — type video-frame number + MT FrameNum directly in the terminal
  C  Calibrate— click intersections in the LEFT grid panel, then their positions
                in the RIGHT video image; ENTER to solve; Y to freeze to
                intrinsics.json (never re-solved after that)

Usage:
    python3 intrinsics_from_grid.py <video>
    python3 intrinsics_from_grid.py <video> --session my.json
    python3 intrinsics_from_grid.py <video> --redo calibrate
"""

# ── EDIT THESE IF YOUR GRID DIFFERS ──────────────────────────────────────────
GRID_SQUARE_CM = 2.54   # one inch per blue square, confirmed against tape border
                         # change to e.g. 1.0 for metric 1-cm grid, 2.0 for 20-mm

GRID_COLS = 20          # number of SQUARE-columns on your sheet (intersections = GRID_COLS+1)
GRID_ROWS = 29          # number of SQUARE-rows on your sheet  (intersections = GRID_ROWS+1)
# ─────────────────────────────────────────────────────────────────────────────

import sys, json, argparse, cv2, numpy as np
from pathlib import Path
from video_handler import VideoHandler

MT_HZ      = 240.0
PANEL_W    = 370        # width of the left grid panel
PANEL_M    = 14         # inner margin for the grid panel
MIN_POINTS = 8          # minimum correspondences before ENTER is allowed

_KEY_LEFT  = 2424832
_KEY_RIGHT = 2555904

# Colours
C_BG     = (28,  28,  28)
C_GRID   = (62,  62,  62)
C_DOT    = (130, 130, 130)
C_SEL    = (80,  255, 130)
C_PLACED = (0,   200, 255)
C_PROJ   = (0,   220, 255)
C_TEXT   = (215, 215, 215)
C_DIM    = (100, 100, 100)


# ── utilities ─────────────────────────────────────────────────────────────────

def load_session(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else {}

def save_session(path, session):
    Path(path).write_text(json.dumps(session, indent=2))
    print(f"  Session saved → {Path(path).resolve()}")

def crop_roi(frame, roi):
    if roi is None:
        return frame
    return frame[roi["y1"]:roi["y2"], roi["x1"]:roi["x2"]]

def put(img, text, xy, scale=0.42, color=C_TEXT, thick=1):
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, thick, cv2.LINE_AA)

def is_enter(key):
    return key in (10, 13) or (key & 0xFF) in (10, 13)

def nav_step(key, cur, total):
    k8 = key & 0xFF
    if key == _KEY_LEFT  or k8 == ord('a'): return max(0, cur - 1)
    if key == _KEY_RIGHT or k8 == ord('d'): return min(total - 1, cur + 1)
    if k8 == ord('['): return max(0, cur - 10)
    if k8 == ord(']'): return min(total - 1, cur + 10)
    if k8 == ord('-'): return max(0, cur - 100)
    if k8 == ord('='): return min(total - 1, cur + 100)
    return None


# ── Step A: ROI ───────────────────────────────────────────────────────────────

def step_roi(video_path):
    print("\n── Step A: ROI Selection ──────────────────────────────────────────")
    print("  Drag a rectangle over the camera view, then press SPACE or ENTER.")
    vh = VideoHandler(video_path)
    frame = vh.get_frame(0)
    vh.close()
    x, y, w, h = cv2.selectROI("Select ROI — drag then SPACE/ENTER",
                                frame, fromCenter=False, showCrosshair=True)
    cv2.destroyAllWindows()
    if w < 10 or h < 10:
        sys.exit("  ROI too small — exiting.")
    print(f"  ROI: ({x},{y}) → ({x+w},{y+h})  {w}×{h} px")
    return {"x1": int(x), "y1": int(y), "x2": int(x+w), "y2": int(y+h)}


# ── Step B: Sync ──────────────────────────────────────────────────────────────

def step_sync(video_path, roi):
    print("\n── Step B: Sync ───────────────────────────────────────────────────")
    print("  Type a video frame number → it displays in the window.")
    print("  Then type the MT FrameNum that aligns with that moment.")
    vh = VideoHandler(video_path)
    fps = vh.fps
    WIN = "Sync preview — type numbers in terminal"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

    def show(fn):
        fr = crop_roi(vh.get_frame(fn), roi).copy()
        put(fr, f"Frame {fn}  ({fn/fps:.2f}s)", (8, 24), color=(255, 255, 255))
        cv2.imshow(WIN, fr)
        cv2.waitKey(1)

    vf = mt_f = None
    while True:
        try:
            vf = int(input(f"  Video frame (0–{vh.frame_count-1}): ").strip())
            vf = max(0, min(vh.frame_count - 1, vf))
            show(vf)
            mt_f = int(input(f"  MT FrameNum at frame {vf}: ").strip())
            print(f"  video {vf} ↔ MT {mt_f}   fps={fps:.3f}  MT Hz={MT_HZ}")
            if input("  Save? [Y/n]: ").strip().lower() in ("", "y"):
                break
        except (ValueError, EOFError):
            print("  (invalid — try again)")

    cv2.destroyWindow(WIN)
    vh.close()
    return {"video_frame": vf, "mt_frame": mt_f, "video_fps": fps, "mt_hz": MT_HZ}


# ── Grid panel (left side) ────────────────────────────────────────────────────

def _draw_grid_panel(h, placed_set, selected):
    """
    Render the left PANEL_W-wide grid panel.
    placed_set: set of (col, row) tuples already placed.
    selected:   (col, row) currently active, or None.
    Returns (img, cell_w, cell_h, ox, oy) for hit-testing.
    """
    img = np.full((h, PANEL_W, 3), C_BG, dtype=np.uint8)
    M = PANEL_M
    HDR = 48

    put(img, "GRID PANEL", (M, 22), scale=0.48, color=C_SEL)
    n_ic = GRID_COLS + 1   # intersection columns
    n_ir = GRID_ROWS + 1   # intersection rows
    put(img, f"{GRID_COLS}×{GRID_ROWS} squares  |  "
            f"{n_ic}×{n_ir} intersections  |  {GRID_SQUARE_CM}cm/sq",
        (M, 36), scale=0.30, color=C_DIM)
    cv2.line(img, (0, HDR - 2), (PANEL_W, HDR - 2), (55, 55, 55), 1)

    FOOTER_H = 34
    avail_w = PANEL_W - 2 * M
    avail_h = h - HDR - M - FOOTER_H

    if avail_w < n_ic or avail_h < n_ir:
        return img, 1.0, 1.0, M, HDR

    cell_w = avail_w / n_ic
    cell_h = avail_h / n_ir
    ox, oy = M, HDR    # pixel origin of intersection (0,0)

    # Grid lines (dim)
    for c in range(n_ic + 1):
        x = int(ox + c * cell_w)
        cv2.line(img, (x, oy), (x, oy + int(avail_h)), C_GRID, 1)
    for r in range(n_ir + 1):
        y = int(oy + r * cell_h)
        cv2.line(img, (ox, y), (ox + int(avail_w), y), C_GRID, 1)

    # Axis tick labels — every 5 columns and 5 rows
    for c in range(0, n_ic, 5):
        x = int(ox + c * cell_w)
        put(img, str(c), (x - 5, oy - 3), scale=0.26, color=C_DIM)
    for r in range(0, n_ir, 5):
        y = int(oy + r * cell_h)
        put(img, str(r), (2, y + 4), scale=0.26, color=C_DIM)

    # Intersection dots
    for c in range(n_ic):
        for r in range(n_ir):
            px = int(ox + c * cell_w)
            py = int(oy + r * cell_h)
            if selected == (c, r):
                cv2.circle(img, (px, py), 6, C_SEL, -1)
                cv2.circle(img, (px, py), 7, (255, 255, 255), 1)
            elif (c, r) in placed_set:
                cv2.circle(img, (px, py), 4, C_PLACED, -1)
            else:
                cv2.circle(img, (px, py), 2, C_DOT, -1)

    # Footer
    n = len(placed_set); ready = n >= MIN_POINTS
    fy = h - FOOTER_H + 12
    put(img, f"pts={n}  ({'ENTER=solve' if ready else f'need {MIN_POINTS-n} more'})",
        (M, fy), scale=0.34, color=C_SEL if ready else (200, 200, 60))
    put(img, "U=undo  SPACE=next col  A/D=frame", (M, fy + 16), scale=0.30, color=C_DIM)

    return img, cell_w, cell_h, ox, oy


def _panel_hit(px, py, cell_w, cell_h, ox, oy):
    """Map panel pixel → nearest (col, row), or None if click is too far."""
    col = int(round((px - ox) / cell_w))
    row = int(round((py - oy) / cell_h))
    col = max(0, min(GRID_COLS, col))
    row = max(0, min(GRID_ROWS, row))
    snap_x = int(ox + col * cell_w)
    snap_y = int(oy + row * cell_h)
    if abs(px - snap_x) > cell_w * 0.55 or abs(py - snap_y) > cell_h * 0.55:
        return None
    return col, row


# ── Loupe ─────────────────────────────────────────────────────────────────────

def _draw_loupe(img, mx, my, dw, dh):
    """4× magnifier inset on img. Returns (lx, ly, lw, lh, src_mx, src_my) or None."""
    r = 55
    x0, y0 = max(0, mx - r), max(0, my - r)
    x1, y1 = min(dw, mx + r), min(dh, my + r)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    patch = img[y0:y1, x0:x1]
    lupe  = cv2.resize(patch, ((x1-x0)*4, (y1-y0)*4), interpolation=cv2.INTER_LINEAR)
    lh, lw = lupe.shape[:2]
    lx = (dw - lw - 6) if mx < dw // 2 else 6
    ly = (dh - lh - 6) if my < dh // 2 else 6
    if lx < 0 or ly < 0 or lx + lw > dw or ly + lh > dh:
        return None
    img[ly:ly+lh, lx:lx+lw] = lupe
    cv2.rectangle(img, (lx, ly), (lx+lw-1, ly+lh-1), (0, 255, 120), 2)
    cx, cy = lx + lw//2, ly + lh//2
    cv2.line(img, (cx-14, cy), (cx+14, cy), (0, 255, 120), 1)
    cv2.line(img, (cx, cy-14), (cx, cy+14), (0, 255, 120), 1)
    return lx, ly, lw, lh, mx, my


# ── Calibration ───────────────────────────────────────────────────────────────

def _do_calibrate(corrs, rw, rh):
    """
    Full cv2.calibrateCamera from one combined planar view.
    All clicks — from any frame — go into a single view because the camera
    and grid are both fixed (different frames only differ in occlusion, not pose).
    Returns (rms, K, dist_flat, rvec, tvec).
    """
    obj_pts = np.array(
        [[c["col"] * GRID_SQUARE_CM, c["row"] * GRID_SQUARE_CM, 0.0]
         for c in corrs], dtype=np.float32)
    img_pts = np.array([[c["px"], c["py"]] for c in corrs], dtype=np.float32)
    K_init  = np.array([[max(rw, rh), 0, rw / 2.0],
                        [0, max(rw, rh), rh / 2.0],
                        [0, 0, 1.0]], dtype=np.float64)
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        [obj_pts], [img_pts], (rw, rh),
        cameraMatrix=K_init, distCoeffs=np.zeros((1, 5)),
        flags=cv2.CALIB_USE_INTRINSIC_GUESS)
    return rms, K, dist.flatten(), rvecs[0], tvecs[0]


def _reproject(corrs, K, dist, rvec, tvec):
    obj = np.array(
        [[[c["col"] * GRID_SQUARE_CM, c["row"] * GRID_SQUARE_CM, 0.0]]
         for c in corrs], dtype=np.float32)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist.reshape(-1, 1))
    return proj.reshape(-1, 2)


def _print_result(rms, K, dist, rvec, tvec, corrs, rw, rh):
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    fov_h  = float(np.degrees(2 * np.arctan(rw / (2 * fx))))
    fov_v  = float(np.degrees(2 * np.arctan(rh / (2 * fy))))
    tz     = float(tvec.flatten()[2])

    print(f"\n  ── Calibration result ({len(corrs)} points) ────────────────────────")
    print(f"  RMS reprojection: {rms:.3f} px", end="")
    if   rms > 3:  print("  ⚠ HIGH — add more edge/corner points or re-check labels")
    elif rms > 2:  print("  ⚠ marginal — try adding points near image corners")
    else:           print("  ✓ good")
    print(f"  fx={fx:.1f}  fy={fy:.1f}  aspect={fy/fx:.4f}  cx={cx:.1f}  cy={cy:.1f}")
    print(f"  FOV h={fov_h:.1f}°  v={fov_v:.1f}°", end="")
    if not (40 <= fov_h <= 110):
        print("  ⚠ unexpected — check GRID_SQUARE_CM or point labels", end="")
    print()
    if abs(cx - rw/2) > rw * 0.15 or abs(cy - rh/2) > rh * 0.15:
        print(f"  ⚠ principal point ({cx:.0f},{cy:.0f}) far from center "
              f"({rw//2},{rh//2}) — possible mislabelled coords")
    d = dist
    print(f"  k1={d[0]:.5f}  k2={d[1]:.5f}  p1={d[2]:.6f}  "
          f"p2={d[3]:.6f}  k3={d[4]:.5f}")
    print(f"  Camera-to-grid depth: {tz:.1f} cm")

    # Scale sanity check: widest pair
    proj = _reproject(corrs, K, dist, rvec, tvec)
    best_i, best_j, best_sq = 0, 1, 0.0
    for i in range(len(corrs)):
        for j in range(i + 1, len(corrs)):
            dc = corrs[i]["col"] - corrs[j]["col"]
            dr = corrs[i]["row"] - corrs[j]["row"]
            sq = dc*dc + dr*dr
            if sq > best_sq:
                best_sq, best_i, best_j = sq, i, j
    i, j = best_i, best_j
    d_cm = (best_sq ** 0.5) * GRID_SQUARE_CM
    d_in = d_cm / 2.54
    obs  = float(np.linalg.norm([corrs[i]["px"] - corrs[j]["px"],
                                  corrs[i]["py"] - corrs[j]["py"]]))
    rep  = float(np.linalg.norm(proj[i] - proj[j]))
    print(f"\n  Scale check (widest pair: #{i} and #{j}):")
    print(f"    Separation: {best_sq**0.5:.1f} sq = {d_cm:.2f} cm = {d_in:.2f} in")
    print(f"    Observed px dist: {obs:.1f}  |  Reprojected: {rep:.1f}  "
          f"(diff {abs(obs-rep):.1f} px)")
    print(f"    → Measure {d_in:.2f} in on your tape border to confirm.")
    print(f"      Small diff + tape matches → GRID_SQUARE_CM is correct.\n")


def _make_overlay(roi_img, corrs, K, dist, rvec, tvec):
    img  = roi_img.copy()
    proj = _reproject(corrs, K, dist, rvec, tvec)
    for i, c in enumerate(corrs):
        ox_, oy_ = int(round(c["px"])), int(round(c["py"]))
        rx, ry   = int(round(proj[i][0])), int(round(proj[i][1]))
        cv2.line(img, (ox_, oy_), (rx, ry), (0, 80, 200), 1)
        cv2.circle(img, (rx, ry), 5, C_PROJ, 2)              # cyan = model
        cv2.circle(img, (ox_, oy_), 4, (60, 220, 80), -1)    # green = observed
        put(img, f"{c['col']},{c['row']}", (ox_+5, oy_-3), scale=0.28,
            color=(220, 220, 80))
    return img


# ── Step C: interactive calibration ──────────────────────────────────────────

def step_grid_calibrate(video_path, roi, sync):
    print("\n── Step C: Grid Intrinsics ─────────────────────────────────────────")
    print(f"  Square: {GRID_SQUARE_CM} cm  |  Grid: {GRID_COLS}×{GRID_ROWS} squares  "
          f"({GRID_COLS+1}×{GRID_ROWS+1} intersections)")
    print(f"  LEFT PANEL : click the intersection you're about to place")
    print(f"  RIGHT IMAGE: click the matching location on the video")
    print(f"  SPACE = advance to next column, same row (click row across quickly)")
    print(f"  U = undo last   A/D = change frame   ENTER = solve   Q = quit\n")
    print(f"  Aim for ≥{MIN_POINTS} pts, spread across the image.")
    print(f"  Points near image corners constrain distortion most.\n")

    vh    = VideoHandler(video_path)
    fps   = vh.fps
    start = sync["video_frame"]

    def get_roi(fn):
        return crop_roi(vh.get_frame(fn), roi)

    rh, rw = get_roi(start).shape[:2]

    # ── state ─────────────────────────────────────────────────────────────────
    cur     = [start]
    sel     = [None]      # (col, row) selected in panel
    corrs   = []          # list of {col, row, px, py, frame}
    calib   = [None]      # (rms, K, dist, rvec, tvec) after solving
    mode    = ["pick"]    # "pick" | "review"
    loupe   = [None]      # last _draw_loupe return (disp-space coords)
    mxy     = [-1, -1]
    redraw_ = [True]
    geo     = [None]      # (cell_w, cell_h, ox, oy) from last panel draw

    placed = lambda: {(c["col"], c["row"]) for c in corrs}

    WIN = "Grid Calibration"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

    def redraw():
        roi_img = get_roi(cur[0])

        # Right side: annotated video
        if calib[0] is not None and mode[0] == "review":
            rms, K, dist, rvec, tvec = calib[0]
            disp = _make_overlay(roi_img, corrs, K, dist, rvec, tvec)
            fx   = float(K[0, 0])
            fov_h = float(np.degrees(2 * np.arctan(rw / (2 * fx))))
            col = (80,255,130) if rms<2 else (0,200,255) if rms<3 else (0,80,220)
            put(disp,
                f"RMS={rms:.2f}px  fx={fx:.0f}  FOV={fov_h:.0f}deg  "
                f"[Y=save  N=more  Q=quit]",
                (6, rh - 8), scale=0.40, color=col)
        else:
            disp = roi_img.copy()
            for c in corrs:
                ox_, oy_ = int(round(c["px"])), int(round(c["py"]))
                cv2.circle(disp, (ox_, oy_), 4, (60, 220, 80), -1)
                put(disp, f"{c['col']},{c['row']}", (ox_+5, oy_-3),
                    scale=0.28, color=(220, 220, 80))

        # Loupe on video portion (drawn before hstack so it stays inside video)
        mx, my = mxy
        vmx = mx - PANEL_W
        if mode[0] == "pick" and 0 <= vmx < rw and 0 <= my < rh:
            loupe[0] = _draw_loupe(disp, vmx, my, rw, rh)
        else:
            loupe[0] = None

        # Status bar on video
        fn  = cur[0]; ts = fn / fps; mm, ss = divmod(ts, 60)
        sel_txt = (f"Selected col={sel[0][0]}, row={sel[0][1]}" if sel[0]
                   else "← click grid panel to select intersection")
        put(disp, f"Frame {fn}  {int(mm):02d}:{ss:05.2f}  |  {sel_txt}",
            (6, 20), color=(255, 255, 255))

        # Left: grid panel
        panel, cw, ch, ox, oy = _draw_grid_panel(rh, placed(), sel[0])
        geo[0] = (cw, ch, ox, oy)

        combined = np.hstack([panel, disp])
        cv2.imshow(WIN, combined)
        cv2.resizeWindow(WIN, min(PANEL_W + rw, 1600), min(rh + 40, 940))

    def on_mouse(event, x, y, flags, _):
        mxy[0], mxy[1] = x, y
        redraw_[0] = True
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        if x < PANEL_W:
            # click on left grid panel
            if geo[0] is None:
                return
            cw, ch, ox, oy = geo[0]
            rc = _panel_hit(x, y, cw, ch, ox, oy)
            if rc is None:
                return
            sel[0] = rc
            print(f"  Selected  col={rc[0]}  row={rc[1]}")
            redraw_[0] = True

        elif mode[0] == "pick":
            # click on video (right side)
            if sel[0] is None:
                print("  Click an intersection on the LEFT grid panel first.")
                return

            # Video-space coordinates (panel offset removed)
            vx = float(x - PANEL_W)
            vy = float(y)

            # Loupe precision: if click lands inside the loupe rectangle
            if loupe[0] is not None:
                lx, ly, lw_, lh_, smx, smy = loupe[0]
                abs_lx = lx + PANEL_W   # loupe left edge in combined-image x
                if abs_lx <= x < abs_lx + lw_ and ly <= y < ly + lh_:
                    vx = smx + (x - (abs_lx + lw_//2)) / 4.0
                    vy = smy + (y - (ly  + lh_//2)) / 4.0

            # cornerSubPix refinement on the ROI (native resolution)
            roi_img = get_roi(cur[0])
            gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
            pt   = np.array([[[vx, vy]]], dtype=np.float32)
            crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01)
            try:
                ref = cv2.cornerSubPix(gray, pt, (11, 11), (-1, -1), crit)
                rx, ry = float(ref[0, 0, 0]), float(ref[0, 0, 1])
                if ((rx - vx)**2 + (ry - vy)**2) > 12**2:
                    rx, ry = vx, vy   # reject bad refinement
            except cv2.error:
                rx, ry = vx, vy

            col, row = sel[0]
            # Replace if same (col,row) already placed
            corrs[:] = [c for c in corrs
                        if not (c["col"] == col and c["row"] == row)]
            corrs.append({"col": col, "row": row, "px": rx, "py": ry,
                           "frame": cur[0]})
            calib[0] = None   # invalidate previous solve
            print(f"  col={col}, row={row}  →  ({rx:.1f}, {ry:.1f})  "
                  f"[frame {cur[0]}]")

            # Auto-advance to next column (same row)
            nc = col + 1
            sel[0] = (nc, row) if nc <= GRID_COLS else None
            redraw_[0] = True

    cv2.setMouseCallback(WIN, on_mouse)

    while True:
        if redraw_[0]:
            redraw(); redraw_[0] = False

        key = cv2.waitKeyEx(30)
        if key == -1:
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
            continue

        k8 = key & 0xFF

        # Frame navigation (works in both modes)
        nf = nav_step(key, cur[0], vh.frame_count)
        if nf is not None:
            cur[0] = nf; redraw_[0] = True; continue

        # SPACE — advance column (same row), no panel click needed
        if k8 == ord(' ') and sel[0] is not None:
            col, row = sel[0]
            nc = col + 1
            if nc <= GRID_COLS:
                sel[0] = (nc, row)
                print(f"  → col={nc}  row={row}")
                redraw_[0] = True
            continue

        # U — undo last placement
        if k8 == ord('u') and corrs:
            c = corrs.pop()
            calib[0] = None
            sel[0]   = (c["col"], c["row"])   # re-select for easy redo
            if mode[0] == "review":
                mode[0] = "pick"
            print(f"  Undo: removed col={c['col']}, row={c['row']}")
            redraw_[0] = True

        # ENTER — solve
        elif is_enter(key) and mode[0] == "pick":
            if len(corrs) < MIN_POINTS:
                print(f"  Need ≥{MIN_POINTS} points (have {len(corrs)})."); continue
            print(f"  Calibrating with {len(corrs)} points …")
            try:
                rms, K, dist, rvec, tvec = _do_calibrate(corrs, rw, rh)
            except Exception as e:
                print(f"  Calibration failed: {e}"); continue
            _print_result(rms, K, dist, rvec, tvec, corrs, rw, rh)
            calib[0] = (rms, K, dist, rvec, tvec)
            mode[0]  = "review"
            print("  Y: save intrinsics.json   N: keep adding points   Q: quit")
            redraw_[0] = True

        # N — back to pick from review
        elif k8 == ord('n') and mode[0] == "review":
            mode[0] = "pick"; redraw_[0] = True

        # Y — confirm and save
        elif k8 == ord('y') and mode[0] == "review":
            rms, K, dist, rvec, tvec = calib[0]
            fx, fy = float(K[0, 0]), float(K[1, 1])
            cx, cy = float(K[0, 2]), float(K[1, 2])
            fov_h  = float(np.degrees(2 * np.arctan(rw / (2 * fx))))
            out = {
                "camera_matrix":       K.tolist(),
                "dist_coeffs":         dist.tolist(),
                "fx": fx, "fy": fy, "cx": cx, "cy": cy,
                "fov_horizontal_deg":  round(fov_h, 2),
                "rms_reprojection_px": round(rms, 4),
                "grid_square_cm":      GRID_SQUARE_CM,
                "n_points_used":       len(corrs),
                "image_size":          [rw, rh],
            }
            Path("intrinsics.json").write_text(json.dumps(out, indent=2))
            print(f"  intrinsics.json saved  "
                  f"(rms={rms:.3f}px  fx={fx:.0f}  FOV={fov_h:.1f}°  "
                  f"k1={dist[0]:.4f})")
            cv2.destroyWindow(WIN)
            vh.close()
            return out

        # Q / ESC
        elif k8 in (ord('q'), 27):
            break

    cv2.destroyWindow(WIN)
    vh.close()
    return None


# ── orchestrator ──────────────────────────────────────────────────────────────

def _ask(prompt):
    return input(prompt).strip().lower() == "y"

def main():
    ap = argparse.ArgumentParser(
        description="Grid-based camera intrinsics calibration")
    ap.add_argument("video",    help="Video file")
    ap.add_argument("--session", default="session.json")
    ap.add_argument("--redo",    choices=["roi", "sync", "calibrate"], default=None)
    args = ap.parse_args()

    session = load_session(args.session)
    redo    = args.redo

    # Step A: ROI
    if "roi" not in session or redo == "roi":
        session["roi"] = step_roi(args.video)
        for k in ("sync", "intrinsics"): session.pop(k, None)
        save_session(args.session, session)
    else:
        r = session["roi"]
        print(f"\nStep A (ROI): ({r['x1']},{r['y1']})→({r['x2']},{r['y2']})  "
              f"{r['x2']-r['x1']}×{r['y2']-r['y1']}px")
        if _ask("  Redo ROI? [y/N]: "):
            session["roi"] = step_roi(args.video)
            for k in ("sync", "intrinsics"): session.pop(k, None)
            save_session(args.session, session)

    # Step B: Sync
    if "sync" not in session or redo in ("sync", "roi"):
        session["sync"] = step_sync(args.video, session.get("roi"))
        session.pop("intrinsics", None)
        save_session(args.session, session)
    else:
        s = session["sync"]
        print(f"\nStep B (Sync): video {s['video_frame']} ↔ MT {s['mt_frame']}")
        if _ask("  Redo Sync? [y/N]: "):
            session["sync"] = step_sync(args.video, session.get("roi"))
            session.pop("intrinsics", None)
            save_session(args.session, session)

    # Step C: Grid calibration
    if "intrinsics" not in session or redo == "calibrate":
        out = step_grid_calibrate(args.video, session.get("roi"), session["sync"])
        if out is None:
            print("  Calibration not completed — intrinsics.json not written.")
            sys.exit(1)
        session["intrinsics"] = {
            "source":  "grid",
            "rms_px":  out["rms_reprojection_px"],
            "fx":      out["fx"],
            "fov_h":   out["fov_horizontal_deg"],
        }
        save_session(args.session, session)
    else:
        s = session["intrinsics"]
        print(f"\nStep C (Intrinsics): already done — "
              f"rms={s['rms_px']:.3f}px  fx={s['fx']:.0f}  FOV={s['fov_h']:.1f}°")
        print("  Run with --redo calibrate to redo.")

    print("\nAll done — intrinsics.json is ready.")
    print("Run: python3 main.py <video> <mt_file>  to use the frozen intrinsics.")

if __name__ == "__main__":
    main()
