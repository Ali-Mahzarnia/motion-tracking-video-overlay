"""
main_ba.py — Intubation Overlay: multi-frame bundle-adjustment pose solve.

Workflow identical to main.py but the pose step collects correspondences from
MULTIPLE frames so each sensor contributes its own per-frame 3D MT position,
breaking the near-coplanar instability that affects single-frame solves.

Usage:
    python main_ba.py <video> <mt_file>
    python main_ba.py <video> <mt_file> --redo roi
    python main_ba.py <video> <mt_file> --redo sync
    python main_ba.py <video> <mt_file> --redo calibrate
    python main_ba.py <video> <mt_file> --redo pose
    python main_ba.py <video> <mt_file> --session my.json
"""

import sys, json, argparse, cv2, numpy as np
from pathlib import Path
from video_handler import VideoHandler
from mt_loader import MTData, SENSOR_LABELS

# ── EDIT THESE IF YOUR GRID DIFFERS ──────────────────────────────────────────
GRID_SQUARE_CM = 2.54
GRID_COLS = 20
GRID_ROWS = 29
# ─────────────────────────────────────────────────────────────────────────────

MT_HZ        = 240.0
GRID_PANEL_W = 340
MIN_DISP_W   = 1200
MIN_GRID_PTS = 8

_KEY_LEFT  = 2424832
_KEY_RIGHT = 2555904

C_BG_PANEL  = (45,  45,  45)
C_BG_SEL    = (25,  85,  45)
C_BG_PLACED = (20,  50,  80)
C_SEL       = (80,  255, 130)
C_PLACED    = (255, 190,  60)
C_PROJ      = (0,   220, 255)
C_TEXT      = (220, 220, 220)
C_DIM       = (130, 130, 130)

TERM_SENSOR_IDS = {6, 7, 8}

POSE_BODY_GROUPS = [
    ("Manikin  [recommended]", frozenset({9, 10, 11})),
    ("Hands",                  frozenset({1, 2, 3, 4, 5})),
    ("Laryngoscope",           frozenset({14, 15})),
]
RECOMMENDED_POSE_SIDS = frozenset({9, 10, 11})


def _body_name(sid: int) -> str | None:
    for name, sids in POSE_BODY_GROUPS:
        if sid in sids:
            return name
    return None


# ── session helpers ───────────────────────────────────────────────────────────

def load_session(path: str) -> dict:
    p = Path(path)
    if p.exists():
        return json.loads(p.read_text())
    return {}

def save_session(path: str, session: dict):
    Path(path).write_text(json.dumps(session, indent=2))
    print(f"  Session saved → {Path(path).resolve()}")


# ── shared helpers ────────────────────────────────────────────────────────────

def crop_roi(frame: np.ndarray, roi: dict | None) -> np.ndarray:
    if roi is None:
        return frame
    return frame[roi["y1"]:roi["y2"], roi["x1"]:roi["x2"]]

def disp_scale(roi_w: int, roi_h: int) -> tuple[int, int, float]:
    scale = max(1.0, MIN_DISP_W / roi_w)
    return int(roi_w * scale), int(roi_h * scale), scale

def put(img, text, xy, scale=0.52, color=C_TEXT, thick=1):
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, thick, cv2.LINE_AA)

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


# ── high-res loupe ────────────────────────────────────────────────────────────

def _loupe_hires(draw_img, src_img, mx_disp, my_disp, dscale, dw, dh):
    """High-res loupe: samples from src_img (native), draws on draw_img (display).

    Returns (lx, ly, lw, lh, x0_src, y0_src, src_scale) for click mapping, or None.
    Click mapping: src_x = x0_src + (click_x - lx) / src_scale
    """
    r_disp = 30
    r_src  = max(8, int(r_disp / dscale))

    mx_src = int(mx_disp / dscale)
    my_src = int(my_disp / dscale)
    sh, sw = src_img.shape[:2]

    x0_src = max(0, mx_src - r_src)
    y0_src = max(0, my_src - r_src)
    x1_src = min(sw, mx_src + r_src)
    y1_src = min(sh, my_src + r_src)

    pw = x1_src - x0_src
    ph = y1_src - y0_src
    if pw < 4 or ph < 4:
        return None

    src_scale = min(4.0, (dw - 12) / pw, (dh - 12) / ph)
    if src_scale < 1.0:
        src_scale = 1.0

    lw = int(pw * src_scale)
    lh = int(ph * src_scale)

    lupe = cv2.resize(src_img[y0_src:y1_src, x0_src:x1_src], (lw, lh),
                      interpolation=cv2.INTER_LANCZOS4)

    lx = (dw - lw - 6) if mx_disp < dw // 2 else 6
    ly = (dh - lh - 6) if my_disp < dh // 2 else 6
    if lx < 0 or ly < 0 or lx + lw > dw or ly + lh > dh:
        return None

    draw_img[ly:ly+lh, lx:lx+lw] = lupe
    cv2.rectangle(draw_img, (lx, ly), (lx+lw-1, ly+lh-1), (0, 255, 120), 2)

    cx_l = lx + int((mx_src - x0_src) * src_scale)
    cy_l = ly + int((my_src - y0_src) * src_scale)
    cv2.line(draw_img, (cx_l - 14, cy_l), (cx_l + 14, cy_l), (0, 255, 120), 1)
    cv2.line(draw_img, (cx_l, cy_l - 14), (cx_l, cy_l + 14), (0, 255, 120), 1)

    return lx, ly, lw, lh, x0_src, y0_src, src_scale


# ── STEP 1: ROI ───────────────────────────────────────────────────────────────

def step_roi(video_path: str) -> dict:
    print("\n── Step 1: ROI Selection ──────────────────────────────────────────")
    print("  Drag a rectangle over the camera view you want to use.")
    print("  Press ENTER or SPACE to confirm.  Press C to reset.\n")

    vh    = VideoHandler(video_path)
    frame = vh.get_frame(0)
    vh.close()

    fh, fw    = frame.shape[:2]
    max_disp  = 1400
    pre_scale = min(1.0, max_disp / max(fw, fh))
    disp = cv2.resize(frame, (int(fw * pre_scale), int(fh * pre_scale))) \
           if pre_scale < 1.0 else frame.copy()

    PAD    = 48
    padded = cv2.copyMakeBorder(disp, PAD, PAD, PAD, PAD,
                                cv2.BORDER_CONSTANT, value=(55, 55, 55))
    put(padded, "Drag to select camera region — ENTER to confirm, C to reset",
        (PAD + 4, PAD - 8), scale=0.5, color=(0, 255, 120))

    while True:
        x, y, rw, rh = cv2.selectROI("ROI Selection", padded,
                                      showCrosshair=True, fromCenter=False)
        if rw > 10 and rh > 10:
            break
        print("  Selection too small — try again.")

    cv2.destroyWindow("ROI Selection")

    roi = {
        "x1": max(0, int((x - PAD) / pre_scale)),
        "y1": max(0, int((y - PAD) / pre_scale)),
        "x2": min(fw, int((x - PAD + rw) / pre_scale)),
        "y2": min(fh, int((y - PAD + rh) / pre_scale)),
    }
    roi_w = roi["x2"] - roi["x1"]
    roi_h = roi["y2"] - roi["y1"]
    print(f"  ROI set: x {roi['x1']}–{roi['x2']},  y {roi['y1']}–{roi['y2']}"
          f"  ({roi_w} × {roi_h} px)")
    return roi


# ── STEP 2: SYNC ─────────────────────────────────────────────────────────────

def step_sync(video_path: str, roi: dict | None) -> dict:
    print("\n── Step 2: Sync ───────────────────────────────────────────────────")
    print("  Navigate to a moment you can identify in the MT software recording.")
    print("  Press S to set the sync point.")
    print("  Keys:  A/← -1   D/→ +1   [ -10   ] +10   - -100   = +100")
    print("         G: jump to frame   S: set sync   Q: quit\n")

    vh  = VideoHandler(video_path)
    fps = vh.fps
    fw, fh = vh.width, vh.height

    dw, dh = fw, fh

    cur           = [0]
    drawn         = [True]
    result        = [None]
    mouse_xy      = [-1, -1]
    _cache_idx    = [-1]
    _cache_img    = [None]

    trackbar_max = vh.frame_count + max(200, vh.frame_count // 50)

    WINDOW = "Sync  (full frame — find the MT-software pane to read FrameNum)"
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, dw, dh + 30)
    cv2.createTrackbar("Frame", WINDOW, 0, trackbar_max,
                       lambda v: (cur.__setitem__(0, v), drawn.__setitem__(0, True)))

    def _get_base(idx: int) -> np.ndarray | None:
        if _cache_idx[0] != idx:
            f = vh.get_frame(idx)
            if f is None:
                return None
            _cache_img[0] = f
            _cache_idx[0] = idx
        return _cache_img[0].copy() if _cache_img[0] is not None else None

    def redraw():
        img = _get_base(cur[0])
        if img is None:
            cur[0] = max(0, cur[0] - 1)
            return

        if roi:
            rx1 = roi["x1"]; ry1 = roi["y1"]
            rx2 = roi["x2"]; ry2 = roi["y2"]
            cv2.rectangle(img, (rx1, ry1), (rx2, ry2), (0, 255, 120), 2)
            put(img, "Camera ROI", (rx1 + 4, max(ry1 + 20, 20)),
                scale=0.45, color=(0, 255, 120))

        ts = cur[0] / fps
        mm, ss = divmod(ts, 60)
        put(img, f"Frame {cur[0]}   {int(mm):02d}:{ss:06.3f}   |   "
                 f"S: set sync   G: jump   Q: quit",
            (8, 28), scale=0.58, color=(255, 255, 255))
        if result[0]:
            vf, mf = result[0]["video_frame"], result[0]["mt_frame"]
            put(img, f"SYNC SET  video {vf} <-> MT {mf}",
                (8, 56), scale=0.55, color=(80, 255, 130))

        mx, my = mouse_xy
        if mx >= 0 and _cache_img[0] is not None:
            _loupe_hires(img, _cache_img[0], mx, my, 1.0, dw, dh)

        cv2.imshow(WINDOW, img)
        cv2.setTrackbarPos("Frame", WINDOW, cur[0])

    cv2.setMouseCallback(WINDOW, lambda e, x, y, f, _:
                         (mouse_xy.__setitem__(0, x), mouse_xy.__setitem__(1, y),
                          drawn.__setitem__(0, True)))

    while True:
        if drawn[0]:
            redraw(); drawn[0] = False

        key = cv2.waitKeyEx(30)
        if key == -1:
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            continue

        k8 = key & 0xFF
        nf = nav_keys(key, cur[0], vh.frame_count)
        if nf is not None:
            cur[0] = nf; drawn[0] = True; continue

        if k8 == ord('g'):
            try:
                v = int(input(f"  Go to frame [0-{vh.frame_count-1}]: ").strip())
                cur[0] = max(0, min(v, vh.frame_count - 1)); drawn[0] = True
                print("  (click the Sync window to return keyboard focus)")
            except (ValueError, EOFError): pass

        elif k8 == ord('s'):
            ts = cur[0] / fps; mm, ss = divmod(ts, 60)
            print(f"\n  Video frame {cur[0]}  =  {int(mm):02d}:{ss:06.3f}")
            print("  Find this moment in the MT software recording and read its FrameNum.")
            try:
                mf = int(input("  Enter MT FrameNum: ").strip())
                result[0] = {
                    "video_frame": cur[0], "mt_frame": mf,
                    "video_fps": fps, "mt_hz": MT_HZ,
                }
                ratio = MT_HZ / fps
                print(f"  Mapping: MT frame = {mf} + round((video_frame - {cur[0]}) × {ratio})")
                print("  (click the Sync window to return keyboard focus)")
                drawn[0] = True
            except (ValueError, EOFError):
                print("  (cancelled)")

        elif k8 in (ord('q'), 27):
            break

    cv2.destroyWindow(WINDOW)
    vh.close()

    if result[0] is None:
        sys.exit("  Sync not set — exiting.")
    return result[0]


# ── STEP 3: GRID CALIBRATION ─────────────────────────────────────────────────

_GP_M   = 14
_GP_HDR = 48
_GP_FTR = 34

def _draw_grid_panel(h, placed_set, selected):
    M    = _GP_M
    n_ic = GRID_COLS + 1
    n_ir = GRID_ROWS + 1
    img  = np.full((h, GRID_PANEL_W, 3), C_BG_PANEL, dtype=np.uint8)

    put(img, "GRID PANEL", (M, 22), scale=0.48, color=C_SEL)
    put(img, f"{GRID_COLS}×{GRID_ROWS} squares  |  {GRID_SQUARE_CM} cm/sq",
        (M, 36), scale=0.30, color=C_DIM)
    cv2.line(img, (0, _GP_HDR - 2), (GRID_PANEL_W, _GP_HDR - 2), (55, 55, 55), 1)

    avail_w = GRID_PANEL_W - 2 * M
    avail_h = h - _GP_HDR - M - _GP_FTR
    if avail_w < n_ic or avail_h < n_ir:
        return img, 1.0, 1.0, M, _GP_HDR

    cell_w = avail_w / n_ic
    cell_h = avail_h / n_ir
    ox, oy = M, _GP_HDR

    for c in range(n_ic + 1):
        x = int(ox + c * cell_w)
        cv2.line(img, (x, oy), (x, oy + int(avail_h)), (62, 62, 62), 1)
    for r in range(n_ir + 1):
        y = int(oy + r * cell_h)
        cv2.line(img, (ox, y), (ox + int(avail_w), y), (62, 62, 62), 1)

    for c in range(0, n_ic, 5):
        put(img, str(c), (int(ox + c * cell_w) - 5, oy - 3), scale=0.26, color=C_DIM)
    for r in range(0, n_ir, 5):
        put(img, str(r), (2, int(oy + r * cell_h) + 4), scale=0.26, color=C_DIM)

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
                cv2.circle(img, (px, py), 2, C_DIM, -1)

    n = len(placed_set); ready = n >= MIN_GRID_PTS
    fy = h - _GP_FTR + 10
    put(img,
        f"pts={n}  ({'ENTER=calibrate' if ready else f'need {MIN_GRID_PTS-n} more'})",
        (M, fy), scale=0.34, color=C_SEL if ready else (200, 200, 60))
    put(img, "U=undo  SPACE=next col  A/D/trackbar=nav",
        (M, fy + 16), scale=0.30, color=C_DIM)

    return img, cell_w, cell_h, ox, oy


def _panel_hit(px, py, cell_w, cell_h, ox, oy):
    col = int(round((px - ox) / cell_w))
    row = int(round((py - oy) / cell_h))
    col = max(0, min(GRID_COLS, col))
    row = max(0, min(GRID_ROWS, row))
    if (abs(px - int(ox + col * cell_w)) > cell_w * 0.55 or
            abs(py - int(oy + row * cell_h)) > cell_h * 0.55):
        return None
    return col, row


def _do_calibrate(corrs, rw, rh):
    obj = np.array([[c["col"] * GRID_SQUARE_CM, c["row"] * GRID_SQUARE_CM, 0.0]
                    for c in corrs], dtype=np.float32)
    pts = np.array([[c["px"], c["py"]] for c in corrs], dtype=np.float32)
    K0  = np.array([[max(rw, rh), 0, rw / 2.0],
                    [0, max(rw, rh), rh / 2.0],
                    [0, 0, 1.0]], dtype=np.float64)
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        [obj], [pts], (rw, rh),
        cameraMatrix=K0, distCoeffs=np.zeros((1, 5)),
        flags=cv2.CALIB_USE_INTRINSIC_GUESS)
    return rms, K, dist.flatten(), rvecs[0], tvecs[0]


def _calib_overlay(roi_img, corrs, K, dist, rvec, tvec):
    img = roi_img.copy()
    rh, rw = img.shape[:2]

    all_obj = np.array(
        [[c * GRID_SQUARE_CM, r * GRID_SQUARE_CM, 0.0]
         for r in range(GRID_ROWS + 1)
         for c in range(GRID_COLS + 1)], dtype=np.float32).reshape(-1, 1, 3)
    proj_all, _ = cv2.projectPoints(all_obj, rvec, tvec, K, dist.reshape(-1, 1))
    for px, py in proj_all.reshape(-1, 2):
        px_, py_ = int(round(px)), int(round(py))
        if 0 <= px_ < rw and 0 <= py_ < rh:
            cv2.circle(img, (px_, py_), 2, (110, 110, 110), -1)

    obj  = np.array([[[c["col"]*GRID_SQUARE_CM, c["row"]*GRID_SQUARE_CM, 0.0]]
                     for c in corrs], dtype=np.float32)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist.reshape(-1, 1))
    proj = proj.reshape(-1, 2)
    for i, c in enumerate(corrs):
        ox_, oy_ = int(round(c["px"])), int(round(c["py"]))
        rx,  ry  = int(round(proj[i][0])), int(round(proj[i][1]))
        cv2.line(img, (ox_, oy_), (rx, ry), (0, 80, 200), 1)
        cv2.circle(img, (rx, ry), 5, C_PROJ, 2)
        cv2.circle(img, (ox_, oy_), 4, C_PLACED, -1)
        put(img, f"{c['col']},{c['row']}", (ox_+5, oy_-3), scale=0.28,
            color=(220, 220, 80))
    return img


def step_calibrate(video_path: str, mt_path: str, roi: dict | None, sync: dict) -> dict:
    print("\n── Step 3: Grid Intrinsics ─────────────────────────────────────────")
    print(f"  Grid: {GRID_COLS}×{GRID_ROWS} squares  |  {GRID_SQUARE_CM} cm/sq")
    print(f"  LEFT PANEL: click intersection to select (col, row)")
    print(f"  RIGHT IMAGE: click matching position on video  (high-res loupe active)")
    print(f"  SPACE=next col   U=undo   ENTER=calibrate   Y=save   Q=quit\n")

    vh  = VideoHandler(video_path)
    fps = vh.fps

    start = sync["video_frame"]
    rh, rw = crop_roi(vh.get_frame(start), roi).shape[:2]
    dw, dh, dscale = disp_scale(rw, rh)

    _ci, _cf = [-1], [None]
    def get_frame(fn):
        if _ci[0] != fn:
            _cf[0] = crop_roi(vh.get_frame(fn), roi)
            _ci[0] = fn
        return _cf[0].copy() if _cf[0] is not None else None

    def to_disp(img):
        return cv2.resize(img, (dw, dh), interpolation=cv2.INTER_LINEAR) \
               if dscale != 1.0 else img.copy()

    cur     = [start]
    sel     = [None]
    corrs   = []
    calib   = [None]
    mode    = ["pick"]
    loupe   = [None]
    mxy     = [-1, -1]
    redraw_ = [True]
    geo     = [None]

    placed = lambda: {(c["col"], c["row"]) for c in corrs}

    WINDOW = "Calibrate"
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    trackbar_max = vh.frame_count + max(200, vh.frame_count // 50)
    cv2.createTrackbar("Frame", WINDOW, start, trackbar_max,
                       lambda v: (cur.__setitem__(0, v), redraw_.__setitem__(0, True)))

    def redraw():
        roi_img = get_frame(cur[0])
        if roi_img is None:
            return
        src_native = _cf[0]  # clean cached native frame

        if calib[0] is not None and mode[0] == "review":
            rms, K, dist, rvec, tvec = calib[0]
            native_overlay = _calib_overlay(roi_img, corrs, K, dist, rvec, tvec)
            disp = to_disp(native_overlay)
            fx   = float(K[0, 0])
            fov_h = float(np.degrees(2 * np.arctan(rw / (2 * fx))))
            col = (80,255,130) if rms<2 else (0,200,255) if rms<3 else (0,80,220)
            put(disp,
                f"RMS={rms:.2f}px  fx={fx:.0f}  FOV={fov_h:.0f}deg  "
                f"[Y=save  N=more  Q=quit]",
                (8, dh - 8), scale=0.44, color=col)
            loupe[0] = None
        else:
            disp = to_disp(roi_img)
            for c in corrs:
                dpx = int(round(c["px"] * dscale))
                dpy = int(round(c["py"] * dscale))
                cv2.circle(disp, (dpx, dpy), 4, C_PLACED, -1)
                put(disp, f"{c['col']},{c['row']}", (dpx+5, dpy-3),
                    scale=0.28, color=(220, 220, 80))

            mx, my = mxy
            vmx = mx - GRID_PANEL_W
            if mode[0] == "pick" and src_native is not None and \
               0 <= vmx < dw and 0 <= my < dh:
                loupe[0] = _loupe_hires(disp, src_native, vmx, my, dscale, dw, dh)
            else:
                loupe[0] = None

        fn = cur[0]; ts = fn / fps; mm, ss = divmod(ts, 60)
        sel_txt = (f"Selected col={sel[0][0]}, row={sel[0][1]}" if sel[0]
                   else "← click grid panel to select intersection")
        put(disp, f"Frame {fn}  {int(mm):02d}:{ss:05.2f}  |  {sel_txt}",
            (6, 20), color=(255, 255, 255))

        panel, cw, ch, ox, oy = _draw_grid_panel(dh, placed(), sel[0])
        geo[0] = (cw, ch, ox, oy)

        combined = np.hstack([panel, disp])
        cv2.imshow(WINDOW, combined)
        cv2.resizeWindow(WINDOW, min(GRID_PANEL_W + dw, 1600), dh + 40)
        cv2.setTrackbarPos("Frame", WINDOW, cur[0])

    def on_mouse(event, x, y, flags, _):
        mxy[0], mxy[1] = x, y
        redraw_[0] = True
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        if x < GRID_PANEL_W:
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
            if sel[0] is None:
                print("  Click an intersection on the LEFT grid panel first.")
                return

            vmx_disp = float(x - GRID_PANEL_W)
            vmy_disp = float(y)

            # Map click through loupe if it lands inside it
            if loupe[0] is not None:
                lx, ly, lw_, lh_, x0s, y0s, sc = loupe[0]
                if lx <= vmx_disp < lx + lw_ and ly <= vmy_disp < ly + lh_:
                    roi_x = x0s + (vmx_disp - lx) / sc
                    roi_y = y0s + (vmy_disp - ly) / sc
                else:
                    roi_x = vmx_disp / dscale
                    roi_y = vmy_disp / dscale
            else:
                roi_x = vmx_disp / dscale
                roi_y = vmy_disp / dscale

            roi_img = get_frame(cur[0])
            if roi_img is None:
                return
            gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
            pt   = np.array([[[roi_x, roi_y]]], dtype=np.float32)
            crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
            try:
                ref = cv2.cornerSubPix(gray, pt, (3, 3), (-1, -1), crit)
                rx, ry = float(ref[0,0,0]), float(ref[0,0,1])
                if ((rx - roi_x)**2 + (ry - roi_y)**2) > 4**2:
                    rx, ry = roi_x, roi_y
            except cv2.error:
                rx, ry = roi_x, roi_y

            col, row = sel[0]
            corrs[:] = [c for c in corrs
                        if not (c["col"] == col and c["row"] == row)]
            corrs.append({"col": col, "row": row, "px": rx, "py": ry,
                           "frame": cur[0]})
            calib[0] = None
            print(f"  col={col}, row={row}  →  ({rx:.1f}, {ry:.1f})  [frame {cur[0]}]")

            nc = col + 1
            sel[0] = (nc, row) if nc <= GRID_COLS else None
            redraw_[0] = True

    cv2.setMouseCallback(WINDOW, on_mouse)
    result = [None]

    while True:
        if redraw_[0]:
            redraw(); redraw_[0] = False

        key = cv2.waitKeyEx(30)
        if key == -1:
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            continue

        k8 = key & 0xFF

        nf = nav_keys(key, cur[0], vh.frame_count)
        if nf is not None:
            cur[0] = nf; redraw_[0] = True; continue

        if k8 == ord(' ') and sel[0] is not None:
            col, row = sel[0]
            nc = col + 1
            if nc <= GRID_COLS:
                sel[0] = (nc, row)
                print(f"  → col={nc}  row={row}")
                redraw_[0] = True
            continue

        if k8 == ord('u') and corrs:
            c = corrs.pop()
            calib[0] = None
            sel[0] = (c["col"], c["row"])
            if mode[0] == "review":
                mode[0] = "pick"
            print(f"  Undo: removed col={c['col']}, row={c['row']}")
            redraw_[0] = True

        elif is_enter(key) and mode[0] == "pick":
            if len(corrs) < MIN_GRID_PTS:
                print(f"  Need ≥{MIN_GRID_PTS} points (have {len(corrs)})."); continue
            print(f"  Calibrating with {len(corrs)} points …")
            try:
                rms, K, dist, rvec, tvec = _do_calibrate(corrs, rw, rh)
            except Exception as e:
                print(f"  Calibration failed: {e}"); continue

            fx, fy = float(K[0,0]), float(K[1,1])
            cx, cy = float(K[0,2]), float(K[1,2])
            fov_h  = float(np.degrees(2 * np.arctan(rw / (2*fx))))
            print(f"\n  RMS: {rms:.3f} px", end="")
            if rms > 3:   print("  ⚠ HIGH — add points near image corners")
            elif rms > 2: print("  ⚠ marginal (>2px)")
            else:          print("  ✓ good")
            print(f"  fx={fx:.1f}  fy={fy:.1f}  cx={cx:.1f}  cy={cy:.1f}")
            print(f"  FOV h={fov_h:.1f}°")
            d = dist
            print(f"  k1={d[0]:.4f}  k2={d[1]:.4f}  "
                  f"p1={d[2]:.5f}  p2={d[3]:.5f}  k3={d[4]:.5f}")

            calib[0] = (rms, K, dist, rvec, tvec)
            mode[0]  = "review"
            print("  Y: save   N: keep adding points   Q: quit")
            redraw_[0] = True

        elif k8 == ord('n') and mode[0] == "review":
            mode[0] = "pick"; redraw_[0] = True

        elif k8 == ord('y') and mode[0] == "review":
            rms, K, dist, rvec, tvec = calib[0]
            fx, fy = float(K[0,0]), float(K[1,1])
            cx, cy = float(K[0,2]), float(K[1,2])
            fov_h  = float(np.degrees(2 * np.arctan(rw / (2*fx))))
            out = {
                "camera_matrix":       K.tolist(),
                "dist_coeffs":         dist.tolist(),
                "fx": fx, "fy": fy, "cx": cx, "cy": cy,
                "reprojection_error":  round(rms, 4),
                "focal_length_px":     round(fx, 1),
                "fov_horizontal_deg":  round(fov_h, 2),
                "grid_square_cm":      GRID_SQUARE_CM,
                "n_points_used":       len(corrs),
                "image_size":          [rw, rh],
            }
            Path("intrinsics.json").write_text(json.dumps(out, indent=2))
            print(f"  intrinsics.json written (rms={rms:.3f}px  fx={fx:.0f}  FOV={fov_h:.1f}°)")
            result[0] = out
            break

        elif k8 in (ord('q'), 27):
            break

    cv2.destroyWindow(WINDOW)
    vh.close()

    if result[0] is None:
        sys.exit("  Calibration not completed — exiting.")
    return result[0]


# ── PnP + projection + annotate helpers ──────────────────────────────────────

def _pnp_once(p3, p2, K, dist):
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


def _project_all(poses, K, dist, rvec, tvec):
    out = {}
    for sid, pose in poses.items():
        if sid in TERM_SENSOR_IDS:
            continue
        pt = np.array([[[pose.x, pose.y, pose.z]]], dtype=np.float64)
        p2, _ = cv2.projectPoints(pt, rvec, tvec, K, dist)
        out[sid] = (int(round(p2[0, 0, 0])), int(round(p2[0, 0, 1])))
    return out


def _annotate(frame, corrs, projected, scale, show_labels=True):
    img    = frame.copy()
    ih, iw = img.shape[:2]
    DOT_R  = 4
    _boxes = []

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
        chosen = None
        for lx, ly in candidates:
            if ok(lx, ly) and not clashes(box(lx, ly)):
                chosen = (lx, ly)
                break
        if chosen is None:
            chosen = candidates[0]
        lx, ly = chosen
        _boxes.append(box(lx, ly))

        def_lx, def_ly = candidates[0]
        if abs(lx - def_lx) > 8 or abs(ly - def_ly) > 8:
            cv2.line(img, (ax, ay), (lx, ly + th // 2), color, 1)
        put(img, txt, (lx, ly), scale=sc, color=color)

    proj_for_corr = {}
    if projected:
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
        sid = c["sensor_id"]
        ydpx, ydpy = int(c["px"] * scale), int(c["py"] * scale)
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


# ── 3D spread report ──────────────────────────────────────────────────────────

def _spread_report(corrs):
    """Print 3D spread metrics for the correspondence set."""
    pts = np.array([[c["mt_x"], c["mt_y"], c["mt_z"]] for c in corrs],
                   dtype=np.float64)
    n_frames = len({c["video_frame"] for c in corrs})

    x_range = float(pts[:, 0].max() - pts[:, 0].min())
    y_range = float(pts[:, 1].max() - pts[:, 1].min())
    z_range = float(pts[:, 2].max() - pts[:, 2].min())

    print(f"\n  ── 3D spread report ─────────────────────────────────────")
    print(f"  Total corrs: {len(corrs)}   Frames: {n_frames}")
    print(f"  X range: {x_range:.3f} cm   Y range: {y_range:.3f} cm   "
          f"Z range: {z_range:.3f} cm")

    if len(pts) >= 3:
        cov = np.cov(pts.T)
        eigvals = np.sort(np.abs(np.linalg.eigvalsh(cov)))[::-1]
        ratio   = float(eigvals[-1] / eigvals[0]) if eigvals[0] > 1e-12 else 0.0
        print(f"  Eigenvalues: {eigvals[0]:.5f}  {eigvals[1]:.5f}  {eigvals[2]:.5f}")
        print(f"  min/max ratio: {ratio:.6f}", end="")
        if ratio < 0.01:
            print("  ⚠ near-coplanar (< 0.01) — PnP depth resolution weak")
        else:
            print(f"  ✓ good spread (>= 0.01)")
    print(f"  ─────────────────────────────────────────────────────────")


# ── STEP 4: POSE BA (multi-frame) ─────────────────────────────────────────────

POSE_PANEL_W = 272


def _build_sensor_panel_ba(h, sids_present, selected_sid, placed_sids,
                           n_frames, n_corrs):
    img = np.full((h, POSE_PANEL_W, 3), C_BG_PANEL, dtype=np.uint8)
    HDR, ROW_H, GRP_H = 46, 24, 17
    put(img, "SENSORS",         (10, 22), scale=0.48, color=C_SEL)
    put(img, "click to select", (10, 36), scale=0.28, color=C_DIM)
    cv2.line(img, (0, HDR - 2), (POSE_PANEL_W, HDR - 2), (55, 55, 55), 1)

    FOOTER = 56
    hit_rows = []
    covered  = set()
    y        = HDR

    for grp_name, grp_sids in POSE_BODY_GROUPS:
        grp_present = [s for s in sids_present if s in grp_sids]
        if not grp_present:
            continue
        covered.update(grp_present)
        is_rec = grp_sids == RECOMMENDED_POSE_SIDS

        if y + GRP_H > h - FOOTER:
            break
        hdr_c = (60, 210, 110) if is_rec else (90, 90, 140)
        cv2.line(img, (6, y), (POSE_PANEL_W - 6, y), (60, 60, 60), 1)
        put(img, grp_name, (8, y + GRP_H - 4), scale=0.28, color=hdr_c)
        y += GRP_H

        for sid in grp_present:
            if y + ROW_H > h - FOOTER:
                break
            is_sel    = sid == selected_sid
            is_placed = sid in placed_sids
            if is_sel:
                bg = C_BG_SEL
            elif is_placed:
                bg = C_BG_PLACED
            elif is_rec:
                bg = (18, 42, 22)
            else:
                bg = C_BG_PANEL
            img[y:y + ROW_H, :] = bg
            dot_c = C_SEL if is_sel else (C_PLACED if is_placed else
                                          ((55, 190, 90) if is_rec else C_DIM))
            cv2.circle(img, (14, y + ROW_H // 2), 4, dot_c, -1)
            label = SENSOR_LABELS.get(sid, f"Sensor {sid}")
            tc    = C_SEL if is_sel else (C_PLACED if is_placed else
                                          ((75, 210, 110) if is_rec else C_TEXT))
            put(img, f"S{sid:02d}  {label}", (26, y + ROW_H // 2 + 5),
                scale=0.33, color=tc, thick=1)
            hit_rows.append((sid, y, y + ROW_H))
            y += ROW_H

    other = [s for s in sids_present if s not in covered]
    if other and y + GRP_H <= h - FOOTER:
        cv2.line(img, (6, y), (POSE_PANEL_W - 6, y), (60, 60, 60), 1)
        put(img, "Other", (8, y + GRP_H - 4), scale=0.28, color=(90, 90, 140))
        y += GRP_H
        for sid in other:
            if y + ROW_H > h - FOOTER:
                break
            is_sel    = sid == selected_sid
            is_placed = sid in placed_sids
            img[y:y + ROW_H, :] = (C_BG_SEL if is_sel else
                                    (C_BG_PLACED if is_placed else C_BG_PANEL))
            dot_c = C_SEL if is_sel else (C_PLACED if is_placed else C_DIM)
            cv2.circle(img, (14, y + ROW_H // 2), 4, dot_c, -1)
            label = SENSOR_LABELS.get(sid, f"Sensor {sid}")
            tc    = C_SEL if is_sel else (C_PLACED if is_placed else C_TEXT)
            put(img, f"S{sid:02d}  {label}", (26, y + ROW_H // 2 + 5),
                scale=0.33, color=tc, thick=1)
            hit_rows.append((sid, y, y + ROW_H))
            y += ROW_H

    fy = h - 52
    enough = n_corrs >= 4
    put(img, f"frames={n_frames}  pts={n_corrs}",
        (10, fy), scale=0.33, color=(C_SEL if enough else (200, 200, 60)))
    put(img, f"{'ENTER=PnP' if enough else f'need {4-n_corrs} more'}",
        (10, fy + 16), scale=0.33, color=(C_SEL if enough else (200, 200, 60)))
    put(img, "F=add-frame  U=undo  R=reset  L=lbl  Q=quit",
        (10, fy + 32), scale=0.27, color=C_DIM)
    return img, hit_rows


def step_pose_ba(video_path: str, mt_path: str, roi: dict | None,
                 sync: dict, calibration: dict) -> dict:
    """
    Step 4 BA: Multi-frame pose solve.

    Collect correspondences from N frames; each stores per-frame MT 3D coords.
    Combined solvePnP over all N corrs breaks near-coplanar instability.

    nav  : scrub freely; ENTER to lock frame for picking
    pick : click sensors (high-res loupe active); F=add-another-frame; ENTER=solve
    review: inspect overlay on any frame; Y=save  F=add-frame  R=full-reset
    """
    print("\n── Step 4 BA: Multi-Frame Pose ─────────────────────────────────────")
    print("  Collect sensor clicks across MULTIPLE frames for a well-conditioned pose.")
    print("  1. Scrub to a frame with visible sensors → ENTER to lock")
    print("  2. Click sensors on right panel, then click on video (loupe for precision)")
    print("  3. F: add another frame (keep existing corrs) → repeat 1-2")
    print("  4. ENTER (in pick mode) to solve PnP with all collected corrs")
    print("  Y=save  R=full-reset  U=undo  L=labels  Q=quit")
    print("  Nav: A/D ±1   [/] ±10   -/= ±100   trackbar\n")

    K    = np.array(calibration["camera_matrix"], dtype=np.float64)
    dist = np.array(calibration["dist_coeffs"],   dtype=np.float64).flatten()

    vh  = VideoHandler(video_path)
    fps = vh.fps
    mt  = MTData.from_file(mt_path)

    sync_vf = sync["video_frame"]
    sync_mf = sync["mt_frame"]
    ratio   = MT_HZ / fps

    def mt_frame_for(vf):
        raw = int(round(sync_mf + (vf - sync_vf) * ratio))
        return min(mt.frames, key=lambda f: abs(f - raw))

    start = sync["video_frame"]
    sample = vh.get_frame(start)
    if sample is None:
        sample = vh.get_frame(0)
    rh, rw = crop_roi(sample, roi).shape[:2]
    dw, dh, dscale = disp_scale(rw, rh)

    _ci, _cf = [-1], [None]
    def get_frame(fn):
        if _ci[0] != fn:
            raw = vh.get_frame(fn)
            _cf[0] = crop_roi(raw, roi) if raw is not None else None
            _ci[0] = fn
        return _cf[0].copy() if _cf[0] is not None else None

    def to_disp(img):
        return cv2.resize(img, (dw, dh), interpolation=cv2.INTER_LINEAR) \
               if dscale != 1.0 else img.copy()

    # ── state ─────────────────────────────────────────────────────────────────
    cur        = [start]
    pick_frame = [start]
    mt_fn      = [mt_frame_for(start)]
    poses_now  = [mt.get_frame(mt_fn[0])]

    def active_sids():
        return [s for s in sorted(poses_now[0].keys()) if s not in TERM_SENSOR_IDS]

    sel_sid   = [active_sids()[0] if active_sids() else None]
    # corrs: {sensor_id, px, py, video_frame, mt_x, mt_y, mt_z}
    corrs      = []
    pnp_res    = [None]
    mode       = ["nav"]
    loupe      = [None]
    mxy        = [-1, -1]
    redraw_    = [True]
    hit_rows_  = [None]
    show_labels = [True]

    WINDOW = "Pose BA"
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    trackbar_max = vh.frame_count + max(200, vh.frame_count // 50)

    def _on_trackbar(v):
        cur[0] = v
        if mode[0] == "nav":
            mt_fn[0]    = mt_frame_for(v)
            poses_now[0] = mt.get_frame(mt_fn[0])
        redraw_[0] = True

    cv2.createTrackbar("Frame", WINDOW, start, trackbar_max, _on_trackbar)

    def placed_set():
        return {c["sensor_id"] for c in corrs if c["video_frame"] == pick_frame[0]}

    def n_frames_used():
        return len({c["video_frame"] for c in corrs})

    def redraw():
        if mode[0] == "nav":
            vf = cur[0]
        else:
            vf = pick_frame[0]

        raw = get_frame(vf)
        if raw is None:
            return
        src_native = _cf[0]

        mx, my = mxy
        mf   = mt_fn[0]
        sids = active_sids()

        if mode[0] == "review" and pnp_res[0] is not None:
            rv, tv, err = pnp_res[0]
            review_poses = mt.get_frame(mf)
            proj = _project_all(review_poses, K, dist, rv, tv)
            cur_corrs = [c for c in corrs if c["video_frame"] == pick_frame[0]]
            cur_corrs_2d = [{"sensor_id": c["sensor_id"],
                             "px": c["px"], "py": c["py"]} for c in cur_corrs]

            # Base display from native source
            disp = to_disp(raw)

            # Draw loupe FIRST from native source (INTER_LANCZOS4, no downsample)
            if src_native is not None and 0 <= mx < dw and 0 <= my < dh:
                loupe[0] = _loupe_hires(disp, src_native, mx, my, dscale, dw, dh)
            else:
                loupe[0] = None

            # _annotate copies disp (loupe already baked in), draws projected
            # sensors and corr dots ON TOP — so dots are always visible through loupe
            disp = _annotate(disp, cur_corrs_2d, proj, dscale, show_labels[0])

            col = (80, 255, 130) if err < 5 else (0, 200, 255)
            put(disp,
                f"RMS={err:.3f}px  pts={len(corrs)}  frames={n_frames_used()}"
                f"  [Y=save  F=add-frame  R=reset  Q=quit]",
                (6, dh - 10), scale=0.38, color=col)
        else:
            disp = to_disp(raw)

            # Show all corrs: yellow filled for current pick frame, gray hollow for others
            for c in corrs:
                dpx = int(round(c["px"] * dscale))
                dpy = int(round(c["py"] * dscale))
                if c["video_frame"] == pick_frame[0]:
                    cv2.circle(disp, (dpx, dpy), 5, C_PLACED, -1)
                    cv2.circle(disp, (dpx, dpy), 5, (255, 255, 255), 1)
                    if show_labels[0]:
                        put(disp, f"S{c['sensor_id']}", (dpx + 7, dpy - 4),
                            scale=0.38, color=C_PLACED)
                else:
                    cv2.circle(disp, (dpx, dpy), 5, (140, 140, 140), 1)

            # Status text
            ts = vf / fps; mm, ss = divmod(ts, 60)
            lbl_hint = "L=lbls-on" if show_labels[0] else "L=lbls-off"
            if mode[0] == "nav":
                txt = (f"Frame {vf}  {int(mm):02d}:{ss:05.2f}  |  MT {mf}"
                       f"  |  ENTER=lock frame")
                cv2.rectangle(disp, (4, dh - 40), (dw - 4, dh - 4), (30, 30, 30), -1)
                put(disp, "NAV MODE — scrub to a frame with visible sensors, then ENTER",
                    (10, dh - 14), scale=0.42, color=(0, 220, 255))
            else:
                sel_txt = f"S{sel_sid[0]}" if sel_sid[0] else "→ pick sensor on right panel"
                n_this = sum(1 for c in corrs if c["video_frame"] == pick_frame[0])
                txt = (f"Frame {vf} (locked)  MT {mf}  |  sel={sel_txt}"
                       f"  here={n_this} total={len(corrs)}  |  {lbl_hint}")
            put(disp, txt, (6, 20), scale=0.38, color=(255, 255, 255))

            # Draw loupe FIRST (from clean native frame), then sensor dots go on top
            if src_native is not None and 0 <= mx < dw and 0 <= my < dh:
                loupe[0] = _loupe_hires(disp, src_native, mx, my, dscale, dw, dh)
            else:
                loupe[0] = None

            # Re-draw sensor dots ON TOP of loupe
            for c in corrs:
                dpx = int(round(c["px"] * dscale))
                dpy = int(round(c["py"] * dscale))
                if c["video_frame"] == pick_frame[0]:
                    cv2.circle(disp, (dpx, dpy), 5, C_PLACED, -1)
                    cv2.circle(disp, (dpx, dpy), 5, (255, 255, 255), 1)
                else:
                    cv2.circle(disp, (dpx, dpy), 5, (140, 140, 140), 1)

        panel, hr = _build_sensor_panel_ba(
            dh, sids, sel_sid[0], placed_set(), n_frames_used(), len(corrs))
        hit_rows_[0] = hr

        combined = np.hstack([disp, panel])
        cv2.imshow(WINDOW, combined)
        cv2.resizeWindow(WINDOW, min(dw + POSE_PANEL_W, 1800), dh + 40)
        cv2.setTrackbarPos("Frame", WINDOW, vf)

    def on_mouse(event, x, y, flags, _):
        mxy[0], mxy[1] = x, y
        redraw_[0] = True
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        if x >= dw:
            if mode[0] == "nav" or hit_rows_[0] is None:
                return
            for sid, y0, y1 in hit_rows_[0]:
                if y0 <= y < y1:
                    sel_sid[0] = sid
                    print(f"  Selected S{sid}: {SENSOR_LABELS.get(sid, '')}")
                    if mode[0] == "review":
                        mode[0] = "pick"
                    redraw_[0] = True
                    return
            return

        if mode[0] == "nav":
            print("  Press ENTER to lock the frame, then click sensors.")
            return
        if mode[0] != "pick":
            return
        if sel_sid[0] is None:
            print("  Click a sensor on the RIGHT panel first.")
            return
        if sel_sid[0] not in poses_now[0]:
            print(f"  S{sel_sid[0]} has no MT data at this frame — pick another sensor.")
            return

        vx, vy = float(x), float(y)

        # Map through loupe if click landed inside it
        if loupe[0] is not None:
            lx, ly, lw_, lh_, x0s, y0s, sc = loupe[0]
            if lx <= vx < lx + lw_ and ly <= vy < ly + lh_:
                roi_x = x0s + (vx - lx) / sc
                roi_y = y0s + (vy - ly) / sc
            else:
                roi_x = vx / dscale
                roi_y = vy / dscale
        else:
            roi_x = vx / dscale
            roi_y = vy / dscale

        sid    = sel_sid[0]
        mt3d   = poses_now[0][sid]
        vframe = pick_frame[0]

        # Dedup on (sensor_id, video_frame)
        corrs[:] = [c for c in corrs
                    if not (c["sensor_id"] == sid and c["video_frame"] == vframe)]
        corrs.append({
            "sensor_id":   sid,
            "px":          roi_x,
            "py":          roi_y,
            "video_frame": vframe,
            "mt_x":        float(mt3d.x),
            "mt_y":        float(mt3d.y),
            "mt_z":        float(mt3d.z),
        })
        pnp_res[0] = None
        print(f"  S{sid} @ frame {vframe}: "
              f"px=({roi_x:.1f},{roi_y:.1f})  "
              f"3D=({mt3d.x:.2f},{mt3d.y:.2f},{mt3d.z:.2f}) cm")

        placed = placed_set()
        remaining = [s for s in active_sids() if s not in placed]
        sel_sid[0] = remaining[0] if remaining else None
        redraw_[0] = True

    cv2.setMouseCallback(WINDOW, on_mouse)
    result = [None]

    while True:
        if redraw_[0]:
            redraw(); redraw_[0] = False

        key = cv2.waitKeyEx(30)
        if key == -1:
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            continue

        k8 = key & 0xFF

        nf = nav_keys(key, cur[0], vh.frame_count)
        if nf is not None:
            cur[0] = nf
            if mode[0] == "nav":
                mt_fn[0]     = mt_frame_for(nf)
                poses_now[0] = mt.get_frame(mt_fn[0])
            redraw_[0] = True
            continue

        # F — add another frame (go to nav, keep corrs)
        if k8 == ord('f'):
            mode[0] = "nav"
            mt_fn[0]     = mt_frame_for(cur[0])
            poses_now[0] = mt.get_frame(mt_fn[0])
            print(f"  Returning to NAV — scrub to another frame and press ENTER.")
            print(f"  Corrs so far: {len(corrs)} pts across "
                  f"{n_frames_used()} frame(s).")
            redraw_[0] = True
            continue

        if is_enter(key):
            if mode[0] == "nav":
                pick_frame[0] = cur[0]
                mt_fn[0]      = mt_frame_for(cur[0])
                poses_now[0]  = mt.get_frame(mt_fn[0])
                mode[0] = "pick"
                sids    = active_sids()
                placed  = placed_set()
                sel_sid[0] = (
                    next((s for s in sids
                          if s in RECOMMENDED_POSE_SIDS and s not in placed), None)
                    or next((s for s in sids if s not in placed), None)
                )
                print(f"  Frame locked: video={pick_frame[0]}  MT={mt_fn[0]}")
                print(f"  Sensors available: {sids}")
                rec = [s for s in sids if s in RECOMMENDED_POSE_SIDS]
                if rec:
                    print(f"  Recommended for PnP: {rec}  [Manikin — one rigid body]")
                redraw_[0] = True

            elif mode[0] == "pick":
                if len(corrs) < 4:
                    print(f"  Need ≥4 correspondences (have {len(corrs)}).")
                    continue

                bodies_used = {}
                for c in corrs:
                    name = _body_name(c["sensor_id"]) or "Other"
                    bodies_used.setdefault(name, []).append(c["sensor_id"])
                if len(bodies_used) > 1:
                    print(f"\n  [!] WARNING — sensors from {len(bodies_used)} "
                          f"rigid bodies in the solve:")
                    for bname, bsids in sorted(bodies_used.items()):
                        print(f"      {bname}: S{bsids}")
                    print(f"  Recommended: use only Manikin S9, S10, S11.\n")

                p3 = np.array([[c["mt_x"], c["mt_y"], c["mt_z"]]
                               for c in corrs], dtype=np.float32)
                p2 = np.array([[c["px"],   c["py"]]
                               for c in corrs], dtype=np.float32)
                res = _pnp_once(p3, p2, K, dist)
                if res is None:
                    print("  PnP failed — check sensor data and clicks.")
                    continue
                rv, tv, err = res
                pnp_res[0] = (rv, tv, err)
                mode[0]    = "review"

                _spread_report(corrs)
                print(f"\n  PnP solved: RMS={err:.3f}px  "
                      f"pts={len(corrs)}  frames={n_frames_used()}")
                if err > 8:
                    print(f"  [!] High RMS — mixed rigid bodies or inaccurate clicks?")
                print(f"  rvec = {[round(v, 4) for v in rv.flatten().tolist()]}")
                print(f"  tvec = {[round(v, 4) for v in tv.flatten().tolist()]}")
                print("  Y=save   F=add more frames   R=full reset   Q=quit\n")
                redraw_[0] = True
            continue

        if k8 == ord('l'):
            show_labels[0] = not show_labels[0]
            redraw_[0] = True; continue

        if k8 == ord('u') and corrs:
            c = corrs.pop()
            pnp_res[0] = None
            if mode[0] == "review":
                mode[0] = "pick"
            sel_sid[0] = c["sensor_id"]
            print(f"  Undo: removed S{c['sensor_id']} @ frame {c['video_frame']}")
            redraw_[0] = True; continue

        if k8 == ord('n') and mode[0] == "review":
            mode[0] = "pick"; redraw_[0] = True; continue

        if k8 == ord('r'):
            mode[0] = "nav"
            corrs.clear(); pnp_res[0] = None
            mt_fn[0]     = mt_frame_for(cur[0])
            poses_now[0] = mt.get_frame(mt_fn[0])
            print("  Full reset — scrub to a frame and press ENTER.")
            redraw_[0] = True; continue

        if k8 == ord('y') and mode[0] == "review" and pnp_res[0] is not None:
            rv, tv, err = pnp_res[0]
            result[0] = {
                "rvec":               rv.flatten().tolist(),
                "tvec":               tv.flatten().tolist(),
                "reprojection_error": round(err, 4),
                "pose_video_frame":   int(pick_frame[0]),
                "pose_mt_frame":      int(mt_fn[0]),
                "n_points_used":      len(corrs),
                "n_frames_used":      n_frames_used(),
            }
            print(f"  Pose saved (RMS={err:.3f}px  pts={len(corrs)}"
                  f"  frames={n_frames_used()})")
            break

        if k8 in (ord('q'), 27):
            break

    cv2.destroyWindow(WINDOW)
    vh.close()

    if result[0] is None:
        sys.exit("  Pose not saved — exiting.")
    return result[0]


# ── STEP 5: PLAYBACK OVERLAY ──────────────────────────────────────────────────

def step_playback(video_path: str, mt_path: str, roi: dict | None,
                  sync: dict, calibration: dict, pose: dict) -> None:
    print("\n── Step 5: Playback Overlay ────────────────────────────────────────")

    K    = np.array(calibration["camera_matrix"], dtype=np.float64)
    dist = np.array(calibration["dist_coeffs"],   dtype=np.float64)
    rv   = np.array(pose["rvec"], dtype=np.float64).reshape(3, 1)
    tv   = np.array(pose["tvec"], dtype=np.float64).reshape(3, 1)

    sync_vf = sync["video_frame"]
    sync_mf = sync["mt_frame"]

    vh  = VideoHandler(video_path)
    fps = vh.fps
    mt  = MTData.from_file(mt_path)

    ratio = MT_HZ / fps
    mt_sorted = sorted(mt.frames)
    vf_lo = max(0, int(round(sync_vf + (mt_sorted[0]  - sync_mf) / ratio)))
    vf_hi = min(vh.frame_count - 1,
                int(round(sync_vf + (mt_sorted[-1] - sync_mf) / ratio)))
    vf_lo, vf_hi = min(vf_lo, vf_hi), max(vf_lo, vf_hi)

    def mt_frame_for(vf: int) -> int:
        raw = int(round(sync_mf + (vf - sync_vf) * ratio))
        return min(mt.frames, key=lambda f: abs(f - raw))

    sample_frame = vh.get_frame(max(vf_lo, sync_vf))
    rh, rw = crop_roi(sample_frame, roi).shape[:2]
    dw, dh, dscale = disp_scale(rw, rh)

    _ci, _cf = [-1], [None]
    def get_frame(fn: int) -> np.ndarray | None:
        if _ci[0] != fn:
            _ci[0] = fn
            raw = vh.get_frame(fn)
            _cf[0] = crop_roi(raw, roi) if raw is not None else None
        return _cf[0]

    def to_disp(img):
        if img is None:
            return np.zeros((dh, dw, 3), dtype=np.uint8)
        return cv2.resize(img, (dw, dh), interpolation=cv2.INTER_LINEAR)

    cur         = [max(vf_lo, min(sync_vf, vf_hi))]
    redraw_     = [True]
    show_labels = [True]
    mxy         = [-1, -1]

    WINDOW = "Overlay BA  (A/D=±1  [/]=±10  L=labels  Q=quit)"
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    _tb_max = max(vf_hi, vh.frame_count - 1)
    cv2.createTrackbar("Frame", WINDOW, cur[0], _tb_max,
                       lambda v: (cur.__setitem__(0, max(vf_lo, min(v, vf_hi))),
                                  redraw_.__setitem__(0, True)))
    cv2.resizeWindow(WINDOW, dw, dh + 60)

    def redraw():
        vf    = cur[0]
        mt_fn = mt_frame_for(vf)
        disp  = to_disp(get_frame(vf))

        poses_ = {sid: pos for sid, pos in mt.get_frame(mt_fn).items()
                  if sid not in TERM_SENSOR_IDS}
        proj = _project_all(poses_, K, dist, rv, tv)
        disp = _annotate(disp, [], proj, dscale, show_labels[0])

        ts = vf / fps
        mm, ss = divmod(ts, 60)
        lbl = "on" if show_labels[0] else "off"
        put(disp,
            f"Frame {vf}  {int(mm):02d}:{ss:05.2f}  |  MT {mt_fn}"
            f"  |  sensors={len(proj)}  |  L=labels({lbl})  Q=quit",
            (6, 20), scale=0.38, color=(255, 255, 255))

        cv2.imshow(WINDOW, disp)
        cv2.setTrackbarPos("Frame", WINDOW, vf)

    cv2.setMouseCallback(WINDOW,
                         lambda e, x, y, f, _:
                         (mxy.__setitem__(0, x), mxy.__setitem__(1, y),
                          redraw_.__setitem__(0, True)))

    dur = (vf_hi - vf_lo) / fps
    print(f"  Video frames {vf_lo}–{vf_hi}  ({dur:.1f}s covered by MT data)")
    print(f"  A/D=±1  [/]=±10  L=labels  Q=quit")

    while True:
        if redraw_[0]:
            redraw(); redraw_[0] = False

        key = cv2.waitKeyEx(30)
        if key == -1:
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            continue

        k8 = key & 0xFF
        nf = nav_keys(key, cur[0], vf_hi + 1)
        if nf is not None:
            cur[0] = max(vf_lo, min(nf, vf_hi))
            redraw_[0] = True; continue

        if k8 == ord('l'):
            show_labels[0] = not show_labels[0]
            redraw_[0] = True; continue

        if k8 in (ord('q'), 27):
            break

    cv2.destroyWindow(WINDOW)
    vh.close()


# ── ORCHESTRATOR ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Intubation overlay — multi-frame BA pose")
    parser.add_argument("video",   help="Video file")
    parser.add_argument("mt_file", help="MT .txt data file")
    parser.add_argument("--redo",  choices=["roi", "sync", "calibrate", "pose"])
    parser.add_argument("--session", default="session_ba.json",
                        help="Session file (default: session_ba.json)")
    args = parser.parse_args()

    session = load_session(args.session)
    session["video_path"] = args.video
    session["mt_path"]    = args.mt_file

    redo = args.redo

    def ask_redo(label: str) -> bool:
        ans = input(f"  Redo {label}? [y/N]: ").strip().lower()
        return ans == "y"

    # ── Step 1: ROI ──────────────────────────────────────────────────────────
    if "roi" not in session or redo == "roi":
        session["roi"] = step_roi(args.video)
        save_session(args.session, session)
    else:
        r = session["roi"]
        print(f"\nStep 1 (ROI): already set — "
              f"x {r['x1']}–{r['x2']}, y {r['y1']}–{r['y2']}"
              f"  ({r['x2']-r['x1']} × {r['y2']-r['y1']} px)")
        if ask_redo("ROI"):
            session["roi"] = step_roi(args.video)
            session.pop("sync",        None)
            session.pop("calibration", None)
            session.pop("pose",        None)
            save_session(args.session, session)

    # ── Step 2: Sync ─────────────────────────────────────────────────────────
    if "sync" not in session or redo in ("sync", "roi"):
        session["sync"] = step_sync(args.video, session.get("roi"))
        save_session(args.session, session)
    else:
        s = session["sync"]
        print(f"\nStep 2 (Sync): already set — "
              f"video {s['video_frame']} ↔ MT {s['mt_frame']}")
        if ask_redo("Sync"):
            session["sync"] = step_sync(args.video, session.get("roi"))
            session.pop("calibration", None)
            session.pop("pose",        None)
            save_session(args.session, session)

    # ── Step 3: Calibration ──────────────────────────────────────────────────
    if "calibration" not in session or redo in ("calibrate", "sync", "roi"):
        session["calibration"] = step_calibrate(
            args.video, args.mt_file, session.get("roi"), session["sync"])
        save_session(args.session, session)
        c = session["calibration"]
        print(f"  reprojection={c['reprojection_error']:.2f}px  "
              f"FOV={c['fov_horizontal_deg']:.0f}°")
    else:
        c = session["calibration"]
        err = c.get("reprojection_error", c.get("fit_reprojection_error", "?"))
        print(f"\nStep 3 (Calibration): already done — "
              f"reprojection={err}px  [--redo calibrate to redo]")

    # ── Step 4: Pose BA ───────────────────────────────────────────────────────
    if "pose" not in session or redo in ("pose", "calibrate", "sync", "roi"):
        session["pose"] = step_pose_ba(
            args.video, args.mt_file, session.get("roi"), session["sync"],
            session["calibration"])
        save_session(args.session, session)
        p = session["pose"]
        print(f"\nAll steps complete.")
        print(f"  Pose RMS={p['reprojection_error']:.2f}px  "
              f"pts={p['n_points_used']}  frames={p.get('n_frames_used', '?')}")
        print(f"Session saved → {Path(args.session).resolve()}")
    else:
        p = session["pose"]
        print(f"\nStep 4 (Pose BA): already done — "
              f"RMS={p['reprojection_error']:.2f}px  [--redo pose to redo]")
        print("\nAll steps complete — launching playback overlay.")

    # ── Step 5: Playback ─────────────────────────────────────────────────────
    if "pose" in session and "calibration" in session:
        step_playback(args.video, args.mt_file, session.get("roi"),
                      session["sync"], session["calibration"], session["pose"])


if __name__ == "__main__":
    main()
