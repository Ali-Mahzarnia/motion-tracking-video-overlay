"""
stereo_calibrate.py — Per-camera calibration UI for the stereo overlay pipeline.

Estimates intrinsics from ROI size (no checkerboard); solves PnP from clicked
sensor correspondences.  Both cameras' poses are returned in the shared Polhemus
world frame because solvePnP receives Polhemus 3-D coords as objectPoints.

Usage (via stereo_main.py):
    cam_a = run_camera_cal(video_path, mt_path, sm, roi_a, "Camera A")
    cam_b = run_camera_cal(video_path, mt_path, sm, roi_b, "Camera B")
"""

import sys
import cv2
import numpy as np
from video_handler import VideoHandler
from mt_loader import MTData, SENSOR_LABELS
from sync_tool import SyncMapper
from stereo_utils import (
    put, is_enter, nav_keys, crop_roi, disp_scale_for,
    estimate_K, _pnp_once, _project_all, _annotate,
    TERM_SENSOR_IDS, C_BG_PANEL, C_BG_SEL, C_BG_PLACED,
    C_SEL, C_PLACED, C_DIM, C_TEXT,
)

MT_HZ = 240.0
MIN_PTS = 4


def _loupe_native(disp, raw, mx, my, dscale, roi, dw, dh):
    """Loupe sampling 110×110 pixels from the native frame — sharp regardless of ROI scale."""
    r  = 55
    rH, rW = raw.shape[:2]
    nx = int(round(mx / dscale)) + roi["x1"]
    ny = int(round(my / dscale)) + roi["y1"]
    nx0 = max(0, nx - r); ny0 = max(0, ny - r)
    nx1 = min(rW, nx + r); ny1 = min(rH, ny + r)
    if nx1 - nx0 < 8 or ny1 - ny0 < 8:
        return
    lw = (nx1 - nx0) * 4; lh = (ny1 - ny0) * 4
    lupe = cv2.resize(raw[ny0:ny1, nx0:nx1], (lw, lh), interpolation=cv2.INTER_LANCZOS4)
    lx = (dw - lw - 6) if mx < dw // 2 else 6
    ly = (dh - lh - 6) if my < dh // 2 else 6
    if lx < 0 or ly < 0 or lx + lw > dw or ly + lh > dh:
        return
    disp[ly:ly + lh, lx:lx + lw] = lupe
    cv2.rectangle(disp, (lx, ly), (lx + lw - 1, ly + lh - 1), (0, 255, 120), 2)
    cx_l = lx + (nx - nx0) * 4; cy_l = ly + (ny - ny0) * 4
    cv2.line(disp, (cx_l - 12, cy_l), (cx_l + 12, cy_l), (0, 255, 120), 1)
    cv2.line(disp, (cx_l, cy_l - 12), (cx_l, cy_l + 12), (0, 255, 120), 1)

POSE_BODY_GROUPS = [
    ("Manikin [recommended]", frozenset({9, 10, 11})),
    ("Hands",                 frozenset({1, 2, 3, 4, 5})),
    ("Laryngoscope",          frozenset({14, 15})),
]
RECOMMENDED_POSE_SIDS = frozenset({9, 10, 11})

PANEL_W = 272
_ROW_H  = 24
_HDR    = 46
_FOOT   = 42


def _body_name(sid: int) -> str | None:
    for name, sids in POSE_BODY_GROUPS:
        if sid in sids:
            return name
    return None


def _build_sensor_panel(h: int, sids_present: list[int],
                        selected_sid, placed_sids: set) -> tuple:
    """Right panel: sensors grouped by rigid body. Returns (img, hit_rows)."""
    img = np.full((h, PANEL_W, 3), C_BG_PANEL, dtype=np.uint8)
    put(img, "SENSORS",         (10, 22), scale=0.48, color=C_SEL)
    put(img, "click to select", (10, 36), scale=0.28, color=C_DIM)
    cv2.line(img, (0, _HDR - 2), (PANEL_W, _HDR - 2), (55, 55, 55), 1)

    hit_rows: list[tuple] = []
    covered: set[int] = set()
    y = _HDR

    for grp_name, grp_sids in POSE_BODY_GROUPS:
        grp_present = [s for s in sids_present if s in grp_sids]
        if not grp_present:
            continue
        covered.update(grp_present)
        is_rec = grp_sids == RECOMMENDED_POSE_SIDS

        if y + 17 > h - _FOOT:
            break
        hdr_c = (60, 210, 110) if is_rec else (90, 90, 140)
        cv2.line(img, (6, y), (PANEL_W - 6, y), (60, 60, 60), 1)
        put(img, grp_name, (8, y + 13), scale=0.28, color=hdr_c)
        y += 17

        for sid in grp_present:
            if y + _ROW_H > h - _FOOT:
                break
            is_sel    = sid == selected_sid
            is_placed = sid in placed_sids
            if is_sel:      bg = C_BG_SEL
            elif is_placed: bg = C_BG_PLACED
            elif is_rec:    bg = (18, 42, 22)
            else:           bg = C_BG_PANEL
            img[y:y + _ROW_H, :] = bg
            dot_c = (C_SEL if is_sel else
                     (C_PLACED if is_placed else
                      ((55, 190, 90) if is_rec else C_DIM)))
            cv2.circle(img, (14, y + _ROW_H // 2), 4, dot_c, -1)
            label = SENSOR_LABELS.get(sid, f"Sensor {sid}")
            tc    = (C_SEL if is_sel else
                     (C_PLACED if is_placed else
                      ((75, 210, 110) if is_rec else C_TEXT)))
            put(img, f"S{sid:02d}  {label}", (26, y + _ROW_H // 2 + 5),
                scale=0.33, color=tc, thick=1)
            hit_rows.append((sid, y, y + _ROW_H))
            y += _ROW_H

    other = [s for s in sids_present if s not in covered]
    if other and y + 17 <= h - _FOOT:
        cv2.line(img, (6, y), (PANEL_W - 6, y), (60, 60, 60), 1)
        put(img, "Other", (8, y + 13), scale=0.28, color=(90, 90, 140))
        y += 17
        for sid in other:
            if y + _ROW_H > h - _FOOT:
                break
            is_sel    = sid == selected_sid
            is_placed = sid in placed_sids
            img[y:y + _ROW_H, :] = (C_BG_SEL if is_sel else
                                     (C_BG_PLACED if is_placed else C_BG_PANEL))
            dot_c = C_SEL if is_sel else (C_PLACED if is_placed else C_DIM)
            cv2.circle(img, (14, y + _ROW_H // 2), 4, dot_c, -1)
            label = SENSOR_LABELS.get(sid, f"Sensor {sid}")
            tc    = C_SEL if is_sel else (C_PLACED if is_placed else C_TEXT)
            put(img, f"S{sid:02d}  {label}", (26, y + _ROW_H // 2 + 5),
                scale=0.33, color=tc, thick=1)
            hit_rows.append((sid, y, y + _ROW_H))
            y += _ROW_H

    n  = len(placed_sids)
    fy = h - 38
    put(img,
        f"pts={n}  ({'ENTER=PnP' if n >= MIN_PTS else f'need {MIN_PTS - n} more'})",
        (10, fy), scale=0.33,
        color=(C_SEL if n >= MIN_PTS else (200, 200, 60)))
    put(img, "U=undo  N=repick  R=reframe  Q=quit",
        (10, fy + 16), scale=0.28, color=C_DIM)
    return img, hit_rows


def run_camera_cal(video_path: str, mt_path: str, sm: SyncMapper,
                   roi: dict, cam_label: str = "Camera") -> dict:
    """
    Interactive per-camera calibration UI.

    Workflow:
      NAV   — scrub to a frame where ≥4 sensors are clearly visible, ENTER to lock
      PICK  — select sensor on right panel, click its position on the video
      REVIEW — inspect projected overlay; Y=save, N=add more, R=new frame

    Returns a calibration dict containing camera_matrix, dist_coeffs, rvec, tvec,
    reprojection_error_px, fov_horizontal_deg, roi_size, correspondences,
    calibration_video_frame, calibration_mt_frame.
    """
    print(f"\n── {cam_label} Calibration ───────────────────────────────────────────────")
    print("  1. Scrub to a frame with ≥4 visible sensors → ENTER to lock")
    print("  2. Select sensor on RIGHT panel, click its position on the video")
    print("     (loupe is active — move cursor over video for sub-pixel precision)")
    print("  3. ENTER to solve PnP → Y to save")
    print("  Nav: A/D ±1   [/] ±10   -/= ±100   trackbar")
    print("  U=undo  N=add more  R=new frame  L=labels  Q=quit\n")

    vh  = VideoHandler(video_path)
    fps = vh.fps
    mt  = MTData.from_file(mt_path)

    sync_vf = sm.video_frame
    sync_mf = sm.mt_frame
    ratio   = MT_HZ / fps

    def mt_frame_for(vf: int) -> int:
        raw = int(round(sync_mf + (vf - sync_vf) * ratio))
        return min(mt.frames, key=lambda f: abs(f - raw))

    # ROI dims for K and coordinate math
    start     = sm.video_frame
    raw_frame = vh.get_frame(start)
    if raw_frame is None:
        raw_frame = vh.get_frame(0)
    rh, rw = crop_roi(raw_frame, roi).shape[:2]

    # Geometry: show camera ROI crop, upscaled to at least 1200px wide
    dw, dh, dscale = disp_scale_for(rw, rh)

    K, dist = estimate_K(rw, rh)
    fov_h   = float(np.degrees(2.0 * np.arctan(rw / (2.0 * K[0, 0]))))
    print(f"  ROI: {rw}×{rh} px   est. fx = {K[0, 0]:.0f} px   FOV ≈ {fov_h:.0f}°")

    # Frame cache — full frames, no ROI crop
    _ci, _cf = [-1], [None]

    def get_frame(fn: int):
        if _ci[0] != fn:
            _cf[0] = vh.get_frame(fn)
            _ci[0] = fn
        return _cf[0]

    def to_disp(raw):
        if raw is None:
            return np.zeros((dh, dw, 3), dtype=np.uint8)
        cropped = crop_roi(raw, roi)
        if cropped is None:
            return np.zeros((dh, dw, 3), dtype=np.uint8)
        if dscale == 1.0:
            return cropped.copy()
        return cv2.resize(cropped, (dw, dh), interpolation=cv2.INTER_LINEAR)

    # ── state ──────────────────────────────────────────────────────────────────
    cur        = [start]
    pose_frame = [start]
    mt_fn      = [mt_frame_for(start)]
    poses      = [mt.get_frame(mt_fn[0])]
    corrs:     list[dict] = []        # {sensor_id, px, py, X, Y, Z}
    pnp_res    = [None]               # (rv, tv, err) or None
    mode       = ["nav"]
    mxy        = [-1, -1]
    redraw_    = [True]
    hit_rows_  = [None]
    show_labels = [True]

    def active_sids():
        return [s for s in sorted(poses[0].keys()) if s not in TERM_SENSOR_IDS]

    sel_sid = [active_sids()[0] if active_sids() else None]

    WINDOW = f"Calibrate — {cam_label}"
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    trackbar_max = vh.frame_count + max(200, vh.frame_count // 50)

    def _on_trackbar(v):
        cur[0] = v
        if mode[0] == "nav":
            mt_fn[0]  = mt_frame_for(v)
            poses[0]  = mt.get_frame(mt_fn[0])
        redraw_[0] = True

    cv2.createTrackbar("Frame", WINDOW, start, trackbar_max, _on_trackbar)

    def placed_set():
        return {c["sensor_id"] for c in corrs}

    def redraw():
        vf     = cur[0] if mode[0] == "nav" else pose_frame[0]
        disp   = to_disp(get_frame(vf))
        mx, my = mxy
        placed = placed_set()

        if mode[0] == "review" and pnp_res[0] is not None:
            rv, tv, err = pnp_res[0]
            proj = _project_all(poses[0], K, dist, rv, tv)
            disp = _annotate(disp, corrs, proj, dscale, show_labels[0])
            col  = (80, 255, 130) if err < 5 else (0, 200, 255)
            put(disp, f"RMS={err:.2f}px  [Y=save  N=more  R=reframe  Q=quit]",
                (6, dh - 10), scale=0.42, color=col)
        else:
            for c in corrs:
                dpx = int(round(c["px"] * dscale))
                dpy = int(round(c["py"] * dscale))
                cv2.circle(disp, (dpx, dpy), 5, C_PLACED, -1)
                cv2.circle(disp, (dpx, dpy), 5, (255, 255, 255), 1)
                if show_labels[0]:
                    put(disp, f"S{c['sensor_id']}", (dpx + 7, dpy - 4),
                        scale=0.38, color=C_PLACED)

        ts = vf / fps
        mm, ss = divmod(ts, 60)
        mf = mt_fn[0]
        lbl = "L=on" if show_labels[0] else "L=off"

        if mode[0] == "nav":
            txt = f"Frame {vf}  {int(mm):02d}:{ss:05.2f}  |  MT {mf}  |  ENTER=lock"
            cv2.rectangle(disp, (4, dh - 40), (dw - 4, dh - 4), (30, 30, 30), -1)
            put(disp, "NAVIGATION — scrub to ≥4 visible sensors, then press ENTER",
                (10, dh - 14), scale=0.42, color=(0, 220, 255))
        else:
            sel_txt = f"S{sel_sid[0]}" if sel_sid[0] else "→ pick sensor on right panel"
            txt = (f"Frame {vf} (locked)  MT {mf}"
                   f"  |  sel={sel_txt}  pts={len(corrs)}  |  ENTER=PnP  {lbl}")
            if corrs:
                bodies = {_body_name(c["sensor_id"]) or "Other" for c in corrs}
                cv2.rectangle(disp, (0, 27), (dw, 51), (20, 20, 20), -1)
                if len(bodies) > 1:
                    put(disp,
                        f"[!] MIXING BODIES: {', '.join(sorted(bodies))} — use one rigid body",
                        (6, 46), scale=0.38, color=(80, 120, 255))
                else:
                    body = next(iter(bodies))
                    col  = (60, 210, 110) if "Manikin" in body else C_TEXT
                    put(disp, f"Body: {body}", (6, 46), scale=0.38, color=col)

        put(disp, txt, (6, 20), scale=0.38, color=(255, 255, 255))

        raw = get_frame(vf)
        if raw is not None and 0 <= mx < dw and 0 <= my < dh:
            _loupe_native(disp, raw, mx, my, dscale, roi, dw, dh)

        panel, hr    = _build_sensor_panel(dh, active_sids(), sel_sid[0], placed)
        hit_rows_[0] = hr
        combined     = np.hstack([disp, panel])
        cv2.imshow(WINDOW, combined)
        cv2.resizeWindow(WINDOW, min(dw + PANEL_W, 1800), dh + 40)
        cv2.setTrackbarPos("Frame", WINDOW, vf)

    def on_mouse(event, x, y, flags, _):
        mxy[0], mxy[1] = x, y
        redraw_[0] = True
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        if x >= dw:                          # panel click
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
            print("  Press ENTER to lock the frame first, then click sensors.")
            return
        if mode[0] != "pick":
            return
        if sel_sid[0] is None:
            print("  Click a sensor on the RIGHT panel first.")
            return
        if sel_sid[0] not in poses[0]:
            print(f"  S{sel_sid[0]} has no MT data at this frame — pick another sensor.")
            return

        roi_x = float(x) / dscale
        roi_y = float(y) / dscale
        sid   = sel_sid[0]
        pose  = poses[0][sid]
        corrs[:] = [c for c in corrs if c["sensor_id"] != sid]
        corrs.append({"sensor_id": sid, "px": roi_x, "py": roi_y,
                      "X": pose.x, "Y": pose.y, "Z": pose.z})
        pnp_res[0] = None
        print(f"  S{sid:02d}: ({roi_x:.1f}, {roi_y:.1f})"
              f"  3D ({pose.x:.2f}, {pose.y:.2f}, {pose.z:.2f}) cm")

        placed = {c["sensor_id"] for c in corrs}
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
                mt_fn[0] = mt_frame_for(nf)
                poses[0] = mt.get_frame(mt_fn[0])
            redraw_[0] = True
            continue

        if is_enter(key):
            if mode[0] == "nav":
                pose_frame[0] = cur[0]
                mode[0]       = "pick"
                sids          = active_sids()
                placed        = placed_set()
                sel_sid[0]    = (
                    next((s for s in sids
                          if s in RECOMMENDED_POSE_SIDS and s not in placed), None)
                    or next((s for s in sids if s not in placed), None)
                )
                print(f"  Frame locked: video={pose_frame[0]}, MT={mt_fn[0]}")
                rec = [s for s in sids if s in RECOMMENDED_POSE_SIDS]
                if rec:
                    print(f"  Recommended (Manikin, one rigid body): S{rec}")
                redraw_[0] = True

            elif mode[0] == "pick":
                valid = [c for c in corrs if c["sensor_id"] in poses[0]]
                if len(valid) < MIN_PTS:
                    print(f"  Need ≥{MIN_PTS} correspondences (have {len(valid)}).")
                    continue

                bodies_used: dict[str, list] = {}
                for c in valid:
                    name = _body_name(c["sensor_id"]) or "Other"
                    bodies_used.setdefault(name, []).append(c["sensor_id"])
                if len(bodies_used) > 1:
                    print(f"\n  [!] WARNING — sensors from {len(bodies_used)} rigid bodies:")
                    for bname, bsids in sorted(bodies_used.items()):
                        print(f"      {bname}: S{bsids}")
                    print("  PnP cannot fit multiple rigid bodies — use Manikin S9/S10/S11.\n")

                p3  = np.array([[c["X"], c["Y"], c["Z"]] for c in valid], dtype=np.float64)
                p2  = np.array([[c["px"], c["py"]]        for c in valid], dtype=np.float64)
                res = _pnp_once(p3, p2, K, dist)
                if res is None:
                    print("  PnP failed — try different/more points.")
                    continue
                rv, tv, err = res
                pnp_res[0]  = (rv, tv, err)
                mode[0]     = "review"
                print(f"\n  PnP solved: RMS={err:.3f} px  FOV={fov_h:.0f}°")
                if err > 8:
                    print("  [!] High RMS — check for mixed rigid bodies or imprecise clicks.")
                print("  Y: save   N: add more   R: new frame   Q: quit\n")
                redraw_[0] = True
            continue

        if k8 == ord('l'):
            show_labels[0] = not show_labels[0]; redraw_[0] = True; continue

        if k8 == ord('u') and corrs:
            c = corrs.pop(); pnp_res[0] = None
            if mode[0] == "review":
                mode[0] = "pick"
            sel_sid[0] = c["sensor_id"]
            print(f"  Undo: removed S{c['sensor_id']}")
            redraw_[0] = True; continue

        if k8 == ord('n') and mode[0] == "review":
            mode[0] = "pick"; redraw_[0] = True; continue

        if k8 == ord('r'):
            mode[0] = "nav"; corrs.clear(); pnp_res[0] = None
            mt_fn[0] = mt_frame_for(cur[0])
            poses[0] = mt.get_frame(mt_fn[0])
            print("  Reset — scrub to a new frame and press ENTER.")
            redraw_[0] = True; continue

        if k8 == ord('y') and mode[0] == "review" and pnp_res[0] is not None:
            rv, tv, err = pnp_res[0]
            fov_save    = float(np.degrees(2.0 * np.arctan(rw / (2.0 * K[0, 0]))))
            result[0]   = {
                "camera_matrix":           K.tolist(),
                "dist_coeffs":             dist.tolist(),
                "rvec":                    rv.flatten().tolist(),
                "tvec":                    tv.flatten().tolist(),
                "reprojection_error_px":   round(err, 4),
                "focal_length_px":         round(float(K[0, 0]), 1),
                "fov_horizontal_deg":      round(fov_save, 1),
                "roi_size":                [rw, rh],
                "correspondences":         list(corrs),
                "calibration_video_frame": int(pose_frame[0]),
                "calibration_mt_frame":    int(mt_fn[0]),
            }
            print(f"  {cam_label} saved: RMS={err:.3f} px  "
                  f"FOV={fov_save:.0f}°  pts={len(corrs)}")
            break

        if k8 == 27:  # ESC — mode transition, same as original calibrate.py
            if mode[0] == "review":
                mode[0] = "pick"; redraw_[0] = True
            elif mode[0] == "pick":
                mode[0] = "nav"; corrs.clear(); pnp_res[0] = None
                mt_fn[0] = mt_frame_for(cur[0])
                poses[0] = mt.get_frame(mt_fn[0])
                print("  Unlocked — back to navigation.")
                redraw_[0] = True
            continue   # ESC never quits

        if k8 == ord('q'):
            break

    cv2.destroyWindow(WINDOW)
    vh.close()

    if result[0] is None:
        sys.exit(f"  {cam_label} calibration not completed — exiting.")
    return result[0]
