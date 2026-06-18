"""
calibrate.py — Standalone calibration tool for intubation-overlay.

Usage:
    python calibrate.py <video> <mt_file> --session session.json
    python calibrate.py <video> <mt_file> --sync sync.json [--out calibration.json]

Workflow:
    1. Navigate to a frame where >=4 sensors are clearly visible.
    2. Click anywhere on the video to lock that frame.
    3. Select each sensor from the right panel (1-9 or click), then click
       its visible location on the video.
    4. Press ENTER: solves PnP with estimated intrinsics, reports reprojection error.
    5. REVIEW mode:
       - Select a sensor (1-9) + arrow keys to nudge its projected dot.
       - Y to accept, N to adjust more, ESC to unlock frame.

Keyboard (NAV):    A/< D/> step 1   [/] step 10   -/= step 100   G: jump
Keyboard (CALIB):  1-9 select sensor   U undo   ENTER solve   ESC unlock
Keyboard (REVIEW): Y accept   N adjust   arrows nudge   ESC back   Q quit
"""

import sys, json, argparse, cv2, numpy as np
from pathlib import Path
from video_handler import VideoHandler
from mt_loader import MTData, SENSOR_LABELS
from sync_tool import SyncMapper

# ── constants ───────────────────────────────────────────────────────
DOT_R        = 3
DOT_RING     = 1
MIN_POINTS   = 4

PANEL_W      = 284
ROW_H        = 28
HDR_H        = 44
FOOTER_H     = 80
VIDEO_MAX_W  = 1220

C_BG_PANEL   = (45,  45,  45)
C_BG_SEL     = (25,  85,  45)
C_BG_PLACED  = (20,  50,  80)
C_SEL        = (80,  255, 130)
C_PLACED     = (255, 190,  60)
C_DIM        = (130, 130, 130)
C_TEXT       = (220, 220, 220)
C_PROJ       = (0,   220, 255)

TERM_SENSOR_IDS = {6, 7, 8}

WINDOW     = "Calibrate"
_KEY_LEFT  = 2424832
_KEY_RIGHT = 2555904
_KEY_UP    = 2490368
_KEY_DOWN  = 2621440


# ── text helper ────────────────────────────────────────────────────
def _put(img, text, xy, scale=0.40, color=(220, 220, 220), thick=1):
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, thick, cv2.LINE_AA)


# ── PnP helper ─────────────────────────────────────────────────────
def _pnp_once(p3, p2, K, dist):
    """Solve PnP + LM refinement. Returns (rv, tv, fit_err) or None."""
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


# ── panel renderer ─────────────────────────────────────────────────
def _build_panel(h, sensors, selected, placed, fit_err=None):
    img  = np.full((h, PANEL_W, 3), C_BG_PANEL, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    cv2.putText(img, "SENSOR PICKER", (8, 26), font, 0.48, C_SEL, 1, cv2.LINE_AA)
    cv2.line(img, (0, HDR_H - 4), (PANEL_W, HDR_H - 4), (80, 80, 80), 1)

    for i, sid in enumerate(sensors):
        y0 = HDR_H + i * ROW_H
        y1 = y0 + ROW_H
        if sid == selected:
            cv2.rectangle(img, (0, y0), (PANEL_W, y1), C_BG_SEL, -1)
        elif sid in placed:
            cv2.rectangle(img, (0, y0), (PANEL_W, y1), C_BG_PLACED, -1)
        hint = str(i + 1) if i < 9 else " "
        hc   = C_SEL if sid == selected else C_DIM
        cv2.putText(img, f"[{hint}]", (4, y0 + 20), font, 0.36, hc, 1, cv2.LINE_AA)
        label = f"S{sid:02d} {SENSOR_LABELS.get(sid, '?')}"
        if len(label) > 27: label = label[:26] + "..."
        if sid in placed: label += " +"
        col = C_SEL if sid == selected else (C_PLACED if sid in placed else C_TEXT)
        cv2.putText(img, label, (32, y0 + 20), font, 0.38, col, 1, cv2.LINE_AA)

    fy    = h - FOOTER_H + 10
    n     = len(placed)
    ready = n >= MIN_POINTS
    cv2.line(img, (0, h - FOOTER_H + 2), (PANEL_W, h - FOOTER_H + 2), (80, 80, 80), 1)
    pp = lambda t, y, c: cv2.putText(img, t, (6, y), font, 0.34, c, 1, cv2.LINE_AA)

    need = "ready - ENTER to solve" if ready else f"need {MIN_POINTS - n} more (min {MIN_POINTS})"
    pp(f"Pts: {n}  ({need})", fy, C_SEL if ready else (200, 200, 60))
    pp("U: undo    ESC: back", fy + 15, C_DIM)
    pp("N: keep adding (in review)", fy + 29, C_DIM)
    pp("1-9 select  arrows nudge dot", fy + 43, C_DIM)

    if fit_err is not None:
        col = (80, 255, 130) if fit_err < 5 else (0, 200, 255) if fit_err < 10 else (0, 80, 220)
        pp(f"Reprojection: {fit_err:.2f} px", fy + 60, col)

    return img


# ── frame annotator ────────────────────────────────────────────────
def _annotate(frame_disp, corrs, projected, offsets, disp_scale):
    img  = frame_disp.copy()
    h, w = img.shape[:2]

    def _win(sid, img_px, img_py):
        ox, oy = (offsets or {}).get(sid, [0, 0])
        return (int(round(img_px * disp_scale)) + ox,
                int(round(img_py * disp_scale)) + oy)

    if projected:
        for sid, (px_img, py_img) in projected.items():
            wx, wy = _win(sid, px_img, py_img)
            if 0 <= wx < w and 0 <= wy < h:
                cv2.circle(img, (wx, wy), DOT_R, C_PROJ, DOT_RING)
                cv2.circle(img, (wx, wy), 1,     C_PROJ, -1)
                _put(img, f"S{sid}", (wx + DOT_R + 2, wy - 2),
                     scale=0.28, color=C_PROJ)

        for c in corrs:
            sid = c["sensor_id"]
            if sid not in projected:
                continue
            px_img, py_img = projected[sid]
            wx_p, wy_p = _win(sid, px_img, py_img)
            wx_c = int(round(c["px"] * disp_scale))
            wy_c = int(round(c["py"] * disp_scale))
            ox, oy = (offsets or {}).get(sid, [0, 0])
            err = float(np.linalg.norm([
                c["px"] - (px_img + ox / disp_scale),
                c["py"] - (py_img + oy / disp_scale),
            ]))
            cv2.line(img, (wx_c, wy_c), (wx_p, wy_p), (0, 80, 200), 1)
            mid = ((wx_c + wx_p) // 2, (wy_c + wy_p) // 2)
            _put(img, f"{err:.0f}px", (mid[0] + 2, mid[1] - 2),
                 scale=0.26, color=(100, 180, 255), thick=1)

    for c in corrs:
        wx = int(round(c["px"] * disp_scale))
        wy = int(round(c["py"] * disp_scale))
        cv2.circle(img, (wx, wy), DOT_R, C_PLACED, -1)
        cv2.circle(img, (wx, wy), DOT_R, (255, 255, 255), DOT_RING)
        _put(img, f"S{c['sensor_id']}", (wx + DOT_R + 2, wy - 2),
             scale=0.28, color=C_PLACED)

    return img


# ── main ────────────────────────────────────────────────────────────
def run(video_path, mt_path, sm, out_path="calibration.json"):
    vh = VideoHandler(video_path)
    mt = MTData.from_file(mt_path)

    available = [s for s in mt.sensors_present()
                 if "SPARE" not in SENSOR_LABELS.get(s, "SPARE")
                 and s not in TERM_SENSOR_IDS]

    W, H       = vh.width, vh.height
    disp_scale = min(VIDEO_MAX_W, W) / W
    disp_w     = int(W * disp_scale)
    disp_h     = int(H * disp_scale)

    # Estimated intrinsics: fx=fy=max(W,H), principal point at centre, zero distortion
    K    = np.array([[max(W, H), 0, W / 2.0],
                     [0, max(W, H), H / 2.0],
                     [0, 0, 1.0]], dtype=np.float64)
    dist = np.zeros(5, dtype=np.float64)

    # State
    cur_frame      = [sm.video_frame]
    mode           = ["nav"]
    selected       = [None]
    corrs          = []
    pnp_result     = [None]   # (rv, tv, fit_err) or None
    projected      = [None]
    locked_fr      = [None]
    sensor_offsets = {}
    needs_draw     = [True]

    _cidx = [-1]; _cframe = [None]

    def _get_disp_frame(idx):
        if _cidx[0] != idx:
            f = vh.get_frame(idx)
            if f is None:
                return None
            _cframe[0] = (cv2.resize(f, (disp_w, disp_h),
                                     interpolation=cv2.INTER_LINEAR)
                          if disp_scale != 1.0 else f.copy())
            _cidx[0] = idx
        return _cframe[0].copy() if _cframe[0] is not None else None

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)

    def _redraw():
        show = locked_fr[0] if mode[0] in ("calib", "review") else cur_frame[0]
        base = _get_disp_frame(show)
        if base is None:
            return

        ts = show / vh.fps; mm, ss = divmod(ts, 60)
        if mode[0] == "nav":
            mstr = "NAV - click video to lock  |  A/D: +/-1  [/]: +/-10  -/=: +/-100  G: jump"
        elif mode[0] == "calib":
            mstr = f"CALIB - select sensor, click pos | ENTER (>={MIN_POINTS}) | ESC unlock"
        else:
            mstr = "REVIEW - Y accept  N adjust  ESC back  arrows nudge"

        _put(base, f"Fr{show}  {int(mm):02d}:{ss:05.2f}  {mstr}",
             (6, 18), scale=0.36, color=(255, 255, 255))

        if mode[0] in ("calib", "review"):
            base = _annotate(base, corrs, projected[0], sensor_offsets, disp_scale)

            if pnp_result[0]:
                rv, tv, fit_err = pnp_result[0]
                fov_h = float(np.degrees(2 * np.arctan(W / (2 * K[0, 0]))))
                col = (80, 255, 130) if fit_err < 5 else (0, 200, 255) if fit_err < 10 else (0, 80, 220)
                _put(base,
                     f"reprojection {fit_err:.2f} px  fx={K[0,0]:.0f}px  FOV={fov_h:.0f}deg",
                     (6, disp_h - 6), scale=0.34, color=col)

            placed = {c["sensor_id"] for c in corrs}
            fit_val = pnp_result[0][2] if pnp_result[0] else None
            panel  = _build_panel(disp_h, available, selected[0], placed, fit_err=fit_val)
            combined = np.hstack([base, panel])
        else:
            combined = base

        cv2.imshow(WINDOW, combined)

    def on_mouse(event, x, y, flags, _):
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        if mode[0] == "nav":
            if x < disp_w:
                locked_fr[0] = cur_frame[0]
                mode[0] = "calib"
                corrs.clear(); pnp_result[0] = None
                projected[0] = None; sensor_offsets.clear()
                mt_fn   = sm.video_to_mt(locked_fr[0])
                nearest = min(mt.frames, key=lambda f: abs(f - mt_fn))
                print(f"\n  Locked frame {locked_fr[0]} -> MT ~= {nearest}")
                print(f"  Place >={MIN_POINTS} sensors, then press ENTER.")
                needs_draw[0] = True
            return

        if x < disp_w:
            if selected[0] is None:
                print("  Select a sensor first (panel or 1-9)."); return
            img_x = int(x / disp_scale)
            img_y = int(y / disp_scale)
            mt_fn   = sm.video_to_mt(locked_fr[0])
            nearest = min(mt.frames, key=lambda f: abs(f - mt_fn))
            poses   = mt.get_frame(nearest)
            if selected[0] not in poses:
                print(f"  S{selected[0]} has no data at MT frame {nearest}."); return
            pose = poses[selected[0]]
            corrs[:] = [c for c in corrs if c["sensor_id"] != selected[0]]
            corrs.append({"sensor_id": selected[0], "label": pose.label,
                          "px": img_x, "py": img_y,
                          "X": pose.x, "Y": pose.y, "Z": pose.z})
            print(f"  S{selected[0]:02d} {pose.label:<22}  ({img_x},{img_y}) px"
                  f"  3D ({pose.x:.2f},{pose.y:.2f},{pose.z:.2f}) cm")
            pnp_result[0] = None; projected[0] = None
            needs_draw[0] = True
        else:
            row = (y - HDR_H) // ROW_H
            if 0 <= row < len(available):
                selected[0] = available[row]
                print(f"  Selected S{selected[0]:02d} - {SENSOR_LABELS.get(selected[0], '?')}")
                needs_draw[0] = True

    cv2.setMouseCallback(WINDOW, on_mouse)

    def _clamp(v):
        return max(0, min(v, vh.frame_count - 1))

    while True:
        if needs_draw[0]:
            _redraw(); needs_draw[0] = False

        key = cv2.waitKeyEx(30)
        if key == -1:
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            continue

        k8 = key & 0xFF

        if mode[0] == "nav":
            if   key in (_KEY_LEFT,)  or k8 == ord('a'):
                cur_frame[0] = _clamp(cur_frame[0] - 1);   needs_draw[0] = True
            elif key in (_KEY_RIGHT,) or k8 == ord('d'):
                cur_frame[0] = _clamp(cur_frame[0] + 1);   needs_draw[0] = True
            elif k8 == ord('['):
                cur_frame[0] = _clamp(cur_frame[0] - 10);  needs_draw[0] = True
            elif k8 == ord(']'):
                cur_frame[0] = _clamp(cur_frame[0] + 10);  needs_draw[0] = True
            elif k8 == ord('-'):
                cur_frame[0] = _clamp(cur_frame[0] - 100); needs_draw[0] = True
            elif k8 == ord('='):
                cur_frame[0] = _clamp(cur_frame[0] + 100); needs_draw[0] = True
            elif k8 == ord('g'):
                try:
                    v = int(input(f"  Go to frame [0-{vh.frame_count-1}]: ").strip())
                    cur_frame[0] = _clamp(v); needs_draw[0] = True
                    print("  (click the Calibrate window to restore keyboard focus)")
                except (ValueError, EOFError):
                    pass
            elif k8 == ord('q'):
                break
            elif k8 == 27:
                pass

        elif mode[0] in ("calib", "review") and \
             key in (_KEY_LEFT, _KEY_RIGHT, _KEY_UP, _KEY_DOWN):
            if selected[0] is None:
                print("  Select a sensor first (1-9 or click panel)."); continue
            off = sensor_offsets.setdefault(selected[0], [0, 0])
            if   key == _KEY_LEFT:  off[0] -= 1
            elif key == _KEY_RIGHT: off[0] += 1
            elif key == _KEY_UP:    off[1] -= 1
            elif key == _KEY_DOWN:  off[1] += 1
            print(f"  S{selected[0]:02d} offset: ({off[0]:+d}, {off[1]:+d}) disp-px")
            needs_draw[0] = True

        elif mode[0] in ("calib", "review") and ord('1') <= k8 <= ord('9'):
            row = k8 - ord('1')
            if row < len(available):
                selected[0] = available[row]
                off = sensor_offsets.get(selected[0], [0, 0])
                print(f"  Selected S{selected[0]:02d} - "
                      f"{SENSOR_LABELS.get(selected[0], '?')}  "
                      f"(offset: {off[0]:+d},{off[1]:+d} px)")
                needs_draw[0] = True

        elif k8 == ord('u') and mode[0] in ("calib", "review"):
            if corrs:
                r = corrs.pop()
                print(f"  Removed S{r['sensor_id']} ({r['label']})")
                pnp_result[0] = None; projected[0] = None
                if mode[0] == "review": mode[0] = "calib"
                needs_draw[0] = True

        elif k8 in (10, 13) and mode[0] in ("calib", "review"):
            if len(corrs) < MIN_POINTS:
                print(f"  Need >={MIN_POINTS} points (have {len(corrs)})."); continue
            p3 = np.array([[c["X"], c["Y"], c["Z"]] for c in corrs], dtype=np.float64)
            p2 = np.array([[c["px"], c["py"]] for c in corrs], dtype=np.float64)
            res = _pnp_once(p3, p2, K, dist)
            if res is None:
                print("  PnP failed - try different/more points."); continue
            rv, tv, fit_err = res
            pnp_result[0] = (rv, tv, fit_err)
            fov_h = float(np.degrees(2 * np.arctan(W / (2 * K[0, 0]))))
            print(f"\n  Solved: reprojection {fit_err:.2f} px  fx={K[0,0]:.0f}px  FOV={fov_h:.0f}deg")

            mt_fn   = sm.video_to_mt(locked_fr[0])
            nearest = min(mt.frames, key=lambda f: abs(f - mt_fn))
            poses   = mt.get_frame(nearest)
            proj = {}
            for sid, pose in poses.items():
                if sid in TERM_SENSOR_IDS:
                    continue
                pt = np.array([[[pose.x, pose.y, pose.z]]], dtype=np.float64)
                p2p, _ = cv2.projectPoints(pt, rv, tv, K, dist)
                proj[sid] = (float(p2p[0, 0, 0]), float(p2p[0, 0, 1]))
            projected[0] = proj
            mode[0] = "review"
            print("  Y: accept & save    N: adjust    Q: quit")
            needs_draw[0] = True

        elif k8 == ord('y') and mode[0] == "review":
            rv, tv, fit_err = pnp_result[0]
            fov_h = float(np.degrees(2 * np.arctan(W / (2 * K[0, 0]))))
            offsets_img = {
                str(sid): [dx / disp_scale, dy / disp_scale]
                for sid, (dx, dy) in sensor_offsets.items()
                if dx != 0 or dy != 0
            }
            out = {
                "video_path":            video_path,
                "mt_path":               mt_path,
                "calibration_frame":     locked_fr[0],
                "mt_frame":              sm.video_to_mt(locked_fr[0]),
                "reprojection_error_px": round(fit_err, 3),
                "focal_length_px":       round(float(K[0, 0]), 1),
                "fov_horizontal_deg":    round(fov_h, 1),
                "camera_matrix":         K.tolist(),
                "dist_coeffs":           dist.tolist(),
                "rvec":                  rv.tolist(),
                "tvec":                  tv.tolist(),
                "sensor_offsets_img_px": offsets_img,
                "correspondences":       corrs,
            }
            Path(out_path).write_text(json.dumps(out, indent=2))
            print(f"\n  Saved -> {Path(out_path).resolve()}")
            print(f"  reprojection={fit_err:.2f}px  FOV={fov_h:.0f}deg")
            if offsets_img:
                print(f"  Sensor offsets saved: {list(offsets_img.keys())}")
            break

        elif k8 == ord('n') and mode[0] == "review":
            mode[0] = "calib"
            print("  Back to calibration - projection stays visible.")
            needs_draw[0] = True

        elif k8 == 27:
            if mode[0] == "review":
                mode[0] = "calib"; needs_draw[0] = True
            elif mode[0] == "calib":
                mode[0] = "nav"
                corrs.clear(); pnp_result[0] = None
                projected[0] = None; sensor_offsets.clear()
                needs_draw[0] = True

        elif k8 == ord('q'):
            break

    cv2.destroyAllWindows()
    vh.close()


# ── CLI ─────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(
        description="Calibrate camera from Polhemus MT correspondences")
    ap.add_argument("video",   help="Video file")
    ap.add_argument("mt_file", help="MT .txt data file")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--session", default=None,
                     help="Load sync from session.json (has 'sync' key)")
    grp.add_argument("--sync",    default="sync.json",
                     help="Load sync from sync.json (default: sync.json)")
    ap.add_argument("--out", default="calibration.json",
                    help="Output file (default: calibration.json)")
    args = ap.parse_args()

    if args.session:
        data = json.loads(Path(args.session).read_text())
        s    = data["sync"]
        sm   = SyncMapper(s["video_frame"], s["mt_frame"],
                          s["video_fps"], s.get("mt_hz", 240.0))
        print(f"  Sync from session: video {s['video_frame']} <-> MT {s['mt_frame']}")
    else:
        sm = SyncMapper.load(args.sync)
        print(f"  Sync: {sm}")

    print(f"\n  Term sensors (S06/S07/S08) hidden - Preterm setup active.\n")
    run(args.video, args.mt_file, sm, args.out)


if __name__ == "__main__":
    main()
