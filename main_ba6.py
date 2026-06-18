#!/usr/bin/env python3
"""
main_ba6.py — Per-sensor stereo-anchored overlay.

Pipeline
--------
1. Setup camera A and B (roi → sync → ruler-cal → manikin PnP).
2. Per-sensor click: navigate to a frame, click the sensor in BOTH camera
   views, DLT-triangulate its 3D position, store (tri_xyz, mt_xyz).
   Repeat for ≥3 frames per sensor.
3. Per-sensor rigid fit: Kabsch SVD to find (R, t) mapping MT → tri space
   for that sensor.  Report fit RMS and flag poor fits.
4. Playback: apply per-sensor (R, t) to MT track → project onto cam-A video.

Camera poses come from manikin sensors only (default: S9, S10, S11).

Session layout
--------------
{
  "cameras": {
    "A": {"video":..., "roi":..., "sync":..., "intrinsics":..., "pose":...},
    "B": {...}
  },
  "sensors": {
    "1": {
      "clicks": [
        {"mt_frame": N,
         "cam_A": {"px": x, "py": y, "video_frame": vf},
         "cam_B": {"px": x, "py": y, "video_frame": vf},
         "tri_xyz": [x, y, z],
         "mt_xyz":  [x, y, z],
         "gap_cm":  g,
         "mt_dist_cm": d}
      ],
      "transform": {"R": [[...]], "t": [...]},
      "tri_rms_cm": ...,
      "fit_rms_cm": ...
    }
  }
}

Usage
-----
  # Two separate camera files:
  python main_ba6.py --cam-A viewA.mp4 --cam-B viewB.mp4 --mt "MT.txt"

  # One multiview side-by-side file:
  python main_ba6.py --video test.mp4 --mt "MT.txt"

  # Redo one sensor's clicks:
  python main_ba6.py --video test.mp4 --mt "MT.txt" --redo-sensor 14

  # Jump straight to playback:
  python main_ba6.py --video test.mp4 --mt "MT.txt" --play
"""

from __future__ import annotations
import argparse, json, os, sys
import bisect
import cv2
import numpy as np
from mt_loader import MTData, SENSOR_LABELS
from video_handler import VideoHandler
import stereo_triangulate as st

# ── Constants ─────────────────────────────────────────────────────────────────

SESSION_FILE   = "session_ba6.json"
MT_HZ          = 240.0
RANSAC_REPR_ERR = 8.0
MANIKIN_SIDS   = [9, 10, 11]
MIN_CLICKS     = 3        # minimum frames per sensor before fitting transform
FIT_WARN_CM    = 1.5      # flag if fit RMS exceeds this
TRI_WARN_CM    = 2.0      # flag if mean triangulation gap exceeds this

C_TEXT = (220, 220, 220)
C_DIM  = (130, 130, 130)
C_OK   = (60, 220, 60)
C_WARN = (50, 100, 255)
C_HI   = (60, 220, 255)

# ── Reuse main_ba4 utilities ──────────────────────────────────────────────────

def _ba4():
    import main_ba4
    return main_ba4

def _ba3():
    import main_ba3
    return main_ba3

# ── Session helpers ───────────────────────────────────────────────────────────

def _load_session(path):
    return json.load(open(path)) if os.path.exists(path) else {}

def _save_session(sess, path):
    json.dump(sess, open(path, "w"), indent=2)
    print(f"  [saved] {path}")

def _cam_pose(sess, label):
    """Return (K, rvec, tvec) numpy arrays for camera label."""
    cs = sess["cameras"][label]
    K    = np.array(cs["intrinsics"]["camera_matrix"], dtype=np.float64)
    pose = cs["pose"]
    rvec = np.array(pose["rvec"], dtype=np.float64).reshape(3, 1)
    tvec = np.array(pose["tvec"], dtype=np.float64).reshape(3, 1)
    return K, rvec, tvec

# ── DLT triangulation (copied from main_ba4 for self-containment) ─────────────

def _triangulate_dlt(cam_list, clicks):
    """
    cam_list : list of (K, rvec, tvec)
    clicks   : list of (px, py) in ROI pixel coordinates
    Returns world XYZ (3,) or None.
    """
    rows = []
    for (K, rvec, tvec), (u, v) in zip(cam_list, clicks):
        R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
        t    = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
        P    = K @ np.hstack([R, t])
        rows.append(u * P[2, :] - P[0, :])
        rows.append(v * P[2, :] - P[1, :])
    A = np.array(rows, dtype=np.float64)
    _, _, Vt = np.linalg.svd(A)
    X = Vt[-1]
    if abs(X[3]) < 1e-10:
        return None
    return (X / X[3])[:3]

# ── Rigid transform fitting (Kabsch / SVD) ────────────────────────────────────

def _fit_rigid(src_pts, dst_pts):
    """
    Fit R, t such that dst ≈ R @ src + t (least-squares, proper rotation).

    src_pts, dst_pts : (N, 3) arrays — MT positions and triangulated positions.
    Returns (R, t, rms_cm) or (None, None, None) if N < 3.
    """
    if len(src_pts) < MIN_CLICKS:
        return None, None, None
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    sc  = src.mean(axis=0)
    dc  = dst.mean(axis=0)
    A   = src - sc
    B   = dst - dc
    H   = A.T @ B
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    t = dc - R @ sc
    residuals = np.linalg.norm((R @ src.T).T + t - dst, axis=1)
    rms = float(np.sqrt(np.mean(residuals ** 2)))
    return R, t, rms

# ── Per-sensor click + triangulate step ───────────────────────────────────────

def step_sensor_click_stereo(sid, sess, mt_path, session_path):
    """
    Split-panel UI: click sensor <sid> in camera A (left) and camera B (right)
    for several MT frames.  DLT-triangulates each click pair immediately.

    Controls
    --------
    A / D         previous / next video frame  (both cameras locked to same MT frame)
    Left / Right  same
    J / L         jump ±10 frames
    Click cam-A   mark sensor in A panel (cyan cross)
    Click cam-B   after A is marked → triangulate + store
    U             undo last click pair
    Q / Enter     finish this sensor (fit transform if ≥MIN_CLICKS pairs)
    Esc           abort (don't save new clicks)
    """
    ba3 = _ba3(); ba4 = _ba4()

    mt  = MTData.from_file(mt_path)
    mt_frames_sorted = sorted(mt.frames)
    n_mt = len(mt_frames_sorted)

    def _mt_idx(mf):
        i = bisect.bisect_left(mt_frames_sorted, mf)
        return max(0, min(i, n_mt - 1))

    # Load both camera resources
    labels = ["A", "B"]
    vhs, rois, syncs, cam_params = {}, {}, {}, {}
    for lb in labels:
        cs = sess["cameras"][lb]
        vhs[lb]  = VideoHandler(cs["video"])
        rois[lb] = cs["roi"]
        syncs[lb] = cs["sync"]
        K, rvec, tvec = _cam_pose(sess, lb)
        cam_params[lb] = (K, rvec, tvec)

    fps_A = vhs["A"].fps
    fps_B = vhs["B"].fps

    # Display geometry — cam A left, cam B right, match heights
    roi_A = rois["A"]; roi_B = rois["B"]
    dw_A, dh_A, ds_A = ba4.disp_scale(roi_A["x2"]-roi_A["x1"], roi_A["y2"]-roi_A["y1"])
    dw_B, dh_B, ds_B = ba4.disp_scale(roi_B["x2"]-roi_B["x1"], roi_B["y2"]-roi_B["y1"])
    total_dh = max(dh_A, dh_B)
    if dh_A != total_dh:
        dh_A = total_dh; dw_A = int(dw_A * total_dh / dh_A)
    if dh_B != total_dh:
        dh_B = total_dh; dw_B = int(dw_B * total_dh / dh_B)
    panel_w = {"A": dw_A, "B": dw_B}
    cam_x0  = {"A": 0, "B": dw_A}
    total_w = dw_A + dw_B

    label_str = SENSOR_LABELS.get(sid, f"Sensor {sid}")
    WIN = f"Sensor S{sid} — {label_str}  (click A then B per frame, Q=done)"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, total_w, total_dh + 60)

    existing = sess.get("sensors", {}).get(str(sid), {}).get("clicks", [])
    clicks   = list(existing)   # work on a copy; commit on Q/Enter

    pending_A = [None]   # waiting for cam-B click after cam-A was clicked
    redraw_   = [True]
    cur_mt_i  = [n_mt // 2]   # current MT frame index

    mouse_pos = [(-1, -1)]
    def _on_mouse(event, x, y, flags, _param):
        mouse_pos[0] = (x, y)
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        # Determine which camera panel was clicked
        if x < dw_A:
            lb = "A"; ox = x; ds = ds_A
        else:
            lb = "B"; ox = x - dw_A; ds = ds_B
        # Convert display pixel → ROI pixel
        px_roi = ox / ds
        py_roi = y  / ds

        mf = mt_frames_sorted[cur_mt_i[0]]
        if lb == "A":
            pending_A[0] = {"lb": "A", "px": px_roi, "py": py_roi,
                            "mt_frame": mf,
                            "video_frame": ba4._vf_for_mt(mf, syncs["A"], fps_A)}
            print(f"  cam-A click: ({px_roi:.1f}, {py_roi:.1f})  mt={mf}  — now click cam-B")
        else:
            if pending_A[0] is None:
                print("  Click cam-A first."); return
            if pending_A[0]["mt_frame"] != mf:
                print("  MT frame changed since cam-A click — click cam-A again."); return

            clk_A = pending_A[0]
            clk_B = {"lb": "B", "px": px_roi, "py": py_roi,
                     "mt_frame": mf,
                     "video_frame": ba4._vf_for_mt(mf, syncs["B"], fps_B)}

            # Triangulate
            K_A, rv_A, tv_A = cam_params["A"]
            K_B, rv_B, tv_B = cam_params["B"]
            xyz = _triangulate_dlt(
                [(K_A, rv_A, tv_A), (K_B, rv_B, tv_B)],
                [(clk_A["px"], clk_A["py"]), (clk_B["px"], clk_B["py"])])

            # MT ground truth
            try:
                mt_frame_poses = mt.get_frame(mf)
            except KeyError:
                print(f"  MT frame {mf} missing"); pending_A[0] = None; return
            if sid not in mt_frame_poses:
                print(f"  S{sid} not in MT frame {mf}"); pending_A[0] = None; return
            mtp = mt_frame_poses[sid]
            mt_xyz = np.array([mtp.x, mtp.y, mtp.z])

            gap_cm = mt_dist_cm = None
            if xyz is not None:
                gap_cm = float(st.ray_ray_closest(
                    st.camera_center(rv_A, tv_A),
                    st.ray_direction(clk_A["px"], clk_A["py"], K_A, rv_A),
                    st.camera_center(rv_B, tv_B),
                    st.ray_direction(clk_B["px"], clk_B["py"], K_B, rv_B))[1])
                mt_dist_cm = float(np.linalg.norm(xyz - mt_xyz))
                print(f"  mt={mf}  tri=({xyz[0]:.1f},{xyz[1]:.1f},{xyz[2]:.1f}) cm  "
                      f"gap={gap_cm:.2f}cm  mt_dist={mt_dist_cm:.2f}cm")
            else:
                print("  Triangulation degenerate — try different clicks.")

            clicks.append({
                "mt_frame": int(mf),
                "cam_A":    {"px": clk_A["px"], "py": clk_A["py"],
                             "video_frame": clk_A["video_frame"]},
                "cam_B":    {"px": clk_B["px"], "py": clk_B["py"],
                             "video_frame": clk_B["video_frame"]},
                "tri_xyz":    xyz.tolist() if xyz is not None else None,
                "mt_xyz":     mt_xyz.tolist(),
                "gap_cm":     gap_cm,
                "mt_dist_cm": mt_dist_cm,
            })
            pending_A[0] = None
            redraw_[0] = True

    cv2.setMouseCallback(WIN, _on_mouse)

    tb_lock = [False]
    def _on_tb(v):
        if not tb_lock[0]:
            cur_mt_i[0] = int(np.clip(v, 0, n_mt - 1))
            redraw_[0] = True
    cv2.createTrackbar("MT frame", WIN, cur_mt_i[0], n_mt - 1, _on_tb)

    result_clicks = [None]

    def _render():
        mf   = mt_frames_sorted[cur_mt_i[0]]
        panels = []
        for lb in labels:
            vf  = ba4._vf_for_mt(mf, syncs[lb], vhs[lb].fps)
            raw = vhs[lb].get_frame(vf)
            roi = rois[lb]
            if raw is None:
                raw = np.zeros((roi["y2"]-roi["y1"], roi["x2"]-roi["x1"], 3), np.uint8)
            crop = ba3.crop_roi(raw, roi)
            if crop is None:
                crop = np.zeros((roi["y2"]-roi["y1"], roi["x2"]-roi["x1"], 3), np.uint8)
            pw = panel_w[lb]
            ph = total_dh
            panel = cv2.resize(crop, (pw, ph), interpolation=cv2.INTER_LANCZOS4)
            ds = ds_A if lb == "A" else ds_B

            # Draw existing clicks for this sensor at this MT frame
            for ck in clicks:
                if ck["mt_frame"] == mf:
                    cx = int(round(ck[f"cam_{lb}"]["px"] * ds))
                    cy = int(round(ck[f"cam_{lb}"]["py"] * ds))
                    cv2.drawMarker(panel, (cx, cy), C_HI, cv2.MARKER_CROSS, 14, 2)
            # Pending cam-A click indicator
            if lb == "A" and pending_A[0] is not None and pending_A[0]["mt_frame"] == mf:
                cx = int(round(pending_A[0]["px"] * ds))
                cy = int(round(pending_A[0]["py"] * ds))
                cv2.drawMarker(panel, (cx, cy), (0, 200, 255), cv2.MARKER_CROSS, 14, 2)
                ba3.put(panel, "click B", (cx + 8, cy - 4), scale=0.35, color=(0,200,255))

            # Label
            ba3.put(panel, f"Cam {lb}  vf={vf}", (6, 18), scale=0.40, color=C_DIM)
            panels.append(panel)

        disp = np.hstack(panels)

        # Status bar at bottom
        n = len(clicks)
        valid = [c for c in clicks if c.get("tri_xyz") is not None]
        hint  = f"mt={mf}  clicks={n}  triangulated={len(valid)}/{n}"
        if valid:
            gaps = [c["gap_cm"] for c in valid if c.get("gap_cm") is not None]
            dsts = [c["mt_dist_cm"] for c in valid if c.get("mt_dist_cm") is not None]
            if gaps: hint += f"  gap={np.mean(gaps):.2f}cm"
            if dsts: hint += f"  mt_dist={np.mean(dsts):.2f}cm"
        ba3.put(disp, hint, (6, total_dh - 20), scale=0.36, color=C_DIM)
        ba3.put(disp, f"S{sid} {label_str}  A/D=frame  U=undo  Q=done",
                (6, total_dh - 6), scale=0.36, color=C_TEXT)
        cv2.imshow(WIN, disp)

    while True:
        if redraw_[0]:
            _render()
            tb_lock[0] = True
            cv2.setTrackbarPos("MT frame", WIN, cur_mt_i[0])
            tb_lock[0] = False
            redraw_[0] = False

        key = cv2.waitKeyEx(30)
        if key == -1:
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                result_clicks[0] = clicks; break
            continue
        k8 = key & 0xFF

        if k8 in (ord('q'), ord('Q')) or ba3.is_enter(key):
            result_clicks[0] = clicks; break
        if k8 == 27:  # Esc — abort, keep old data
            result_clicks[0] = existing; break
        if k8 in (ord('u'), ord('U')):
            if clicks:
                clicks.pop(); pending_A[0] = None; redraw_[0] = True
                print(f"  Undo — {len(clicks)} clicks remain.")
            continue

        # Navigation
        step = 1
        if key in (0x250000, 2424832) or k8 == ord('a') or k8 == ord('A'):
            step = -1
        elif key in (0x270000, 2555904) or k8 == ord('d') or k8 == ord('D'):
            step = 1
        elif k8 == ord('j') or k8 == ord('J'):
            step = -10
        elif k8 == ord('l') or k8 == ord('L'):
            step = 10
        else:
            continue
        cur_mt_i[0] = int(np.clip(cur_mt_i[0] + step, 0, n_mt - 1))
        pending_A[0] = None
        redraw_[0] = True

    cv2.destroyWindow(WIN)
    for vh in vhs.values(): vh.close()
    return result_clicks[0]

# ── Fit transform and report ──────────────────────────────────────────────────

def _fit_and_report(sid, clicks):
    """Fit rigid transform from valid click pairs. Returns sensor session dict."""
    valid = [c for c in clicks if c.get("tri_xyz") is not None]
    if len(valid) < MIN_CLICKS:
        print(f"  S{sid}: only {len(valid)} valid triangulation(s) — need ≥{MIN_CLICKS}. "
              f"Transform not fitted.")
        return {"clicks": clicks, "transform": None, "tri_rms_cm": None, "fit_rms_cm": None}

    mt_pts  = np.array([c["mt_xyz"]  for c in valid], dtype=np.float64)
    tri_pts = np.array([c["tri_xyz"] for c in valid], dtype=np.float64)
    gaps    = [c["gap_cm"]     for c in valid if c.get("gap_cm")     is not None]
    dists   = [c["mt_dist_cm"] for c in valid if c.get("mt_dist_cm") is not None]
    tri_rms = float(np.sqrt(np.mean(np.array(gaps)**2))) if gaps else None

    R, t, fit_rms = _fit_rigid(mt_pts, tri_pts)

    tri_warn = tri_rms is not None and tri_rms > TRI_WARN_CM
    fit_warn = fit_rms is not None and fit_rms > FIT_WARN_CM

    lbl = SENSOR_LABELS.get(sid, f"S{sid}")
    print(f"\n  S{sid} {lbl}")
    print(f"    triangulation pairs : {len(valid)}")
    print(f"    mean gap (cam-ray)  : {np.mean(gaps):.2f} cm"
          + (" [!] poor stereo" if tri_warn else ""))
    print(f"    mean MT dist        : {np.mean(dists):.2f} cm" if dists else "")
    if R is not None:
        print(f"    rigid fit RMS       : {fit_rms:.3f} cm"
              + (" [!] non-rigid motion?" if fit_warn else ""))
    else:
        print("    rigid fit           : skipped (too few points)")

    return {
        "clicks":      clicks,
        "transform":   {"R": R.tolist(), "t": t.tolist()} if R is not None else None,
        "tri_rms_cm":  tri_rms,
        "fit_rms_cm":  fit_rms,
    }

# ── Playback overlay ──────────────────────────────────────────────────────────

def step_playback(sess, mt_path, session_path):
    """
    Navigate cam-A video.  For each sensor with a fitted transform, apply
    R @ mt_xyz + t and project onto cam-A.  Sensors without a transform are
    projected using the identity (raw MT in world frame, if cam-A pose is set).
    """
    ba3 = _ba3(); ba4 = _ba4()

    cs_A   = sess["cameras"]["A"]
    mt     = MTData.from_file(mt_path)
    vh     = VideoHandler(cs_A["video"])
    fps    = vh.fps
    total  = vh.frame_count
    roi    = cs_A["roi"]
    sync   = cs_A["sync"]
    K, rvec_cam, tvec_cam = _cam_pose(sess, "A")
    dist   = np.zeros(5, dtype=np.float64)

    roi_w  = roi["x2"] - roi["x1"]; roi_h = roi["y2"] - roi["y1"]
    dw, dh, dscale = ba3.disp_scale(roi_w, roi_h)

    sensors_data = sess.get("sensors", {})

    # Pre-build per-sensor transform arrays
    sensor_transforms = {}
    for sid_str, sd in sensors_data.items():
        sid = int(sid_str)
        tr  = sd.get("transform")
        if tr and tr["R"] is not None:
            sensor_transforms[sid] = {
                "R": np.array(tr["R"], dtype=np.float64),
                "t": np.array(tr["t"], dtype=np.float64),
                "fit_rms": sd.get("fit_rms_cm"),
            }
        else:
            sensor_transforms[sid] = None

    WIN = "Playback — per-sensor stereo-anchored  (Q=quit  A/D=frame)"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, dw, dh + 60)

    cur     = [max(0, sync.get("video_frame", 0))]
    redraw_ = [True]

    tb_lock = [False]
    def _on_tb(v):
        if not tb_lock[0]:
            cur[0] = v; redraw_[0] = True
    cv2.createTrackbar("Frame", WIN, cur[0], total - 1, _on_tb)

    colors = [(60,220,60),(255,100,30),(255,200,60),(100,200,255),
              (60,60,255),(150,60,220),(0,220,255),(255,60,200),
              (60,200,150),(200,200,60)]

    sid_list  = sorted(sensor_transforms.keys())
    sid_color = {sid: colors[i % len(colors)] for i, sid in enumerate(sid_list)}

    while True:
        if redraw_[0]:
            mf_raw = ba4._mt_frame_for(cur[0], sync, fps)
            mf     = ba4._closest_mt_frame(mt, mf_raw)
            raw    = vh.get_frame(cur[0])
            if raw is None: raw = np.zeros((roi_h, roi_w, 3), np.uint8)
            crop = ba3.crop_roi(raw, roi)
            if crop is None: crop = np.zeros((roi_h, roi_w, 3), np.uint8)
            disp = cv2.resize(crop, (dw, dh), interpolation=cv2.INTER_LANCZOS4)

            try:
                frame_poses = mt.get_frame(mf)
            except KeyError:
                frame_poses = {}

            ly = 18
            for sid in sid_list:
                if sid not in frame_poses: continue
                p   = frame_poses[sid]
                xyz = np.array([p.x, p.y, p.z])

                tr = sensor_transforms.get(sid)
                if tr is not None:
                    xyz = tr["R"] @ xyz + tr["t"]

                pt3 = np.array([[[xyz[0], xyz[1], xyz[2]]]], dtype=np.float64)
                p2, _ = cv2.projectPoints(pt3, rvec_cam, tvec_cam, K, dist)
                px = int(round(float(p2[0,0,0]) * dscale))
                py = int(round(float(p2[0,0,1]) * dscale))
                col = sid_color[sid]
                if 0 <= px < dw and 0 <= py < dh:
                    cv2.circle(disp, (px, py), 6, col, -1)
                    cv2.circle(disp, (px, py), 7, (255,255,255), 1)
                    lbl = SENSOR_LABELS.get(sid, f"S{sid}")
                    ba3.put(disp, f"S{sid}", (px+8, py-4), scale=0.34, color=col)

                rms_str = f"{tr['fit_rms']:.2f}cm" if tr and tr.get("fit_rms") else "id"
                ba3.put(disp, f"■ S{sid} {SENSOR_LABELS.get(sid,'')[:12]} [{rms_str}]",
                        (8, ly), scale=0.33, color=col)
                ly += 16

            ts = cur[0] / fps; mm, ss = divmod(ts, 60)
            ba3.put(disp, f"vf={cur[0]}  {int(mm):02d}:{ss:05.2f}  mt={mf}",
                    (8, dh - 10), scale=0.40, color=C_DIM)
            cv2.imshow(WIN, disp)
            tb_lock[0] = True
            cv2.setTrackbarPos("Frame", WIN, cur[0])
            tb_lock[0] = False
            redraw_[0] = False

        key = cv2.waitKeyEx(30)
        if key == -1:
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1: break
            continue
        k8 = key & 0xFF
        if k8 in (ord('q'), ord('Q'), 27): break
        nf = ba3.nav_keys(key, cur[0], total)
        if nf is not None:
            cur[0] = nf; redraw_[0] = True

    cv2.destroyWindow(WIN); vh.close()

# ── Quick intrinsics (ruler + VP only, no grid-fit) ──────────────────────────

def step_quick_intrinsics(video_path, roi):
    """
    Estimate focal length (K) from two perpendicular line sets — no ruler clicks.
    Phases: nav → draw_A → draw_B → Enter → VP solve → return K.
    Scale comes entirely from manikin PnP (MT coords in cm); only pixels needed here.
    """
    ba3 = _ba3()
    print("\n── Quick Intrinsics (focal estimate) ────────────────────────────────────")
    print("  1. Navigate to a frame with clear grid/perspective lines → Enter to lock")
    print("  2. Drag ≥2 lines along direction A, Enter")
    print("  3. Drag ≥2 lines along direction B (perpendicular), Enter → done")

    vh    = VideoHandler(video_path)
    total = vh.frame_count; fps = vh.fps
    roi_h = roi["y2"] - roi["y1"]; roi_w = roi["x2"] - roi["x1"]
    dw, dh, dscale = ba3.disp_scale(roi_w, roi_h)

    cur        = [0]
    phase      = ["nav"]
    lines_A: list = []; lines_B: list = []
    drag_start = [None]
    lock_crop  = [None]
    redraw_    = [True]
    result     = [None]

    WIN = "QuickIntrinsics — draw lines A+B for focal estimate"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, dw, dh + 60)
    _tb_upd = [False]
    def _on_tb(v):
        if not _tb_upd[0]: cur[0] = v; redraw_[0] = True
    cv2.createTrackbar("Frame", WIN, 0, total - 1, _on_tb)

    def _draw_line_d(disp, p1, p2, color, thick=2):
        d1 = (int(round(p1[0]*dscale)), int(round(p1[1]*dscale)))
        d2 = (int(round(p2[0]*dscale)), int(round(p2[1]*dscale)))
        cv2.line(disp, d1, d2, color, thick, cv2.LINE_AA)
        cv2.circle(disp, d1, 4, color, -1); cv2.circle(disp, d2, 4, color, -1)

    def _bar(disp, lines_text):
        bar_h = len(lines_text) * 22 + 10
        ys = max(0, dh - bar_h)
        ov = disp.copy()
        cv2.rectangle(ov, (0, ys), (dw, dh), (0,0,0), -1)
        cv2.addWeighted(ov, 0.60, disp, 0.40, 0, disp)
        for i, (txt, col) in enumerate(lines_text):
            ba3.put(disp, txt, (8, ys + 18 + i*22), scale=0.40, color=col)

    def on_mouse(event, x, y, flags, _):
        if phase[0] not in ("draw_A", "draw_B"): return
        ox, oy = x / dscale, y / dscale
        if event == cv2.EVENT_LBUTTONDOWN:
            drag_start[0] = (ox, oy)
        elif event == cv2.EVENT_LBUTTONUP and drag_start[0] is not None:
            p1 = drag_start[0]; p2 = (ox, oy); drag_start[0] = None
            dx_ = p2[0]-p1[0]; dy_ = p2[1]-p1[1]
            if dx_*dx_ + dy_*dy_ >= (30.0/dscale)**2:
                target = lines_A if phase[0] == "draw_A" else lines_B
                target.append((p1, p2))
                d_name = "A" if phase[0] == "draw_A" else "B"
                print(f"  [Line {d_name}{len(target)}] ({p1[0]:.0f},{p1[1]:.0f})"
                      f"→({p2[0]:.0f},{p2[1]:.0f})")
            redraw_[0] = True

    cv2.setMouseCallback(WIN, on_mouse)

    while True:
        if redraw_[0]:
            ph = phase[0]
            if ph == "nav":
                raw  = vh.get_frame(cur[0])
                if raw is None: raw = np.zeros((roi_h, roi_w, 3), np.uint8)
                crop = ba3.crop_roi(raw, roi)
                if crop is None: crop = np.zeros((roi_h, roi_w, 3), np.uint8)
                disp = cv2.resize(crop, (dw, dh), interpolation=cv2.INTER_LANCZOS4)
                ts = cur[0]/fps; mm, ss = divmod(ts, 60)
                ba3.put(disp, f"vf={cur[0]}  {int(mm):02d}:{ss:05.2f}", (10,22), scale=0.50)
                _bar(disp, [("Navigate to frame with clear perspective lines, then ENTER.",
                              (0,200,255)),
                             ("A/D=±1  [/]=±10  Q=abort", C_DIM)])
            else:
                disp = cv2.resize(lock_crop[0], (dw, dh), interpolation=cv2.INTER_LANCZOS4)
                for p1, p2 in lines_A: _draw_line_d(disp, p1, p2, (0, 200, 255))
                for p1, p2 in lines_B: _draw_line_d(disp, p1, p2, (200, 200, 0))
                hints = {
                    "draw_A": [(f"Drag ≥2 lines along direction A.  So far: {len(lines_A)}",
                                (0,200,255)),
                               ("Backspace=undo  ENTER when ≥2 done", C_DIM)],
                    "draw_B": [(f"Drag ≥2 lines along direction B (perpendicular).  So far: {len(lines_B)}",
                                (200,200,0)),
                               ("Backspace=undo  ENTER to compute K and finish", C_DIM)],
                }.get(ph, [])
                _bar(disp, hints)

            cv2.imshow(WIN, disp)
            _tb_upd[0] = True
            cv2.setTrackbarPos("Frame", WIN, cur[0])
            _tb_upd[0] = False
            redraw_[0] = False

        key = cv2.waitKeyEx(30)
        if key == -1:
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1: break
            continue
        k8 = key & 0xFF
        ph = phase[0]

        if k8 in (ord('q'), ord('Q'), 27): break

        if ph == "nav":
            if ba3.is_enter(key):
                raw  = vh.get_frame(cur[0])
                crop = ba3.crop_roi(raw, roi)
                if crop is None: crop = np.zeros((roi_h, roi_w, 3), np.uint8)
                lock_crop[0] = crop; phase[0] = "draw_A"; redraw_[0] = True
                print(f"  Locked frame {cur[0]}  → drag lines along direction A")
            else:
                nf = ba3.nav_keys(key, cur[0], total)
                if nf is not None: cur[0] = nf; redraw_[0] = True

        elif ph == "draw_A":
            if ba3.is_enter(key):
                if len(lines_A) >= 2:
                    phase[0] = "draw_B"; redraw_[0] = True
                    print("  Direction A locked.  Now drag ≥2 lines along direction B.")
                else:
                    print(f"  Need ≥2 lines for A, have {len(lines_A)}.")
            elif k8 in (8, 127) and lines_A:
                lines_A.pop(); redraw_[0] = True

        elif ph == "draw_B":
            if ba3.is_enter(key):
                if len(lines_B) < 2:
                    print(f"  Need ≥2 lines for B, have {len(lines_B)}."); continue
                vc = ba3._compute_vp_calib(lines_A, lines_B, roi_w, roi_h)
                if vc is None:
                    print("  VP solve failed — try redrawing lines."); continue
                result[0] = {
                    "camera_matrix":      vc["K"].tolist(),
                    "dist_coeffs":        [0.0, 0.0, 0.0, 0.0, 0.0],
                    "fx":                 float(vc["K"][0, 0]),
                    "fov_horizontal_deg": float(vc["fov_h"]),
                    "image_size":         [roi_w, roi_h],
                    "method":             "vp_lines",
                }
                print(f"  Intrinsics accepted: f={vc['K'][0,0]:.1f}px  FOV_H={vc['fov_h']:.1f}°")
                break
            elif k8 in (8, 127) and lines_B:
                lines_B.pop(); redraw_[0] = True

    cv2.destroyWindow(WIN); vh.close()
    return result[0]


# ── Camera setup (quick intrinsics variant) ───────────────────────────────────

def setup_camera_ba6(label, video_path, mt_path, sess, session_path,
                     redo, manikin_sids, ransac_threshold):
    """
    roi → sync → quick focal estimate → manikin PnP.
    Mirrors main_ba4.setup_camera but uses step_quick_intrinsics instead of
    the full step_rulercal, skipping the grid-fit phase.
    """
    ba3 = _ba3(); ba4 = _ba4()
    cs = ba4._cam_sess(sess, label)
    cs["video"] = video_path

    print(f"\n{'═'*70}")
    print(f"  Camera {label}  —  {video_path}")
    print(f"{'═'*70}")

    if "roi" not in cs or "roi" in redo:
        cs["roi"] = ba3.step_roi(video_path)
        _save_session(sess, session_path)
    else:
        print(f"  [cam {label}] roi cached")

    if "sync" not in cs or "sync" in redo:
        result = ba3.step_sync(video_path, mt_path, cs["roi"])
        if result is None:
            print(f"  [cam {label}] sync aborted."); return False
        cs["sync"] = result
        _save_session(sess, session_path)
    else:
        print(f"  [cam {label}] sync cached")

    if "intrinsics" not in cs or "intrinsics" in redo:
        result = step_quick_intrinsics(video_path, cs["roi"])
        if result is None:
            print(f"  [cam {label}] intrinsics aborted."); return False
        cs["intrinsics"] = result
        _save_session(sess, session_path)
    else:
        print(f"  [cam {label}] intrinsics cached  "
              f"f={cs['intrinsics'].get('fx',0):.0f}px  "
              f"FOV={cs['intrinsics'].get('fov_horizontal_deg',0):.1f}°")

    if "pose" not in cs or "pose" in redo:
        result = ba4.step_pose_manikin(
            video_path, mt_path, cs["roi"], cs["sync"], cs["intrinsics"],
            manikin_sids, ransac_threshold)
        if result is None:
            print(f"  [cam {label}] pose aborted."); return False
        cs["pose"] = result
        _save_session(sess, session_path)
    else:
        print(f"  [cam {label}] pose cached")

    return True


# ── Main orchestrator ─────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--mt",       required=True, metavar="MT_FILE")
    ap.add_argument("--video",    default=None, metavar="VIDEO",
                    help="Single multiview file (defines two ROIs)")
    ap.add_argument("--cam-A",    default=None, dest="cam_A", metavar="VIDEO")
    ap.add_argument("--cam-B",    default=None, dest="cam_B", metavar="VIDEO")
    ap.add_argument("--session",  default=SESSION_FILE, metavar="JSON")
    ap.add_argument("--sensors",  nargs="*", type=int, default=None, metavar="SID",
                    help="Sensor IDs to process (default: all present in MT file)")
    ap.add_argument("--manikin-sensors", nargs="*", type=int, default=MANIKIN_SIDS,
                    dest="manikin_sids", metavar="SID")
    ap.add_argument("--ransac-threshold", type=float, default=RANSAC_REPR_ERR,
                    dest="ransac_threshold", metavar="PX")
    ap.add_argument("--redo-cam", nargs=2, action="append", default=[],
                    metavar=("CAM", "STEP"),
                    help="Redo a camera setup step: --redo-cam A roi")
    ap.add_argument("--redo-sensor", nargs="*", type=int, default=None,
                    dest="redo_sensor", metavar="SID",
                    help="Re-click these sensor IDs (default: none)")
    ap.add_argument("--play",     action="store_true",
                    help="Skip to playback")
    args = ap.parse_args()

    # Resolve video paths
    if args.video:
        cam_A_vid = cam_B_vid = args.video
    elif args.cam_A and args.cam_B:
        cam_A_vid = args.cam_A; cam_B_vid = args.cam_B
    else:
        ap.error("Provide --video (multiview) or --cam-A + --cam-B")

    sess = _load_session(args.session)
    sess.setdefault("cameras", {})
    sess.setdefault("sensors", {})

    # Camera setup redo sets
    redo_cam = {"A": set(), "B": set()}
    for cam, step in args.redo_cam:
        if cam in redo_cam: redo_cam[cam].add(step)

    redo_sids = set(args.redo_sensor) if args.redo_sensor is not None else set()

    if not args.play:
        # ── Camera A setup ────────────────────────────────────────────────────
        ok = setup_camera_ba6("A", cam_A_vid, args.mt, sess, args.session,
                              redo_cam["A"], args.manikin_sids, args.ransac_threshold)
        if not ok: sys.exit(1)

        # ── Camera B setup ────────────────────────────────────────────────────
        # Multiview: inherit cam-A sync for cam-B
        if args.video and "sync" not in sess["cameras"].get("B", {}):
            _ba4()._cam_sess(sess, "B")["sync"] = sess["cameras"]["A"]["sync"]
        ok = setup_camera_ba6("B", cam_B_vid, args.mt, sess, args.session,
                              redo_cam["B"], args.manikin_sids, args.ransac_threshold)
        if not ok: sys.exit(1)

        # ── Determine sensors to process ──────────────────────────────────────
        mt = MTData.from_file(args.mt)
        if args.sensors is not None:
            target_sids = args.sensors
        else:
            target_sids = [s for s in mt.sensors_present()
                           if s not in args.manikin_sids]

        # ── Per-sensor click + fit ─────────────────────────────────────────────
        for sid in target_sids:
            sid_str = str(sid)
            existing = sess["sensors"].get(sid_str, {}).get("clicks", [])
            if existing and sid not in redo_sids:
                sd = sess["sensors"][sid_str]
                tr = sd.get("transform")
                print(f"  S{sid} cached  {len(existing)} clicks  "
                      f"fit_rms={sd.get('fit_rms_cm','?')}")
                continue

            print(f"\n{'═'*60}")
            print(f"  Sensor S{sid}  —  {SENSOR_LABELS.get(sid, '?')}")
            print(f"  Click in cam-A then cam-B, ≥{MIN_CLICKS} frames.  Q=done  Esc=skip")
            print(f"{'═'*60}")

            new_clicks = step_sensor_click_stereo(sid, sess, args.mt, args.session)
            if new_clicks is None:
                print(f"  S{sid} skipped."); continue

            sd = _fit_and_report(sid, new_clicks)
            sess["sensors"][sid_str] = sd
            _save_session(sess, args.session)

        # Summary table
        print(f"\n{'═'*60}")
        print("  Per-sensor transform summary")
        print(f"{'═'*60}")
        for sid in sorted(int(k) for k in sess["sensors"]):
            sd  = sess["sensors"][str(sid)]
            tr  = sd.get("transform")
            n   = len([c for c in sd.get("clicks", []) if c.get("tri_xyz")])
            print(f"  S{sid:<3} {SENSOR_LABELS.get(sid,''):<22}  "
                  f"n={n}  "
                  f"tri_rms={sd.get('tri_rms_cm') or 'n/a':>6}  "
                  f"fit_rms={sd.get('fit_rms_cm') or 'n/a':>6}")
        print()

    # ── Playback ──────────────────────────────────────────────────────────────
    if "cameras" not in sess or "A" not in sess["cameras"]:
        print("[!] No camera A in session — run setup first."); sys.exit(1)
    step_playback(sess, args.mt, args.session)


if __name__ == "__main__":
    main()
