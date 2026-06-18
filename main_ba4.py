#!/usr/bin/env python3
"""
main_ba4.py — Manikin-anchored stereo pipeline (N-camera extensible)

Architecture
------------
Each camera (label "A", "B", later "C" …) runs the same setup chain:
  roi   → sync → rulercal (intrinsics) → pose_manikin (PnP on S9/S10/S11)

All camera poses land in the shared Polhemus/MT world frame because PnP is
called with Polhemus XYZ as objectPoints.

Moving sensors (S1/S2/…) are triangulated per-frame: the user clicks the
sensor in every camera view at the same MT instant; the code back-projects
one ray per camera and finds the closest 3-D point.  The MT ground-truth
position is pulled for the same MT instant to validate accuracy.

Session layout (N-camera extensible)
-------------------------------------
{
  "cameras": {
    "A": { "video": "...", "roi": {}, "sync": {}, "intrinsics": {},
           "pose": { "rvec": [], "tvec": [], "reprojection_error": ...,
                     "correspondences": [] } },
    "B": { ... }
  },
  "triangulations": [
    { "mt_frame": N, "sensor_id": S,
      "clicks":  { "A": {"px": ..., "py": ..., "video_frame": ...},
                   "B": {"px": ..., "py": ..., "video_frame": ...} },
      "result":  { "gap_cm": ..., "mt_dist_cm": ...,
                   "tri_xyz": [x,y,z], "mt_xyz": [x,y,z] } }
  ]
}

Usage
-----
  python main_ba4.py --mt "OMSNI 16 MT.txt" --cam-A camA.mp4 --cam-B camB.mp4
  python main_ba4.py --mt "OMSNI 16 MT.txt" --cam-A view.mp4 --cam-B view.mp4
  python main_ba4.py --mt "OMSNI 16 MT.txt" --cam-A camA.mp4 --cam-B camB.mp4
                     --redo-cam A pose
  python main_ba4.py --mt "OMSNI 16 MT.txt" --cam-A camA.mp4 --cam-B camB.mp4
                     --redo-step triangulate
"""

from __future__ import annotations
import argparse, bisect, json, os, sys
import cv2
import numpy as np
from mt_loader import MTData, SENSOR_LABELS
from video_handler import VideoHandler
import stereo_triangulate as tri

# ── Constants ─────────────────────────────────────────────────────────────────

SESSION_FILE    = "session_ba4.json"
MT_HZ           = 240.0
RANSAC_REPR_ERR = 8.0
MANIKIN_SIDS    = [9, 10, 11]   # stable sensors used for manikin PnP pose

# macOS extended key codes
_KEY_LEFT  = 2424832
_KEY_RIGHT = 2555904
_KEY_UP    = 2490368
_KEY_DOWN  = 2621440
_KEY_PGUP  = 2162688
_KEY_PGDN  = 2228224
_KEY_HOME  = 2359296
_KEY_END   = 2293760

# Colours (BGR)
C_SEL     = (80,  255, 130)
C_PLACED  = (255, 190,  60)
C_PROJ    = (0,   220, 255)
C_DIM     = (130, 130, 130)
C_TEXT    = (220, 220, 220)
C_LOUPE   = (0,   255, 120)
C_INLIER  = (60,  220,  60)
C_OUTLIER = (30,   30, 220)
C_LINE_A  = (0,   200, 255)
C_LINE_B  = (80,  255, 120)
C_GRID    = (255, 200,  30)
C_ANCHOR  = (255,   0, 200)

_SP_W   = 290
_SP_ROW = 22
_SP_HDR = 28

# ── Display / nav utilities ───────────────────────────────────────────────────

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
    if k8 == ord('['): return max(0, cur - 10)
    if k8 == ord(']'): return min(total - 1, cur + 10)
    if k8 == ord('-'): return max(0, cur - 100)
    if k8 == ord('='): return min(total - 1, cur + 100)
    return None

def crop_roi(frame, roi):
    if frame is None or roi is None: return frame
    return frame[roi["y1"]:roi["y2"], roi["x1"]:roi["x2"]]

def disp_scale(roi_w, roi_h, min_w=800):
    """Scale ROI to at least min_w wide; returns (dw, dh, scale)."""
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

# ── MT / sync helpers ─────────────────────────────────────────────────────────

def _mt_frame_for(vf, sync, fps):
    """Video frame index → nearest MT frame index."""
    return int(round(sync["mt_frame"] + (vf + 0.5 - sync["video_frame"]) * MT_HZ / fps))

def _vf_for_mt(mf, sync, fps):
    """MT frame index → nearest video frame index (inverse of _mt_frame_for)."""
    return int(round(sync["video_frame"] + (mf - sync["mt_frame"]) * fps / MT_HZ))

def _closest_mt_frame(mt, raw_mf):
    return min(mt.frames, key=lambda f: abs(f - raw_mf))

# ── Session helpers ───────────────────────────────────────────────────────────

def _load_session(path):
    return json.load(open(path)) if os.path.exists(path) else {}

def _save_session(sess, path):
    json.dump(sess, open(path, "w"), indent=2)
    print(f"  [saved] {path}")

def _cam_sess(sess, label):
    """Return (creating if needed) the per-camera sub-dict."""
    sess.setdefault("cameras", {})
    sess["cameras"].setdefault(label, {})
    return sess["cameras"][label]

# ── RANSAC / PnP helpers ──────────────────────────────────────────────────────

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
        iterationsCount=2000, reprojectionError=float(threshold),
        confidence=0.99, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or inliers is None or len(inliers) == 0:
        print("  [!] solvePnPRansac failed")
        return None
    inl_idx = inliers.flatten()
    out_set = set(range(len(pool))) - set(inl_idx.tolist())
    out_idx = np.array(sorted(out_set), dtype=int)
    cv2.solvePnP(obj[inl_idx], img[inl_idx], K, dist,
                 rvec=rvec, tvec=tvec, useExtrinsicGuess=True,
                 flags=cv2.SOLVEPNP_ITERATIVE)
    proj, _ = cv2.projectPoints(
        obj.reshape(-1, 1, 3).astype(np.float64), rvec, tvec, K, dist)
    resid = np.linalg.norm(
        img.astype(np.float64) - proj.reshape(-1, 2), axis=1)
    inl_rms = float(np.sqrt(np.mean(resid[inl_idx] ** 2)))
    n_inl = len(inl_idx); n_out = len(out_idx)
    return {"rvec": rvec, "tvec": tvec, "inl_rms": inl_rms,
            "inl_idx": inl_idx, "out_idx": out_idx, "resid": resid,
            "n_total": len(pool), "n_inl": n_inl, "n_out": n_out,
            "frac_out": n_out / len(pool), "threshold": float(threshold)}

def _print_ransac_report(pool, result):
    n = result["n_total"]; n_inl = result["n_inl"]
    frac = result["frac_out"]; rms = result["inl_rms"]; thr = result["threshold"]
    resid = result["resid"]
    inl_set = set(result["inl_idx"].tolist())
    print(f"\n{'='*70}")
    print(f"  RANSAC PnP  (threshold={thr:.1f}px)  "
          f"inliers={n_inl}/{n}  RMS={rms:.2f}px")
    if frac > 0.40:
        print(f"  [!] WARNING: {100*frac:.0f}% rejected — check clicks")
    print(f"\n  {'VF':>6}  {'MF':>7}  {'Sensor':<26}  {'Residual':>9}  Status")
    for i, c in enumerate(pool):
        sid  = c["sensor_id"]
        name = f"S{sid:02d} {SENSOR_LABELS.get(sid, '')}"
        status = "OK" if i in inl_set else "OUTLIER"
        print(f"  {c['video_frame']:>6}  {c['mt_frame']:>7}  "
              f"{name:<26}  {resid[i]:>8.2f}px  {status}")
    print(f"  rvec: {result['rvec'].flatten().round(4).tolist()}")
    print(f"  tvec: {result['tvec'].flatten().round(4).tolist()}")
    print(f"{'='*70}\n")

def _spread_report(pool):
    if len(pool) < 2: return
    pts = np.array([[c["mt_x"], c["mt_y"], c["mt_z"]] for c in pool])
    xr = pts[:,0].max()-pts[:,0].min()
    yr = pts[:,1].max()-pts[:,1].min()
    zr = pts[:,2].max()-pts[:,2].min()
    print(f"  3D spread — X:{xr:.2f}cm  Y:{yr:.2f}cm  Z:{zr:.2f}cm")
    if len(pts) >= 3:
        ev = np.sort(np.abs(np.linalg.eigvalsh(np.cov(pts.T))))[::-1]
        rat = float(ev[-1]/ev[0]) if ev[0] > 1e-12 else 0.0
        if rat < 0.01:
            print(f"  [!] Near-coplanar (ratio={rat:.4f}) — Z poorly constrained")

# ── Setup steps (delegated to main_ba3) ──────────────────────────────────────

def step_roi(video_path):
    import main_ba3
    return main_ba3.step_roi(video_path)

def step_sync(video_path, mt_path, roi):
    import main_ba3
    return main_ba3.step_sync(video_path, mt_path, roi)

def step_rulercal(video_path, roi):
    import main_ba3
    return main_ba3.step_rulercal(video_path, roi)

def step_pose_manikin(video_path, mt_path, roi, sync, intrinsics,
                      manikin_sids, ransac_threshold):
    """PnP pose using only the stable manikin sensors."""
    import main_ba3
    return main_ba3.step_sensor_click(
        video_path, mt_path, roi, sync, intrinsics,
        allowed_sids=manikin_sids,
        ransac_threshold=ransac_threshold)

# ── N-camera DLT triangulation ───────────────────────────────────────────────

def _triangulate_dlt(cam_list, clicks):
    """
    Linear (DLT) triangulation from N ≥ 2 cameras.

    cam_list : list of (K, rvec, tvec) — one per camera, K is np.float64 3×3
    clicks   : list of (px, py) in ROI pixel coords — same order as cam_list

    Returns world XYZ (3,) or None if degenerate.
    Extensible: add a 3rd camera by appending to cam_list/clicks.
    """
    rows = []
    for (K, rvec, tvec), (u, v) in zip(cam_list, clicks):
        R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
        t    = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
        P    = K @ np.hstack([R, t])          # 3×4 projection matrix
        rows.append(u * P[2, :] - P[0, :])   # 2 equations per camera
        rows.append(v * P[2, :] - P[1, :])
    A = np.array(rows, dtype=np.float64)
    _, _, Vt = np.linalg.svd(A)
    X = Vt[-1]
    if abs(X[3]) < 1e-10:
        return None
    return (X / X[3])[:3]


def _ray_to_point_dist(pt, C, d):
    """Distance from point pt to ray (origin C, unit direction d)."""
    v = pt - C
    return float(np.linalg.norm(v - (v @ d) * d))


# ── step_triangulate ──────────────────────────────────────────────────────────

def step_triangulate(cam_labels, cam_videos, mt_path, sess, session_path,
                     moving_sids, ransac_threshold):
    """
    Split-panel per-frame triangulation of moving sensors.

    cam_labels  : list of camera labels, e.g. ["A", "B"]
    cam_videos  : dict label → video_path
    moving_sids : sensor IDs to triangulate (non-manikin)

    MT frame is the shared clock: one slider moves both cameras simultaneously.
    Clicking sensor S in each camera panel at the same MT instant yields one
    triangulated 3D point, validated against MT ground truth.

    Extensible to N cameras: add a label to cam_labels and a panel appears;
    triangulation uses _triangulate_dlt which handles any N ≥ 2.
    """
    mt        = MTData.from_file(mt_path)
    mt_frames = sorted(mt.frames)   # sorted list of all MT frame indices

    def _mt_idx(mf):
        """Nearest index into mt_frames for a given MT frame number."""
        i = bisect.bisect_left(mt_frames, mf)
        if i == 0: return 0
        if i == len(mt_frames): return len(mt_frames) - 1
        return i if mt_frames[i] - mf < mf - mt_frames[i-1] else i-1

    # ── Per-camera data ───────────────────────────────────────────────────────
    PANEL_W = 320   # right-side sensor / result panel
    cam_data = {}
    for label in cam_labels:
        cs  = sess["cameras"][label]
        roi = cs["roi"]
        roi_w = roi["x2"] - roi["x1"]; roi_h = roi["y2"] - roi["y1"]
        dw, dh, dscale = disp_scale(roi_w, roi_h, min_w=700)
        cam_data[label] = {
            "vh":     VideoHandler(cam_videos[label]),
            "fps":    VideoHandler(cam_videos[label]).fps,
            "roi":    roi, "roi_w": roi_w, "roi_h": roi_h,
            "dw": dw, "dh": dh, "dscale": dscale,
            "K":      np.array(cs["intrinsics"]["camera_matrix"], dtype=np.float64),
            "dist":   np.zeros(5),
            "rvec":   np.array(cs["pose"]["rvec"], dtype=np.float64).reshape(3, 1),
            "tvec":   np.array(cs["pose"]["tvec"], dtype=np.float64).reshape(3, 1),
            "sync":   cs["sync"],
        }
    # Open each VideoHandler once (above we opened it twice; reopen cleanly)
    for label in cam_labels:
        cam_data[label]["vh"].close()
        cam_data[label]["vh"] = VideoHandler(cam_videos[label])
        cam_data[label]["fps"] = cam_data[label]["vh"].fps

    total_dh = max(cd["dh"] for cd in cam_data.values())
    total_dw = sum(cd["dw"] for cd in cam_data.values()) + PANEL_W

    # x-pixel ranges per camera panel (for mouse hit-testing)
    cam_x0 = {}
    x_off = 0
    for label in cam_labels:
        cam_x0[label] = x_off
        x_off += cam_data[label]["dw"]
    panel_x = x_off   # right panel starts here

    # ── State ─────────────────────────────────────────────────────────────────
    sync_a   = sess["cameras"][cam_labels[0]]["sync"]
    fps_a    = cam_data[cam_labels[0]]["fps"]
    start_mt = _closest_mt_frame(mt, sync_a["mt_frame"])
    cur_mt   = [_mt_idx(start_mt)]    # index into mt_frames

    sel_sid       = [moving_sids[0] if moving_sids else None]
    pending       = [{label: None for label in cam_labels}]   # clicks this round
    last_result   = [None]    # last TriResult entry for display
    redraw_       = [True]
    loupe_info    = [None]    # (label, lx, ly, lw, lh, x0s, y0s, sc)

    # ── Window ────────────────────────────────────────────────────────────────
    WIN = "Stereo Triangulation — MT-frame shared clock"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, total_dw, total_dh + 60)

    _tb_upd = [False]
    def _on_tb(v):
        if not _tb_upd[0]:
            cur_mt[0] = v
            pending[0] = {label: None for label in cam_labels}
            redraw_[0] = True
    cv2.createTrackbar("MT idx", WIN, cur_mt[0], len(mt_frames) - 1, _on_tb)

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _get_frame(label):
        """Return (disp_img, vf, crop_img) for the current MT instant."""
        cd  = cam_data[label]
        mf  = mt_frames[cur_mt[0]]
        vf  = _vf_for_mt(mf, cd["sync"], cd["fps"])
        vf  = max(0, min(cd["vh"].frame_count - 1, vf))
        raw = cd["vh"].get_frame(vf)
        if raw is None: raw = np.zeros((cd["roi_h"], cd["roi_w"], 3), dtype=np.uint8)
        crop = crop_roi(raw, cd["roi"])
        if crop is None: crop = np.zeros((cd["roi_h"], cd["roi_w"], 3), dtype=np.uint8)
        disp = cv2.resize(crop, (cd["dw"], cd["dh"]), interpolation=cv2.INTER_LINEAR)
        return disp, vf, crop

    def _do_triangulate():
        """Triangulate once all cameras have clicks; save + display result."""
        clicks = pending[0]
        if any(v is None for v in clicks.values()): return
        sid = sel_sid[0]
        if sid is None: return

        mf = mt_frames[cur_mt[0]]
        try:
            frame_poses = mt.get_frame(mf)
            mt_xyz = (np.array([frame_poses[sid].x,
                                frame_poses[sid].y,
                                frame_poses[sid].z])
                      if sid in frame_poses else None)
        except KeyError:
            mt_xyz = None

        # Build camera list for DLT (N-camera extensible)
        cam_list = [(cam_data[l]["K"], cam_data[l]["rvec"], cam_data[l]["tvec"])
                    for l in cam_labels]
        click_coords = [(clicks[l]["px"], clicks[l]["py"]) for l in cam_labels]

        pt = _triangulate_dlt(cam_list, click_coords)
        if pt is None:
            print("  [!] DLT degenerate — check camera poses"); return

        # Ray-ray gap: mean pairwise distance (works for N cameras)
        gaps = []
        for i in range(len(cam_labels)):
            for j in range(i+1, len(cam_labels)):
                la, lb = cam_labels[i], cam_labels[j]
                Ca = tri.camera_center(cam_data[la]["rvec"], cam_data[la]["tvec"])
                da = tri.ray_direction(clicks[la]["px"], clicks[la]["py"],
                                       cam_data[la]["K"], cam_data[la]["rvec"])
                Cb = tri.camera_center(cam_data[lb]["rvec"], cam_data[lb]["tvec"])
                db = tri.ray_direction(clicks[lb]["px"], clicks[lb]["py"],
                                       cam_data[lb]["K"], cam_data[lb]["rvec"])
                _, gap = tri.ray_ray_closest(Ca, da, Cb, db)
                gaps.append(gap)
        mean_gap = float(np.mean(gaps))

        mt_dist = (float(np.linalg.norm(pt - mt_xyz))
                   if mt_xyz is not None else None)

        entry = {
            "mt_frame":  int(mf),
            "sensor_id": sid,
            "clicks":    {l: dict(clicks[l]) for l in cam_labels},
            "result": {
                "gap_cm":     mean_gap,
                "mt_dist_cm": mt_dist,
                "tri_xyz":    pt.tolist(),
                "mt_xyz":     mt_xyz.tolist() if mt_xyz is not None else None,
            },
        }
        sess["triangulations"].append(entry)
        _save_session(sess, session_path)
        last_result[0] = entry
        pending[0] = {label: None for label in cam_labels}

        print(f"\n  [tri] S{sid}  mt={mf}  gap={mean_gap:.2f}cm"
              + (f"  MT-dist={mt_dist:.2f}cm" if mt_dist is not None else ""))
        xyz = pt.tolist()
        print(f"        tri:  ({xyz[0]:.1f}, {xyz[1]:.1f}, {xyz[2]:.1f}) cm")
        if mt_xyz is not None:
            print(f"        MT:   ({mt_xyz[0]:.1f}, {mt_xyz[1]:.1f}, {mt_xyz[2]:.1f}) cm")
        redraw_[0] = True

    def _draw_right_panel():
        panel = np.full((total_dh, PANEL_W, 3), (35, 35, 35), dtype=np.uint8)
        put(panel, "Moving sensors", (6, 18), scale=0.42, color=C_TEXT)
        cv2.line(panel, (0, 28), (PANEL_W, 28), (55, 55, 55), 1)

        y = 46
        for sid in moving_sids:
            lbl    = SENSOR_LABELS.get(sid, f"S{sid}")
            is_sel = (sid == sel_sid[0])
            if is_sel:
                cv2.rectangle(panel, (2, y - 16), (PANEL_W - 2, y + 5),
                              (40, 80, 40), -1)
            put(panel, f"S{sid:02d} {lbl[:22]}", (6, y), scale=0.34,
                color=C_SEL if is_sel else C_DIM)
            y += _SP_ROW

        cv2.line(panel, (0, y + 4), (PANEL_W, y + 4), (55, 55, 55), 1)
        y += 18
        mf = mt_frames[cur_mt[0]]
        put(panel, f"MT frame: {mf}", (6, y), scale=0.34, color=C_TEXT); y += 18

        # Click status per camera
        clicks = pending[0]
        for label in cam_labels:
            cl = clicks.get(label)
            if cl is None:
                put(panel, f"  Cam {label}: waiting...", (6, y),
                    scale=0.34, color=C_DIM)
            else:
                put(panel, f"  Cam {label}: ({cl['px']:.0f},{cl['py']:.0f})",
                    (6, y), scale=0.32, color=C_PLACED)
            y += _SP_ROW

        # Last result
        y += 6
        cv2.line(panel, (0, y), (PANEL_W, y), (55, 55, 55), 1); y += 14
        res = last_result[0]
        if res is not None:
            r = res["result"]
            put(panel, f"Last: S{res['sensor_id']}  mt={res['mt_frame']}",
                (6, y), scale=0.34, color=C_TEXT); y += 16
            gap = r["gap_cm"]
            gcol = ((0,200,100) if gap < 1.5 else
                    (0,140,255) if gap < 3.0 else (30,30,220))
            put(panel, f"  ray-ray gap: {gap:.2f} cm", (6, y),
                scale=0.34, color=gcol); y += 16
            if r["mt_dist_cm"] is not None:
                md = r["mt_dist_cm"]
                mcol = ((0,200,100) if md < 2.0 else
                        (0,140,255) if md < 4.0 else (30,30,220))
                put(panel, f"  MT-dist:     {md:.2f} cm", (6, y),
                    scale=0.34, color=mcol); y += 16
            xyz = r["tri_xyz"]
            put(panel, f"  tri: ({xyz[0]:.1f},{xyz[1]:.1f},{xyz[2]:.1f})",
                (6, y), scale=0.30, color=C_TEXT); y += 14
            if r["mt_xyz"]:
                m = r["mt_xyz"]
                put(panel, f"  MT:  ({m[0]:.1f},{m[1]:.1f},{m[2]:.1f})",
                    (6, y), scale=0.30, color=C_DIM); y += 14

        # Footer
        fy = total_dh - 76
        cv2.line(panel, (0, fy), (PANEL_W, fy), (55, 55, 55), 1); fy += 12
        n = len(sess["triangulations"])
        put(panel, f"{n} triangulations saved", (6, fy), scale=0.34,
            color=C_TEXT); fy += 16
        put(panel, "click sensor in each panel", (6, fy), scale=0.29,
            color=C_DIM); fy += 14
        put(panel, "A/D=[/]=nav  U=undo  Q=finish", (6, fy), scale=0.29,
            color=C_DIM)
        return panel

    # ── Mouse callback ────────────────────────────────────────────────────────
    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_MOUSEMOVE:
            redraw_[0] = True; return
        if event != cv2.EVENT_LBUTTONDOWN: return

        # Right panel: select sensor
        if x >= panel_x:
            idx = (y - 46) // _SP_ROW
            if 0 <= idx < len(moving_sids):
                sel_sid[0] = moving_sids[idx]
                pending[0] = {label: None for label in cam_labels}
                last_result[0] = None
                print(f"  -> S{sel_sid[0]} {SENSOR_LABELS.get(sel_sid[0],'')} selected")
            redraw_[0] = True; return

        # Camera panels: record click
        for label in cam_labels:
            x0 = cam_x0[label]
            cd  = cam_data[label]
            if x0 <= x < x0 + cd["dw"]:
                if sel_sid[0] is None:
                    print("  Select a sensor first."); return
                lx     = x - x0
                px_roi = lx      / cd["dscale"]
                py_roi = y       / cd["dscale"]
                mf     = mt_frames[cur_mt[0]]
                vf     = max(0, min(cd["vh"].frame_count - 1,
                                    _vf_for_mt(mf, cd["sync"], cd["fps"])))
                pending[0][label] = {"px": float(px_roi),
                                     "py": float(py_roi), "vf": vf}
                print(f"  [cam {label}] S{sel_sid[0]} "
                      f"({px_roi:.1f},{py_roi:.1f}) vf={vf} mt={mf}")
                _do_triangulate()
                redraw_[0] = True
                return

    cv2.setMouseCallback(WIN, on_mouse)

    # ── Main loop ─────────────────────────────────────────────────────────────
    while True:
        if redraw_[0]:
            panels = []
            for label in cam_labels:
                cd = cam_data[label]
                disp, vf, crop = _get_frame(label)

                cl = pending[0].get(label)
                if cl is not None:
                    dpx = int(round(cl["px"] * cd["dscale"]))
                    dpy = int(round(cl["py"] * cd["dscale"]))
                    cv2.drawMarker(disp, (dpx, dpy), C_PLACED,
                                   cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)

                put(disp, f"Cam {label}  vf={vf}  mt={mt_frames[cur_mt[0]]}",
                    (8, 22), scale=0.46, color=C_TEXT)
                if sel_sid[0] is not None:
                    lbl = SENSOR_LABELS.get(sel_sid[0], f"S{sel_sid[0]}")
                    col = C_PLACED if cl is not None else C_SEL
                    put(disp, f"Target: S{sel_sid[0]} {lbl}", (8, 44),
                        scale=0.42, color=col)
                panels.append(disp)

            right = _draw_right_panel()
            # Normalize heights before hstack (disp_scale rounding may differ by 1px)
            panels = [p if p.shape[0] == total_dh
                      else cv2.resize(p, (p.shape[1], total_dh)) for p in panels]
            frame = np.hstack(panels + [right])
            cv2.imshow(WIN, frame)

            _tb_upd[0] = True
            cv2.setTrackbarPos("MT idx", WIN, cur_mt[0])
            _tb_upd[0] = False
            redraw_[0] = False

        key = cv2.waitKeyEx(30)
        if key == -1:
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1: break
            continue
        k8 = key & 0xFF
        if k8 == ord('q') or k8 == 27: break

        # MT navigation: A/D and arrows step 1 MT frame; [/] step 10
        step = None
        if key in (_KEY_LEFT,)  or k8 == ord('a'): step = -1
        elif key in (_KEY_RIGHT,) or k8 == ord('d'): step = 1
        elif k8 == ord('['): step = -10
        elif k8 == ord(']'): step = 10
        elif k8 == ord('-'): step = -100
        elif k8 == ord('='): step = 100
        if step is not None:
            cur_mt[0] = max(0, min(len(mt_frames)-1, cur_mt[0] + step))
            pending[0] = {label: None for label in cam_labels}
            redraw_[0] = True
            continue

        if k8 == ord('u'):
            # Undo: clear last camera's pending click first, else remove last saved tri
            cleared = False
            for label in reversed(cam_labels):
                if pending[0][label] is not None:
                    pending[0][label] = None
                    print(f"  [undo] cleared cam {label} click")
                    cleared = True; break
            if not cleared and sess["triangulations"]:
                removed = sess["triangulations"].pop()
                last_result[0] = None
                print(f"  [undo] removed S{removed['sensor_id']} mt={removed['mt_frame']}")
            redraw_[0] = True

    cv2.destroyWindow(WIN)
    for cd in cam_data.values():
        cd["vh"].close()

    n = len(sess["triangulations"])
    print(f"\n  Triangulation step done.  {n} points saved.")
    if n == 0:
        return

    # Final summary report
    results = [
        tri.TriResult(
            e["sensor_id"],
            e["result"]["gap_cm"],
            e["result"]["mt_dist_cm"] if e["result"]["mt_dist_cm"] is not None else 0.0,
            np.array(e["result"]["tri_xyz"]))
        for e in sess["triangulations"]
    ]
    la, lb = cam_labels[0], cam_labels[1]
    cam_a_rep = {
        "camera_matrix":        sess["cameras"][la]["intrinsics"]["camera_matrix"],
        "rvec":                  sess["cameras"][la]["pose"]["rvec"],
        "tvec":                  sess["cameras"][la]["pose"]["tvec"],
        "reprojection_error_px": sess["cameras"][la]["pose"].get("reprojection_error", 0.0),
    }
    cam_b_rep = {
        "camera_matrix":        sess["cameras"][lb]["intrinsics"]["camera_matrix"],
        "rvec":                  sess["cameras"][lb]["pose"]["rvec"],
        "tvec":                  sess["cameras"][lb]["pose"]["tvec"],
        "reprojection_error_px": sess["cameras"][lb]["pose"].get("reprojection_error", 0.0),
    }
    tri.print_report(results, cam_a_rep, cam_b_rep)

# ── Per-camera setup orchestrator ────────────────────────────────────────────

def setup_camera(label, video_path, mt_path, sess, session_path,
                 redo, manikin_sids, ransac_threshold):
    """
    Run roi → sync → rulercal → pose_manikin for one camera.
    Cached results in sess["cameras"][label].  Returns True on success.
    """
    cs = _cam_sess(sess, label)
    cs["video"] = video_path

    print(f"\n{'═'*70}")
    print(f"  Camera {label}  —  {video_path}")
    print(f"{'═'*70}")

    if "roi" not in cs or "roi" in redo:
        cs["roi"] = step_roi(video_path)
        _save_session(sess, session_path)
    else:
        print(f"  [cam {label}] roi cached  (--redo-cam {label} roi to redo)")

    if "sync" not in cs or "sync" in redo:
        result = step_sync(video_path, mt_path, cs["roi"])
        if result is None:
            print(f"  [cam {label}] sync aborted."); return False
        cs["sync"] = result
        _save_session(sess, session_path)
    else:
        print(f"  [cam {label}] sync cached")

    if "intrinsics" not in cs or "intrinsics" in redo:
        result = step_rulercal(video_path, cs["roi"])
        if result is None:
            print(f"  [cam {label}] ruler-cal aborted."); return False
        cs["intrinsics"] = result
        _save_session(sess, session_path)
    else:
        print(f"  [cam {label}] intrinsics cached")

    if "pose" not in cs or "pose" in redo:
        result = step_pose_manikin(
            video_path, mt_path, cs["roi"], cs["sync"], cs["intrinsics"],
            manikin_sids, ransac_threshold)
        if result is None:
            print(f"  [cam {label}] pose aborted."); return False
        cs["pose"] = result
        _save_session(sess, session_path)
    else:
        print(f"  [cam {label}] pose cached")

    return True

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--mt",      required=True, metavar="MT_FILE")
    ap.add_argument("--video",   default=None, metavar="VIDEO",
                    help="Single multiview file with both camera views (defines two ROIs)")
    ap.add_argument("--cam-A",   default=None, metavar="VIDEO",
                    help="Camera A video (use with --cam-B for two separate files)")
    ap.add_argument("--cam-B",   default=None, metavar="VIDEO",
                    help="Camera B video (use with --cam-A for two separate files)")
    ap.add_argument("--session", default=SESSION_FILE, metavar="JSON")
    ap.add_argument("--manikin-sensors", nargs="*", type=int,
                    default=MANIKIN_SIDS, metavar="SID",
                    help="Stable manikin sensor IDs for PnP pose (default: 9 10 11)")
    ap.add_argument("--moving-sensors",  nargs="*", type=int,
                    default=None, metavar="SID",
                    help="Sensor IDs to triangulate (default: all non-manikin)")
    ap.add_argument("--ransac-threshold", type=float, default=RANSAC_REPR_ERR,
                    dest="ransac_threshold", metavar="PX")
    # --redo-cam A roi   → redo roi for camera A
    # --redo-cam B pose  → redo pose for camera B
    ap.add_argument("--redo-cam", nargs=2, action="append", default=[],
                    metavar=("CAM", "STEP"),
                    help="Redo STEP for camera CAM (repeatable)")
    ap.add_argument("--redo-step", nargs="*", default=[], metavar="STEP",
                    help="Redo a global step, e.g. triangulate")
    args = ap.parse_args()

    sess = _load_session(args.session)
    sess.setdefault("cameras", {})
    sess.setdefault("triangulations", [])

    # Build per-camera redo sets
    cam_redo: dict[str, set[str]] = {}
    for cam_label, step in args.redo_cam:
        cam_redo.setdefault(cam_label, set()).add(step)

    # Resolve video paths: single multiview file OR two separate files
    if args.video and (args.cam_A or args.cam_B):
        ap.error("Use --video OR --cam-A/--cam-B, not both.")
    if args.video:
        cam_videos   = {"A": args.video, "B": args.video}
        multiview    = True
    elif args.cam_A and args.cam_B:
        cam_videos   = {"A": args.cam_A, "B": args.cam_B}
        multiview    = False
    else:
        ap.error("Provide --video (single multiview file) or both --cam-A and --cam-B.")

    cam_labels = ["A", "B"]

    for label in cam_labels:
        # Multiview: camera B inherits camera A's sync (shared frame clock)
        if multiview and label == "B" and "sync" not in cam_redo.get("B", set()):
            sync_a = sess.get("cameras", {}).get("A", {}).get("sync")
            if sync_a and "sync" not in sess.get("cameras", {}).get("B", {}):
                _cam_sess(sess, "B")["sync"] = sync_a
                _save_session(sess, args.session)
                print("  [cam B] sync inherited from cam A (shared multiview clock)")

        ok = setup_camera(
            label, cam_videos[label], args.mt, sess, args.session,
            redo=cam_redo.get(label, set()),
            manikin_sids=args.manikin_sensors,
            ransac_threshold=args.ransac_threshold)
        if not ok:
            print(f"\n[!] Camera {label} setup incomplete — exiting.")
            sys.exit(1)

    # Both cameras must have poses before triangulating
    for label in cam_labels:
        if "pose" not in sess["cameras"].get(label, {}):
            print(f"\n[!] Camera {label} has no pose — complete setup first.")
            sys.exit(1)

    if "triangulate" in (args.redo_step or []):
        sess["triangulations"] = []

    # Resolve moving sensors
    moving_sids = args.moving_sensors
    if moving_sids is None:
        mt = MTData.from_file(args.mt)
        moving_sids = sorted(set(mt.sensors_present()) -
                             set(args.manikin_sensors))

    print(f"\n  Manikin sensors (pose): {args.manikin_sensors}")
    print(f"  Moving sensors (triangulate): {moving_sids}")

    step_triangulate(cam_labels, cam_videos, args.mt, sess, args.session,
                     moving_sids, args.ransac_threshold)
    _save_session(sess, args.session)

if __name__ == "__main__":
    main()
