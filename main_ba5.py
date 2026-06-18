#!/usr/bin/env python3
"""
main_ba5.py — Per-body PnP overlay pipeline.

Solves a separate solvePnPRansac transform for each rigid body.
Bodies are clicked independently; each body's sensors are projected
using only that body's own transform during playback.

Bodies
------
  manikin     : S9, S10, S11  (stable reference)
  left_thumb  : S1
  left_index  : S2
  left_pinky  : S3
  right_thumb : S4
  right_index : S5
  blade       : S14, S15

Session layout
--------------
{
  "roi": {...},
  "sync": {...},
  "intrinsics": {...},
  "bodies": {
    "manikin": {
      "sensors": [9, 10, 11],
      "pool": [...],                # accumulated correspondences
      "pose": {"rvec": [], "tvec": [], "reprojection_error": ...,
               "n_inliers": ..., "n_total": ...}
    },
    ...
  }
}

Usage
-----
  python main_ba5.py --video test.mp4 --mt "OMSNI 16 MT.txt"
  python main_ba5.py --video test.mp4 --mt "OMSNI 16 MT.txt" --redo blade
  python main_ba5.py --video test.mp4 --mt "OMSNI 16 MT.txt" --play
"""

from __future__ import annotations
import argparse, json, os, sys
import cv2
import numpy as np
from mt_loader import MTData, SENSOR_LABELS
from video_handler import VideoHandler

# ── Body definitions ──────────────────────────────────────────────────────────

BODIES: dict[str, list[int]] = {
    "manikin":     [9, 10, 11],
    "left_thumb":  [1],
    "left_index":  [2],
    "left_pinky":  [3],
    "right_thumb": [4],
    "right_index": [5],
    "blade":       [14, 15],
}

# Distinct BGR colours per body for playback overlay
BODY_COLORS: dict[str, tuple] = {
    "manikin":     (60,  220,  60),   # green
    "left_thumb":  (255, 120,  30),   # blue-ish orange
    "left_index":  (255, 200,  60),   # cyan-ish
    "left_pinky":  (100, 180, 255),   # light blue
    "right_thumb": (60,  60,  255),   # red
    "right_index": (100,  60, 220),   # purple-red
    "blade":       (0,   220, 255),   # yellow
}

# ── Constants (match main_ba3) ────────────────────────────────────────────────

SESSION_FILE    = "session_ba5.json"
MT_HZ           = 240.0
RANSAC_REPR_ERR = 8.0

_KEY_LEFT  = 2424832; _KEY_RIGHT = 2555904
_KEY_UP    = 2490368; _KEY_DOWN  = 2621440

C_TEXT = (220, 220, 220); C_DIM = (130, 130, 130)

# ── Session helpers ───────────────────────────────────────────────────────────

def _load_session(path):
    return json.load(open(path)) if os.path.exists(path) else {}

def _save_session(sess, path):
    json.dump(sess, open(path, "w"), indent=2)
    print(f"  [saved] {path}")

# ── Delegated steps (reuse main_ba3 verbatim) ─────────────────────────────────

def _ba3():
    import main_ba3
    return main_ba3

def step_roi(video_path):
    return _ba3().step_roi(video_path)

def step_sync(video_path, mt_path, roi):
    return _ba3().step_sync(video_path, mt_path, roi)

def step_rulercal(video_path, roi):
    return _ba3().step_rulercal(video_path, roi)

def step_body_click(body_name, video_path, mt_path, roi, sync, intrinsics,
                    ransac_threshold):
    """
    Click correspondences for one body and solve its PnP.
    Delegates entirely to main_ba3.step_sensor_click with the body's sensor IDs.
    Returns the pose dict (rvec, tvec, reprojection_error, correspondences, …)
    or None if aborted.
    """
    sids = BODIES[body_name]
    min_pts = 6
    print(f"\n── Body: {body_name}  sensors={sids} ────────────────────────────────")
    if len(sids) == 1:
        print(f"  Single sensor — click S{sids[0]} in ≥{min_pts} different frames.")
    else:
        print(f"  Multi-sensor — click any combination of {sids} across frames.")
    return _ba3().step_sensor_click(
        video_path, mt_path, roi, sync, intrinsics,
        allowed_sids=sids,
        ransac_threshold=ransac_threshold,
    )

# ── Playback overlay ──────────────────────────────────────────────────────────

def step_playback(video_path, mt_path, roi, sync, intrinsics, bodies_sess):
    """
    Navigate the video; project each body's sensors using that body's own
    (rvec, tvec).  Bodies without a solved pose are skipped silently.
    """
    import main_ba3 as ba3

    solved = {name: bd for name, bd in bodies_sess.items()
              if "pose" in bd and bd["pose"] is not None}
    if not solved:
        print("  No solved bodies — run body clicks first."); return

    vh    = VideoHandler(video_path)
    mt    = MTData.from_file(mt_path)
    fps   = vh.fps
    total = vh.frame_count

    roi_h = roi["y2"] - roi["y1"]; roi_w = roi["x2"] - roi["x1"]
    dw, dh, dscale = ba3.disp_scale(roi_w, roi_h)

    K    = np.array(intrinsics["camera_matrix"], dtype=np.float64)
    dist = np.zeros(5, dtype=np.float64)

    # Pre-load per-body pose arrays
    body_poses = {}
    for name, bd in solved.items():
        p = bd["pose"]
        body_poses[name] = {
            "rvec": np.array(p["rvec"], dtype=np.float64).reshape(3, 1),
            "tvec": np.array(p["tvec"], dtype=np.float64).reshape(3, 1),
            "sids": BODIES[name],
            "color": BODY_COLORS[name],
        }

    cur     = [max(0, sync.get("video_frame", 0))]
    redraw_ = [True]

    WIN = "Playback — per-body overlay  (Q=quit  A/D=frame)"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, dw, dh + 60)

    _tb_upd = [False]
    def _on_tb(v):
        if not _tb_upd[0]:
            cur[0] = v; redraw_[0] = True
    cv2.createTrackbar("Frame", WIN, cur[0], total - 1, _on_tb)

    def _project_body(disp, name, bp, mf):
        try:
            frame_poses = mt.get_frame(mf)
        except KeyError:
            return
        for sid in bp["sids"]:
            if sid not in frame_poses: continue
            pose = frame_poses[sid]
            pt   = np.array([[[pose.x, pose.y, pose.z]]], dtype=np.float64)
            p2, _ = cv2.projectPoints(pt, bp["rvec"], bp["tvec"], K, dist)
            px = int(round(float(p2[0, 0, 0]) * dscale))
            py = int(round(float(p2[0, 0, 1]) * dscale))
            if not (0 <= px < dw and 0 <= py < dh): continue
            col = bp["color"]
            cv2.circle(disp, (px, py), 6, col, -1)
            cv2.circle(disp, (px, py), 7, (255, 255, 255), 1)
            lbl = SENSOR_LABELS.get(sid, f"S{sid}")
            ba3.put(disp, f"S{sid} {lbl[:10]}", (px + 8, py - 4),
                    scale=0.34, color=col)

    while True:
        if redraw_[0]:
            raw  = vh.get_frame(cur[0])
            if raw is None: raw = np.zeros((roi_h, roi_w, 3), dtype=np.uint8)
            crop = ba3.crop_roi(raw, roi)
            if crop is None: crop = np.zeros((roi_h, roi_w, 3), dtype=np.uint8)
            disp = cv2.resize(crop, (dw, dh), interpolation=cv2.INTER_LANCZOS4)

            mf_raw = ba3._mt_frame_for(cur[0], sync, fps)
            mf     = ba3._closest_mt_frame(mt, mf_raw)

            for name, bp in body_poses.items():
                _project_body(disp, name, bp, mf)

            # Legend
            ly = 18
            for name, bp in body_poses.items():
                ba3.put(disp, f"■ {name}", (8, ly), scale=0.34, color=bp["color"])
                ly += 18

            ts = cur[0] / fps; mm, ss = divmod(ts, 60)
            ba3.put(disp, f"vf={cur[0]}  {int(mm):02d}:{ss:05.2f}  mt={mf}",
                    (8, dh - 10), scale=0.40, color=C_DIM)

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
        if k8 == ord('q') or k8 == 27: break
        nf = ba3.nav_keys(key, cur[0], total)
        if nf is not None:
            cur[0] = nf; redraw_[0] = True
            _tb_upd[0] = True
            cv2.setTrackbarPos("Frame", WIN, cur[0])
            _tb_upd[0] = False

    cv2.destroyWindow(WIN); vh.close()

# ── Orchestrator ──────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--video",   required=True, metavar="VIDEO")
    ap.add_argument("--mt",      required=True, metavar="MT_FILE")
    ap.add_argument("--session", default=SESSION_FILE, metavar="JSON")
    ap.add_argument("--redo",    nargs="*", default=[], metavar="STEP",
                    help="Steps/bodies to redo: roi sync intrinsics "
                         + " ".join(BODIES.keys()))
    ap.add_argument("--ransac-threshold", type=float, default=RANSAC_REPR_ERR,
                    dest="ransac_threshold", metavar="PX")
    ap.add_argument("--play",    action="store_true",
                    help="Skip to playback (requires solved bodies in session)")
    ap.add_argument("--bodies",  nargs="*", default=list(BODIES.keys()),
                    metavar="BODY",
                    help="Which bodies to solve (default: all)")
    args = ap.parse_args()

    redo = set(args.redo or [])
    sess = _load_session(args.session)
    sess.setdefault("bodies", {name: {"sensors": sids, "pool": [], "pose": None}
                               for name, sids in BODIES.items()})

    # ── Shared setup ──────────────────────────────────────────────────────────
    if not args.play:
        if "roi" not in sess or "roi" in redo:
            sess["roi"] = step_roi(args.video)
            _save_session(sess, args.session)
        else:
            print("  roi cached")

        if "sync" not in sess or "sync" in redo:
            sess["sync"] = step_sync(args.video, args.mt, sess["roi"])
            if sess["sync"] is None: print("  sync aborted"); sys.exit(1)
            _save_session(sess, args.session)
        else:
            print("  sync cached")

        if "intrinsics" not in sess or "intrinsics" in redo:
            sess["intrinsics"] = step_rulercal(args.video, sess["roi"])
            if sess["intrinsics"] is None: print("  ruler-cal aborted"); sys.exit(1)
            _save_session(sess, args.session)
        else:
            print("  intrinsics cached")

        # ── Per-body solve ────────────────────────────────────────────────────
        for body_name in args.bodies:
            if body_name not in BODIES:
                print(f"  [!] Unknown body '{body_name}' — skipping"); continue
            bd = sess["bodies"].setdefault(
                body_name, {"sensors": BODIES[body_name], "pool": [], "pose": None})
            if bd.get("pose") and body_name not in redo:
                p = bd["pose"]
                print(f"  [{body_name}] pose cached  "
                      f"RMS={p.get('reprojection_error',0):.2f}px  "
                      f"inliers={p.get('n_inliers','?')}/{p.get('n_total','?')}")
                continue
            result = step_body_click(
                body_name, args.video, args.mt,
                sess["roi"], sess["sync"], sess["intrinsics"],
                args.ransac_threshold)
            if result is None:
                print(f"  [{body_name}] aborted — skipping"); continue
            bd["pool"] = result.get("correspondences", [])
            bd["pose"] = {k: v for k, v in result.items()
                          if k != "correspondences"}
            _save_session(sess, args.session)

        # Summary
        print(f"\n{'═'*60}")
        print("  Per-body solve summary")
        print(f"{'═'*60}")
        for name in BODIES:
            bd = sess["bodies"].get(name, {})
            p  = bd.get("pose")
            if p:
                print(f"  {name:<14}  RMS={p.get('reprojection_error',0):.2f}px  "
                      f"inliers={p.get('n_inliers','?')}/{p.get('n_total','?')}")
            else:
                print(f"  {name:<14}  not solved")
        print()

    # ── Playback ──────────────────────────────────────────────────────────────
    if "intrinsics" not in sess or "roi" not in sess or "sync" not in sess:
        print("[!] Session incomplete — run setup first."); sys.exit(1)

    step_playback(args.video, args.mt, sess["roi"], sess["sync"],
                  sess["intrinsics"], sess["bodies"])

if __name__ == "__main__":
    main()
