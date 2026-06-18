"""
stereo_main.py — Two-camera stereo overlay: sequential setup workflow.

  Step 1  ROI         — drag two ROI boxes, one per camera pane
  Step 2  Sync        — one sync point shared by both cameras (same video clock)
  Step 3  Camera A    — click sensors in ROI-A → PnP → pose in Polhemus frame
  Step 4  Camera B    — same for ROI-B
  Step 5  Triangulate — for sensors clicked in both views: ray-ray gap + tri-vs-MT
  Step 6  Playback    — side-by-side scrub overlay, all sensors, both cameras

Usage:
    python stereo_main.py <video> <mt_file>
    python stereo_main.py <video> <mt_file> --redo roi
    python stereo_main.py <video> <mt_file> --redo sync
    python stereo_main.py <video> <mt_file> --redo cam_a
    python stereo_main.py <video> <mt_file> --redo cam_b
    python stereo_main.py <video> <mt_file> --session my_stereo.json
"""

import sys
import argparse
import cv2
import numpy as np
from pathlib import Path

from video_handler import VideoHandler
from sync_tool import SyncMapper
import stereo_session
import stereo_calibrate
import stereo_overlay
from stereo_triangulate import check_all, print_report
from stereo_utils import put, nav_keys

MT_HZ = 240.0


# ── Step 1: drag two ROIs ─────────────────────────────────────────────────────

def step_roi_two(video_path: str) -> tuple[dict, dict]:
    """Show the first frame; user drags ROI boxes for Camera A then Camera B."""
    vh    = VideoHandler(video_path)
    frame = vh.get_frame(0)
    vh.close()

    fh, fw    = frame.shape[:2]
    max_disp  = 1400
    pre_scale = min(1.0, max_disp / max(fw, fh))
    disp      = (cv2.resize(frame, (int(fw * pre_scale), int(fh * pre_scale)))
                 if pre_scale < 1.0 else frame.copy())

    PAD    = 48
    padded = cv2.copyMakeBorder(disp, PAD, PAD, PAD, PAD,
                                cv2.BORDER_CONSTANT, value=(55, 55, 55))

    def to_roi(x, y, rw, rh) -> dict:
        return {
            "x1": max(0, int((x - PAD) / pre_scale)),
            "y1": max(0, int((y - PAD) / pre_scale)),
            "x2": min(fw, int((x - PAD + rw) / pre_scale)),
            "y2": min(fh, int((y - PAD + rh) / pre_scale)),
        }

    def select_one(label: str, prev_roi: dict | None = None) -> dict:
        canvas = padded.copy()
        if prev_roi is not None:
            px1 = int(prev_roi["x1"] * pre_scale) + PAD
            py1 = int(prev_roi["y1"] * pre_scale) + PAD
            px2 = int(prev_roi["x2"] * pre_scale) + PAD
            py2 = int(prev_roi["y2"] * pre_scale) + PAD
            cv2.rectangle(canvas, (px1, py1), (px2, py2), (0, 255, 0), 2)
            put(canvas, "Camera A (green)", (px1 + 4, py1 + 20),
                scale=0.40, color=(0, 255, 0))
        put(canvas, f"Drag to select {label} — ENTER/SPACE to confirm, C to reset",
            (PAD + 4, PAD - 8), scale=0.50, color=(0, 255, 120))
        while True:
            x, y, rw, rh = cv2.selectROI("ROI Selection", canvas,
                                          showCrosshair=True, fromCenter=False)
            if rw > 10 and rh > 10:
                break
            print("  Selection too small or cancelled — try again.")
        cv2.destroyWindow("ROI Selection")
        return to_roi(x, y, rw, rh)

    print("\n── Step 1a: ROI — Camera A ─────────────────────────────────────────────")
    print("  Drag a rectangle over the Camera A camera pane.")
    roi_a = select_one("Camera A")
    ra = roi_a
    print(f"  Camera A: x {ra['x1']}–{ra['x2']},  y {ra['y1']}–{ra['y2']}"
          f"  ({ra['x2']-ra['x1']} × {ra['y2']-ra['y1']} px)")

    print("\n── Step 1b: ROI — Camera B ─────────────────────────────────────────────")
    print("  Drag a rectangle over the Camera B camera pane (a DIFFERENT angle).")
    print("  Tip: maximum angular separation between the two panes gives the best")
    print("       triangulation geometry (well-separated rays → small gap).")
    roi_b = select_one("Camera B", prev_roi=roi_a)
    rb = roi_b
    print(f"  Camera B: x {rb['x1']}–{rb['x2']},  y {rb['y1']}–{rb['y2']}"
          f"  ({rb['x2']-rb['x1']} × {rb['y2']-rb['y1']} px)")

    return roi_a, roi_b


# ── Step 2: sync (shared clock for both cameras) ──────────────────────────────

def step_sync(video_path: str, roi_a: dict, roi_b: dict) -> dict:
    """
    Scrub the full frame (both ROIs highlighted) to a recognisable moment.
    Press S to enter the matching MT FrameNum.
    """
    print("\n── Step 2: Sync ────────────────────────────────────────────────────────")
    print("  Both camera panes share the same video clock, so one sync point covers both.")
    print("  Scrub to a moment you can identify in the MT software recording.")
    print("  Keys:  A/← -1   D/→ +1   [ -10   ] +10   - -100   = +100")
    print("         G: jump to frame   S: set sync point   Q: quit\n")

    vh  = VideoHandler(video_path)
    fps = vh.fps
    fw, fh = vh.width, vh.height

    pre_scale = min(1.0, 1400 / max(fw, fh))
    dw = int(fw * pre_scale)
    dh = int(fh * pre_scale)

    cur      = [0]
    result   = [None]
    drawn    = [True]
    mxy      = [-1, -1]
    _ci, _cf = [-1], [None]

    trackbar_max = vh.frame_count + max(200, vh.frame_count // 50)

    WINDOW = "Sync  (find the MT-software pane, read FrameNum, press S)"
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, dw, dh + 30)
    cv2.createTrackbar("Frame", WINDOW, 0, trackbar_max,
                       lambda v: (cur.__setitem__(0, v), drawn.__setitem__(0, True)))

    def _get_base(fn):
        if _ci[0] != fn:
            f = vh.get_frame(fn)
            _cf[0] = f; _ci[0] = fn
        return _cf[0].copy() if _cf[0] is not None else None

    def _scaled_roi(roi, ps):
        return (int(roi["x1"] * ps), int(roi["y1"] * ps),
                int(roi["x2"] * ps), int(roi["y2"] * ps))

    def redraw():
        img = _get_base(cur[0])
        if img is None:
            cur[0] = max(0, cur[0] - 1); return
        if pre_scale != 1.0:
            img = cv2.resize(img, (dw, dh), interpolation=cv2.INTER_LINEAR)

        ax1, ay1, ax2, ay2 = _scaled_roi(roi_a, pre_scale)
        bx1, by1, bx2, by2 = _scaled_roi(roi_b, pre_scale)
        cv2.rectangle(img, (ax1, ay1), (ax2, ay2), (0, 255, 0),   2)
        cv2.rectangle(img, (bx1, by1), (bx2, by2), (0, 180, 255), 2)
        put(img, "Cam A", (ax1 + 4, ay1 + 20), scale=0.40, color=(0, 255, 0))
        put(img, "Cam B", (bx1 + 4, by1 + 20), scale=0.40, color=(0, 180, 255))

        ts = cur[0] / fps; mm, ss = divmod(ts, 60)
        put(img, f"Frame {cur[0]}   {int(mm):02d}:{ss:06.3f}   |   S: set sync   Q: quit",
            (8, 28), scale=0.55, color=(255, 255, 255))
        if result[0]:
            vf, mf = result[0]["video_frame"], result[0]["mt_frame"]
            put(img, f"SYNC SET  video {vf} <-> MT {mf}",
                (8, 56), scale=0.52, color=(80, 255, 130))

        mx, my = mxy
        if mx >= 0:
            from stereo_utils import _draw_loupe
            _draw_loupe(img, mx, my, dw, dh)

        cv2.imshow(WINDOW, img)
        cv2.setTrackbarPos("Frame", WINDOW, cur[0])

    cv2.setMouseCallback(WINDOW,
                         lambda e, x, y, f, _:
                         (mxy.__setitem__(0, x), mxy.__setitem__(1, y),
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
            except (ValueError, EOFError):
                pass

        elif k8 == ord('s'):
            ts = cur[0] / fps; mm, ss = divmod(ts, 60)
            print(f"\n  Video frame {cur[0]}  =  {int(mm):02d}:{ss:06.3f}")
            print("  Find this moment in the MT software recording and read its FrameNum.")
            try:
                mf = int(input("  Enter MT FrameNum: ").strip())
                result[0] = {
                    "video_frame": cur[0], "mt_frame": mf,
                    "video_fps":   fps,    "mt_hz":    MT_HZ,
                }
                ratio = MT_HZ / fps
                print(f"  Mapping: MT frame = {mf} + round((video_frame - {cur[0]}) × {ratio:.4f})")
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


# ── orchestrator ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Two-camera stereo overlay: ROI → Sync → Calibrate → Playback")
    parser.add_argument("video",   help="Video file (multi-view mosaic)")
    parser.add_argument("mt_file", help="MT .txt data file")
    parser.add_argument("--redo",
                        choices=["roi", "sync", "cam_a", "cam_b"],
                        help="Re-run a specific step even if already done")
    parser.add_argument("--session", default="stereo_session.json",
                        help="Session state file (default: stereo_session.json)")
    args = parser.parse_args()

    session = stereo_session.load(args.session)
    session["video_path"] = args.video
    session["mt_path"]    = args.mt_file
    redo = args.redo

    def ask(label: str) -> bool:
        return input(f"  Redo {label}? [y/N]: ").strip().lower() == "y"

    # ── Step 1: ROI ──────────────────────────────────────────────────────────
    if "roi_a" not in session or "roi_b" not in session or redo == "roi":
        roi_a, roi_b = step_roi_two(args.video)
        session["roi_a"] = roi_a
        session["roi_b"] = roi_b
        for k in ("sync", "cam_a", "cam_b"):
            session.pop(k, None)
        stereo_session.save(args.session, session)
    else:
        ra, rb = session["roi_a"], session["roi_b"]
        print(f"\nStep 1 (ROI): already set")
        print(f"  Cam A: x {ra['x1']}–{ra['x2']},  y {ra['y1']}–{ra['y2']}"
              f"  ({ra['x2']-ra['x1']}×{ra['y2']-ra['y1']} px)")
        print(f"  Cam B: x {rb['x1']}–{rb['x2']},  y {rb['y1']}–{rb['y2']}"
              f"  ({rb['x2']-rb['x1']}×{rb['y2']-rb['y1']} px)")
        if ask("ROI (both cameras)"):
            roi_a, roi_b = step_roi_two(args.video)
            session["roi_a"] = roi_a; session["roi_b"] = roi_b
            for k in ("sync", "cam_a", "cam_b"):
                session.pop(k, None)
            stereo_session.save(args.session, session)

    roi_a = session["roi_a"]
    roi_b = session["roi_b"]

    # ── Step 2: Sync ─────────────────────────────────────────────────────────
    if "sync" not in session or redo in ("sync", "roi"):
        session["sync"] = step_sync(args.video, roi_a, roi_b)
        for k in ("cam_a", "cam_b"):
            session.pop(k, None)
        stereo_session.save(args.session, session)
    else:
        s = session["sync"]
        print(f"\nStep 2 (Sync): already set — "
              f"video {s['video_frame']} ↔ MT {s['mt_frame']}")
        if ask("Sync"):
            session["sync"] = step_sync(args.video, roi_a, roi_b)
            for k in ("cam_a", "cam_b"):
                session.pop(k, None)
            stereo_session.save(args.session, session)

    sync = session["sync"]
    sm   = SyncMapper(sync["video_frame"], sync["mt_frame"],
                      sync["video_fps"], sync.get("mt_hz", MT_HZ))

    # ── Step 3: Camera A ─────────────────────────────────────────────────────
    if "cam_a" not in session or redo in ("cam_a", "sync", "roi"):
        session["cam_a"] = stereo_calibrate.run_camera_cal(
            args.video, args.mt_file, sm, roi_a, "Camera A")
        stereo_session.save(args.session, session)
    else:
        ca = session["cam_a"]
        print(f"\nStep 3 (Camera A): already done — "
              f"RMS={ca['reprojection_error_px']:.2f} px  "
              f"FOV={ca['fov_horizontal_deg']:.0f}°  "
              f"pts={len(ca.get('correspondences', []))}")
        if ask("Camera A"):
            session["cam_a"] = stereo_calibrate.run_camera_cal(
                args.video, args.mt_file, sm, roi_a, "Camera A")
            stereo_session.save(args.session, session)

    # ── Step 4: Camera B ─────────────────────────────────────────────────────
    if "cam_b" not in session or redo in ("cam_b", "sync", "roi"):
        session["cam_b"] = stereo_calibrate.run_camera_cal(
            args.video, args.mt_file, sm, roi_b, "Camera B")
        stereo_session.save(args.session, session)
    else:
        cb = session["cam_b"]
        print(f"\nStep 4 (Camera B): already done — "
              f"RMS={cb['reprojection_error_px']:.2f} px  "
              f"FOV={cb['fov_horizontal_deg']:.0f}°  "
              f"pts={len(cb.get('correspondences', []))}")
        if ask("Camera B"):
            session["cam_b"] = stereo_calibrate.run_camera_cal(
                args.video, args.mt_file, sm, roi_b, "Camera B")
            stereo_session.save(args.session, session)

    cam_a = session["cam_a"]
    cam_b = session["cam_b"]

    # ── Step 5: Triangulation cross-check ────────────────────────────────────
    results = check_all(cam_a["correspondences"], cam_b["correspondences"],
                        cam_a, cam_b)
    print_report(results, cam_a, cam_b)

    # ── Step 6: Playback overlay ─────────────────────────────────────────────
    print("All calibration steps complete — launching stereo playback overlay.")
    stereo_overlay.run_playback(
        args.video, args.mt_file, roi_a, roi_b, sync, cam_a, cam_b)


if __name__ == "__main__":
    main()
