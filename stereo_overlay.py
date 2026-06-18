"""
stereo_overlay.py — Side-by-side full-video playback overlay for both cameras.

Projects every sensor with data at each frame (excluding Term S6/7/8) through
each camera's fixed pose.  Displays Camera A on the left, Camera B on the right,
with a single slider controlling both.

Keys: A/← ±1   D/→ ±1   [ ±10   ] ±10   - ±100   = ±100   L=labels   Q=quit
"""

from __future__ import annotations

import cv2
import numpy as np
from video_handler import VideoHandler
from mt_loader import MTData
from stereo_utils import (
    put, nav_keys, crop_roi, _project_all, _annotate,
    TERM_SENSOR_IDS,
)

MT_HZ = 240.0
SEP_W = 6        # pixel gap between the two panels


def run_playback(
    video_path: str,
    mt_path:    str,
    roi_a:      dict,
    roi_b:      dict,
    sync:       dict,
    cam_a:      dict,
    cam_b:      dict,
) -> None:
    print("\n── Stereo Playback Overlay ─────────────────────────────────────────────")

    K_a    = np.array(cam_a["camera_matrix"], dtype=np.float64)
    dist_a = np.array(cam_a["dist_coeffs"],   dtype=np.float64).flatten()
    rv_a   = np.array(cam_a["rvec"],          dtype=np.float64).reshape(3, 1)
    tv_a   = np.array(cam_a["tvec"],          dtype=np.float64).reshape(3, 1)

    K_b    = np.array(cam_b["camera_matrix"], dtype=np.float64)
    dist_b = np.array(cam_b["dist_coeffs"],   dtype=np.float64).flatten()
    rv_b   = np.array(cam_b["rvec"],          dtype=np.float64).reshape(3, 1)
    tv_b   = np.array(cam_b["tvec"],          dtype=np.float64).reshape(3, 1)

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

    # Display geometry — both panels share the same height
    sample  = vh.get_frame(max(vf_lo, sync_vf))
    cr_a    = crop_roi(sample, roi_a); rh_a, rw_a = cr_a.shape[:2]
    cr_b    = crop_roi(sample, roi_b); rh_b, rw_b = cr_b.shape[:2]

    target_h = min(max(rh_a, rh_b), 800)
    sc_a  = target_h / rh_a;  dw_a = int(rw_a * sc_a)
    sc_b  = target_h / rh_b;  dw_b = int(rw_b * sc_b)

    total_w = dw_a + SEP_W + dw_b
    bar_h   = 30

    # One raw-frame cache shared between both crops (same video frame each tick)
    _raw_fn:    list = [-1]
    _raw_frame: list = [None]

    def _get_raw(fn: int):
        if _raw_fn[0] != fn:
            _raw_fn[0]    = fn
            _raw_frame[0] = vh.get_frame(fn)
        return _raw_frame[0]

    def get_panel(fn, roi, dw, dh, sc) -> np.ndarray:
        raw     = _get_raw(fn)
        cropped = crop_roi(raw, roi) if raw is not None else None
        if cropped is None:
            return np.zeros((dh, dw, 3), dtype=np.uint8)
        return (cv2.resize(cropped, (dw, dh), interpolation=cv2.INTER_LINEAR)
                if sc != 1.0 else cropped.copy())

    cur         = [max(vf_lo, min(sync_vf, vf_hi))]
    redraw_     = [True]
    show_labels = [True]

    WINDOW = "Stereo Overlay  (A/D=±1   [/]=±10   L=labels   Q=quit)"
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, total_w, target_h + bar_h + 40)
    cv2.createTrackbar(
        "Frame", WINDOW, cur[0], vf_hi,
        lambda v: (cur.__setitem__(0, max(vf_lo, min(v, vf_hi))),
                   redraw_.__setitem__(0, True)),
    )

    def redraw():
        vf    = cur[0]
        mt_fn = mt_frame_for(vf)

        all_poses = {sid: pos for sid, pos in mt.get_frame(mt_fn).items()
                     if sid not in TERM_SENSOR_IDS}

        proj_a = _project_all(all_poses, K_a, dist_a, rv_a, tv_a)
        proj_b = _project_all(all_poses, K_b, dist_b, rv_b, tv_b)

        pa = get_panel(vf, roi_a, dw_a, target_h, sc_a)
        pb = get_panel(vf, roi_b, dw_b, target_h, sc_b)

        pa = _annotate(pa, [], proj_a, sc_a, show_labels[0])
        pb = _annotate(pb, [], proj_b, sc_b, show_labels[0])

        ts = vf / fps
        mm, ss = divmod(ts, 60)
        put(pa, f"Cam A  Fr {vf}  {int(mm):02d}:{ss:05.2f}  MT {mt_fn}  s={len(proj_a)}",
            (4, 18), scale=0.36, color=(255, 255, 255))
        put(pb, f"Cam B  s={len(proj_b)}",
            (4, 18), scale=0.36, color=(255, 255, 255))

        sep  = np.full((target_h, SEP_W, 3), (55, 55, 55), dtype=np.uint8)
        side = np.hstack([pa, sep, pb])

        lbl = "on" if show_labels[0] else "off"
        bar = np.full((bar_h, total_w, 3), (25, 25, 25), dtype=np.uint8)
        put(bar,
            f"A/D ±1   [/] ±10   -/= ±100   L=labels({lbl})   Q=quit",
            (6, bar_h - 8), scale=0.40, color=(170, 170, 170))

        cv2.imshow(WINDOW, np.vstack([side, bar]))
        cv2.setTrackbarPos("Frame", WINDOW, vf)

    dur = (vf_hi - vf_lo) / fps
    print(f"  Video frames {vf_lo}–{vf_hi}  ({dur:.1f} s covered by MT data)")
    print(f"  Cam A: {rw_a}×{rh_a} px → display {dw_a}×{target_h}")
    print(f"  Cam B: {rw_b}×{rh_b} px → display {dw_b}×{target_h}")
    print(f"  A/D=±1   [/]=±10   L=labels   Q=quit")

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
            redraw_[0] = True
            continue

        if k8 == ord('l'):
            show_labels[0] = not show_labels[0]; redraw_[0] = True; continue

        if k8 in (ord('q'), 27):
            break

    cv2.destroyWindow(WINDOW)
    vh.close()
