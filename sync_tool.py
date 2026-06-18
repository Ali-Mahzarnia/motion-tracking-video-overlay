"""
Sync Tool: manually establish the MT-FrameNum ↔ video-frame correspondence.

Scrub the video to a recognisable moment (e.g. the "Trial 3.1" call),
note the same moment in the MT-software recording to read its FrameNum,
then press S here and type it in.  Saves sync.json for all later modules.

Controls (OpenCV window must be in focus):
  ← / →     ±1 frame          (or A / D)
  [ / ]      ±10 frames
  - / =      ±100 frames
  G          jump to a specific frame number
  S          set sync point (prompts for MT FrameNum in terminal)
  Q / ESC    quit without saving

Usage:
    python sync_tool.py <video_path> [--sync sync.json]

Import API:
    from sync_tool import SyncMapper
    sm = SyncMapper.load("sync.json")
    mt_frame  = sm.video_to_mt(video_frame_idx)
    vid_frame = sm.mt_to_video(mt_frame_num)
"""

import sys
import json
import argparse
import cv2
import numpy as np
from pathlib import Path
from video_handler import VideoHandler

MT_HZ = 240.0

# Arrow key codes returned by cv2.waitKeyEx on macOS
_KEY_LEFT  = 2424832
_KEY_RIGHT = 2555904

WINDOW = "Sync Tool"


def _draw_overlay(frame: np.ndarray, idx: int, vh: VideoHandler,
                  sync: dict | None) -> np.ndarray:
    img = frame.copy()
    h, w = img.shape[:2]
    fps = vh.fps
    ts = idx / fps if fps > 0 else 0.0
    minutes, seconds = divmod(ts, 60)

    lines_top = [
        f"Frame {idx:6d} / {vh.frame_count - 1}",
        f"Time  {int(minutes):02d}:{seconds:06.3f}",
    ]
    if sync:
        vf, mf = sync["video_frame"], sync["mt_frame"]
        lines_top.append(f"SYNC SET  video {vf} <-> MT {mf}")
    else:
        lines_top.append("SYNC: not set yet — press S")

    controls = [
        "A/← -1   D/→ +1   [ -10   ] +10   - -100   = +100",
        "G: go to frame   S: set sync point   Q/ESC: quit",
    ]

    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
    pad = 6

    # top info block
    for i, line in enumerate(lines_top):
        y = 22 + i * 22
        color = (0, 255, 80) if (sync and i == 2) else (255, 255, 255)
        cv2.putText(img, line, (pad, y), font, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
        cv2.putText(img, line, (pad, y), font, scale, color, thick, cv2.LINE_AA)

    # semi-transparent controls bar at bottom
    bar_h = len(controls) * 22 + pad * 2
    overlay = img.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.65, img, 0.35, 0, img)
    for i, line in enumerate(controls):
        y = h - bar_h + pad + 16 + i * 22
        cv2.putText(img, line, (pad, y), font, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

    return img


def run_scrubber(video_path: str, sync_path: str = "sync.json") -> dict | None:
    vh = VideoHandler(video_path)
    info = vh.info()
    print(f"\nVideo: {info['path']}")
    print(f"  {info['frame_count']} frames  |  {info['fps']} fps  |  "
          f"{info['width']}x{info['height']}  |  {info['duration_s']:.1f} s")
    print(f"  MT rate: {MT_HZ} Hz  →  ratio {MT_HZ / info['fps']:.4f} MT frames per video frame\n")

    current = [0]
    sync_point = [None]
    needs_redraw = [True]

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, min(info["width"], 1200), min(info["height"] + 60, 800))

    def on_trackbar(val):
        current[0] = val
        needs_redraw[0] = True

    cv2.createTrackbar("Frame", WINDOW, 0, info["frame_count"] - 1, on_trackbar)

    def clamp(v):
        return max(0, min(v, info["frame_count"] - 1))

    def redraw():
        frame = vh.get_frame(current[0])
        if frame is not None:
            img = _draw_overlay(frame, current[0], vh, sync_point[0])
            cv2.imshow(WINDOW, img)
            cv2.setTrackbarPos("Frame", WINDOW, current[0])

    result = None

    while True:
        if needs_redraw[0]:
            redraw()
            needs_redraw[0] = False

        key = cv2.waitKeyEx(30)

        if key == -1:
            # check if window was closed
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            continue

        k8 = key & 0xFF

        # navigation
        if key == _KEY_LEFT or k8 == ord('a'):
            current[0] = clamp(current[0] - 1)
        elif key == _KEY_RIGHT or k8 == ord('d'):
            current[0] = clamp(current[0] + 1)
        elif k8 == ord('['):
            current[0] = clamp(current[0] - 10)
        elif k8 == ord(']'):
            current[0] = clamp(current[0] + 10)
        elif k8 == ord('-'):
            current[0] = clamp(current[0] - 100)
        elif k8 == ord('='):
            current[0] = clamp(current[0] + 100)

        # jump to frame
        elif k8 == ord('g'):
            cv2.waitKey(1)  # let window repaint
            try:
                val = int(input(f"  Go to frame [0–{info['frame_count']-1}]: ").strip())
                current[0] = clamp(val)
            except (ValueError, EOFError):
                print("  (cancelled)")

        # set sync point
        elif k8 == ord('s'):
            vf = current[0]
            ts = vf / info["fps"]
            mm, ss = divmod(ts, 60)
            print(f"\n  Video frame {vf}  =  {int(mm):02d}:{ss:06.3f}")
            print("  Open the MT-software recording, seek to this same moment,")
            print("  and read the FrameNum displayed there.")
            try:
                raw = input("  Enter MT FrameNum: ").strip()
                mf = int(raw)
                sync_point[0] = {
                    "video_path": str(Path(video_path).resolve()),
                    "video_frame": vf,
                    "mt_frame": mf,
                    "video_fps": info["fps"],
                    "mt_hz": MT_HZ,
                }
                out = Path(sync_path)
                out.write_text(json.dumps(sync_point[0], indent=2))
                print(f"  Saved → {out.resolve()}")
                print(f"  Mapping: video frame N  →  MT frame {mf} + round((N - {vf}) × {MT_HZ}/{info['fps']})")
                result = sync_point[0]
            except (ValueError, EOFError):
                print("  (cancelled — sync not saved)")

        # quit
        elif k8 in (ord('q'), 27):  # q or ESC
            break

        else:
            continue

        needs_redraw[0] = True

    cv2.destroyAllWindows()
    vh.close()
    return result


# ── importable mapper ──────────────────────────────────────────────────────────

class SyncMapper:
    """Convert between video frame indices and MT FrameNums."""

    def __init__(self, video_frame: int, mt_frame: int,
                 video_fps: float, mt_hz: float = MT_HZ):
        self.video_frame = video_frame
        self.mt_frame = mt_frame
        self.video_fps = video_fps
        self.mt_hz = mt_hz
        self._ratio = mt_hz / video_fps  # MT frames per video frame

    @classmethod
    def load(cls, path: str = "sync.json") -> "SyncMapper":
        data = json.loads(Path(path).read_text())
        return cls(
            video_frame=data["video_frame"],
            mt_frame=data["mt_frame"],
            video_fps=data["video_fps"],
            mt_hz=data.get("mt_hz", MT_HZ),
        )

    def video_to_mt(self, video_frame_idx: int) -> int:
        """Return the nearest MT FrameNum for a given video frame index."""
        return self.mt_frame + round((video_frame_idx - self.video_frame) * self._ratio)

    def mt_to_video(self, mt_frame_num: int) -> int:
        """Return the nearest video frame index for a given MT FrameNum."""
        return self.video_frame + round((mt_frame_num - self.mt_frame) / self._ratio)

    def __repr__(self):
        return (f"SyncMapper(video[{self.video_frame}] ↔ MT[{self.mt_frame}], "
                f"ratio={self._ratio:.4f})")


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="MT ↔ video sync tool")
    parser.add_argument("video", help="Path to video file")
    parser.add_argument("--sync", default="sync.json",
                        help="Output sync file (default: sync.json)")
    args = parser.parse_args()

    result = run_scrubber(args.video, args.sync)
    if result:
        print("\nSync established:")
        for k, v in result.items():
            print(f"  {k}: {v}")
        sm = SyncMapper(result["video_frame"], result["mt_frame"],
                        result["video_fps"], result["mt_hz"])
        print(f"\nVerification:")
        print(f"  video frame {result['video_frame']} → MT {sm.video_to_mt(result['video_frame'])}")
        print(f"  MT {result['mt_frame']} → video frame {sm.mt_to_video(result['mt_frame'])}")
    else:
        print("\nNo sync point saved.")


if __name__ == "__main__":
    main()
