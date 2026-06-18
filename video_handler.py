"""
Module B: Video handler for intubation overlay project.

Opens a video file, reports metadata, and provides seek-and-display
of individual frames via an OpenCV window.

Usage (interactive):
    python video_handler.py test.mp4
    python video_handler.py test.mp4 --frame 120

Usage (as a module):
    from video_handler import VideoHandler
    vh = VideoHandler("test.mp4")
    frame = vh.get_frame(150)
    vh.show_frame(150)
    vh.close()
"""

import sys
import argparse
import cv2


class VideoHandler:
    def __init__(self, path: str):
        self.path = path
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {path}")

        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration_s = self.frame_count / self.fps if self.fps > 0 else 0.0

    def info(self) -> dict:
        return {
            "path": self.path,
            "fps": self.fps,
            "width": self.width,
            "height": self.height,
            "frame_count": self.frame_count,
            "duration_s": round(self.duration_s, 3),
        }

    def get_frame(self, frame_idx: int):
        """Return the BGR frame at frame_idx, or None if unreadable.

        Does not raise for indices slightly beyond frame_count — large H.264
        files often have a slightly underreported CAP_PROP_FRAME_COUNT.
        """
        if frame_idx < 0:
            return None
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = self.cap.read()
        if not ok:
            return None
        return frame

    def show_frame(self, frame_idx: int, window_title: str = "video_handler"):
        """
        Display a single frame in an OpenCV window.
        Press any key or close the window to dismiss.
        Returns the displayed frame.
        """
        frame = self.get_frame(frame_idx)
        if frame is None:
            print(f"Could not read frame {frame_idx}.")
            return None

        ts = frame_idx / self.fps if self.fps > 0 else 0.0
        label = f"frame {frame_idx}  |  {ts:.3f} s  |  {self.fps:.3f} fps"
        annotated = frame.copy()
        cv2.putText(
            annotated, label,
            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA,
        )

        cv2.imshow(window_title, annotated)
        cv2.waitKey(0)
        cv2.destroyWindow(window_title)
        return frame

    def close(self):
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def main():
    parser = argparse.ArgumentParser(description="Module B: video handler")
    parser.add_argument("video", help="Path to video file")
    parser.add_argument(
        "--frame", type=int, default=0,
        help="Frame index to display (default: 0)",
    )
    args = parser.parse_args()

    with VideoHandler(args.video) as vh:
        info = vh.info()
        print("=== Video info ===")
        for k, v in info.items():
            print(f"  {k}: {v}")
        print(f"\nDisplaying frame {args.frame} — press any key to close.")
        vh.show_frame(args.frame)


if __name__ == "__main__":
    main()
