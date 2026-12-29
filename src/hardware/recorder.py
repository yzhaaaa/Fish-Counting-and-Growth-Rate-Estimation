"""Records the raw camera frames to disk while counting / sampling.

Frames are queued by the camera grabber and encoded in their own thread, so
recording never blocks the camera or the detector. If the encoder ever falls
behind, frames are dropped from the recording (never from detection).

Settings are the constants below.
"""
import queue
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2

ENABLED = True                       # set to False to turn recording off
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "recordings"
CODEC = "MJPG"                       # MJPG: light on CPU, big files
EXTENSION = ".avi"                   # (use "mp4v" + ".mp4" for smaller files, more CPU)
FPS = 15                             # should match CAMERA_FPS in camera.py
MIN_FREE_GB = 1.0                    # stop recording if the disk gets this full
QUEUE_FRAMES = 45                    # about 3 s of buffer


class VideoRecorder:
    def __init__(self, label):
        self.label = label           # "counting" or "sampling"
        self.path = None
        self.written = 0
        self.dropped = 0
        self._q = queue.Queue(maxsize=QUEUE_FRAMES)
        self._stop = threading.Event()
        self._dead = False
        self._thread = None

    def start(self):
        try:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            free_gb = shutil.disk_usage(OUTPUT_DIR).free / 1e9
        except OSError as e:
            print(f"[recorder] cannot use {OUTPUT_DIR}: {e}")
            return False
        if free_gb < MIN_FREE_GB:
            print(f"[recorder] only {free_gb:.1f} GB free, not recording")
            return False

        name = f"{self.label}_{datetime.now():%Y%m%d_%H%M%S}{EXTENSION}"
        self.path = OUTPUT_DIR / name
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="recorder")
        self._thread.start()
        print(f"[recorder] recording to {self.path}")
        return True

    def write(self, frame):
        """Called from the grabber thread. Never blocks."""
        if self._dead or self._stop.is_set():
            return
        try:
            self._q.put_nowait(frame)
        except queue.Full:
            self.dropped += 1

    def stop(self):
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=15.0)

    def _run(self):
        writer = None
        last_check = time.time()
        while True:
            try:
                frame = self._q.get(timeout=0.2)
            except queue.Empty:
                if self._stop.is_set():
                    break
                continue

            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(
                    str(self.path), cv2.VideoWriter_fourcc(*CODEC), FPS, (w, h))
                if not writer.isOpened():
                    print(f"[recorder] could not open {self.path} "
                          f"(codec {CODEC}); recording disabled")
                    self._dead = True
                    return
            writer.write(frame)
            self.written += 1

            if time.time() - last_check >= 5:
                last_check = time.time()
                if shutil.disk_usage(OUTPUT_DIR).free / 1e9 < MIN_FREE_GB:
                    print("[recorder] disk almost full, recording stopped")
                    self._dead = True
                    break

        if writer is not None:
            writer.release()
        print(f"[recorder] saved {self.path} "
              f"({self.written} frames, {self.dropped} dropped)")