import cv2
import time
import threading
import os
from typing import Union


# Webcam capture settings (only used for live USB cameras, not video files)
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30
CAMERA_BUFFERS = 4


class CameraStreamer:
    def __init__(self, source: Union[int, str] = 0):
        self.source = source
        self.source_is_file = isinstance(
            source, str) and os.path.isfile(source)
        self.source_is_stream = isinstance(source, str) and source.lower(
        ).startswith(("rtsp://", "http://", "https://"))

        self.cap = None
        self.latest_frame = None
        self.frame_lock = threading.Lock()
        self.recorder = None  # optional VideoRecorder, set by FishCounter

        self._running = False
        self.thread = None
        self.frame_id = 0
        self.file_frame_time = 0.0

    def start(self) -> bool:
        if self._running:
            return False

        if self.cap is not None:
            self.cap.release()
            time.sleep(0.5)

        # Connect to camera with V4L2 fallback
        if isinstance(self.source, int):
            self.cap = cv2.VideoCapture(self.source, cv2.CAP_V4L2)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(self.source)
        else:
            self.cap = cv2.VideoCapture(self.source)

        if not self.cap.isOpened():
            print("Failed to open camera")
            return False

        if self.source_is_stream:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        elif isinstance(self.source, int):
            # A single driver buffer can make a USB webcam skip every other
            # frame (30 -> 15 FPS) whenever the CPU is busy. The grabber thread
            # always keeps only the newest frame, so extra buffers add no lag.
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, CAMERA_BUFFERS)

        if isinstance(self.source, int):
            # MJPG first: lets the webcam deliver full frame rate over USB.
            # The order matters: FOURCC, then size, then FPS.
            self.cap.set(cv2.CAP_PROP_FOURCC,
                         cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
            self.cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
            fourcc = int(self.cap.get(cv2.CAP_PROP_FOURCC))
            fourcc_str = "".join(chr((fourcc >> (8 * i)) & 0xFF)
                                 for i in range(4))
            print(f"[camera] {self.cap.get(cv2.CAP_PROP_FRAME_WIDTH):.0f}x"
                  f"{self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f} "
                  f"@ {self.cap.get(cv2.CAP_PROP_FPS):.0f} fps, "
                  f"format={fourcc_str}")

        if self.source_is_file:
            fps = self.cap.get(cv2.CAP_PROP_FPS)
            self.file_frame_time = 1.0 / fps if fps > 1.0 else 1.0 / 30.0

        self._running = True

        # Only start a background grabber for live streams/cameras
        if not self.source_is_file:
            self.thread = threading.Thread(
                target=self._grab_frames, daemon=True, name="grabber")
            self.thread.start()
            time.sleep(0.2)  # Let grabber buffer first frame

        return True

    def _grab_frames(self):
        while self._running:
            if self.cap is None or not self.cap.isOpened():
                time.sleep(0.01)
                continue

            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.005)
                continue

            with self.frame_lock:
                self.latest_frame = frame
                self.frame_id += 1

            rec = self.recorder
            if rec is not None:
                rec.write(frame)

    def read_file_frame(self):
        """Used specifically for reading local video files synchronously"""
        if self.cap and self.cap.isOpened():
            return self.cap.read()
        return False, None

    def stop(self):
        self._running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=5.0)

        if self.cap is not None:
            self.cap.release()
            self.cap = None

        with self.frame_lock:
            self.latest_frame = None