"""Standalone webcam FPS test. Stop the Fin-Ally app/service first.

Run:  python camera_test.py
Measures the real frame rate OpenCV gets from the camera, with different
buffer settings, both idle and while the CPU is busy (like during YOLO).
"""
import multiprocessing as mp
import time

import cv2

DEVICE = 0
SECONDS = 6


def burn():
    while True:
        pass


def measure(buffers, set_fps=True):
    cap = cv2.VideoCapture(DEVICE, cv2.CAP_V4L2)
    if buffers is not None:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, buffers)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if set_fps:
        cap.set(cv2.CAP_PROP_FPS, 30)
    for _ in range(10):          # warm-up, not counted
        cap.read()
    n = 0
    start = time.time()
    while time.time() - start < SECONDS:
        ok, _ = cap.read()
        if ok:
            n += 1
    fps = n / (time.time() - start)
    cap.release()
    time.sleep(0.5)
    return fps


def run_all(label):
    print(f"\n--- {label} ---")
    for name, buf, setfps in [
        ("buffersize=1 (old setting)", 1, True),
        ("buffersize=4 (new setting)", 4, True),
        ("default buffers, FPS not set", None, False),
    ]:
        print(f"{name:32s} -> {measure(buf, setfps):5.1f} FPS")


if __name__ == "__main__":
    run_all("CPU idle")
    workers = [mp.Process(target=burn, daemon=True) for _ in range(3)]
    for w in workers:
        w.start()
    run_all("CPU busy (3 cores burning, like YOLO)")
    for w in workers:
        w.terminate()