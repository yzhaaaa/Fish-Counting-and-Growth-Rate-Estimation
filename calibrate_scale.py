"""Pixel-to-centimeter calibration helper for Fin-Ally.

Run from the project root (the folder that contains `src`), with the app stopped.

  1) python calibrate_scale.py snap
        Takes a frame from the camera with the app's settings and saves
        calibration_frame.png. Put a ruler (or any object of known length) IN THE
        WATER, in the counting zone, at the depth the fish swim, lying flat and
        parallel to the image's horizontal axis.

  2) python calibrate_scale.py click calibration_frame.png 10
        Opens the image. Click the two ends of the object (10 = its real length
        in cm), repeat for several placements. Keys: u = undo, q = finish.
        Prints each result, the average and the line to paste into config.py.
        (No screen on the Pi? Copy the PNG to a PC and run this step there.)

  3) python calibrate_scale.py compute x1 y1 x2 y2 real_cm
        Same math without a window, if you read pixel positions elsewhere.

IMPORTANT: measure on the saved PNG, never on the Tk window. The window stretches
the picture to fit the label, so its pixels are not the camera's pixels.
"""
import math
import sys

import cv2

try:
    from src.hardware.camera import CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS
except Exception:                      # fallback if run from elsewhere
    CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS = 640, 480, 15
try:
    from src.core.config import SOURCE
except Exception:
    SOURCE = 0

ZOOM = 2   # the click window is shown at 2x so clicks are more precise


def px_per_cm(p1, p2, real_cm):
    return math.dist(p1, p2) / real_cm


def report(values):
    mean = sum(values) / len(values)
    spread = (max(values) - min(values)) / mean * 100 if len(values) > 1 else 0.0
    print("\nMeasurements (px/cm):", ", ".join(f"{v:.2f}" for v in values))
    print(f"Average: {mean:.2f} px/cm   (spread between placements: {spread:.1f}%)")
    if spread > 5:
        print("Spread is over 5%: the camera may be tilted, the ruler not at the "
              "same depth, or the clicks are imprecise. Redo before trusting it.")
    print("\nPaste into src/core/config.py:")
    print(f"PIXELS_PER_CM = {mean:.2f}    # pixels per cm; code does length_px / PIXELS_PER_CM")


def snap():
    cap = cv2.VideoCapture(SOURCE, cv2.CAP_V4L2)
    if not cap.isOpened():
        sys.exit("Could not open the camera. Is the app/service still running?")
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 4)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
    frame = None
    for _ in range(40):                # let focus/exposure settle
        ok, f = cap.read()
        if ok:
            frame = f
    cap.release()
    if frame is None:
        sys.exit("No frames received from the camera.")
    h, w = frame.shape[:2]
    cv2.imwrite("calibration_frame.png", frame)
    print(f"Saved calibration_frame.png ({w}x{h}).")
    print("This scale is only valid at this resolution and camera position.")


def click(path, real_cm):
    img = cv2.imread(path)
    if img is None:
        sys.exit(f"Cannot read {path}")
    pts, results = [], []
    win = "click both ends of the object  (u=undo  q=finish)"

    def redraw():
        view = cv2.resize(img, None, fx=ZOOM, fy=ZOOM,
                          interpolation=cv2.INTER_NEAREST)
        for i in range(0, len(pts) - 1, 2):
            a, b = pts[i], pts[i + 1]
            cv2.line(view, (a[0] * ZOOM, a[1] * ZOOM), (b[0] * ZOOM, b[1] * ZOOM),
                     (0, 0, 255), 1)
        for p in pts:
            cv2.circle(view, (p[0] * ZOOM, p[1] * ZOOM), 3, (0, 255, 0), -1)
        cv2.imshow(win, view)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            pts.append((x / ZOOM, y / ZOOM))
            if len(pts) % 2 == 0:
                v = px_per_cm(pts[-2], pts[-1], real_cm)
                results.append(v)
                print(f"placement {len(results)}: "
                      f"{math.dist(pts[-2], pts[-1]):.1f} px -> {v:.2f} px/cm")
            redraw()

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    redraw()
    while True:
        k = cv2.waitKey(50) & 0xFF
        if k == ord("q"):
            break
        if k == ord("u") and pts:
            pts.pop()
            if len(pts) % 2 == 1 and results:
                results.pop()
            elif len(pts) % 2 == 0 and len(results) > len(pts) // 2:
                results.pop()
            redraw()
    cv2.destroyAllWindows()
    if results:
        report(results)
    else:
        print("No measurements made.")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["snap"]:
        snap()
    elif a[:1] == ["click"] and len(a) == 3:
        click(a[1], float(a[2]))
    elif a[:1] == ["compute"] and len(a) == 6:
        x1, y1, x2, y2, cm = map(float, a[1:])
        report([px_per_cm((x1, y1), (x2, y2), cm)])
    else:
        print(__doc__)