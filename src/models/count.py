import cv2
import numpy as np
import time
import threading
from typing import Union
from ultralytics import YOLO

from src.core.config import (
    OBJECT_DETECTION_MODEL,
    OBJ_CONF,
    OBJ_IMG_SZ,
    OBJ_IOU,
    OBJ_VERBOSE,
    PIXELS_PER_CM,
    DEBUG_MODE,
)
from src.hardware.camera import CameraStreamer
from src.hardware.recorder import VideoRecorder, ENABLED as RECORD_ENABLED
from src.utils.drawing import FrameAnnotator

# task="detect" is required when loading an exported folder (e.g. NCNN);
# it is harmless for a plain .pt file.
model = YOLO(OBJECT_DETECTION_MODEL, task="detect")

# Warm-up so the first real frame isn't slow.
model.predict(np.zeros((264, 384, 3), dtype=np.uint8), imgsz=OBJ_IMG_SZ,
              conf=OBJ_CONF, iou=OBJ_IOU, verbose=False)


def _smooth(old, new, k=0.2):
    """Exponential moving average used for the FPS readouts."""
    return new if old == 0 else (1 - k) * old + k * new


class Track:
    __slots__ = ("track_id", "along", "across", "v", "last_frame", "hits", "lengths")

    def __init__(self, track_id, along, across, frame_idx, length_cm=None):
        self.track_id = track_id
        self.along, self.across = along, across
        self.v = 0.0                 # px/frame in the flow direction (signed)
        self.last_frame = frame_idx
        self.hits = 1
        self.lengths = [length_cm] if length_cm is not None else []

    def add_length(self, length_cm):
        if length_cm is not None:
            self.lengths.append(length_cm)

    @property
    def average_length(self):
        if not self.lengths:
            return 0.0
        return round(sum(self.lengths) / len(self.lengths), 2)


def merge_close(points, min_dist):
    """Merge detections closer than min_dist (duplicate boxes on one fish)."""
    merged = []
    for a, c, length_cm, box_idx in points:
        for i, (ma, mc, m_len, box_indices) in enumerate(merged):
            if (a - ma) ** 2 + (c - mc) ** 2 <= min_dist ** 2:
                if m_len is not None and length_cm is not None:
                    avg_len = round((m_len + length_cm) / 2, 2)
                else:
                    avg_len = m_len if m_len is not None else length_cm
                merged[i] = ((a + ma) / 2, (c + mc) / 2, avg_len, box_indices + [box_idx])
                break
        else:
            merged.append((a, c, length_cm, [box_idx]))
    return merged


class FlowTracker:
    """
    Points are (along, across, length_cm, box_indices): `along` is the coordinate
    in the flow direction, `across` is perpendicular to it.
    """

    def __init__(self, gate_across=40, max_step=120, back_tol=15,
                 pred_tol=40, max_age=3, direction=+1,
                 slow_v=8.0, slow_age=15, dup_radius=60):
        self.gate_across = gate_across
        self.max_step = max_step
        self.back_tol = back_tol
        self.pred_tol = pred_tol
        self.max_age = max_age
        self.direction = direction
        self.slow_v = slow_v
        self.slow_age = slow_age
        self.dup_radius = dup_radius
        self.tracks = []
        self.all_tracks = []  # Stores only counted fish tracks
        self.next_track_id = 1
        self.stat_matched = 0
        self.stat_new = 0
        self.stat_dup = 0

    def update(self, points, frame_idx):
        pairs = []
        for ti, t in enumerate(self.tracks):
            dt = max(1, frame_idx - t.last_frame)
            for di, (a, c, _, _) in enumerate(points):
                d_across = abs(c - t.across)
                if d_across > self.gate_across:
                    continue
                step = (a - t.along) * self.direction
                if t.hits >= 2:
                    err = abs(step - t.v * dt)
                    ok = err <= self.pred_tol + 0.3 * abs(t.v) * dt
                    cost = (err / (self.pred_tol + 1e-6)) ** 2
                else:
                    ok = -self.back_tol <= step <= self.max_step * dt
                    cost = (max(step, 0) / (self.max_step * dt)) ** 2
                if ok:
                    cost += (d_across / self.gate_across) ** 2
                    pairs.append((cost, ti, di))
        pairs.sort()

        used_t, used_d = set(), set()
        counted_box_lengths = {}

        for _, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            t = self.tracks[ti]
            a, c, length_cm, box_indices = points[di]
            dt = max(1, frame_idx - t.last_frame)
            new_v = (a - t.along) * self.direction / dt
            t.v = new_v if t.hits == 1 else 0.5 * t.v + 0.5 * new_v
            t.along, t.across = a, c
            t.last_frame = frame_idx
            t.hits += 1
            t.add_length(length_cm)

            if t.lengths:
                for b_idx in box_indices:
                    counted_box_lengths[b_idx] = t.average_length

        self.stat_matched += len(used_d)

        slow_tracks = [t for t in self.tracks if self._is_slow(t)]

        new_tracks = []
        for di, (a, c, length_cm, box_indices) in enumerate(points):
            if di not in used_d:
                # Suppress duplicate detections near a slow fish (neither counted nor measured)
                if any((a - t.along) ** 2 + (c - t.across) ** 2
                       <= self.dup_radius ** 2 for t in slow_tracks):
                    self.stat_dup += 1
                    continue
                nt = Track(self.next_track_id, a, c, frame_idx, length_cm)
                self.next_track_id += 1
                new_tracks.append(nt)
                self.tracks.append(nt)
                self.all_tracks.append(nt)

                if nt.lengths:
                    for b_idx in box_indices:
                        counted_box_lengths[b_idx] = nt.average_length

        self.stat_new += len(new_tracks)

        self.tracks = [
            t for t in self.tracks
            if frame_idx - t.last_frame
            <= (self.slow_age if self._is_slow(t) else self.max_age)]
        return new_tracks, counted_box_lengths

    def _is_slow(self, t):
        return t.hits >= 3 and abs(t.v) < self.slow_v


class FishCounter:
    FLOW_AXIS = "x"
    DIRECTION = +1
    GATE_ACROSS = 40
    MAX_STEP = 120
    BACK_TOL = 15
    PRED_TOL = 40
    MAX_AGE = 4
    MERGE_DIST = 50
    SLOW_V = 8.0
    SLOW_AGE = 5
    DUP_RADIUS = 40
    DISPLAY_FPS_CAP = 30  # max feed rate (the Tk window polls at ~30 FPS anyway)

    def __init__(self, source: Union[int, str] = 0):
        self.camera = CameraStreamer(source)
        self.annotator = FrameAnnotator()
        self.final_count = 0
        self.measure_length = False
        self.tracker = self._new_tracker()
        self.count_lock = threading.Lock()
        self.display_frame = None
        self.display_id = 0  # increments on every new display frame
        self.display_lock = threading.Lock()
        self._running = False
        self._stop_event = threading.Event()
        self.processor_thread = None
        self.display_thread = None
        self.recorder = None
        self._annot_lock = threading.Lock()
        self._annot = None      # latest detections/overlay info from the detector
        self._det_fps = 0.0     # detection (YOLO) FPS
        self._disp_fps = 0.0    # live feed FPS

    def _new_tracker(self):
        return FlowTracker(
            gate_across=self.GATE_ACROSS,
            max_step=self.MAX_STEP,
            back_tol=self.BACK_TOL,
            pred_tol=self.PRED_TOL,
            max_age=self.MAX_AGE,
            direction=self.DIRECTION,
            slow_v=self.SLOW_V,
            slow_age=self.SLOW_AGE,
            dup_radius=self.DUP_RADIUS,
        )

    def start(self, measure_length: bool = False):
        if self._running:
            return False

        with self.count_lock:
            self.final_count = 0
        self.measure_length = measure_length
        self.tracker = self._new_tracker()
        self._stop_event.clear()
        with self.display_lock:
            self.display_frame = None
        with self._annot_lock:
            self._annot = None
        self._det_fps = 0.0
        self._disp_fps = 0.0

        cam_started = self.camera.start()
        if not cam_started:
            return False

        # Record the raw camera frames (live cameras only) so the session can
        # be replayed later for offline testing.
        self.recorder = None
        if RECORD_ENABLED and not self.camera.source_is_file:
            rec = VideoRecorder("sampling" if measure_length else "counting")
            if rec.start():
                self.recorder = rec
                self.camera.recorder = rec

        self._running = True
        self.processor_thread = threading.Thread(
            target=self._run, daemon=True, name="processor")
        self.processor_thread.start()

        # Live cameras: draw the feed in its own thread so it isn't limited
        # by YOLO speed. Video files keep the original one-frame-at-a-time path.
        if not self.camera.source_is_file:
            self.display_thread = threading.Thread(
                target=self._display_loop, daemon=True, name="display")
            self.display_thread.start()
        return True

    def stop(self, keep_camera=False):
        if not self._running:
            return self.final_count

        self._running = False
        self._stop_event.set()

        if (self.processor_thread
                and self.processor_thread.is_alive()
                and self.processor_thread is not threading.current_thread()):
            self.processor_thread.join(timeout=10.0)

        if (self.display_thread
                and self.display_thread.is_alive()
                and self.display_thread is not threading.current_thread()):
            self.display_thread.join(timeout=5.0)

        self._stop_recorder()

        if not keep_camera:
            self.camera.stop()

        with self.display_lock:
            self.display_frame = None

        return self.final_count

    def _stop_recorder(self):
        rec, self.recorder = self.recorder, None
        self.camera.recorder = None
        if rec is not None:
            rec.stop()

    def get_estimations(self):
        """Returns one length entry per counted fish for the current session."""
        return [
            {
                "id": track.track_id,
                "length": track.average_length,
            }
            for track in self.tracker.all_tracks
            if track.lengths
        ]

    def _to_points(self, zone_detections):
        """(cx, cy, length_cm, box_idx) -> (along, across, length_cm, box_idx)."""
        if self.FLOW_AXIS == "x":
            return [(cx, cy, length_cm, box_idx) for cx, cy, length_cm, box_idx in zone_detections]
        return [(cy, cx, length_cm, box_idx) for cx, cy, length_cm, box_idx in zone_detections]

    @staticmethod
    def _roi_bounds(h, w):
        return int(h * 0.3), int(h * 0.85), int(w * 0.2), int(w * 0.8)

    def _render(self, roi, annot):
        """Draws boxes, zone lines, lengths and the FPS readout onto roi."""
        roi_h, roi_w = roi.shape[:2]
        zone_left = int(roi_w * 0.35)
        zone_right = int(roi_w * 0.65)

        if annot is None:
            detections, counted_keys, counted_lengths, marks = [], [], None, []
        else:
            detections = annot["detections"]
            counted_keys = annot["counted_keys"]
            counted_lengths = annot["counted_lengths"]
            marks = annot["marks"]

        display_img = self.annotator.draw_tracking_ui(
            roi, detections, zone_left, zone_right, roi_h,
            counted_keys, counted_lengths=counted_lengths)

        for px, py in marks:
            cv2.circle(display_img, (px, py), 12, (0, 0, 255), 2)

        text = f"Display {self._disp_fps:.0f} | Detect {self._det_fps:.1f} FPS"
        cv2.putText(display_img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 0), 4, cv2.LINE_AA)        # dark outline
        cv2.putText(display_img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2, cv2.LINE_AA)  # white text
        return display_img

    def _display_loop(self):
        """Live cameras only: newest camera frame + latest detections."""
        last_id = 0
        last_pub = time.time()
        min_interval = 1.0 / self.DISPLAY_FPS_CAP

        while self._running and not self._stop_event.is_set():
            wait = min_interval - (time.time() - last_pub)
            if wait > 0:
                time.sleep(wait)

            roi = None
            with self.camera.frame_lock:
                frame = self.camera.latest_frame
                if frame is not None and self.camera.frame_id != last_id:
                    last_id = self.camera.frame_id
                    h, w = frame.shape[:2]
                    y0, y1, x0, x1 = self._roi_bounds(h, w)
                    roi = frame[y0:y1, x0:x1].copy()
            if roi is None:
                time.sleep(0.005)
                continue

            with self._annot_lock:
                annot = self._annot

            now = time.time()
            self._disp_fps = _smooth(
                self._disp_fps, 1.0 / max(now - last_pub, 1e-6), 0.1)
            last_pub = now

            display_img = self._render(roi, annot)
            with self.display_lock:
                if self._running:
                    self.display_frame = display_img
                    self.display_id += 1

    def _run(self):
        frame_count = 0
        last_processed_id = 0
        live = not self.camera.source_is_file
        last_done = time.time()

        # timing stats (printed every 5 s when DEBUG_MODE is True)
        t_pred = t_total = 0.0
        n_stat = 0
        last_report = time.time()

        while self._running:
            if self._stop_event.is_set():
                break

            loop_start = time.time()
            roi = None

            if not live:
                ret, frame = self.camera.read_file_frame()
                if not ret:
                    break
                h, w = frame.shape[:2]
                y0, y1, x0, x1 = self._roi_bounds(h, w)
                roi = frame[y0:y1, x0:x1]
            else:
                with self.camera.frame_lock:
                    frame = self.camera.latest_frame
                    if (self.camera.frame_id != last_processed_id
                            and frame is not None):
                        h, w = frame.shape[:2]
                        y0, y1, x0, x1 = self._roi_bounds(h, w)
                        roi = frame[y0:y1, x0:x1].copy()  # copy only the ROI
                        last_processed_id = self.camera.frame_id

            if roi is None:
                time.sleep(0.005)
                continue

            frame_count += 1

            roi_h, roi_w = roi.shape[:2]
            zone_left = int(roi_w * 0.35)
            zone_right = int(roi_w * 0.65)

            t_pred_start = time.time()
            results = model.predict(
                roi, imgsz=OBJ_IMG_SZ, conf=OBJ_CONF, iou=OBJ_IOU,
                verbose=OBJ_VERBOSE)
            t_pred += time.time() - t_pred_start
            if self._stop_event.is_set():
                break

            boxes = results[0].boxes
            detections = boxes.xyxy.cpu().numpy() if (  # type: ignore
                boxes is not None and boxes.xyxy is not None) else []

            zone_detections = []
            for idx, box in enumerate(detections):
                x1, y1, x2, y2 = map(int, box[:4])
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                # Only calculate bounding-box length for detections inside the counting zone
                if zone_left <= cx <= zone_right:
                    length_cm = None
                    if self.measure_length:
                        bbox_w = max(0, x2 - x1)
                        bbox_h = max(0, y2 - y1)
                        length_px = max(bbox_w, bbox_h)
                        length_cm = round(length_px / PIXELS_PER_CM, 2)
                    zone_detections.append((cx, cy, length_cm, idx))

            points = merge_close(self._to_points(zone_detections), self.MERGE_DIST)
            new_tracks, counted_box_lengths = self.tracker.update(points, frame_count)

            if new_tracks:
                with self.count_lock:
                    self.final_count += len(new_tracks)
                print(f"Counted: {self.final_count}")

            counted_keys = [int(cy // 10) for _, cy, _, _ in zone_detections]

            marks = []
            for t in new_tracks:
                if self.FLOW_AXIS == "x":
                    marks.append((int(t.along), int(t.across)))
                else:
                    marks.append((int(t.across), int(t.along)))

            annot = {
                "detections": detections,
                "counted_keys": counted_keys,
                "counted_lengths": (counted_box_lengths
                                    if self.measure_length else None),
                "marks": marks,
            }

            now = time.time()
            self._det_fps = _smooth(
                self._det_fps, 1.0 / max(now - last_done, 1e-6), 0.2)
            last_done = now

            if live:
                # The display thread draws this onto the newest camera frame.
                with self._annot_lock:
                    self._annot = annot
            else:
                self._disp_fps = self._det_fps
                display_img = self._render(roi, annot)
                with self.display_lock:
                    self.display_frame = display_img
                    self.display_id += 1

            t_total += time.time() - loop_start
            n_stat += 1
            if DEBUG_MODE and time.time() - last_report >= 5:
                span = time.time() - last_report
                print(f"[stats] roi={roi_w}x{roi_h}  "
                      f"predict={t_pred / n_stat * 1000:.0f}ms  "
                      f"loop={t_total / n_stat * 1000:.0f}ms  "
                      f"detect_fps={n_stat / span:.1f}  "
                      f"display_fps={self._disp_fps:.0f}  "
                      f"camera_frames={self.camera.frame_id}")
                t_pred = t_total = 0.0
                n_stat = 0
                last_report = time.time()

            if not live:
                elapsed = time.time() - loop_start
                sleep_for = self.camera.file_frame_time - elapsed
                if sleep_for > 0:
                    time.sleep(sleep_for)

        tr = self.tracker
        print(f"Tracker stats: matched={tr.stat_matched} new={tr.stat_new} "
              f"suppressed_dup={tr.stat_dup}")

        if self._running:
            self.stop()