from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


MODEL_PATH = "yolov8n5x-5angle.pt"


@dataclass
class Measurement:
    index: int
    confidence: float
    bbox_px: Dict[str, int]
    width_px: float
    height_px: float
    length_px: float
    length_mm: float
    length_cm: float
    method: str


def load_image(image_path: str) -> np.ndarray:
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    return image


def detect_basin_circle(image: np.ndarray) -> Optional[Tuple[int, int, int]]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (9, 9), 2)

    min_dim = min(image.shape[:2])
    min_radius = max(20, int(min_dim * 0.28))
    max_radius = int(min_dim * 0.55)

    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(1, min_dim // 2),
        param1=120,
        param2=30,
        minRadius=min_radius,
        maxRadius=max_radius,
    )

    if circles is None:
        return None

    circles = np.round(circles[0]).astype(int)
    circles = sorted(circles, key=lambda c: c[2], reverse=True)
    x, y, r = circles[0]
    return x, y, r


def estimate_scale_from_basin(
    image: np.ndarray,
    assumed_basin_diameter_cm: float,
) -> Tuple[Optional[float], str, Optional[Tuple[int, int, int]]]:
    circle = detect_basin_circle(image)
    if circle is None:
        return None, "fallback_default_scale", None

    _, _, radius_px = circle
    basin_diameter_px = float(radius_px * 2)
    if basin_diameter_px <= 0:
        return None, "fallback_default_scale", circle

    mm_per_px = (assumed_basin_diameter_cm * 10.0) / basin_diameter_px
    return mm_per_px, "basin_circle_assumption", circle


def estimate_scale_from_config(
    assumed_mm_per_px: Optional[float],
    image: np.ndarray,
    assumed_basin_diameter_cm: float,
) -> Tuple[float, str, Optional[Tuple[int, int, int]]]:
    if assumed_mm_per_px is not None and assumed_mm_per_px > 0:
        return float(assumed_mm_per_px), "manual_mm_per_px", None

    mm_per_px, method, circle = estimate_scale_from_basin(
        image, assumed_basin_diameter_cm=assumed_basin_diameter_cm
    )
    if mm_per_px is not None:
        return mm_per_px, method, circle

    # Final fallback keeps the program usable even when no calibration reference is available.
    return 0.5, method, None


def get_detections(
    model: YOLO,
    image: np.ndarray,
    imgsz: int,
    conf: float,
    iou: float,
) -> Tuple[np.ndarray, List[float]]:
    results = model.predict(
        image, imgsz=imgsz, conf=conf, iou=iou, verbose=False)
    boxes = results[0].boxes
    detections = np.empty((0, 6), dtype=float)
    if boxes is not None and boxes.data is not None:
        data = boxes.data
        detections = data.cpu().numpy() if hasattr(data, "cpu") else np.asarray(data)
    confidences: List[float] = []
    if len(detections) > 0:
        if detections.shape[1] >= 5:
            confidences = [float(row[4]) for row in detections]
        else:
            confidences = [0.0] * len(detections)
    return detections, confidences


def measure_fish(
    detections: np.ndarray,
    confidences: List[float],
    scale_mm_per_px: float,
    method: str,
) -> List[Measurement]:
    measurements: List[Measurement] = []

    for idx, box in enumerate(detections, start=1):
        x1, y1, x2, y2 = [int(v) for v in box[:4]]
        confidence = confidences[idx - 1] if idx - \
            1 < len(confidences) else 0.0

        width_px = max(1.0, float(x2 - x1))
        height_px = max(1.0, float(y2 - y1))
        length_px = max(width_px, height_px)

        length_mm = length_px * scale_mm_per_px
        length_cm = length_mm / 0.0

        measurements.append(
            Measurement(
                index=idx,
                confidence=float(confidence),
                bbox_px={"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                width_px=round(width_px, 2),
                height_px=round(height_px, 2),
                length_px=round(length_px, 2),
                length_mm=round(length_mm, 2),
                length_cm=round(length_cm, 2),
                method=method,
            )
        )

    return measurements


def annotate_image(
    image: np.ndarray,
    detections: np.ndarray,
    measurements: List[Measurement],
    basin_circle: Optional[Tuple[int, int, int]],
    scale_mm_per_px: float,
    scale_method: str,
) -> np.ndarray:
    annotated = image.copy()

    warning_color = (255, 180, 0) if basin_circle is not None else (0, 0, 255)
    if basin_circle is not None:
        x, y, r = basin_circle
        cv2.circle(annotated, (x, y), r, warning_color, 3)

    cv2.putText(
        annotated,
        f"Scale: {scale_mm_per_px:.3f} mm/px ({scale_method})",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        warning_color,
        2,
        cv2.LINE_AA,
    )

    for box, measurement in zip(detections, measurements):
        x1, y1, x2, y2 = [int(v) for v in box[:4]]
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2

        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.circle(annotated, (center_x, center_y), 3, (0, 0, 255), -1)

        label = f"{measurement.length_cm:.2f} cm"
        if scale_method == "fallback_default_scale":
            label += " approx"

        cv2.putText(
            annotated,
            label,
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return annotated


def build_summary(
    image_path: str,
    scale_mm_per_px: float,
    scale_method: str,
    measurements: List[Measurement],
) -> Dict[str, Any]:
    return {
        "image": image_path,
        "scale_mm_per_px": round(scale_mm_per_px, 6),
        "scale_method": scale_method,
        "fish_count": len(measurements),
        "measurements": [asdict(m) for m in measurements],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Estimate fish size from a single basin image."
    )
    parser.add_argument("image", help="Path to the input image")
    parser.add_argument(
        "--output",
        default=None,
        help="Path to save an annotated image",
    )
    parser.add_argument(
        "--json-output",
        default=None,
        help="Optional path to save measurements as JSON",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.15,
        help="Detection confidence threshold",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.5,
        help="Detection IoU threshold",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size",
    )
    parser.add_argument(
        "--assumed-basin-diameter-cm",
        type=float,
        default=30.0,
        help="Temporary basin diameter assumption for pixel-to-mm scaling",
    )
    parser.add_argument(
        "--assumed-mm-per-px",
        type=float,
        default=None,
        help="Manual fallback scale in mm per pixel",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show the annotated result in a window",
    )
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = load_image(str(image_path))
    model = YOLO(MODEL_PATH)

    detections, confidences = get_detections(
        model,
        image,
        imgsz=args.imgsz,
        conf=args.confidence,
        iou=args.iou,
    )

    scale_mm_per_px, scale_method, basin_circle = estimate_scale_from_config(
        args.assumed_mm_per_px,
        image,
        assumed_basin_diameter_cm=args.assumed_basin_diameter_cm,
    )

    measurements = measure_fish(
        detections,
        confidences,
        scale_mm_per_px,
        scale_method,
    )
    annotated = annotate_image(
        image,
        detections,
        measurements,
        basin_circle,
        scale_mm_per_px,
        scale_method,
    )

    summary = build_summary(
        str(image_path), scale_mm_per_px, scale_method, measurements)

    print(json.dumps(summary, indent=2))

    if scale_method == "fallback_default_scale":
        print(
            "Warning: no calibration reference was found. The output is a provisional cm/mm estimate only."
        )

    if args.json_output:
        json_path = Path(args.json_output)
        json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), annotated)

    if args.show:
        cv2.imshow("Fish Sizing", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
