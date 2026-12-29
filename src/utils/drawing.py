import cv2


class FrameAnnotator:
    @staticmethod
    def draw_tracking_ui(
        roi,
        detections,
        zone_left,
        zone_right,
        roi_h,
        counted_keys,
        counted_lengths=None,
    ):
        """Draws bounding boxes, counting zones, and lengths for counted fish only."""

        # Draw the counting zone boundaries
        cv2.line(roi, (zone_left, 0), (zone_left, roi_h), (255, 0, 0), 2)
        cv2.line(roi, (zone_right, 0), (zone_right, roi_h), (255, 0, 0), 2)

        for idx, box in enumerate(detections):
            x1, y1, x2, y2 = map(int, box[:4])
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            # Default tracking box
            cv2.rectangle(roi, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(roi, (center_x, center_y), 4, (0, 0, 255), -1)

            # Highlight if inside the zone
            key = int(center_y // 10)
            if key in counted_keys:
                cv2.rectangle(roi, (x1, y1), (x2, y2), (0, 255, 255), 3)

            # Draw length only for counted fish during sampling
            if counted_lengths is not None and idx in counted_lengths:
                label = f"{counted_lengths[idx]:.2f} cm"
                text_y = max(18, y1 - 8)
                cv2.putText(
                    roi,
                    label,
                    (x1, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2,
                )

        # Convert to RGB for Tkinter
        rgb_frame = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        return rgb_frame