import numpy as np
from pathlib import Path
from ultralytics import YOLO
import cv2
from src.core.config import (
    S_OBJECT_DETECTION_MODEL,
    S_OBJ_CONF,
    S_OBJ_IMG_SZ,
    S_OBJ_IOU,
    S_OBJ_VERBOSE,
    POSE_ESTIMATION_MODEL,
    PIXELS_PER_CM,
    POSE_CONF,
    POSE_IMG_SZ,
    POSE_IOU,
    POSE_VERBOSE,
    INTERCEPT_CONSTANT,
    ALLOMETRIC_EXPONENT,
)
from src.models.weight import WeightPredictor
import math


# model = YOLO(POSE_ESTIMATION_MODEL)
model = YOLO(S_OBJECT_DETECTION_MODEL)


def _draw_measurement_text(image, lines, anchor):
    """Draw a scale-aware, vertically stacked text block near an image point."""
    image_height, image_width = image.shape[:2]
    minimum_dimension = min(image_height, image_width)
    font_scale = max(0.4, min(1.5, minimum_dimension / 700))
    thickness = max(1, round(font_scale * 2))
    margin = max(6, round(minimum_dimension * 0.02))
    line_gap = max(3, round(minimum_dimension * 0.01))

    text_sizes = [
        cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale, thickness)[0]
        for text, _ in lines
    ]
    block_width = max(width for width, _ in text_sizes)
    block_height = sum(height for _, height in text_sizes)
    block_height += line_gap * (len(lines) - 1)

    x = min(max(anchor[0] + margin, margin),
            max(margin, image_width - block_width - margin))
    y = anchor[1] - block_height // 2
    y = min(max(y, margin), max(margin, image_height - block_height - margin))

    for (text, color), (_, text_height) in zip(lines, text_sizes):
        cv2.putText(
            image, text, (x, y + text_height),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness
        )
        y += text_height + line_gap

# 
# class FishSizeEstimator:
#     def __init__(self) -> None:
#         self.fish_id_counter = 0
#         self.weight_predictor = WeightPredictor()

#     def run(self, image_input):
#         img = None
#         if image_input is None:
#             return [], None

#         if isinstance(image_input, str):
#             img = cv2.imread(image_input)
#             if img is None:
#                 return [], None
#         else:
#             img = image_input

#         api_results = []
#         display_img = None

#         if img is not None:
#             results = model(source=img, conf=POSE_CONF,
#                             imgsz=POSE_IMG_SZ, iou=POSE_IOU, verbose=POSE_VERBOSE)

#             for result in results:
#                 if result.keypoints is None:
#                     continue

#                 keypoints_tensor = result.keypoints.xy.cpu().numpy()
#                 keypoints_conf = result.keypoints.conf.cpu().numpy()

#                 for i, subject_kpts in enumerate(keypoints_tensor):
#                     self.fish_id_counter += 1
#                     if len(subject_kpts) < 4:
#                         continue

#                     head, tail, dorsal, abdomen = subject_kpts[
#                         0], subject_kpts[1], subject_kpts[2], subject_kpts[3]
#                     head_x, head_y = int(head[0]), int(head[1])
#                     tail_x, tail_y = int(tail[0]), int(tail[1])
#                     dorsal_x, dorsal_y = int(dorsal[0]), int(dorsal[1])
#                     abdomen_x, abdomen_y = int(abdomen[0]), int(abdomen[1])

#                     if (head_x, head_y) != (0, 0) and (tail_x, tail_y) != (0, 0) and (dorsal_x, dorsal_y) != (0, 0) and (abdomen_x, abdomen_y) != (0, 0):

#                         len_pixel_distance = math.hypot(
#                             tail_x - head_x, tail_y - head_y)
#                         real_length_cm = round(
#                             len_pixel_distance / PIXELS_PER_CM, 2)
#                         depth_pixel_distance = math.hypot(
#                             abdomen_x - dorsal_x, abdomen_y - dorsal_y)
#                         real_depth_cm = round(
#                             depth_pixel_distance / PIXELS_PER_CM, 2)
#                         # estimated_weight = self.weight_predictor.predict_weight(
#                         #     real_length_cm, real_depth_cm)
#                         estimated_weight = round(
#                             INTERCEPT_CONSTANT * (len_pixel_distance / PIXELS_PER_CM)**ALLOMETRIC_EXPONENT, 2)

#                         # ... (keep your math calculations above this the same) ...

#                         # 4. Draw keypoints and connecting line (LARGER)
#                         cv2.circle(img, (head_x, head_y), 4, (0, 255, 0), -1)
#                         cv2.circle(img, (tail_x, tail_y), 4, (0, 255, 0), -1)
#                         cv2.line(img, (head_x, head_y),
#                                  (tail_x, tail_y), (255, 0, 0), 2)

#                         # 5. Overlay measurement text with image-relative sizing.
#                         cv2.circle(img, (dorsal_x, dorsal_y),
#                                    4, (0, 0, 255), -1)
#                         cv2.circle(img, (abdomen_x, abdomen_y),
#                                    4, (0, 0, 255), -1)
#                         cv2.line(img, (dorsal_x, dorsal_y),
#                                  (abdomen_x, abdomen_y), (255, 0, 0), 2)

#                         mid_x, mid_y = (
#                             dorsal_x + abdomen_x) // 2, (dorsal_y + abdomen_y) // 2
#                         _draw_measurement_text(
#                             img,
#                             [
#                                 (f"Fish {self.fish_id_counter}",
#                                  (255, 255, 255)),
#                                 (f"TL: {real_length_cm:.2f}cm", (0, 255, 255)),
#                                 (f"D: {real_depth_cm:.2f}cm", (0, 255, 255)),
#                                 (f"W: {estimated_weight}g", (0, 255, 255)),
#                             ],
#                             (mid_x, mid_y),
#                         )

#                         # ... (keep your detections dictionary saving the same) ...

#                         detections = {
#                             'id': self.fish_id_counter,
#                             'length': real_length_cm,
#                             'depth': real_depth_cm,
#                             'estimated_weight': estimated_weight,
#                             'keypoints_confidence': {
#                                 'head': round(float(keypoints_conf[i][0]), 2),
#                                 'tail': round(float(keypoints_conf[i][1]), 2),
#                                 'dorsal': round(float(keypoints_conf[i][2]), 2),
#                                 'abdomen': round(float(keypoints_conf[i][3]), 2)
#                             }
#                         }
#                         api_results.append(detections)

#             # Convert the final drawn image to RGB for Tkinter
#             display_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
#             # display_img = cv2.resize(
#             #     rgb_display_img, (640, 640), interpolation=cv2.INTER_AREA)

#         # REVISION: Return the tuple containing both the data and the image
#         return api_results, display_img


class FishSizeEstimator:
    """Bounding-box version of FishSizeEstimator.

    Enable this class manually when OBJECT_DETECTION_MODEL points to an
    object-detection model. The longer bbox side is used as total length and
    the shorter side is used as depth.
    """

    def __init__(self) -> None:
        self.fish_id_counter = 0
        self.weight_predictor = WeightPredictor()

    def run(self, image_input):
        if image_input is None:
            return [], None

        if isinstance(image_input, str):
            img = cv2.imread(image_input)
            if img is None:
                return [], None
        else:
            img = image_input

        api_results = []
        results = model(
            source=img,
            conf=S_OBJ_CONF,
            imgsz=S_OBJ_IMG_SZ,
            iou=S_OBJ_IOU,
            verbose=S_OBJ_VERBOSE
        )

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            box_coordinates = boxes.xyxy.cpu().numpy()
            confidences = boxes.conf.cpu().numpy()
            class_ids = boxes.cls.cpu().numpy()

            for box_index, coordinates in enumerate(box_coordinates):
                self.fish_id_counter += 1
                xmin, ymin, xmax, ymax = map(int, coordinates)
                bbox_width = max(0, xmax - xmin)
                bbox_height = max(0, ymax - ymin)
                if bbox_width == 0 or bbox_height == 0:
                    continue

                length_pixels = max(bbox_width, bbox_height)
                depth_pixels = min(bbox_width, bbox_height)
                real_length_cm = round(length_pixels / PIXELS_PER_CM, 2)
                real_depth_cm = round(depth_pixels / PIXELS_PER_CM, 2)
                estimated_weight = self.weight_predictor.predict_weight(
                    real_length_cm, real_depth_cm)
                # estimated_weight = round(
                #     INTERCEPT_CONSTANT
                #     * (real_length_cm ** ALLOMETRIC_EXPONENT),
                #     2,
                # )

                cv2.rectangle(
                    img,
                    (xmin, ymin),
                    (xmax, ymax),
                    (0, 255, 0),
                    2,
                )
                _draw_measurement_text(
                    img,
                    [
                        (f"Fish {self.fish_id_counter}", (255, 255, 255)),
                        (f"TL: {real_length_cm:.2f}cm", (0, 255, 255)),
                        (f"D: {real_depth_cm:.2f}cm", (0, 255, 255)),
                        (f"W: {estimated_weight}g", (0, 255, 255)),
                    ],
                    ((xmin + xmax) // 2, (ymin + ymax) // 2),
                )

                api_results.append(
                    {
                        "id": self.fish_id_counter,
                        "length": real_length_cm,
                        "depth": real_depth_cm,
                        "estimated_weight": estimated_weight,
                        "confidence": round(float(confidences[box_index]), 2),
                        "class_id": int(class_ids[box_index]),
                        "bounding_box": {
                            "xmin": xmin,
                            "ymin": ymin,
                            "xmax": xmax,
                            "ymax": ymax,
                        },
                    }
                )

        display_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return api_results, display_img


#  ============================================================
# # for batch testing only
# class FishSizeEstimator:
#     def __init__(self, size_model, weight_model, model_key) -> None:
#         self.fish_id_counter = 0
#         self.model = YOLO(size_model)
#         self.weight_predictor = WeightPredictor(weight_model)
#         self.model_key = model_key

#     def run(self, image_input):
#         img = None
#         if image_input is None:
#             return [], None

#         if isinstance(image_input, str):
#             img = cv2.imread(image_input)
#             if img is None:
#                 return [], None
#         else:
#             img = image_input

#         api_results = []
#         display_img = None

#         if img is not None:
#             results = self.model(source=img, conf=POSE_CONF, imgsz=POSE_IMG_SZ)

#             for result in results:
#                 if result.keypoints is None:
#                     continue

#                 keypoints_tensor = result.keypoints.xy.cpu().numpy()
#                 keypoints_conf = result.keypoints.conf.cpu().numpy()

#                 for i, subject_kpts in enumerate(keypoints_tensor):
#                     self.fish_id_counter += 1
#                     if len(subject_kpts) < 4:
#                         continue

#                     head, tail, dorsal, abdomen = subject_kpts[
#                         0], subject_kpts[1], subject_kpts[2], subject_kpts[3]
#                     head_x, head_y = int(head[0]), int(head[1])
#                     tail_x, tail_y = int(tail[0]), int(tail[1])
#                     dorsal_x, dorsal_y = int(dorsal[0]), int(dorsal[1])
#                     abdomen_x, abdomen_y = int(abdomen[0]), int(abdomen[1])

#                     if (head_x, head_y) != (0, 0) and (tail_x, tail_y) != (0, 0) and (dorsal_x, dorsal_y) != (0, 0) and (abdomen_x, abdomen_y) != (0, 0):

#                         len_pixel_distance = math.hypot(
#                             tail_x - head_x, tail_y - head_y)
#                         real_length_cm = round(
#                             len_pixel_distance / PIXELS_PER_CM, 2)
#                         depth_pixel_distance = math.hypot(
#                             abdomen_x - dorsal_x, abdomen_y - dorsal_y)
#                         real_depth_cm = round(
#                             depth_pixel_distance / PIXELS_PER_CM, 2)
#                         estimated_weight = self.weight_predictor.predict_weight(
#                             real_length_cm, real_depth_cm, self.model_key)

#                         # ... (keep your math calculations above this the same) ...

#                         # 4. Draw keypoints and connecting line (LARGER)
#                         cv2.circle(img, (head_x, head_y), 4, (0, 255, 0), -1)
#                         cv2.circle(img, (tail_x, tail_y), 4, (0, 255, 0), -1)
#                         cv2.line(img, (head_x, head_y),
#                                  (tail_x, tail_y), (255, 0, 0), 2)

#                         # 5. Overlay measurement text (LARGER FONT & SPACING)
#                         mid_x, mid_y = (
#                             dorsal_x + abdomen_x) // 2, (dorsal_y + abdomen_y) // 2
#                         cv2.putText(
#                             img, f"TL: {real_length_cm:.2f}cm",
#                             (mid_x - 300, mid_y), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2
#                         )

#                         cv2.circle(img, (dorsal_x, dorsal_y),
#                                    4, (0, 0, 255), -1)
#                         cv2.circle(img, (abdomen_x, abdomen_y),
#                                    4, (0, 0, 255), -1)
#                         cv2.line(img, (dorsal_x, dorsal_y),
#                                  (abdomen_x, abdomen_y), (255, 0, 0), 2)

#                         mid_x, mid_y = (
#                             dorsal_x + abdomen_x) // 2, (dorsal_y + abdomen_y) // 2
#                         cv2.putText(
#                             img, f"D: {real_depth_cm:.2f}cm",
#                             (mid_x, mid_y), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2
#                         )

#                         cv2.putText(
#                             img, f'Fish {self.fish_id_counter}',
#                             (mid_x - 600, mid_y), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2
#                         )
#                         cv2.putText(
#                             img, f'W: {estimated_weight}g',
#                             (mid_x + 300, mid_y), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2
#                         )

#                         # ... (keep your detections dictionary saving the same) ...

#                         detections = {
#                             'id': self.fish_id_counter,
#                             'length': real_length_cm,
#                             'depth': real_depth_cm,
#                             'estimated_weight': estimated_weight,
#                             'keypoints_confidence': {
#                                 'head': round(float(keypoints_conf[i][0]), 2),
#                                 'tail': round(float(keypoints_conf[i][1]), 2),
#                                 'dorsal': round(float(keypoints_conf[i][2]), 2),
#                                 'abdomen': round(float(keypoints_conf[i][3]), 2)
#                             }
#                         }
#                         api_results.append(detections)

#             # Convert the final drawn image to RGB for Tkinter
#             # display_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
#             # cv2.imwrite()

#             # display_img = cv2.resize(
#             #     rgb_display_img, (640, 640), interpolation=cv2.INTER_AREA)

#         # REVISION: Return the tuple containing both the data and the image
#         return img


# output_paths = {
#     'pose': {
#         'lr': Path(r'C:\Users\My PC\Desktop\ruler\outputs\pose\lr'),
#         'rfr': Path(r'C:\Users\My PC\Desktop\ruler\outputs\pose\rfr'),
#         'xgb': Path(r'C:\Users\My PC\Desktop\ruler\outputs\pose\xgboost')
#     },
#     'v8n': {
#         'lr': Path(r'C:\Users\My PC\Desktop\ruler\outputs\v8n\lr'),
#         'rfr': Path(r'C:\Users\My PC\Desktop\ruler\outputs\v8n\rfr'),
#         'xgb': Path(r'C:\Users\My PC\Desktop\ruler\outputs\v8n\xgboost')
#     },
#     '11n': {
#         'lr': Path(r'C:\Users\My PC\Desktop\ruler\outputs\11n\lr'),
#         'rfr': Path(r'C:\Users\My PC\Desktop\ruler\outputs\11n\rfr'),
#         'xgb': Path(r'C:\Users\My PC\Desktop\ruler\outputs\11n\xgboost')
#     },
#     '26n': {
#         'lr': Path(r'C:\Users\My PC\Desktop\ruler\outputs\26n\lr'),
#         'rfr': Path(r'C:\Users\My PC\Desktop\ruler\outputs\26n\rfr'),
#         'xgb': Path(r'C:\Users\My PC\Desktop\ruler\outputs\26n\xgboost')
#     }
# }


# input_image_paths = [
#     r"C:\Users\My PC\Desktop\ruler\attached_ruler\1.png",
#     r"C:\Users\My PC\Desktop\ruler\attached_ruler\2.png",
#     r"C:\Users\My PC\Desktop\ruler\attached_ruler\3.png",
#     r"C:\Users\My PC\Desktop\ruler\attached_ruler\4.png",
#     r"C:\Users\My PC\Desktop\ruler\attached_ruler\5.png",
#     r"C:\Users\My PC\Desktop\ruler\attached_ruler\6.png",
#     r"C:\Users\My PC\Desktop\ruler\attached_ruler\7.png",
#     r"C:\Users\My PC\Desktop\ruler\attached_ruler\8.png",
#     r"C:\Users\My PC\Desktop\ruler\attached_ruler\9.png",
#     r"C:\Users\My PC\Desktop\ruler\attached_ruler\10.png",
#     r"C:\Users\My PC\Desktop\ruler\attached_ruler\11.png",
#     r"C:\Users\My PC\Desktop\ruler\attached_ruler\12.png",
#     r"C:\Users\My PC\Desktop\ruler\attached_ruler\13.png",
#     r"C:\Users\My PC\Desktop\ruler\attached_ruler\14.png",
#     r"C:\Users\My PC\Desktop\ruler\attached_ruler\15.png",
#     r"C:\Users\My PC\Desktop\ruler\attached_ruler\16.png",
#     r"C:\Users\My PC\Desktop\ruler\attached_ruler\17.png",
#     r"C:\Users\My PC\Desktop\ruler\attached_ruler\18.png",
#     r"C:\Users\My PC\Desktop\ruler\attached_ruler\19.png",
#     r"C:\Users\My PC\Desktop\ruler\attached_ruler\20.png",
#     r"C:\Users\My PC\Desktop\ruler\attached_ruler\21.png",
#     r"C:\Users\My PC\Desktop\ruler\attached_ruler\22.png",
#     r"C:\Users\My PC\Desktop\ruler\attached_ruler\23.png",
# ]

# pose_models = {
#     'pose': 'models/pose.pt',
#     'v8n': 'models/yolov8n-pose.pt',
#     '11n': 'models/yolo11n-pose.pt',
#     '26n': 'models/yolo26n-pose.pt'
# }


# regression_models = {
#     'lr': 'models/linear_regression_model.pkl',
#     'rfr': 'models/random_forest_model.pkl',
#     'xgb': 'models/xg_boost.json'
# }


# for pkey, pose_model in pose_models.items():
#     for rkey, regression_model in regression_models.items():
#         sizer = FishSizeEstimator(
#             pose_model, regression_model, rkey)

#         image_count = 0
#         for input_image in input_image_paths:
#             image_count += 1

#             annotated_image = sizer.run(input_image)

#             outputh_path = output_paths[pkey][rkey]
#             image_name = f'{image_count}.png'
#             full_path = outputh_path / image_name

#             success = cv2.imwrite(
#                 str(full_path), annotated_image)  # type: ignore
#             if not success:
#                 print(f'Failed to save the image on {str(full_path)}')

#     print('Done')
