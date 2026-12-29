from textwrap import indent
import json

from ultralytics import YOLO
import cv2

model = YOLO('models/object-detection.pt')
img_path = 'data/input/images/m6.png'

img = cv2.imread(img_path)

results = model.predict(source=img_path, conf=0.5, imgsz=640)

# Initialize your structured data dictionary for the JSON file
json_data = {
    "image_source": img_path,
    "detections": []
}

# m4-resize
# ref_len = 9 / 568
# ref_height = 13 / 369

# m6
ref_len = 6 / 530
ref_height = 13 / 369

# m7
# ref_len = 6 / 530
# ref_height = 13 / 369

# 2. Iterate through detections and map numbers
for result in results:
    class_names = result.names
    boxes = result.boxes

    # Counter using enumerate (starts at 1)
    for index, box in enumerate(boxes, start=1):  # type: ignore
        xyxy = box.xyxy[0].tolist()  # [xmin, ymin, xmax, ymax]
        xywhn = box.xywhn[0].tolist()
        class_name = class_names[int(box.cls)]
        confidence = float(box.conf)

        # Create the synchronized label string (e.g., "fish 1", "person 2")
        synced_label = f"{class_name} {index}"

        xmin, ymin, xmax, ymax = xyxy

        pixel_width = xmax - xmin
        pixel_height = ymax - ymin
        actual_width = round(pixel_width * ref_len, 2)
        actual_height = round(pixel_height * ref_height, 2)
        length = f'Length: {actual_width}cm'
        depth = f'Depth: {actual_height}cm'

        # 3. Add details to JSON structure
        detection_entry = {
            "label_id": synced_label,       # Matches image visual text
            "class_name": class_name,
            "sequence_number": index,
            "confidence": round(confidence, 2),
            "bounding_box": {
                "xmin": int(xyxy[0]),
                "ymin": int(xyxy[1]),
                "xmax": int(xyxy[2]),
                "ymax": int(xyxy[3])
            },
            'bounding_box2': {
                'x': xywhn[0],
                'y': xywhn[1],
                'width': xywhn[2],
                'height': xywhn[3]
            },
            'pixel width': pixel_width,
            'pixel height': pixel_height,
            'actual width': actual_width,
            'actual height': actual_height
        }
        json_data["detections"].append(detection_entry)

        # 4. Draw on the image using the EXACT same label
        xmin, ymin, xmax, ymax = map(int, xyxy)

        # Draw bounding box
        cv2.rectangle(img, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)

        # Draw the synchronized label (e.g., "fish 1")
        cv2.putText(img, synced_label, (xmin, ymin - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.putText(img, length, (xmin, ymin - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.putText(img, depth, (xmax + 5, ymax - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow('Detection', img)

    if cv2.waitKey(0) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()

# 5. Save the output image
cv2.imwrite(f"outputs/{img_path[5:]}", img)

# 6. Save the synchronized JSON file
with open(f"data/{img_path[5:-4]}detections_output.json", "w") as json_file:
    json.dump(json_data, json_file, indent=4)

print("Process complete! Image and JSON file are fully synchronized.")
