from ultralytics import YOLO
YOLO("models/obj-detection-640-ft1.pt").export(format="ncnn", imgsz=(448, 640))
