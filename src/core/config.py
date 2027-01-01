DEBUG_MODE = True

# network config
HOTSPOT_SSID = "FinAlly_pi"
HOTSPOT_PASSWORD = "finally2k26"

# input source
# SOURCE = "data/input/vids/catfish5.mp4"
# SOURCE = r"C:\Users\My PC\Desktop\slide dataset\mp4\catfish3.mp4"
SOURCE = 0

# automatic disconnection duration due to inactivity
DISCONNECT_TIMEOUT = 600

# pre-trained models and inference configurations
# OBJECT_DETECTION_MODEL = 'models/object-detection_ncnn_model'
OBJECT_DETECTION_MODEL = 'models/obj-detection-640-ft1_ncnn_model'
OBJ_CONF = 0.3
OBJ_IMG_SZ = (448, 640)  # 320, 480, 640
OBJ_IOU = 0.5
OBJ_VERBOSE = False

# backup for size estimation
S_OBJECT_DETECTION_MODEL = 'models/object-detection.pt'
S_OBJ_CONF = 0.7
S_OBJ_IMG_SZ = 720  # 320, 480, 640, 720, 1280
S_OBJ_IOU = 0.5
S_OBJ_VERBOSE = False

# POSE_ESTIMATION_MODEL = 'models/pose.pt'
# POSE_ESTIMATION_MODEL = 'models/roboflow.pt'
# POSE_ESTIMATION_MODEL = 'models/yolov8n-pose.pt'
# POSE_ESTIMATION_MODEL = 'models/yolo11n-pose.pt'
POSE_ESTIMATION_MODEL = 'models/yolo26n-pose.pt'
POSE_CONF = 0.50
POSE_IMG_SZ = 1024  # try 640, 720, 1024
POSE_IOU = 0.5
POSE_VERBOSE = False

# REGRESSION_MODEL = 'models/linear_regression_model.pkl'
REGRESSION_MODEL = 'models/random_forest_model.pkl'
# REGRESSION_MODEL = 'models/xg_boost.json'

INTERCEPT_CONSTANT = 0.03050  # a (body shape)
ALLOMETRIC_EXPONENT = 3.050  # b (growth exponent)


# for calibration
# PIXELS_PER_CM = 865 / 7
# PIXELS_PER_CM = 392 / 7
# PIXELS_PER_CM = 25.4 / 475
PIXELS_PER_CM = 9.3875