import cv2


def rotate_sampling_frame(frame):
    return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    # return frame
