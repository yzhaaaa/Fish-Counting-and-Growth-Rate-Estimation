import time
from src.hardware.camera import CameraStreamer
from src.models.size import FishSizeEstimator
from src.core.config import SOURCE


def run_size_estimator():
    camera = CameraStreamer(SOURCE)
    sizer = FishSizeEstimator()

    if not camera.start():
        print('Camera failed to start.')
        return

    time.sleep(1.5)

    frame = None
    with camera.frame_lock:
        if camera.latest_frame is not None:
            frame = camera.latest_frame.copy()

    camera.stop()
    print('Camera stopped. Processing image...')

    if frame is not None:
        sizer.run(frame)
        print('Size and weight predicted')
    else:
        print('Error')


if __name__ == '__main__':
    run_size_estimator()
