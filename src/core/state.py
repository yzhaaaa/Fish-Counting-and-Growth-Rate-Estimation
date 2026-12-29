import time
from typing import Optional
import threading
from src.models.count import FishCounter
from src.core.config import DISCONNECT_TIMEOUT


class LCDStateMachine:
    def __init__(self):
        self.state = "QR"
        self.count = 0
        self.last_api_call = time.time()
        self.running = False
        self.ignore_timeout = False

        self.current_task = "counting"
        self.sampled_data = []
        self.connected_client_ip = None

        self.counter: Optional[FishCounter] = None
        self._state_lock = threading.Lock()

    def update_api_call(self):
        self.last_api_call = time.time()

    def start_counting(self):
        if not self.counter:
            return
        self.current_task = "counting"
        success = self.counter.start(measure_length=False)
        if success:
            self.running = True
            with self._state_lock:
                self.state = "Starting"
            threading.Timer(1.0, self._set_active_task_state).start()

    def start_sampling(self):
        if not self.counter:
            return
        self.current_task = "sampling"
        self.sampled_data = []
        success = self.counter.start(measure_length=True)
        if success:
            self.running = True
            with self._state_lock:
                self.state = "Starting"
            threading.Timer(1.0, self._set_active_task_state).start()

    def _set_active_task_state(self):
        with self._state_lock:
            if self.state == "Starting":
                self.state = "Sampling" if self.current_task == "sampling" else "Counting"

    def stop_counting(self):
        if not self.counter or not self.running:
            return self.count

        self.running = False
        with self._state_lock:
            self.state = "Sending"

        snapshot = self.counter.final_count
        self.count = snapshot

        def _do_stop():
            if not self.counter:
                return
            final = self.counter.stop(keep_camera=False)
            self.count = final

        threading.Thread(target=_do_stop, daemon=True, name="stopper").start()
        return snapshot

    def stop_sampling(self):
        """Stops live sampling, collects per-fish lengths, and resets session memory."""
        if not self.counter:
            return [], 0

        self.running = False
        with self._state_lock:
            self.state = "Sending"

        final_count = self.counter.stop(keep_camera=False)
        estimations = self.counter.get_estimations()

        lengths = [
            item["length"]
            for item in estimations
            if isinstance(item.get("length"), (int, float))
        ]
        average_length = round(sum(lengths) / len(lengths), 2) if lengths else 0

        final_data = [
            {
                "count": final_count,
                "estimations": estimations,
            }
        ]

        # Reset device memory for the next task
        self.sampled_data = []
        self.count = 0
        self.counter.final_count = 0

        return final_data, average_length

    def set_sending(self):
        with self._state_lock:
            self.state = "Sending"

    def done(self):
        with self._state_lock:
            self.state = "Done"
        threading.Timer(2.0, self._back_to_connected).start()

    def _back_to_connected(self):
        with self._state_lock:
            if self.state == "Done":
                self.state = "Connected"

    def check_timeout(self):
        if self.ignore_timeout:
            return

        if self.state == "Connected" and (time.time() - self.last_api_call > DISCONNECT_TIMEOUT):
            with self._state_lock:
                self.state = "QR"
                self.connected_client_ip = None

            current_counter = self.counter
            if current_counter and current_counter._running:
                threading.Thread(target=current_counter.stop,
                                 daemon=True).start()

            self.running = False

    def disconnect(self):
        with self._state_lock:
            self.state = "Disconnected"
            self.ignore_timeout = False
            self.connected_client_ip = None

        self.running = False

        current_counter = self.counter
        if current_counter and current_counter._running:
            threading.Thread(target=current_counter.stop, daemon=True).start()

        threading.Timer(2.5, self._back_to_qr).start()

    def _back_to_qr(self):
        with self._state_lock:
            if self.state == "Disconnected":
                self.state = "QR"
                self.connected_client_ip = None

    def connected(self, client_ip=None):
        with self._state_lock:
            self.state = "Connected"
            self.ignore_timeout = False
            self.sampled_data = []
            self.current_task = "counting"
            self.connected_client_ip = client_ip

        self.running = False

        current_counter = self.counter
        if current_counter and current_counter._running:
            threading.Thread(target=current_counter.stop, daemon=True).start()

    def shutdown_resources(self):
        """Safely stops active threads and releases the camera hardware."""
        with self._state_lock:
            self.state = "Disconnected"
            self.connected_client_ip = None
        self.running = False

        if self.counter:
            self.counter.stop(keep_camera=False)