import os
import sys
import subprocess
import threading
from flask import Flask, jsonify, request
from src.models.count import FishCounter
from src.core.state import LCDStateMachine
from src.core.config import SOURCE

app = Flask(__name__)
lcd_state = LCDStateMachine()
counter = FishCounter(source=SOURCE)
lcd_state.counter = counter

app.json.sort_keys = False  # type: ignore


@app.before_request
def before_request():
    lcd_state.update_api_call()


@app.route("/connect", methods=["POST"])
def connect():
    client_ip = request.remote_addr

    if lcd_state.state not in ["QR", "Disconnected"]:
        if lcd_state.connected_client_ip and lcd_state.connected_client_ip != client_ip:
            return jsonify({
                "error": "Device is currently in use by another user.",
                "state": lcd_state.state
            }), 403

    lcd_state.connected(client_ip)
    return jsonify({"status": "connected"}), 200


@app.route("/finish", methods=["POST"])
def finish():
    lcd_state.disconnect()
    return jsonify({"status": "disconnected"}), 200


@app.route("/status", methods=["GET"])
def status():
    return jsonify({"state": lcd_state.state, "count": lcd_state.count})


@app.route("/pause", methods=["POST"])
def pause():
    lcd_state.ignore_timeout = True
    return jsonify({"status": "timeout paused"}), 200


@app.route("/start_count", methods=["POST"])
def start_count():
    if lcd_state.state not in ["Connected", "Done"]:
        return jsonify({"error": "not ready", "state": lcd_state.state}), 409

    lcd_state.start_counting()
    return jsonify({"status": "counting started"}), 200


@app.route("/stop_counting", methods=["POST"])
def stop_counting():
    if lcd_state.state not in ["Counting", "Starting"]:
        return jsonify({"error": "not counting", "state": lcd_state.state}), 400

    snapshot = lcd_state.stop_counting()
    threading.Timer(3.5, lcd_state.done).start()
    return jsonify({"status": "success", "count": snapshot}), 200


@app.route("/start_sampling", methods=["POST"])
def start_sampling():
    if lcd_state.state not in ["Connected", "Done"]:
        return jsonify({"error": "not ready", "state": lcd_state.state}), 409

    lcd_state.start_sampling()
    return jsonify({"status": "sampling started"}), 200


@app.route("/stop_sampling", methods=["POST"])
def stop_sampling():
    if lcd_state.state not in ["Sampling", "Starting"]:
        return jsonify({"error": "not sampling", "state": lcd_state.state}), 400

    final_data, average_length = lcd_state.stop_sampling()
    threading.Timer(3.5, lcd_state.done).start()

    return jsonify({
        "status": "success",
        "data": final_data,
        "average_length": average_length
    }), 200


def _is_authorized_client(client_ip: str | None) -> bool:
    if lcd_state.state in ["QR", "Disconnected"] or not lcd_state.connected_client_ip:
        return True
    return lcd_state.connected_client_ip == client_ip


@app.route("/shutdown", methods=["POST"])
def shutdown_device():
    if not _is_authorized_client(request.remote_addr):
        return jsonify({"error": "Device is currently in use by another user."}), 403

    def _perform_shutdown():
        lcd_state.shutdown_resources()
        if sys.platform.startswith("linux"):
            subprocess.run(["sudo", "shutdown", "-h", "now"], check=False)
        os._exit(0)

    threading.Timer(1.5, _perform_shutdown).start()
    return jsonify({"status": "success", "message": "Terminating program and shutting down Raspberry Pi..."}), 200


@app.route("/reboot", methods=["POST"])
def reboot_device():
    if not _is_authorized_client(request.remote_addr):
        return jsonify({"error": "Device is currently in use by another user."}), 403

    def _perform_reboot():
        lcd_state.shutdown_resources()
        if sys.platform.startswith("linux"):
            subprocess.run(["sudo", "shutdown", "-r", "now"], check=False)
        os._exit(0)

    threading.Timer(1.5, _perform_reboot).start()
    return jsonify({"status": "success", "message": "Terminating program and rebooting Raspberry Pi..."}), 200


@app.route("/restart", methods=["POST"])
def restart_program():
    if not _is_authorized_client(request.remote_addr):
        return jsonify({"error": "Device is currently in use by another user."}), 403

    def _perform_restart():
        lcd_state.shutdown_resources()

        if sys.platform.startswith("linux"):
            result = subprocess.run(
                ["sudo", "systemctl", "restart", "fin-ally.service"],
                check=False
            )
            if result.returncode == 0:
                return

        os.execv(sys.executable, [sys.executable] + sys.argv)

    threading.Timer(1.0, _perform_restart).start()
    return jsonify({"status": "success", "message": "Restarting Fin-Ally program..."}), 200


def run_flask():
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)