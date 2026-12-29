from PIL import Image, ImageTk
import tkinter as tk
from tkinter import font as tkfont
from src.core.config import HOTSPOT_SSID, HOTSPOT_PASSWORD


class FishCounterUI:
    def __init__(self, root, state_machine):
        self.root = root
        self.state_machine = state_machine
        self.root.title("Fin-Ally")
        self.root.attributes("-fullscreen", True)
        self.root.configure(bg="#1391f9")

        main = tk.Frame(root, bg="#f5f7fa")
        main.pack(fill="both", expand=True, padx=40, pady=40)

        # ---- Left panel: connection instructions ----
        left = tk.Frame(main, bg="white", relief="flat", width=700)
        left.pack_propagate(False)
        left.pack(side="left", fill="both", expand=True, padx=(0, 20))

        # ---- Right panel: live feed + status ----
        right = tk.Frame(main, bg="white", relief="flat", width=800)
        right.pack_propagate(False)
        right.pack(side="right", fill="both", expand=True, padx=(20, 0))

        tk.Label(left, text="Fin-Ally",
                 font=tkfont.Font(family="Segoe UI", size=36, weight="bold"),
                 bg="white", fg="#2c3e50"
                 ).pack(anchor="w", pady=(30, 5), padx=30)

        tk.Label(left, text="Fish Counting and Growth Rate Estimation Device",
                 font=tkfont.Font(family="Segoe UI", size=18),
                 bg="white", fg="#7f8c8d"
                 ).pack(anchor="w", padx=30, pady=(0, 30))

        steps = [
            ("1", "Launch the Fin-Ally App."),
            ("2", "Navigate to Device and select Add Device."),
            ("3", "Connect using the hotspot credentials below:"),
            ("4", "Select a Task."),
        ]
        for num, text in steps:
            row = tk.Frame(left, bg="white")
            row.pack(anchor="w", pady=14, padx=30)
            if num:
                tk.Label(row, text=num,
                         font=tkfont.Font(family="Segoe UI",
                                          size=16, weight="bold"),
                         bg="#1391f9", fg="white", width=3, height=1
                         ).pack(side="left", padx=(0, 15))
            tk.Label(row, text=text,
                     font=tkfont.Font(family="Segoe UI", size=14),
                     bg="white", fg="#2c3e50", wraplength=420, justify="left"
                     ).pack(side="left")

            if num == "3":
                creds_frame = tk.Frame(left, bg="#ecf0f1", padx=15, pady=10)
                creds_frame.pack(anchor="w", padx=(88, 30), pady=(0, 10))
                tk.Label(creds_frame,
                         text=f"SSID: {HOTSPOT_SSID}\nPassword: {HOTSPOT_PASSWORD}",
                         font=tkfont.Font(family="Courier New",
                                          size=14, weight="bold"),
                         bg="#ecf0f1", fg="#1391f9", justify="left"
                         ).pack(anchor="w")

        # Right panel layout
        tk.Label(right, text="Display",
                 font=tkfont.Font(family="Segoe UI", size=24, weight="bold"),
                 bg="white", fg="#2c3e50"
                 ).pack(pady=(20, 10))

        border_frame = tk.Frame(right, bg="#1391f9")
        border_frame.pack(fill="both", expand=True, padx=30, pady=(0, 10))
        display_panel = tk.Frame(border_frame, bg="white", bd=1)
        display_panel.pack(fill="both", expand=True, padx=1, pady=1)

        self.status_label = tk.Label(display_panel, text="",
                                     font=tkfont.Font(
                                         family="Segoe UI", size=26, weight="bold"),
                                     bg="white", fg="#2c3e50")
        self.status_label.pack(pady=(15, 5))

        self.count_label = tk.Label(display_panel, text="",
                                    font=tkfont.Font(
                                        family="Segoe UI", size=40, weight="bold"),
                                    bg="white", fg="#27ae60")
        self.count_label.pack(pady=(0, 10))

        self.camera_label = tk.Label(display_panel, bg="black")
        self.camera_label.pack(fill="both", expand=True, padx=10, pady=(0, 15))
        self._current_photo = None
        self._last_display_id = -1

        self.update_ui()
        self.update_camera()
        self.root.bind("<Escape>", lambda e: self.root.attributes(
            "-fullscreen", False))

    def update_camera(self):
        state = self.state_machine.state
        counter = self.state_machine.counter
        active = (state in ["Counting", "Sampling"]
                  and counter is not None and counter._running)

        if active:
            with counter.display_lock:
                frame = counter.display_frame
                fid = counter.display_id
                rgb = frame.copy() if frame is not None else None

            # Only redraw when the processor has published a NEW frame.
            if rgb is not None and fid != self._last_display_id:
                self._last_display_id = fid
                lw = self.camera_label.winfo_width()
                lh = self.camera_label.winfo_height()
                if lw > 1 and lh > 1:
                    pil_img = Image.fromarray(rgb).resize(
                        (lw, lh), Image.BILINEAR)  # type: ignore
                else:
                    pil_img = Image.fromarray(rgb)
                self._current_photo = ImageTk.PhotoImage(pil_img)
                self.camera_label.config(image=self._current_photo)
        else:
            if self._current_photo is not None:
                self.camera_label.config(image="")
                self._current_photo = None
            self._last_display_id = -1

        self.root.after(33, self.update_camera)

    def update_ui(self):
        state = self.state_machine.state

        if state in ["Counting", "Sampling"] and self.state_machine.counter:
            live_count = self.state_machine.counter.final_count
            self.state_machine.count = live_count
        else:
            live_count = self.state_machine.count

        show_count = False

        if state == "QR":
            self.status_label.config(
                text="Waiting for connection...", fg="#8d8d8d")

        elif state == "Connected":
            self.status_label.config(text="Device Connected", fg="#27ae60")
            self.count_label.config(text="Select a Task to Start", font=tkfont.Font(
                family="Segoe UI", size=28, weight="bold"), fg="#2c3e50")
            show_count = True

        elif state == "Disconnected":
            self.status_label.config(text="Disconnected", fg="#e82a43")

        elif state == "Starting":
            self.status_label.config(text="Starting...", fg="#e67e22")

        elif state == "Counting":
            self.status_label.config(text="Counting Fish", fg="#2c3e50")
            self.count_label.config(text=str(live_count), font=tkfont.Font(
                family="Segoe UI", size=70, weight="bold"), fg="#1391f9")
            show_count = True

        elif state == "Sampling":
            self.status_label.config(text="Sampling Fish", fg="#8e44ad")
            self.count_label.config(text=str(live_count), font=tkfont.Font(
                family="Segoe UI", size=70, weight="bold"), fg="#8e44ad")
            show_count = True

        elif state == "Sending":
            self.status_label.config(text="Sending Data to App", fg="#e67e22")

        elif state == "Done":
            if self.state_machine.current_task == "sampling":
                self.status_label.config(
                    text="Sampling Completed", fg="#27ae60")
            else:
                self.status_label.config(
                    text="Counting Completed", fg="#27ae60")

        if show_count:
            if not self.count_label.winfo_manager():
                self.count_label.pack(pady=(0, 10), before=self.camera_label)
        else:
            if self.count_label.winfo_manager():
                self.count_label.pack_forget()

        self.state_machine.check_timeout()
        self.root.after(200, self.update_ui)