import threading
import tkinter as tk
from src.ui.app import FishCounterUI
from src.api.routes import run_flask, lcd_state


if __name__ == "__main__":
    flask_thread = threading.Thread(target=run_flask, daemon=True)
    flask_thread.start()

    root = tk.Tk()
    ui = FishCounterUI(root, lcd_state)
    root.update_idletasks()
    root.deiconify()
    root.attributes("-fullscreen", True)  # Keeps the Fin-Ally UI full-screen on the display
    root.lift()
    root.focus_force()
    root.mainloop()
