import tkinter as tk
from tkinter import ttk, messagebox
import threading
import subprocess
import sys
import os

sys.path.insert(0, os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))


class Dashboard:

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Face Attendance System")
        self.root.geometry("520x320")
        self.root.resizable(False, False)
        self.root.configure(bg="#1a1a2e")
        self._build_ui()

    def _build_ui(self):
        title = tk.Label(
            self.root,
            text="Face Attendance System",
            font=("Helvetica", 18, "bold"),
            bg="#1a1a2e", fg="#e0e0e0")
        title.pack(pady=(30, 8))

        subtitle = tk.Label(
            self.root,
            text="Select an action to continue",
            font=("Helvetica", 10),
            bg="#1a1a2e", fg="#888888")
        subtitle.pack(pady=(0, 30))

        btn_frame = tk.Frame(
            self.root, bg="#1a1a2e")
        btn_frame.pack()

        buttons = [
            ("Run Tests",
             "Verify system components",
             "#0d47a1", "#90caf9",
             self._run_test),
            ("System Check",
             "Camera + gesture check",
             "#4a148c", "#ce93d8",
             self._run_check),
            ("Add Employee",
             "Register new face",
             "#1b5e20", "#a5d6a7",
             self._run_add),
            ("Attendance",
             "Mark IN / LEFT",
             "#e65100", "#ffcc80",
             self._run_attendance),
        ]

        for i, (title, subtitle, bg, fg, cmd) in \
                enumerate(buttons):
            r, c = divmod(i, 2)
            outer = tk.Frame(btn_frame,
                bg=bg, padx=2, pady=2)
            outer.grid(row=r, column=c,
                       padx=10, pady=10)
            btn = tk.Button(
                outer,
                text=f"{title}\n{subtitle}",
                font=("Helvetica", 11),
                bg=bg, fg=fg,
                activebackground=bg,
                activeforeground="#ffffff",
                width=18, height=3,
                relief="flat",
                cursor="hand2",
                command=cmd)
            btn.pack()

        self.status_var = tk.StringVar(
            value="Ready")
        status_bar = tk.Label(
            self.root,
            textvariable=self.status_var,
            font=("Helvetica", 9),
            bg="#111111", fg="#666666",
            anchor="w", padx=10)
        status_bar.pack(
            side="bottom", fill="x")

    def _set_status(self, msg: str,
                    color: str = "#666666"):
        self.status_var.set(msg)
        for w in self.root.winfo_children():
            if isinstance(w, tk.Label) and \
                    hasattr(w, '_is_status'):
                w.config(fg=color)

    def _run_test(self):
        from ui.screens import TestScreen
        TestScreen(self.root)

    def _run_check(self):
        from ui.screens import SystemCheckScreen
        SystemCheckScreen(self.root)

    def _run_add(self):
        from ui.screens import AddEmployeeScreen
        AddEmployeeScreen(self.root)

    def _run_attendance(self):
        from ui.screens import AttendanceScreen
        AttendanceScreen(self.root)

    def run(self):
        self.root.mainloop()
