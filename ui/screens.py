import tkinter as tk
from tkinter import ttk, messagebox
import threading
import time
import os
import sys


# ─────────────────────────────────────────────
# CLASS 1: TestScreen
# ─────────────────────────────────────────────

class TestScreen:

    def __init__(self, parent):
        self.win = tk.Toplevel(parent)
        self.win.title("System Tests")
        self.win.geometry("420x380")
        self.win.configure(bg="#1a1a2e")
        self.win.grab_set()
        self._build_ui()
        threading.Thread(
            target=self._run_tests,
            daemon=True).start()

    def _build_ui(self):
        tk.Label(self.win, text="Running Tests...",
            font=("Helvetica", 14, "bold"),
            bg="#1a1a2e", fg="#e0e0e0").pack(pady=15)

        self.results_frame = tk.Frame(
            self.win, bg="#1a1a2e")
        self.results_frame.pack(
            fill="both", expand=True, padx=20)

        self.summary_label = tk.Label(
            self.win, text="",
            font=("Helvetica", 12, "bold"),
            bg="#1a1a2e", fg="#888888")
        self.summary_label.pack(pady=10)

        tk.Button(self.win, text="Close",
            bg="#333", fg="#ccc",
            relief="flat", cursor="hand2",
            command=self.win.destroy
        ).pack(pady=10)

    def _add_result(self, name: str,
                    passed: bool, detail: str = ""):
        """Add a test result row to the UI."""
        row = tk.Frame(
            self.results_frame, bg="#1a1a2e")
        row.pack(fill="x", pady=2)

        icon = "PASS" if passed else "FAIL"
        icon_color = "#4caf50" if passed else "#f44336"
        tk.Label(row, text=icon,
            font=("Helvetica", 9, "bold"),
            bg="#1a1a2e", fg=icon_color,
            width=5).pack(side="left")
        tk.Label(row, text=name,
            font=("Helvetica", 10),
            bg="#1a1a2e", fg="#cccccc",
            anchor="w").pack(
                side="left", fill="x", expand=True)
        if detail:
            tk.Label(row, text=detail,
                font=("Helvetica", 9),
                bg="#1a1a2e",
                fg="#888888").pack(side="right")

    def _run_tests(self):
        """Run all tests in background thread."""
        results = []

        def test(name, fn):
            try:
                result = fn()
                self.win.after(0, self._add_result,
                    name, True, str(result))
                results.append(True)
            except Exception as e:
                self.win.after(0, self._add_result,
                    name, False, str(e)[:40])
                results.append(False)

        # Test 1: Config
        def t1():
            import config
            assert hasattr(config,
                'EAR_BLINK_THRESHOLD')
            return f"EAR={config.EAR_BLINK_THRESHOLD}"
        test("Config loaded", t1)
        time.sleep(0.3)

        # Test 2: EAR math
        def t2():
            import numpy as np
            from utils.ear import compute_ear
            eye = np.array([[0, 0], [1, 2], [2, 2],
                [3, 0], [2, -1], [1, -1]], float)
            ear = compute_ear(eye)
            assert 0 < ear < 2
            return f"EAR={ear:.3f}"
        test("EAR calculation", t2)
        time.sleep(0.3)

        # Test 3: Face model import
        def t3():
            from models.face_model import detect_faces
            return "OK"
        test("Face model import", t3)
        time.sleep(0.3)

        # Test 4: Eye model import
        def t4():
            from models.eye_model import FaceMeshModel
            return "OK"
        test("Eye model import", t4)
        time.sleep(0.3)

        # Test 5: State machine
        def t5():
            from core.state_machine import (
                AuthStateMachine, State)
            sm = AuthStateMachine()
            sm.transition(State.FACE_VERIFIED)
            assert sm.get_state() == State.FACE_VERIFIED
            return "OK"
        test("State machine", t5)
        time.sleep(0.3)

        # Test 6: Employee service
        def t6():
            from services.employee import load_employees
            data = load_employees()
            return f"{len(data)} employees"
        test("Employee DB", t6)
        time.sleep(0.3)

        # Test 7: Attendance file
        def t7():
            from services.attendance import (
                init_attendance_file)
            init_attendance_file()
            return "OK"
        test("Attendance file", t7)
        time.sleep(0.3)

        # Summary
        passed = sum(results)
        total = len(results)
        all_ok = passed == total
        color = "#4caf50" if all_ok else "#f44336"
        msg = (f"All {total} tests passed!"
               if all_ok else
               f"{passed}/{total} passed")
        self.win.after(0,
            lambda: self.summary_label.config(
                text=msg, fg=color))


# ─────────────────────────────────────────────
# CLASS 2: SystemCheckScreen
# ─────────────────────────────────────────────

class SystemCheckScreen:

    def __init__(self, parent):
        self.win = tk.Toplevel(parent)
        self.win.title("System Check")
        self.win.geometry("380x260")
        self.win.configure(bg="#1a1a2e")
        self.win.grab_set()
        self._build_ui()
        threading.Thread(
            target=self._run,
            daemon=True).start()

    def _build_ui(self):
        tk.Label(self.win,
            text="System Check",
            font=("Helvetica", 14, "bold"),
            bg="#1a1a2e", fg="#e0e0e0"
        ).pack(pady=20)

        self.status = tk.Label(self.win,
            text="Opening camera...",
            font=("Helvetica", 11),
            bg="#1a1a2e", fg="#aaaaaa")
        self.status.pack(pady=10)

        self.detail = tk.Label(self.win,
            text="Camera -> Thumbs Up -> Blink",
            font=("Helvetica", 9),
            bg="#1a1a2e", fg="#666666")
        self.detail.pack()

        self.result_label = tk.Label(self.win,
            text="", font=("Helvetica", 13, "bold"),
            bg="#1a1a2e", fg="#888888")
        self.result_label.pack(pady=20)

        tk.Button(self.win, text="Close",
            bg="#333", fg="#ccc",
            relief="flat", cursor="hand2",
            command=self.win.destroy
        ).pack(pady=5)

    def _run(self):
        try:
            from core.system_check import SystemCheck
            checker = SystemCheck()
            passed = checker.run()
            if passed:
                self.win.after(0, lambda:
                    self.result_label.config(
                        text="All systems OK",
                        fg="#4caf50"))
                self.win.after(0, lambda:
                    self.status.config(
                        text="Check complete"))
            else:
                self.win.after(0, lambda:
                    self.result_label.config(
                        text="Check cancelled",
                        fg="#f44336"))
        except Exception as e:
            self.win.after(0, lambda:
                self.result_label.config(
                    text=f"Error: {str(e)[:40]}",
                    fg="#f44336"))


# ─────────────────────────────────────────────
# CLASS 3: AddEmployeeScreen
# ─────────────────────────────────────────────

class AddEmployeeScreen:

    def __init__(self, parent):
        self.win = tk.Toplevel(parent)
        self.win.title("Add Employee")
        self.win.geometry("400x340")
        self.win.configure(bg="#1a1a2e")
        self.win.grab_set()
        self._build_ui()

    def _build_ui(self):
        tk.Label(self.win,
            text="Add New Employee",
            font=("Helvetica", 14, "bold"),
            bg="#1a1a2e", fg="#e0e0e0"
        ).pack(pady=20)

        form = tk.Frame(self.win, bg="#1a1a2e")
        form.pack(padx=40, fill="x")

        # Name field
        tk.Label(form, text="Full Name",
            font=("Helvetica", 10),
            bg="#1a1a2e", fg="#aaaaaa",
            anchor="w").grid(
                row=0, column=0,
                sticky="w", pady=5)
        self.name_var = tk.StringVar()
        name_entry = tk.Entry(form,
            textvariable=self.name_var,
            font=("Helvetica", 11),
            bg="#2d2d44", fg="#ffffff",
            insertbackground="#ffffff",
            relief="flat", width=28)
        name_entry.grid(
            row=1, column=0, pady=(0, 12),
            ipady=6)

        # Employee ID field
        tk.Label(form, text="Employee ID",
            font=("Helvetica", 10),
            bg="#1a1a2e", fg="#aaaaaa",
            anchor="w").grid(
                row=2, column=0,
                sticky="w", pady=5)
        self.id_var = tk.StringVar()
        id_entry = tk.Entry(form,
            textvariable=self.id_var,
            font=("Helvetica", 11),
            bg="#2d2d44", fg="#ffffff",
            insertbackground="#ffffff",
            relief="flat", width=28)
        id_entry.grid(
            row=3, column=0, pady=(0, 12),
            ipady=6)

        # Message label
        self.msg_label = tk.Label(self.win,
            text="",
            font=("Helvetica", 10),
            bg="#1a1a2e", fg="#888888",
            wraplength=340)
        self.msg_label.pack(pady=5)

        # Buttons
        btn_frame = tk.Frame(
            self.win, bg="#1a1a2e")
        btn_frame.pack(pady=10)

        tk.Button(btn_frame,
            text="Add Employee",
            font=("Helvetica", 11, "bold"),
            bg="#1b5e20", fg="#a5d6a7",
            relief="flat", cursor="hand2",
            padx=20, pady=8,
            command=self._submit
        ).pack(side="left", padx=8)

        tk.Button(btn_frame,
            text="Cancel",
            font=("Helvetica", 11),
            bg="#333", fg="#ccc",
            relief="flat", cursor="hand2",
            padx=20, pady=8,
            command=self.win.destroy
        ).pack(side="left", padx=8)

    def _submit(self):
        name = self.name_var.get().strip()
        emp_id = self.id_var.get().strip().upper()

        if not name or not emp_id:
            self.msg_label.config(
                text="Please fill in both fields.",
                fg="#f44336")
            return

        from services.employee import employee_exists
        check = employee_exists(name, emp_id)

        if check["exists"]:
            self.msg_label.config(
                text=f"Employee already exists: "
                     f"{check['reason']}",
                fg="#f44336")
            return

        self.msg_label.config(
            text="Opening camera for capture...",
            fg="#4caf50")
        self.win.update()

        threading.Thread(
            target=self._capture,
            args=(name, emp_id),
            daemon=True).start()

    def _capture(self, name: str, emp_id: str):
        try:
            from services.add_face import capture_face
            from services.employee import (
                register_employee)
            success = capture_face(name)
            if success:
                register_employee(name, emp_id)
                self.win.after(0, lambda:
                    self.msg_label.config(
                        text=f"{name} ({emp_id}) "
                             f"added successfully!",
                        fg="#4caf50"))
                # Close window after 2 seconds
                self.win.after(2000,
                    self.win.destroy)
            else:
                self.win.after(0, lambda:
                    self.msg_label.config(
                        text="Capture failed or "
                             "cancelled. Try again.",
                        fg="#f44336"))
        except Exception as e:
            self.win.after(0, lambda:
                self.msg_label.config(
                    text=f"Error: {str(e)[:50]}",
                    fg="#f44336"))


# ─────────────────────────────────────────────
# CLASS 4: AttendanceScreen
# ─────────────────────────────────────────────

class AttendanceScreen:

    def __init__(self, parent):
        self.win = tk.Toplevel(parent)
        self.win.title("Attendance")
        self.win.geometry("600x480")
        self.win.configure(bg="#1a1a2e")
        self.win.grab_set()
        self._build_ui()
        self._refresh_table()

    def _build_ui(self):
        header = tk.Frame(self.win, bg="#1a1a2e")
        header.pack(fill="x", padx=20, pady=15)

        tk.Label(header,
            text="Today's Attendance",
            font=("Helvetica", 14, "bold"),
            bg="#1a1a2e", fg="#e0e0e0"
        ).pack(side="left")

        tk.Button(header,
            text="Start Camera",
            font=("Helvetica", 10, "bold"),
            bg="#e65100", fg="#ffcc80",
            relief="flat", cursor="hand2",
            padx=12, pady=4,
            command=self._start_camera
        ).pack(side="right")

        tk.Button(header,
            text="Refresh",
            font=("Helvetica", 10),
            bg="#333", fg="#ccc",
            relief="flat", cursor="hand2",
            padx=12, pady=4,
            command=self._refresh_table
        ).pack(side="right", padx=8)

        # Table
        cols = ("EmpID", "Name", "Time", "Status")
        self.tree = ttk.Treeview(
            self.win, columns=cols,
            show="headings", height=14)

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Treeview",
            background="#2d2d44",
            foreground="#cccccc",
            fieldbackground="#2d2d44",
            rowheight=28)
        style.configure("Treeview.Heading",
            background="#1a1a2e",
            foreground="#aaaaaa",
            font=("Helvetica", 10, "bold"))

        for col in cols:
            self.tree.heading(col, text=col)

        self.tree.column("EmpID",  width=90,  anchor="center")
        self.tree.column("Name",   width=180, anchor="w")
        self.tree.column("Time",   width=90,  anchor="center")
        self.tree.column("Status", width=80,  anchor="center")

        self.tree.tag_configure(
            "IN", foreground="#4caf50")
        self.tree.tag_configure(
            "LEFT", foreground="#ff9800")

        scroll = ttk.Scrollbar(
            self.win,
            orient="vertical",
            command=self.tree.yview)
        self.tree.configure(
            yscrollcommand=scroll.set)
        self.tree.pack(
            side="left", fill="both",
            expand=True, padx=(20, 0),
            pady=(0, 20))
        scroll.pack(side="right",
                    fill="y", pady=(0, 20))

        self.status_label = tk.Label(
            self.win, text="",
            font=("Helvetica", 10),
            bg="#1a1a2e", fg="#888888")
        self.status_label.pack(pady=5)

    def _refresh_table(self):
        """Clear and reload all today's records."""
        # Clear existing rows
        for row in self.tree.get_children():
            self.tree.delete(row)

        try:
            from services.attendance import (
                get_all_today)
            records = get_all_today()
        except Exception as e:
            self.status_label.config(
                text=f"Error loading: {str(e)[:40]}",
                fg="#f44336")
            return

        for r in records:
            status = r.get("Status", "")
            emp_id = r.get("EmployeeID", "—")
            name   = r.get("Name", "")
            time   = r.get("Time", "")
            tag = "IN" if status == "IN" else "LEFT"
            self.tree.insert("", "end",
                values=(emp_id, name, time, status),
                tags=(tag,))

        count = len(records)
        in_count = sum(
            1 for r in records
            if r.get("Status") == "IN")
        left_count = sum(
            1 for r in records
            if r.get("Status") == "LEFT")
        self.status_label.config(
            text=f"Total: {count} records  |  "
                 f"IN: {in_count}  |  "
                 f"LEFT: {left_count}",
            fg="#888888")

    def _start_camera(self):
        self.status_label.config(
            text="Camera running...",
            fg="#ff9800")
        threading.Thread(
            target=self._run_attendance,
            daemon=True).start()

    def _run_attendance(self):
        try:
            from core.attendance_pipeline import (
                AttendancePipeline)
            pipeline = AttendancePipeline()
            redirect = pipeline.run()
            self.win.after(0,
                self._refresh_table)
            if redirect:
                # Open Add Employee screen
                self.win.after(
                    500,
                    lambda: AddEmployeeScreen(
                        self.win))
                self.win.after(0, lambda:
                    self.status_label.config(
                        text="Redirected to "
                             "Add Employee",
                        fg="#ff9800"))
            else:
                self.win.after(0, lambda:
                    self.status_label.config(
                        text="Done. "
                             "Table refreshed.",
                        fg="#4caf50"))
        except Exception as e:
            self.win.after(0, lambda:
                self.status_label.config(
                    text=f"Error: "
                         f"{str(e)[:50]}",
                    fg="#f44336"))
