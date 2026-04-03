import cv2
import time

import config
from models.face_model import detect_faces
from services.face_service import FaceVerificationService
from services.attendance import (mark_attendance,
    get_today_status, print_today_report)
from utils.ear import compute_ear, average_ear
from utils.smoother import SignalSmoother
from models.eye_model import FaceMeshModel, HandModel
from utils.logger import setup_logger

logger = setup_logger(__name__)


class AttendancePipeline:

    def __init__(self):
        self.face_svc = FaceVerificationService()
        self.face_mesh = FaceMeshModel()
        self.hand_model = HandModel()
        self.ear_smoother = SignalSmoother()
        self.state = "WAITING"
        self.current_name = None
        self.current_face_loc = None
        self.today_status = None
        self.blink_counter = 0
        self.hand_stable = 0
        self.state_time = time.time()
        self.frame_count = 0
        self.done_at = None
        self.result = None
        self.unrecognized_frames = 0
        self.unrecognized_threshold = 30
        self.redirect_to_add = False

    def _draw_overlay(self, frame):
        h, w = frame.shape[:2]

        if self.state == "WAITING":
            cv2.putText(frame,
                "Look at the camera",
                (w//2 - 130, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (200, 200, 200), 2)

        elif self.state == "RECOGNISED":
            # Green box around face
            if self.current_face_loc:
                top, right, bottom, left = \
                    self.current_face_loc
                cv2.rectangle(frame,
                    (left, top), (right, bottom),
                    (0, 255, 0), 3)
                # Name above box
                cv2.rectangle(frame,
                    (left, top - 36),
                    (right, top),
                    (0, 200, 0), -1)
                cv2.putText(frame,
                    self.current_name,
                    (left + 6, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 0), 2)

            # Bottom instruction based on today_status
            if self.today_status is None:
                msg = "Blink to mark IN"
                color = (100, 255, 100)
            elif self.today_status == "IN":
                msg = "Thumbs UP to mark LEFT"
                color = (100, 180, 255)
            else:
                msg = ""
                color = (200, 200, 200)

            if msg:
                cv2.putText(frame, msg,
                    (w//2 - 160, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, color, 2)

        elif self.state == "MARKED_IN":
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, h),
                          (0, 180, 0), -1)
            frame = cv2.addWeighted(
                overlay, 0.35, frame, 0.65, 0)
            cv2.putText(frame, "Attendance Marked: IN",
                (w//2 - 200, h//2 - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1, (255, 255, 255), 3)
            cv2.putText(frame,
                f"{self.current_name}  "
                f"{self.result['time']}",
                (w//2 - 160, h//2 + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (200, 255, 200), 2)

        elif self.state == "MARKED_LEFT":
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, h),
                          (0, 100, 200), -1)
            frame = cv2.addWeighted(
                overlay, 0.35, frame, 0.65, 0)
            cv2.putText(frame, "Marked as LEFT",
                (w//2 - 160, h//2 - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1, (255, 255, 255), 3)
            cv2.putText(frame,
                f"{self.current_name}  "
                f"{self.result['time']}",
                (w//2 - 160, h//2 + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (200, 220, 255), 2)

        elif self.state == "ALREADY":
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, h),
                          (80, 80, 80), -1)
            frame = cv2.addWeighted(
                overlay, 0.4, frame, 0.6, 0)
            status_text = self.today_status or "IN"
            cv2.putText(frame,
                f"Already Marked {status_text} Today",
                (w//2 - 230, h//2 - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0, (255, 255, 255), 3)
            cv2.putText(frame,
                self.current_name,
                (w//2 - 100, h//2 + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (200, 200, 200), 2)

        elif self.state == "NOT_RECOGNIZED":
            overlay = frame.copy()
            cv2.rectangle(overlay, (0,0),
                          (w,h), (180,0,0), -1)
            frame = cv2.addWeighted(
                overlay, 0.4, frame, 0.6, 0)
            cv2.putText(frame,
                "Face Not Recognized",
                (w//2-200, h//2-20),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2, (255,255,255), 3)
            cv2.putText(frame,
                "Redirecting to Add Employee...",
                (w//2-210, h//2+25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255,180,180), 2)

        return frame

    def run(self) -> bool:
        cap = cv2.VideoCapture(config.CAMERA_INDEX)
        if not cap.isOpened():
            logger.error("Camera not found")
            return

        print_today_report()
        logger.info("Attendance pipeline started")

        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            self.frame_count += 1
            now = time.time()

            # ── WAITING ──────────────────────────────
            if self.state == "WAITING":
                if self.frame_count % 8 == 0:
                    verified, name = \
                        self.face_svc.verify(frame)
                    if verified:
                        locs = detect_faces(frame)
                        self.current_face_loc = \
                            locs[0] if locs else None
                        self.current_name = name
                        self.today_status = \
                            get_today_status(name)
                        self.state = "RECOGNISED"
                        self.state_time = now
                        self.unrecognized_frames = 0
                        logger.info(
                            f"Recognised: {name}")
                    else:
                        # Face detected but not matched
                        locs = detect_faces(frame)
                        if locs:
                            self.unrecognized_frames += 1
                        else:
                            self.unrecognized_frames = 0

                # Show not recognized message
                # after threshold frames
                if self.unrecognized_frames >= \
                        self.unrecognized_threshold:
                    self.state = "NOT_RECOGNIZED"
                    self.done_at = now
                    logger.info(
                        "Face not recognized")

            # ── RECOGNISED ───────────────────────────
            elif self.state == "RECOGNISED":

                # Update face box
                if self.frame_count % 5 == 0:
                    locs = detect_faces(frame)
                    if locs:
                        self.current_face_loc = locs[0]

                # Already marked LEFT -> show message
                if self.today_status == "LEFT":
                    self.state = "ALREADY"
                    self.done_at = now
                    continue

                # No record: wait for BLINK -> mark IN
                if self.today_status is None:
                    landmarks = \
                        self.face_mesh.extract_landmarks(
                            frame)
                    if landmarks is not None:
                        from models.eye_model import (
                            LEFT_EYE_IDX, RIGHT_EYE_IDX)
                        l = landmarks[LEFT_EYE_IDX]
                        r = landmarks[RIGHT_EYE_IDX]
                        ear = self.ear_smoother.update(
                            average_ear(
                                compute_ear(l),
                                compute_ear(r)))
                        if ear < config.EAR_BLINK_THRESHOLD:
                            self.blink_counter += 1
                        elif self.blink_counter >= \
                                config.EAR_CONSECUTIVE_FRAMES:
                            from services.employee import get_employee_by_name
                            emp = get_employee_by_name(self.current_name)
                            emp_id = emp["id"] if emp else ""
                            self.result = mark_attendance(
                                self.current_name, "IN", emp_id)
                            self.state = "MARKED_IN"
                            self.done_at = now
                            self.blink_counter = 0
                        else:
                            self.blink_counter = 0

                # Has IN record: wait for THUMBS_UP -> LEFT
                elif self.today_status == "IN":
                    hand_lm = \
                        self.hand_model.extract_landmarks(
                            frame)
                    gesture = \
                        self.hand_model.classify_gesture(
                            hand_lm) \
                        if hand_lm is not None else None

                    if gesture == "THUMBS_UP":
                        self.hand_stable += 1
                    else:
                        self.hand_stable = 0

                    if self.hand_stable >= 8:
                        from services.employee import get_employee_by_name
                        emp = get_employee_by_name(self.current_name)
                        emp_id = emp["id"] if emp else ""
                        self.result = mark_attendance(
                            self.current_name, "LEFT", emp_id)
                        self.state = "MARKED_LEFT"
                        self.done_at = now
                        self.hand_stable = 0

                    # Timeout 10s: show already marked IN
                    if now - self.state_time > 10:
                        self.state = "ALREADY"
                        self.done_at = now

            # ── AUTO CLOSE STATES ────────────────────
            elif self.state in (
                    "MARKED_IN", "MARKED_LEFT",
                    "ALREADY", "NOT_RECOGNIZED"):
                if self.done_at and \
                        now - self.done_at >= 2.0:
                    if self.state == "NOT_RECOGNIZED":
                        self.redirect_to_add = True
                    break

            frame = self._draw_overlay(frame)
            cv2.imshow("Attendance", frame)

            if cv2.waitKey(1) & 0xFF == 27:
                break

        cap.release()
        cv2.destroyAllWindows()
        self.face_mesh.close()
        self.hand_model.close()
        print_today_report()
        logger.info("Attendance pipeline stopped")
        return self.redirect_to_add
