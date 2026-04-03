import time

import cv2
import numpy as np

import config
from models.eye_model import (
    FaceMeshModel,
    HandModel,
    LEFT_EYE_IDX,
    RIGHT_EYE_IDX,
)
from utils.ear import average_ear, compute_ear
from utils.logger import setup_logger
from utils.smoother import SignalSmoother

logger = setup_logger(__name__)

CHECKS = ["camera", "thumbs_up", "blink"]

_FONT  = cv2.FONT_HERSHEY_SIMPLEX
_WHITE = (255, 255, 255)


class SystemCheck:
    """Interactive pre-flight hardware verification.

    Walks the operator through three sequential checks:
      1. camera  — live feed confirmed after 2 seconds of stable capture
      2. thumbs_up — hand gesture held for 8 consecutive frames
      3. blink   — single confirmed eye blink

    Returns True when all three pass, False if ESC is pressed.
    """

    def __init__(self):
        self.face_mesh    = FaceMeshModel()
        self.hand_model   = HandModel()
        self.ear_smoother = SignalSmoother()
        self.blink_counter = 0
        self.results = {
            "camera":    False,
            "thumbs_up": False,
            "blink":     False,
        }
        self.camera_confirmed_at: float | None = None
        self.hand_stable_count = 0
        self.last_hand: str | None = None
        self.all_passed_at: float | None = None

    # ── Overlay ──────────────────────────────────────────────────────────────

    def _draw_overlay(self, frame: np.ndarray) -> np.ndarray:
        """Render the checklist HUD onto frame in-place and return it.

        Each check shows a dark-green filled box when passed or a gray box
        while pending. A full-screen green tint plus "SYSTEM OK" banner is
        drawn once all three checks pass.

        Args:
            frame: BGR video frame to annotate.

        Returns:
            The annotated frame (same object, modified in-place).
        """
        items = [
            ("camera",    "Camera feed"),
            ("thumbs_up", "Thumbs up"),
            ("blink",     "Eye blink"),
        ]

        cv2.putText(frame, "System Check", (20, 35),
                    _FONT, 0.9, _WHITE, 2, cv2.LINE_AA)

        for i, (key, label) in enumerate(items):
            y     = 80 + i * 50
            done  = self.results[key]
            color = (20, 120, 20) if done else (60, 60, 60)

            cv2.rectangle(frame, (20, y - 22), (240, y + 14), color, cv2.FILLED)
            cv2.rectangle(frame, (20, y - 22), (240, y + 14), (200, 200, 200), 1)

            mark       = "OK" if done else "--"
            mark_color = (100, 255, 100) if done else (160, 160, 160)
            cv2.putText(frame, f"{mark}  {label}", (30, y + 4),
                        _FONT, 0.6, mark_color, 2, cv2.LINE_AA)

        if all(self.results.values()):
            h, w = frame.shape[:2]
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, h), (0, 180, 0), cv2.FILLED)
            frame = cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)

            cv2.putText(frame, "SYSTEM OK",
                        (w // 2 - 120, h // 2),
                        _FONT, 2.0, _WHITE, 4, cv2.LINE_AA)
            cv2.putText(frame, "All checks passed",
                        (w // 2 - 120, h // 2 + 50),
                        _FONT, 0.8, (200, 255, 200), 2, cv2.LINE_AA)

        return frame

    # ── Main loop ────────────────────────────────────────────────────────────

    def run(self) -> bool:
        """Run all three system checks sequentially.

        Opens the camera, executes each check in order, and displays
        results live. Automatically closes after a 2-second success
        display. ESC cancels at any point.

        Returns:
            True if all checks pass, False if cancelled via ESC.
        """
        cap = cv2.VideoCapture(config.CAMERA_INDEX)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

        if not cap.isOpened():
            logger.error("Camera not found")
            print("ERROR: Camera not found.")
            return False

        logger.info("System check started")
        camera_start = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            now = time.time()

            # ── CHECK 1: Camera ───────────────────────────────────────────
            if not self.results["camera"]:
                if now - camera_start >= 2.0:
                    self.results["camera"] = True
                    logger.info("Check passed: camera")

            # ── CHECK 2: Thumbs up ────────────────────────────────────────
            elif not self.results["thumbs_up"]:
                hand_lm = self.hand_model.extract_landmarks(frame)
                gesture = (
                    self.hand_model.classify_gesture(hand_lm)
                    if hand_lm is not None else None
                )

                if gesture == "THUMBS_UP":
                    self.hand_stable_count += 1
                else:
                    self.hand_stable_count = 0

                if self.hand_stable_count >= 8:
                    self.results["thumbs_up"] = True
                    self.hand_stable_count    = 0
                    logger.info("Check passed: thumbs_up")

            # ── CHECK 3: Blink ────────────────────────────────────────────
            elif not self.results["blink"]:
                landmarks = self.face_mesh.extract_landmarks(frame)
                if landmarks is not None:
                    left  = landmarks[LEFT_EYE_IDX]
                    right = landmarks[RIGHT_EYE_IDX]
                    ear   = average_ear(compute_ear(left), compute_ear(right))
                    ear   = self.ear_smoother.update(ear)

                    if ear < config.EAR_BLINK_THRESHOLD:
                        self.blink_counter += 1
                    elif self.blink_counter >= config.EAR_CONSECUTIVE_FRAMES:
                        self.results["blink"] = True
                        self.all_passed_at    = now
                        logger.info("Check passed: blink")
                        self.blink_counter = 0
                    else:
                        self.blink_counter = 0

            # ── ALL PASSED: hold 2 seconds then exit ──────────────────────
            if all(self.results.values()):
                if self.all_passed_at is None:
                    self.all_passed_at = now
                if now - self.all_passed_at >= 2.0:
                    break

            frame = self._draw_overlay(frame)
            cv2.imshow("System Check", frame)

            if cv2.waitKey(1) & 0xFF == 27:
                logger.info("System check cancelled")
                cap.release()
                cv2.destroyAllWindows()
                self.face_mesh.close()
                self.hand_model.close()
                return False

        cap.release()
        cv2.destroyAllWindows()
        self.face_mesh.close()
        self.hand_model.close()
        logger.info("System check completed successfully")
        return True
