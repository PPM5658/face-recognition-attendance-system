import time

import cv2

import config
from core.state_machine import AuthStateMachine, State
from models.eye_model import FaceMeshModel, HandModel
from services.eye_service import EyeGestureService
from services.face_service import FaceVerificationService
from utils.logger import setup_logger
from utils.overlay import draw_overlay


class AuthPipeline:
    """Main real-time authentication pipeline.

    Owns the camera capture, the state machine, and all service/model
    instances. Each call to run() enters a blocking frame loop that reads
    from the webcam, delegates work to the appropriate handler based on
    the current authentication state, draws the HUD overlay, and displays
    the result until ESC is pressed or an unrecoverable error occurs.
    """

    def __init__(self):
        """Initialise all sub-systems; camera is opened lazily in run()."""
        self.logger = setup_logger(__name__)
        self.sm = AuthStateMachine()
        self.face_svc = FaceVerificationService()
        self.eye_svc = EyeGestureService()
        self.face_mesh = FaceMeshModel()
        self.hand_model = HandModel()
        self.cap = None
        self.frame_count = 0
        self.fps = 0.0
        self.face_check_interval = config.FACE_CHECK_INTERVAL

    def _init_camera(self) -> bool:
        """Open and configure the webcam capture device.

        Applies the resolution and FPS settings from config. Returns False
        and logs an error if the camera cannot be opened so the caller can
        exit cleanly without entering the frame loop.

        Returns:
            True if the camera opened successfully, False otherwise.
        """
        self.cap = cv2.VideoCapture(config.CAMERA_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, config.TARGET_FPS)

        if not self.cap.isOpened():
            self.logger.error(
                "Camera not found. Check CAMERA_INDEX in config.py"
            )
            return False

        self.logger.info("Camera initialized")
        return True

    def _handle_locked(self, frame) -> None:
        """Run face verification periodically while the system is LOCKED.

        Face recognition is intentionally throttled to every
        face_check_interval frames to reduce CPU load. On a successful
        verification the state machine advances to FACE_VERIFIED and the
        verified name is stored for display.

        Args:
            frame: Current BGR video frame.
        """
        if self.frame_count % self.face_check_interval != 0:
            return

        verified, name = self.face_svc.verify(frame)
        if verified:
            self.sm.verified_name = name
            self.sm.transition(State.FACE_VERIFIED)

    def _handle_face_verified(self, frame, landmarks) -> tuple[float, str, str]:
        """Process face, head, and hand landmarks and advance state on a match.

        Runs the eye/head pipeline via EyeGestureService.process_frame() and
        the hand pipeline via HandModel + EyeGestureService.process_hand().
        Hand events take priority over face/head events when both fire in the
        same frame. Handles all terminal sequence outcomes and logs them.

        Args:
            frame:     Current BGR video frame used for hand landmark extraction.
            landmarks: NumPy array of shape (478, 2) or None if FaceMesh
                       produced no result this frame.

        Returns:
            Tuple of (smoothed_ear, head_state, hand_state) for the HUD overlay.
            Defaults to (0.0, "STILL", "NONE") when landmarks are unavailable.
        """
        if landmarks is None:
            return (0.0, "STILL", "NONE")

        # Head + blink events
        event, ear, head_state, _ = self.eye_svc.process_frame(
            landmarks, self.face_mesh)

        # Hand events (separate pipeline)
        hand_lm = self.hand_model.extract_landmarks(frame)
        raw_hand = self.hand_model.classify_gesture(hand_lm) \
            if hand_lm is not None else None
        hand_event = self.eye_svc.process_hand(raw_hand)
        hand_state = raw_hand or "NONE"

        # Merge: hand event takes priority if no face event
        final_event = event or hand_event

        if final_event and self.eye_svc.liveness_confirmed:
            status = self.eye_svc.update_sequence(final_event)
            if status == "MATCH":
                self.sm.transition(State.EYE_AUTH)
                self.sm.transition(State.UNLOCKED)
                self.logger.info("System UNLOCKED")
            elif status == "MISMATCH":
                self.logger.warning("Wrong sequence. Reset.")
            elif status == "TIMEOUT":
                self.logger.warning("Timeout. Reset.")

        return (ear, head_state, hand_state)

    def run(self) -> None:
        """Enter the main frame loop and run the authentication pipeline.

        Initialises the camera, then continuously reads frames, routes each
        one through the correct state handler, draws the overlay, and shows
        the result in a window. The loop exits cleanly when ESC is pressed
        or when cap.read() fails. All resources are released before returning.
        """
        if not self._init_camera():
            return

        self.logger.info("Auth pipeline running. Press ESC to quit.")
        prev_time = time.time()

        while True:
            ret, frame = self.cap.read()
            if not ret:
                self.logger.warning("Empty frame received")
                continue

            self.frame_count += 1

            curr_time = time.time()
            self.fps = 1.0 / max(curr_time - prev_time, 1e-6)
            prev_time = curr_time

            if self.fps < config.TARGET_FPS:
                self.logger.debug("Low FPS: %.1f", self.fps)

            state = self.sm.get_state()
            landmarks = None
            ear, head_state, hand_state = 0.0, "STILL", "NONE"

            if state == State.LOCKED:
                self._handle_locked(frame)

            if state == State.FACE_VERIFIED:
                landmarks = self.face_mesh.extract_landmarks(frame)
                ear, head_state, hand_state = \
                    self._handle_face_verified(frame, landmarks)

            if state == State.UNLOCKED:
                if self.sm.should_auto_reset():
                    self.eye_svc.reset_sequence()
                    self.sm.reset()

            frame = draw_overlay(
                frame=frame,
                state=self.sm.get_state().value,
                sequence=self.eye_svc.sequence,
                ear=ear,
                gaze=f"{head_state} | {hand_state}",
                verified_name=self.sm.verified_name,
                liveness_ok=self.eye_svc.liveness_confirmed,
            )

            cv2.putText(
                frame,
                f"FPS: {self.fps:.1f}",
                (frame.shape[1] - 120, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (200, 200, 200),
                1,
            )

            cv2.imshow("\U0001f510 Auth System", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break

        self.cap.release()
        cv2.destroyAllWindows()
        self.face_mesh.close()
        self.hand_model.close()
        self.logger.info("Pipeline shut down cleanly")
