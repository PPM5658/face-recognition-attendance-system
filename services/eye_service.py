import time

import numpy as np

import config
from utils.ear import compute_ear, average_ear
from utils.smoother import SignalSmoother
from utils.logger import setup_logger

logger = setup_logger(__name__)


class EyeGestureService:
    """Detects blink, head-gesture, and hand-gesture events from per-frame
    data and tracks gesture sequences for the authentication layer.

    Replaces the old gaze/iris pipeline with:
      - Double-blink detection (DOUBLE_BLINK)
      - Head nod/shake detection (NOD / SHAKE)
      - Hand-gesture stable-frame counting via process_hand()

    Sequence evaluation and liveness gating are unchanged.
    """

    def __init__(self):
        # EAR / blink
        self.ear_smoother = SignalSmoother()
        self.blink_counter = 0
        self.liveness_blink_count = 0
        self.liveness_confirmed = False
        # Double blink
        self.last_blink_time = 0.0
        # Head gesture
        self.prev_nose = None
        self.head_cooldown_until = 0.0
        self.head_gesture_frames = 0
        self.pending_head_direction = None
        # Hand gesture
        self.hand_stable_count = 0
        self.last_hand_gesture = None
        self.hand_cooldown_until = 0.0
        # Sequence
        self.sequence: list = []
        self.sequence_start_time: float | None = None
        self.last_event_time = 0.0
        self.event_cooldown = 0.8

    def _check_timeout(self) -> bool:
        """Return True if the gesture sequence has exceeded the allowed time.

        Returns False immediately when no sequence is in progress
        (sequence_start_time is None).

        Returns:
            True if elapsed time since the first gesture exceeds
            config.GESTURE_TIMEOUT_SECONDS, False otherwise.
        """
        if self.sequence_start_time is None:
            return False
        return (time.time() - self.sequence_start_time) > config.GESTURE_TIMEOUT_SECONDS

    def process_frame(
        self,
        landmarks,
        eye_model,
        hand_landmarks=None,
    ) -> tuple:
        """Analyse one frame and return any detected gesture event.

        Args:
            landmarks:      np.ndarray of shape (478, 2) from FaceMeshModel,
                            or None when no face is detected.
            eye_model:      FaceMeshModel instance used to slice eye points.
            hand_landmarks: np.ndarray of shape (21, 2) or None.

        Returns:
            Tuple of (event, ear, head_state, hand_state) where event is one
            of "NOD", "SHAKE", "DOUBLE_BLINK", "THUMBS_UP", "OPEN_PALM",
            "PEACE", or None.
        """
        event = None
        ear = 0.0
        head_state = "STILL"
        hand_state = "NONE"
        now = time.time()

        # ── EAR / BLINK ──────────────────────────────────────────────────────
        if landmarks is not None:
            left_eye  = eye_model.get_eye_points(landmarks, "left")
            right_eye = eye_model.get_eye_points(landmarks, "right")
            avg_ear   = average_ear(compute_ear(left_eye), compute_ear(right_eye))
            ear       = self.ear_smoother.update(avg_ear)

            if ear < config.EAR_BLINK_THRESHOLD:
                self.blink_counter += 1
            elif self.blink_counter >= config.EAR_CONSECUTIVE_FRAMES:
                self.blink_counter = 0
                if not self.liveness_confirmed:
                    self.liveness_blink_count += 1
                    if self.liveness_blink_count >= config.MIN_BLINK_FOR_LIVENESS:
                        self.liveness_confirmed = True
                else:
                    # Double-blink: second blink within the time window
                    if now - self.last_blink_time < config.DOUBLE_BLINK_WINDOW:
                        event = "DOUBLE_BLINK"
                        logger.debug("DOUBLE_BLINK detected")
                        self.last_blink_time = 0.0
                    else:
                        self.last_blink_time = now
            else:
                self.blink_counter = 0

        # ── HEAD GESTURE ─────────────────────────────────────────────────────
        if landmarks is not None and event is None:
            nose = landmarks[1]  # nose tip landmark
            if self.prev_nose is not None:
                h, w = 480, 640  # approximate frame size
                dy = (nose[1] - self.prev_nose[1]) / h
                dx = (nose[0] - self.prev_nose[0]) / w

                if abs(dy) > config.NOD_THRESHOLD:
                    direction  = "NOD"
                    head_state = "NODDING"
                elif abs(dx) > config.SHAKE_THRESHOLD:
                    direction  = "SHAKE"
                    head_state = "SHAKING"
                else:
                    direction  = None
                    head_state = "STILL"

                if direction and now > self.head_cooldown_until:
                    if direction == self.pending_head_direction:
                        self.head_gesture_frames += 1
                    else:
                        self.head_gesture_frames = 1
                        self.pending_head_direction = direction

                    if self.head_gesture_frames >= config.HEAD_STABLE_FRAMES:
                        event = direction
                        logger.debug("HEAD gesture: %s", direction)
                        self.head_cooldown_until  = now + config.HEAD_COOLDOWN_SECONDS
                        self.head_gesture_frames  = 0
                        self.pending_head_direction = None

            self.prev_nose = nose.copy()

        # ── HAND GESTURE ─────────────────────────────────────────────────────
        # Hand gesture classification is done in the pipeline via process_hand().
        # hand_landmarks is accepted here for future direct use if needed.

        # ── EVENT COOLDOWN ───────────────────────────────────────────────────
        if event is not None:
            if now - self.last_event_time < self.event_cooldown:
                event = None
            else:
                self.last_event_time = now

        return (event, ear, head_state, hand_state)

    def process_hand(self, hand_gesture: str | None) -> str | None:
        """Apply stable-frame counting and cooldown to a pre-classified hand gesture.

        Called from the pipeline with a gesture string already produced by
        HandModel.classify_gesture().

        Args:
            hand_gesture: One of "THUMBS_UP", "OPEN_PALM", "PEACE", or None.

        Returns:
            The confirmed gesture string once it has been held for
            config.HAND_STABLE_FRAMES consecutive frames, or None.
        """
        now = time.time()
        if now < self.hand_cooldown_until:
            return None

        if hand_gesture == self.last_hand_gesture:
            self.hand_stable_count += 1
        else:
            self.hand_stable_count   = 1
            self.last_hand_gesture   = hand_gesture

        if (
            hand_gesture is not None
            and self.hand_stable_count >= config.HAND_STABLE_FRAMES
        ):
            self.hand_cooldown_until = now + config.HAND_COOLDOWN_SECONDS
            self.hand_stable_count   = 0
            self.last_hand_gesture   = None
            logger.debug("HAND gesture confirmed: %s", hand_gesture)
            return hand_gesture

        return None

    def update_sequence(self, event: str) -> str:
        """Append an event to the in-progress gesture sequence and evaluate it.

        Silently waits while the liveness blink requirement has not yet been
        satisfied. Starts the timeout clock on the first gesture. Evaluates
        the full sequence against the password using an LCS score once the
        expected number of gestures has been received.

        Args:
            event: A gesture event string — "NOD", "SHAKE", "DOUBLE_BLINK",
                   "THUMBS_UP", "OPEN_PALM", or "PEACE".

        Returns:
            One of:
              "IN_PROGRESS" — sequence still being built (or awaiting liveness).
              "MATCH"       — sequence matches the password.
              "MISMATCH"    — sequence completed but did not match; reset done.
              "TIMEOUT"     — time limit exceeded; reset done.
        """
        if config.LIVENESS_BLINK_REQUIRED and not self.liveness_confirmed:
            return "IN_PROGRESS"

        if not self.sequence:
            self.sequence_start_time = time.time()

        if self._check_timeout():
            self.reset_sequence()
            return "TIMEOUT"

        self.sequence.append(event)
        logger.info("Sequence: %s", self.sequence)

        if len(self.sequence) == len(config.GESTURE_PASSWORD):
            score = self._gesture_match_score(self.sequence, config.GESTURE_PASSWORD)
            logger.info("Gesture score: %.2f", score)
            if score >= config.GESTURE_SCORE_THRESHOLD:
                return "MATCH"
            self.reset_sequence()
            return "MISMATCH"

        return "IN_PROGRESS"

    def _gesture_match_score(self, input_seq: list, password: list) -> float:
        """Compute an LCS-based similarity score between two gesture sequences.

        Uses standard dynamic-programming LCS to find the length of the
        longest common subsequence, then normalises by the password length.

        Args:
            input_seq: The sequence of gestures the user performed.
            password:  The target gesture password from config.

        Returns:
            Float in [0.0, 1.0] — 1.0 means a perfect match.
        """
        m, n = len(input_seq), len(password)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if input_seq[i - 1] == password[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
        return dp[m][n] / n if n > 0 else 0.0

    def reset_sequence(self) -> None:
        """Reset all sequence state, smoothers, and liveness flags.

        Call this after a successful unlock, a mismatch, or a timeout so
        the service is ready for a fresh authentication attempt.
        """
        self.sequence            = []
        self.sequence_start_time = None
        self.liveness_confirmed  = False
        self.liveness_blink_count = 0
        self.last_event_time     = 0.0
        self.prev_nose           = None
        self.hand_stable_count   = 0
        self.last_hand_gesture   = None
        self.hand_cooldown_until = 0.0
        self.head_gesture_frames = 0
        self.pending_head_direction = None
        self.ear_smoother.reset()
        logger.info("Gesture sequence reset")
