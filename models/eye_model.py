import cv2
import mediapipe as mp
import numpy as np

import config
from utils.logger import setup_logger

logger = setup_logger(__name__)

LEFT_EYE_IDX   = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_IDX  = [33,  160, 158, 133, 153, 144]
LEFT_IRIS_IDX  = [474, 475, 476, 477]
RIGHT_IRIS_IDX = [469, 470, 471, 472]


class FaceMeshModel:
    """Wrapper around MediaPipe FaceMesh for eye and iris landmark extraction.

    Initialises a single FaceMesh instance configured for real-time video
    processing (static_image_mode=False) with iris refinement enabled so
    that iris landmark indices 469–477 are available.
    """

    def __init__(self):
        """Set up the MediaPipe FaceMesh solution with tracking parameters."""
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        logger.info("FaceMesh model initialized")

    def extract_landmarks(self, frame: np.ndarray) -> np.ndarray | None:
        """Run FaceMesh on a BGR frame and return pixel-space landmarks.

        Converts the frame to RGB, runs the MediaPipe pipeline, then maps
        each normalised (x, y) coordinate back to pixel coordinates using
        the frame dimensions. Only the first detected face is processed.

        Args:
            frame: BGR image as a NumPy array.

        Returns:
            Array of shape (478, 2) with (x, y) pixel coords for every
            landmark, or None if no face is detected in the frame.
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return None

        face_landmarks = results.multi_face_landmarks[0]
        h, w = frame.shape[:2]
        landmarks = np.array(
            [(lm.x * w, lm.y * h) for lm in face_landmarks.landmark]
        )
        return landmarks

    def get_eye_points(self, landmarks: np.ndarray, side: str) -> np.ndarray:
        """Extract the six eye-contour landmark points for one eye.

        Args:
            landmarks: Full landmark array of shape (478, 2) from
                       extract_landmarks().
            side:      "left" for the left eye, "right" for the right eye.

        Returns:
            Array of shape (6, 2) containing the (x, y) coords of the six
            eye-contour landmarks used for EAR computation.
        """
        indices = LEFT_EYE_IDX if side == "left" else RIGHT_EYE_IDX
        return landmarks[indices]

    def get_iris_points(self, landmarks: np.ndarray, side: str) -> np.ndarray:
        """Extract the four iris landmark points for one eye.

        Args:
            landmarks: Full landmark array of shape (478, 2) from
                       extract_landmarks().
            side:      "left" for the left iris, "right" for the right iris.

        Returns:
            Array of shape (4, 2) containing the (x, y) coords of the four
            iris landmarks used for gaze-ratio computation.
        """
        indices = LEFT_IRIS_IDX if side == "left" else RIGHT_IRIS_IDX
        return landmarks[indices]

    def close(self) -> None:
        """Release the underlying MediaPipe FaceMesh resources.

        Should be called when the model is no longer needed to free the
        native MediaPipe graph and avoid resource leaks.
        """
        self.face_mesh.close()
        logger.info("FaceMesh released")


class HandModel:
    """
    Detects hand landmarks using MediaPipe Hands.
    Used for gesture recognition (thumbs up, open palm, peace).
    """

    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=config.HAND_CONFIDENCE,
            min_tracking_confidence=0.5,
        )
        logger.info("HandModel initialized")

    def extract_landmarks(self, frame: np.ndarray):
        """
        Returns hand landmarks as np.ndarray shape (21, 2)
        in pixel coordinates, or None if no hand detected.
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)
        if not results.multi_hand_landmarks:
            return None
        h, w = frame.shape[:2]
        lm = results.multi_hand_landmarks[0].landmark
        return np.array([(p.x * w, p.y * h) for p in lm])

    def classify_gesture(self, landmarks: np.ndarray) -> str | None:
        """
        Classifies hand gesture from 21 landmarks.
        Returns: THUMBS_UP | OPEN_PALM | PEACE | None

        Hand landmark indices (MediaPipe):
          0=wrist, 4=thumb_tip, 8=index_tip,
          12=middle_tip, 16=ring_tip, 20=pinky_tip
          3=thumb_ip, 6=index_pip, 10=mid_pip,
          14=ring_pip, 18=pinky_pip
        """
        if landmarks is None:
            return None

        wrist    = landmarks[0]
        thumb    = landmarks[4]
        index    = landmarks[8]
        middle   = landmarks[12]
        ring     = landmarks[16]
        pinky    = landmarks[20]
        idx_pip  = landmarks[6]
        mid_pip  = landmarks[10]
        ring_pip = landmarks[14]
        pink_pip = landmarks[18]
        thumb_ip = landmarks[3]

        def up(tip, pip):
            return tip[1] < pip[1]  # y decreases upward

        index_up  = up(index,  idx_pip)
        middle_up = up(middle, mid_pip)
        ring_up   = up(ring,   ring_pip)
        pinky_up  = up(pinky,  pink_pip)
        thumb_up  = thumb[1] < thumb_ip[1]

        # THUMBS_UP: only thumb extended upward, other fingers curled
        if (thumb_up and not index_up and
                not middle_up and not ring_up
                and not pinky_up):
            return "THUMBS_UP"

        # OPEN_PALM: all 5 fingers extended
        if (index_up and middle_up and
                ring_up and pinky_up):
            return "OPEN_PALM"

        # PEACE: index and middle up only
        if (index_up and middle_up and
                not ring_up and not pinky_up):
            return "PEACE"

        return None

    def close(self):
        """Release MediaPipe Hands resources."""
        self.hands.close()
        logger.info("HandModel released")
