import cv2
import face_recognition
import numpy as np

from utils.logger import setup_logger

logger = setup_logger(__name__)


def detect_faces(frame: np.ndarray) -> list:
    """Detect all face bounding boxes in a BGR video frame.

    Converts the frame from BGR to RGB before passing it to the
    face_recognition HOG model. Returns an empty list and logs the
    error if detection raises an exception.

    Args:
        frame: BGR image as a NumPy array.

    Returns:
        List of (top, right, bottom, left) tuples, one per detected face.
    """
    try:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        locations = face_recognition.face_locations(rgb, model="hog")
        return locations
    except Exception as exc:
        logger.error("Face detection failed: %s", exc)
        return []


def encode_face(frame: np.ndarray, location: tuple) -> np.ndarray | None:
    """Extract a 128-dimensional face encoding for a single face location.

    Converts the frame from BGR to RGB, then computes the encoding for the
    face at the given bounding-box location. Returns None and logs a warning
    if no encoding could be extracted (e.g. the crop is too small or blurry).

    Args:
        frame:    BGR image as a NumPy array.
        location: Bounding box tuple (top, right, bottom, left).

    Returns:
        A 128-d NumPy encoding array, or None if extraction failed.
    """
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    encodings = face_recognition.face_encodings(rgb, [location])
    if encodings:
        return encodings[0]
    logger.warning("No encoding extracted for location %s", location)
    return None


def encode_frame(frame: np.ndarray) -> list:
    """Detect all faces in a frame and return their encodings.

    Combines detect_faces() and encode_face() into a single convenience
    call. Silently skips any face for which encoding returns None.

    Args:
        frame: BGR image as a NumPy array.

    Returns:
        List of 128-d NumPy encoding arrays for every successfully encoded
        face. Returns an empty list if no faces are detected.
    """
    locations = detect_faces(frame)
    if not locations:
        return []

    encodings = []
    for location in locations:
        encoding = encode_face(frame, location)
        if encoding is not None:
            encodings.append(encoding)
    return encodings
