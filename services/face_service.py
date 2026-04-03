import pickle

import face_recognition
import numpy as np

import config
from models.face_model import detect_faces, encode_face
from utils.logger import setup_logger

logger = setup_logger(__name__)


class FaceVerificationService:
    """Loads enrolled face encodings and verifies live frames against them.

    On construction the service immediately reads the encodings pickle file
    so that verify() calls are fast (no disk I/O per frame).
    """

    def __init__(self):
        """Initialise the service and load known encodings from disk."""
        self.known_encodings: dict = {}
        self.known_encodings = self._load_encodings()

    def _load_encodings(self) -> dict:
        """Read the enrolled face encodings from the configured pickle file.

        Returns an empty dict and logs an appropriate message if the file
        does not exist yet or cannot be deserialised.

        Returns:
            Dictionary mapping name strings to 128-d NumPy encoding arrays.
        """
        try:
            with open(config.ENCODINGS_PATH, "rb") as f:
                data = pickle.load(f)
            logger.info("Loaded %d known encoding(s) from %s", len(data), config.ENCODINGS_PATH)
            return data
        except FileNotFoundError:
            logger.warning("Encodings file not found at %s — no enrolled users", config.ENCODINGS_PATH)
            return {}
        except Exception as exc:
            logger.error("Failed to load encodings: %s", exc)
            return {}

    def verify(self, frame) -> tuple[bool, str | None]:
        """Attempt to verify the most prominent face in a video frame.

        Detects faces, encodes the first one found, and compares it against
        all enrolled encodings using the configured tolerance. Returns the
        name associated with the closest matching encoding when a match is
        confirmed, otherwise returns a falsy result.

        Args:
            frame: BGR image as a NumPy array from the video capture.

        Returns:
            (True, name)   if the face matches a known enrolment.
            (False, None)  if no face is detected, encoding fails, no
                           enrolled users exist, or no match is found.
        """
        locations = detect_faces(frame)
        if not locations:
            return (False, None)

        encoding = encode_face(frame, locations[0])
        if encoding is None:
            return (False, None)

        known_names = list(self.known_encodings.keys())
        known_vecs = list(self.known_encodings.values())

        if not known_names:
            logger.warning("No enrolled faces to compare against")
            return (False, None)

        matches = face_recognition.compare_faces(
            known_vecs, encoding, tolerance=config.FACE_MATCH_TOLERANCE
        )
        distances = face_recognition.face_distance(known_vecs, encoding)

        if any(matches):
            best_idx = int(np.argmin(distances))
            name = known_names[best_idx]
            logger.info(
                "Face verified: %s (distance=%.3f)", name, distances[best_idx]
            )
            return (True, name)

        logger.debug("Face not recognized")
        return (False, None)
