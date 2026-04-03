import os
import pickle
import time

import cv2
import numpy as np

import config
from models.face_model import encode_frame
from utils.logger import setup_logger

logger = setup_logger(__name__)


def capture_and_save(name: str) -> bool:
    """Enrol a new user by capturing face encodings from the webcam.

    Opens the configured camera, captures 10 frames, and attempts to
    extract a face encoding from each one. If at least 5 valid encodings
    are obtained, they are averaged into a single representative encoding
    and saved to the pickle file at config.ENCODINGS_PATH under the given
    name. Existing enrollments in the file are preserved.

    Args:
        name: The label to store the encoding under (e.g. a person's name).

    Returns:
        True if enrollment succeeded, False otherwise.
    """
    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    if not cap.isOpened():
        logger.error("Failed to open camera (index %d)", config.CAMERA_INDEX)
        return False

    print(f"📸 Enrolling '{name}'. Look at camera. Capturing 10 frames...")

    valid_encodings = []
    for i in range(10):
        ret, frame = cap.read()
        if not ret or frame is None:
            print(f"  Frame {i + 1}/10 — ✗ no face")
            time.sleep(0.2)
            continue

        encodings = encode_frame(frame)
        found = len(encodings) > 0
        if found:
            valid_encodings.append(encodings[0])

        print(f"  Frame {i + 1}/10 — {'✓ face found' if found else '✗ no face'}")
        time.sleep(0.2)

    cap.release()

    if len(valid_encodings) < 5:
        logger.error(
            "Enrollment failed for '%s': only %d valid frames captured",
            name,
            len(valid_encodings),
        )
        print("❌ Not enough valid frames. Try again.")
        return False

    mean_encoding = np.mean(valid_encodings, axis=0)

    existing_encodings = {}
    if os.path.exists(config.ENCODINGS_PATH):
        try:
            with open(config.ENCODINGS_PATH, "rb") as f:
                existing_encodings = pickle.load(f)
        except Exception as exc:
            logger.warning("Could not load existing encodings: %s", exc)

    existing_encodings[name] = mean_encoding

    os.makedirs("data", exist_ok=True)
    with open(config.ENCODINGS_PATH, "wb") as f:
        pickle.dump(existing_encodings, f)

    logger.info("Enrolled %s successfully", name)
    print("✅ Enrolled successfully!")
    return True
