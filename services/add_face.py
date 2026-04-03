import cv2
import pickle
import os
import time
import numpy as np

from models.face_model import encode_frame
from utils.logger import setup_logger

logger = setup_logger(__name__)

ENCODINGS_PATH = "data/encodings.pkl"
CAPTURE_DURATION = 10  # seconds


def capture_face(name: str) -> bool:
    """
    Opens camera and captures face encodings for 10 seconds.
    Shows countdown top-left. Shows "Face Captured"
    bottom-center when done. Auto-closes.
    Returns True on success, False on failure/cancel.
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Camera not found.")
        return False

    all_encodings = []
    start_time = time.time()
    finish_at = None

    logger.info(f"Starting 10s capture for {name}")
    print(f"Camera open. Capturing {name} for "
          f"{CAPTURE_DURATION} seconds...")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        now = time.time()
        elapsed = now - start_time
        remaining = max(0.0, CAPTURE_DURATION - elapsed)
        h, w = frame.shape[:2]

        if elapsed < CAPTURE_DURATION:
            # Capture encoding every frame if face found
            encodings = encode_frame(frame)
            if encodings:
                all_encodings.append(encodings[0])

            # TOP-LEFT countdown box
            cv2.rectangle(frame, (10, 10),
                          (160, 55), (0, 0, 0), -1)
            cv2.rectangle(frame, (10, 10),
                          (160, 55), (100, 100, 100), 1)
            cv2.putText(frame,
                        f"Adding: {name}",
                        (18, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (200, 200, 200), 1)
            cv2.putText(frame,
                        f"Time left: {remaining:.1f}s",
                        (18, 48),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (100, 220, 100), 1)

            # Progress bar below countdown
            bar_width = int(150 * (elapsed / CAPTURE_DURATION))
            cv2.rectangle(frame, (10, 58),
                          (160, 68), (50, 50, 50), -1)
            cv2.rectangle(frame, (10, 58),
                          (10 + bar_width, 68),
                          (50, 200, 50), -1)

        else:
            # Capture done — show "Face Captured" message
            if finish_at is None:
                finish_at = now
                logger.info(
                    f"Capture done: {len(all_encodings)}"
                    f" frames for {name}")

            # BOTTOM-CENTER message
            msg = "Face Captured!"
            text_size = cv2.getTextSize(
                msg, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0]
            tx = (w - text_size[0]) // 2
            ty = h - 25
            cv2.rectangle(frame,
                          (tx - 12, ty - 28),
                          (tx + text_size[0] + 12, ty + 8),
                          (0, 120, 0), -1)
            cv2.putText(frame, msg,
                        (tx, ty),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (255, 255, 255), 2)

            # Auto-close after 1.5 seconds
            if now - finish_at >= 1.5:
                break

        cv2.imshow(f"Add Face — {name}", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            cap.release()
            cv2.destroyAllWindows()
            print("Cancelled.")
            return False

    cap.release()
    cv2.destroyAllWindows()

    if len(all_encodings) < 5:
        print("Not enough frames captured. "
              "Make sure your face is visible.")
        return False

    # Average all encodings -> single robust encoding
    mean_enc = np.mean(all_encodings, axis=0)

    # Load existing and save
    try:
        with open(ENCODINGS_PATH, "rb") as f:
            enc_dict = pickle.load(f)
    except Exception:
        enc_dict = {}

    enc_dict[name] = mean_enc
    os.makedirs("data", exist_ok=True)
    with open(ENCODINGS_PATH, "wb") as f:
        pickle.dump(enc_dict, f)

    logger.info(f"Saved encoding for {name}")
    print(f"Done! {name} added successfully.")
    return True
