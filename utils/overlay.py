import cv2
import numpy as np

import config

STATE_COLORS = {
    "LOCKED": (0, 0, 255),
    "FACE_VERIFIED": (0, 165, 255),
    "EYE_AUTH": (255, 165, 0),
    "UNLOCKED": (0, 255, 0),
}

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_WHITE = (255, 255, 255)
_BLACK = (0, 0, 0)
_GREEN = (0, 255, 0)
_RED = (0, 0, 255)
_YELLOW = (0, 255, 255)


def draw_overlay(
    frame: np.ndarray,
    state: str,
    sequence: list,
    ear: float,
    gaze: str,
    verified_name: str = None,
    liveness_ok: bool = False,
) -> np.ndarray:
    """Draw the authentication HUD onto a copy of the given video frame.

    Renders the following elements:

    - Top-left: current state label (colour-coded) and EAR / gaze readings.
    - Top-right: FPS placeholder label (numeric value is filled in by the
      pipeline that calls this function).
    - Middle-left (FACE_VERIFIED state only): liveness prompt or confirmation.
    - Bottom bar: black strip showing gesture password progress, with
      completed steps highlighted in green.
    - UNLOCKED state: thick green border and centred welcome message.
    - LOCKED state: centred red "LOCKED" banner at the top of the frame.

    The original frame is never modified; all drawing is performed on a copy.

    Args:
        frame:         BGR frame from the video capture.
        state:         Current authentication state string (e.g. "LOCKED").
        sequence:      Gestures successfully entered so far in this attempt.
        ear:           Latest (smoothed) Eye Aspect Ratio value.
        gaze:          Latest classified gaze direction string.
        verified_name: Name of the recognised face (used in the welcome text).
        liveness_ok:   Whether the liveness blink check has been passed.

    Returns:
        A new BGR frame with the overlay drawn onto it.
    """
    out = frame.copy()
    h, w = out.shape[:2]

    # ── Top-left: state label ────────────────────────────────────────────────
    state_color = STATE_COLORS.get(state, _WHITE)
    cv2.putText(out, state, (10, 36), _FONT, 1.2, state_color, 2, cv2.LINE_AA)

    # ── Top-left: EAR and gaze readings ─────────────────────────────────────
    ear_gaze = f"EAR: {ear:.3f}  State: {gaze}"
    cv2.putText(out, ear_gaze, (10, 66), _FONT, 0.6, _WHITE, 1, cv2.LINE_AA)

    # ── Top-right: FPS placeholder ───────────────────────────────────────────
    fps_label = "FPS:"
    (fps_w, _), _ = cv2.getTextSize(fps_label, _FONT, 0.6, 1)
    cv2.putText(out, fps_label, (w - fps_w - 10, 36), _FONT, 0.6, _WHITE, 1, cv2.LINE_AA)

    # ── Middle-left: liveness status (FACE_VERIFIED only) ───────────────────
    if state == "FACE_VERIFIED":
        mid_y = h // 2
        if not liveness_ok:
            cv2.putText(
                out,
                "Blink once to confirm liveness",
                (10, mid_y),
                _FONT, 0.7, _YELLOW, 2, cv2.LINE_AA,
            )
        else:
            cv2.putText(
                out,
                "\u2713 Liveness confirmed",
                (10, mid_y),
                _FONT, 0.7, _GREEN, 2, cv2.LINE_AA,
            )

    # ── Bottom bar ───────────────────────────────────────────────────────────
    bar_top = h - 50
    cv2.rectangle(out, (0, bar_top), (w, h), _BLACK, cv2.FILLED)

    label = "Gesture: "
    (lbl_w, _), _ = cv2.getTextSize(label, _FONT, 0.6, 1)
    cv2.putText(out, label, (10, h - 18), _FONT, 0.6, _WHITE, 1, cv2.LINE_AA)

    x_cursor = 10 + lbl_w + 4
    for i, gesture in enumerate(config.GESTURE_PASSWORD):
        if i < len(sequence):
            token = f"[\u2713 {gesture}]"
            color = _GREEN
        else:
            token = f"[ {gesture} ]"
            color = _WHITE
        cv2.putText(out, token, (x_cursor, h - 18), _FONT, 0.6, color, 1, cv2.LINE_AA)
        (token_w, _), _ = cv2.getTextSize(token, _FONT, 0.6, 1)
        x_cursor += token_w + 8

    # ── UNLOCKED: border + welcome message ───────────────────────────────────
    if state == "UNLOCKED":
        cv2.rectangle(out, (0, 0), (w - 1, h - 1), _GREEN, 8)
        name = verified_name if verified_name else "User"
        welcome = f"\u2713 Welcome, {name}!"
        (tw, th), _ = cv2.getTextSize(welcome, _FONT, 1.5, 3)
        cx = (w - tw) // 2
        cy = (h + th) // 2
        cv2.putText(out, welcome, (cx, cy), _FONT, 1.5, _GREEN, 3, cv2.LINE_AA)

    # ── LOCKED: centred banner ───────────────────────────────────────────────
    if state == "LOCKED":
        locked_text = "\U0001f512 LOCKED"
        (tw, _), _ = cv2.getTextSize(locked_text, _FONT, 1.0, 2)
        cx = (w - tw) // 2
        cv2.putText(out, locked_text, (cx, 36), _FONT, 1.0, _RED, 2, cv2.LINE_AA)

    return out
