import numpy as np

import config


def compute_iris_ratio(iris_points: np.ndarray, eye_points: np.ndarray) -> float:
    """Compute the horizontal iris position ratio within the eye.

    Calculates where the iris center sits relative to the eye corners,
    expressed as a value between 0.0 (far left) and 1.0 (far right).
    Returns 0.5 (center) if the eye width is too small to be meaningful,
    preventing division by near-zero values.

    Args:
        iris_points: Array of shape (4, 2) containing iris landmark (x, y) coords.
        eye_points:  Array of shape (6, 2) containing eye landmark (x, y) coords.

    Returns:
        Clamped float in [0.0, 1.0] representing the iris horizontal ratio.
    """
    eye_left_x = eye_points[0, 0]
    eye_right_x = eye_points[3, 0]
    eye_width = eye_right_x - eye_left_x

    if eye_width < 1e-6:
        return 0.5

    iris_center_x = np.mean(iris_points[:, 0])
    ratio = (iris_center_x - eye_left_x) / eye_width

    return float(np.clip(ratio, 0.0, 1.0))


def classify_gaze(ratio: float) -> str:
    """Classify gaze direction from an iris ratio value.

    Compares the ratio against the left and right thresholds defined in
    config. Anything between the two thresholds is considered CENTER.

    Args:
        ratio: Horizontal iris ratio in [0.0, 1.0] from compute_iris_ratio().

    Returns:
        One of "LEFT", "RIGHT", or "CENTER".
    """
    left_thresh  = getattr(config, 'IRIS_LEFT_THRESHOLD',  0.38)
    right_thresh = getattr(config, 'IRIS_RIGHT_THRESHOLD', 0.62)
    if ratio < left_thresh:
        return "LEFT"
    elif ratio > right_thresh:
        return "RIGHT"
    return "CENTER"
