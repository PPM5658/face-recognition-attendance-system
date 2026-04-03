import numpy as np


def compute_ear(eye_points: np.ndarray) -> float:
    """Compute the Eye Aspect Ratio (EAR) for a single eye.

    Uses the standard EAR formula:
        EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)

    where p1–p6 are six eye landmark coordinates mapped as:
        p1 = eye_points[0]  (left corner)
        p2 = eye_points[1]  (upper-left)
        p3 = eye_points[2]  (upper-right)
        p4 = eye_points[3]  (right corner)
        p5 = eye_points[4]  (lower-right)
        p6 = eye_points[5]  (lower-left)

    A lower EAR value indicates a more closed eye. Returns 0.0 if the
    horizontal distance (denominator) is zero to prevent division by zero.

    Args:
        eye_points: Array of shape (6, 2) containing (x, y) landmark coords.

    Returns:
        EAR as a float, or 0.0 if the denominator is zero.
    """
    vertical_a = np.linalg.norm(eye_points[1] - eye_points[5])
    vertical_b = np.linalg.norm(eye_points[2] - eye_points[4])
    horizontal = np.linalg.norm(eye_points[0] - eye_points[3])

    if horizontal == 0.0:
        return 0.0

    return (vertical_a + vertical_b) / (2.0 * horizontal)


def average_ear(left_ear: float, right_ear: float) -> float:
    """Return the average Eye Aspect Ratio across both eyes.

    Args:
        left_ear:  EAR value for the left eye.
        right_ear: EAR value for the right eye.

    Returns:
        Mean of left_ear and right_ear as a float.
    """
    return (left_ear + right_ear) / 2.0
