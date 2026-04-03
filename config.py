# ── Camera ──────────────────────────────────────────────────
CAMERA_INDEX = 0          # Webcam device index
FRAME_WIDTH = 640         # Capture resolution width
FRAME_HEIGHT = 480        # Capture resolution height
TARGET_FPS = 15           # Minimum acceptable FPS

# ── Face Recognition ────────────────────────────────────────
FACE_MATCH_TOLERANCE = 0.5        # Lower = stricter match
ENCODINGS_PATH = "data/encodings.pkl"  # Stored face data

# ── Head Gesture (replaces gaze/iris detection) ──────────────
NOD_THRESHOLD = 0.04        # Vertical nose tip movement ratio
SHAKE_THRESHOLD = 0.04      # Horizontal nose tip movement ratio
HEAD_STABLE_FRAMES = 3      # Frames to confirm head gesture
HEAD_COOLDOWN_SECONDS = 0.8 # Prevent duplicate head events

# ── Double Blink Detection ────────────────────────────────────
DOUBLE_BLINK_WINDOW = 0.8   # Seconds between two blinks to count
EAR_BLINK_THRESHOLD = 0.21  # Below this = eye closing
EAR_CONSECUTIVE_FRAMES = 2  # Frames to confirm blink

# ── Hand Gesture Detection ────────────────────────────────────
HAND_CONFIDENCE = 0.7       # Min detection confidence
HAND_STABLE_FRAMES = 5      # Frames hand must be held
HAND_COOLDOWN_SECONDS = 1.0 # Prevent duplicate hand events

# ── Gesture Password ──────────────────────────────────────────
GESTURE_PASSWORD = ["NOD", "THUMBS_UP", "DOUBLE_BLINK"]
GESTURE_TIMEOUT_SECONDS = 25
GESTURE_SCORE_THRESHOLD = 0.9

# ── Signal Smoothing ────────────────────────────────────────
SMOOTHING_WINDOW = 5              # Rolling average window size

# ── State Machine ───────────────────────────────────────────
UNLOCK_DISPLAY_SECONDS = 5        # How long UNLOCKED shows
FACE_CHECK_INTERVAL = 10          # Run face verification every N frames

# ── Liveness Detection ──────────────────────────────────────
LIVENESS_BLINK_REQUIRED = True    # Require blink before gesture
MIN_BLINK_FOR_LIVENESS = 1        # Minimum blinks required

# ── Logging ─────────────────────────────────────────────────
LOG_FILE = "logs/auth_log.txt"
LOG_LEVEL = "DEBUG"
