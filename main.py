import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

from utils.logger import setup_logger

logger = setup_logger("main")


def run_enrollment(name: str) -> None:
    """Enrol a new user by capturing their face from the webcam.

    Args:
        name: The label to store the face encoding under.
    """
    from services.enrollment import capture_and_save

    logger.info("Starting enrollment for: %s", name)
    success = capture_and_save(name)
    if success:
        print(f"✅ '{name}' enrolled successfully.")
    else:
        print(f"❌ Enrollment failed for '{name}'. Please try again.")


def run_pipeline() -> None:
    """System check mode for tech team."""
    print("\n=== System Check ===")
    print("Checking: camera, thumbs up, eye blink...")
    print("Press ESC to cancel.\n")
    from core.system_check import SystemCheck
    checker = SystemCheck()
    passed = checker.run()
    if passed:
        print("\nAll systems operational.")
    else:
        print("\nSystem check cancelled or failed.")


def run_tests() -> None:
    """Smoke test — no camera needed.

    Exercises core utility functions and the state machine with known inputs
    to catch import errors or logic regressions before running on hardware.
    """
    print("🧪 Running smoke tests...")

    try:
        # Test 1: config integrity
        import config
        assert isinstance(config.GESTURE_PASSWORD, list), \
            "GESTURE_PASSWORD must be a list"
        print("  ✓ Config loaded, GESTURE_PASSWORD is a list")

        # Test 2: EAR computation
        from utils.ear import compute_ear
        import numpy as np
        eye = np.array(
            [[0, 0], [1, 2], [2, 2], [3, 0], [2, -1], [1, -1]], float
        )
        ear = compute_ear(eye)
        assert 0 < ear < 2, "EAR out of range"
        print(f"  ✓ EAR: {ear:.3f}")

        # Test 3: Head gesture config exists
        assert hasattr(config, 'NOD_THRESHOLD'), \
            "NOD_THRESHOLD missing from config"
        assert hasattr(config, 'SHAKE_THRESHOLD'), \
            "SHAKE_THRESHOLD missing from config"
        assert hasattr(config, 'HAND_CONFIDENCE'), \
            "HAND_CONFIDENCE missing from config"
        assert "NOD" in config.GESTURE_PASSWORD or \
               "THUMBS_UP" in config.GESTURE_PASSWORD, \
            "GESTURE_PASSWORD not updated"
        print("  ✓ Head + hand gesture config verified")

        # Test 4: Signal smoother rolling average
        from utils.smoother import SignalSmoother
        s = SignalSmoother(3)
        s.update(1.0)
        s.update(2.0)
        s.update(3.0)
        result = s.update(3.0)
        assert abs(result - 8 / 3) < 0.01, f"Smoother returned {result}"
        print("  ✓ Smoother working")

        # Test 5: State machine transitions
        from core.state_machine import AuthStateMachine, State
        sm = AuthStateMachine()
        assert sm.get_state() == State.LOCKED
        ok = sm.transition(State.FACE_VERIFIED)
        assert ok and sm.get_state() == State.FACE_VERIFIED
        bad = sm.transition(State.UNLOCKED)
        assert not bad
        print("  ✓ State machine transitions correct")

        print("✅ All smoke tests passed!")

    except AssertionError as exc:
        print(f"❌ Smoke test failed: {exc}")


def run_add_face() -> None:
    """Guided multi-angle face enrollment."""
    print("\n=== Add New Face ===")
    name = input("Enter person's full name: ").strip()
    if not name:
        print("Name cannot be empty.")
        return
    print(f"\nAdding: {name}")
    print("Camera will open. Capturing for 10 seconds.\n")
    from services.add_face import capture_face
    capture_face(name)


def run_ui():
    """Launch the main dashboard UI."""
    from ui.dashboard import Dashboard
    print("Launching Face Attendance System UI...")
    app = Dashboard()
    app.run()


def run_attendance() -> None:
    """Run the face attendance system."""
    print("\n=== Face Attendance System ===")
    print("Look at camera and blink to mark attendance.")
    print("Press R to view today's report.")
    print("Press ESC to quit.\n")
    from core.attendance_pipeline import AttendancePipeline
    try:
        AttendancePipeline().run()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Dual-Layer Biometric Auth System",
        epilog="Run --enroll first, then --run",
    )
    parser.add_argument(
        "--enroll",
        type=str,
        metavar="NAME",
        help="Enroll a new face (e.g. --enroll Alice)",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Start the authentication pipeline",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run smoke tests (no camera needed)",
    )
    parser.add_argument(
        "--add",
        action="store_true",
        help="Add a new face with guided multi-angle capture",
    )
    parser.add_argument(
        "--attendance",
        action="store_true",
        help="Run the face attendance marking system",
    )
    parser.add_argument(
        "--ui",
        action="store_true",
        help="Launch the main dashboard UI"
    )
    args = parser.parse_args()

    if args.enroll:
        run_enrollment(args.enroll)
    elif args.run:
        run_pipeline()
    elif args.test:
        run_tests()
    elif args.add:
        run_add_face()
    elif args.attendance:
        run_attendance()
    elif args.ui:
        run_ui()
    else:
        run_ui()
