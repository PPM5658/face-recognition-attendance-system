import enum
import time

import config
from utils.logger import setup_logger


class State(enum.Enum):
    LOCKED        = "LOCKED"
    FACE_VERIFIED = "FACE_VERIFIED"
    EYE_AUTH      = "EYE_AUTH"
    UNLOCKED      = "UNLOCKED"


VALID_TRANSITIONS = {
    State.LOCKED:        [State.FACE_VERIFIED],
    State.FACE_VERIFIED: [State.EYE_AUTH, State.LOCKED],
    State.EYE_AUTH:      [State.UNLOCKED, State.FACE_VERIFIED],
    State.UNLOCKED:      [State.LOCKED],
}


class AuthStateMachine:
    """Finite-state machine governing the authentication flow.

    Enforces the allowed state transitions defined in VALID_TRANSITIONS,
    records the time each state was entered, stores the verified user's
    name, and detects when the UNLOCKED display period has elapsed so the
    pipeline can auto-reset to LOCKED.
    """

    def __init__(self):
        """Initialise the machine in the LOCKED state."""
        self.state = State.LOCKED
        self.state_entered_at = time.time()
        self.verified_name: str | None = None
        self.logger = setup_logger(__name__)

    def transition(self, new_state: State) -> bool:
        """Attempt to move to a new state.

        The transition is only performed if new_state appears in the list of
        allowed next states for the current state. Rejected transitions are
        logged as warnings and leave the machine unchanged.

        Args:
            new_state: The target State enum member.

        Returns:
            True if the transition was accepted and applied, False otherwise.
        """
        if new_state not in VALID_TRANSITIONS[self.state]:
            self.logger.warning(
                "Invalid transition: %s -> %s", self.state, new_state
            )
            return False

        old = self.state
        self.state = new_state
        self.state_entered_at = time.time()
        suffix = f" ({self.verified_name})" if self.verified_name else ""
        self.logger.info("State: %s -> %s%s", old.value, new_state.value, suffix)
        return True

    def get_state(self) -> State:
        """Return the current authentication state.

        Returns:
            The active State enum member.
        """
        return self.state

    def time_in_state(self) -> float:
        """Return the number of seconds spent in the current state.

        Returns:
            Elapsed seconds as a float since the last state transition.
        """
        return time.time() - self.state_entered_at

    def should_auto_reset(self) -> bool:
        """Return True when the UNLOCKED display period has expired.

        The pipeline should call this every frame while in the UNLOCKED state
        and trigger a reset() when it returns True.

        Returns:
            True if the machine is UNLOCKED and has been so for longer than
            config.UNLOCK_DISPLAY_SECONDS, False otherwise.
        """
        return (
            self.state == State.UNLOCKED
            and self.time_in_state() > config.UNLOCK_DISPLAY_SECONDS
        )

    def reset(self) -> None:
        """Return the machine to the initial LOCKED state and clear user data.

        Resets the state, the entry timestamp, and the verified name so the
        next authentication attempt starts completely fresh.
        """
        self.state = State.LOCKED
        self.state_entered_at = time.time()
        self.verified_name = None
        self.logger.info("System reset to LOCKED")
