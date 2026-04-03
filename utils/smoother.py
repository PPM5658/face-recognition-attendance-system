import collections

import config


class SignalSmoother:
    """Rolling average smoother for noisy per-frame numeric signals.

    Maintains a fixed-size deque buffer and computes the mean of all
    values currently in the window. Useful for stabilising EAR and iris
    ratio readings before applying threshold comparisons.
    """

    def __init__(self, window_size: int = config.SMOOTHING_WINDOW):
        """Initialise the smoother with a fixed-length rolling buffer.

        Args:
            window_size: Maximum number of values retained in the buffer.
                         Older values are automatically discarded once full.
        """
        self.buffer: collections.deque = collections.deque(maxlen=window_size)

    def update(self, value: float) -> float:
        """Append a new value and return the current rolling mean.

        Args:
            value: The latest signal sample to add to the buffer.

        Returns:
            Mean of all values currently held in the buffer.
        """
        self.buffer.append(value)
        return float(sum(self.buffer) / len(self.buffer))

    def reset(self) -> None:
        """Clear all values from the buffer.

        Call this when the signal context resets — for example, when the
        state machine moves to a new authentication stage.
        """
        self.buffer.clear()

    def is_stable(self, threshold: float = 0.05) -> bool:
        """Return True if the buffered signal is stable within a threshold.

        Stability is defined as the difference between the maximum and
        minimum values in the buffer being smaller than the given threshold.
        Fewer than two values are always considered stable, since no
        meaningful variation can be measured.

        Useful for confirming that a gaze direction has been held steadily
        rather than being a transient reading.

        Args:
            threshold: Maximum allowed spread (max - min) to be considered
                       stable.

        Returns:
            True if the buffer is stable or has fewer than 2 values,
            False otherwise.
        """
        if len(self.buffer) < 2:
            return True
        return (max(self.buffer) - min(self.buffer)) < threshold
