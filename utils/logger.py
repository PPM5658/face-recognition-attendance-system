import logging
import os
import sys

import config


def setup_logger(name: str) -> logging.Logger:
    """Create and return a configured logger with file and console handlers.

    Creates the logs directory if it does not already exist. Avoids adding
    duplicate handlers if the logger has already been configured by a previous
    call. Log file path and level are read exclusively from config.
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    log_level = getattr(logging, config.LOG_LEVEL.upper(), logging.DEBUG)
    logger.setLevel(log_level)

    os.makedirs(os.path.dirname(config.LOG_FILE), exist_ok=True)

    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s"
    )

    file_handler = logging.FileHandler(config.LOG_FILE, encoding="utf-8")
    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setStream(
        open(sys.stdout.fileno(), mode="w", encoding="utf-8", closefd=False)
    )
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger
