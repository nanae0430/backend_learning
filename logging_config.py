import logging
from logging.handlers import TimedRotatingFileHandler, RotatingFileHandler
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parent / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("app")
logger.setLevel(logging.DEBUG)

console_handler = logging.StreamHandler()
time_rotating_handler = TimedRotatingFileHandler(
    LOG_DIR / "app.log_by_time", when="S", backupCount=3, encoding="utf-8"
)
rotating_handler = RotatingFileHandler(
    LOG_DIR / "app.log_by_size", maxBytes=5 * 1024**2, backupCount=3, encoding="utf-8"
)

console_handler.setLevel(logging.INFO)

logger.addHandler(console_handler)
logger.addHandler(time_rotating_handler)
logger.addHandler(rotating_handler)
