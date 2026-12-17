import logging
from logging.handlers import TimedRotatingFileHandler, RotatingFileHandler
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parent / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("app")
logger.setLevel(logging.DEBUG)
formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
console_handler = logging.StreamHandler()
time_rotating_handler = TimedRotatingFileHandler(
    LOG_DIR / "app.log",
    when="midnight",
    interval=1,
    backupCount=7,
    encoding="utf-8",
)
rotating_handler = RotatingFileHandler(
    LOG_DIR / "error.log",
    maxBytes=5 * 1024**2,
    backupCount=3,
    encoding="utf-8",
)

console_handler.setLevel(logging.INFO)
time_rotating_handler.setLevel(logging.DEBUG)
rotating_handler.setLevel(logging.ERROR)
for h in (console_handler, time_rotating_handler, rotating_handler):
    h.setFormatter(formatter)
    logger.addHandler(h)
logger.propagate = False
