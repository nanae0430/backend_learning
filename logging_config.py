import logging, json
from logging.handlers import TimedRotatingFileHandler, RotatingFileHandler
from pathlib import Path
from request_context import get_request_id


class RecordFilter(logging.Filter):
    def __init__(self, name=""):
        super().__init__(name)

    def filter(self, record):
        record.request_id = get_request_id()
        return super().filter(record)


class JsonFormatter(logging.Formatter):
    def __init__(
        self, fmt=None, datefmt=None, style="%", validate=True, *, defaults=None
    ):
        super().__init__(fmt, datefmt, style, validate, defaults=defaults)

    def format(self, record):
        data = {
            "timestamp": record.created,
            "level": record.levelname,
            "logger": record.name,
            "request_id": record.request_id,
            "message": record.getMessage(),
        }
        return json.dumps(data, ensure_ascii=False)


LOG_DIR = Path(__file__).resolve().parent / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("app")
logger.setLevel(logging.DEBUG)
formatter = logging.Formatter(
    "%(asctime)s %(levelname)s %(request_id)s %(name)s %(message)s"
)
record_filter = RecordFilter()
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
    h.addFilter(record_filter)
    h.setFormatter(formatter)

    logger.addHandler(h)
logger.propagate = False
