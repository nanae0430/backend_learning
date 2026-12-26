import logging, json
from logging.handlers import TimedRotatingFileHandler, RotatingFileHandler
from pathlib import Path
from app.core.paths import PROJECT_ROOT
from app.core.request_context import get_request_id
from datetime import datetime, timezone, timedelta


class RecordFilter(logging.Filter):
    def __init__(self, name=""):
        super().__init__(name)

    def filter(self, record):
        record.request_id = get_request_id()
        return super().filter(record)


class JsonFormatter(logging.Formatter):

    def format(self, record):
        data = {
            "timestamp": datetime.fromtimestamp(
                record.created, tz=timezone(timedelta(hours=8))
            ).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", "-"),
            "message": record.getMessage(),
        }
        for attr in ["method", "path", "status_code", "elapsed"]:
            if hasattr(record, attr):
                data[attr] = getattr(record, attr, None)
        if record.exc_info:
            data["exception"] = self.formatException(record.exc_info)
        return json.dumps(data, ensure_ascii=False)


LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("app")
logger.setLevel(logging.DEBUG)
formatter = JsonFormatter()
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
