import logging
from logging.handlers import TimedRotatingFileHandler, RotatingFileHandler

logger = logging.getLogger("app")
logger.setLevel(logging.DEBUG)

stream_handler = logging.StreamHandler()
time_rotating_handler = TimedRotatingFileHandler()
rotating_handler = RotatingFileHandler()

logger.addHandler(stream_handler)
logger.addHandler(time_rotating_handler)
logger.addHandler(rotating_handler)
