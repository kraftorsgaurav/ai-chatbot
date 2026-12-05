import logging
import os
import json
from datetime import datetime
from logging.handlers import RotatingFileHandler, TimedRotatingFileHandler
import threading
from typing import Any, Dict, Optional

# ------------------ Logs directory setup ------------------
LOGS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs')
os.makedirs(LOGS_DIR, exist_ok=True)
try:
    os.chmod(LOGS_DIR, 0o777)
except Exception:
    pass
LOG_FILE = os.path.join(LOGS_DIR, 'app_logs.log')

# ------------------ Thread-local session filter ------------------
class SessionIDFilter(logging.Filter):
    def __init__(self):
        super().__init__()
        self.local = threading.local()

    def set(self, session_id: str):
        self.local.session_id = str(session_id) if session_id else "N/A"

    def filter(self, record):
        record.session_id = getattr(self.local, "session_id", "N/A")
        return True

SESSION_FILTER = SessionIDFilter()

# ------------------ Logger configuration ------------------
def configure_logger():
    logger = logging.getLogger("evchat")
    if getattr(logger, "_evchat_configured", False):
        return logger

    logger.handlers.clear()
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    # Format: datetime | level | session_id | logger_name | message
    formatter = logging.Formatter(
        '[%(asctime)s] [%(levelname)s] [Session: %(session_id)s] [%(name)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # File handler: rotate at midnight, keep dated backups
    file_handler = TimedRotatingFileHandler(
        LOG_FILE, when='midnight', interval=1, backupCount=30, encoding='utf-8'
    )
    file_handler.suffix = '%Y%m%d'
    file_handler.setFormatter(formatter)
    file_handler.addFilter(SESSION_FILTER)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.addFilter(SESSION_FILTER)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    logger._evchat_configured = True

    logger.debug("Logger configured successfully")
    return logger

# ------------------ Helpers ------------------
logger = configure_logger()


def set_session_id(session_id: Optional[str]):
    """Set session ID for the current thread/request so it appears in all log lines."""
    SESSION_FILTER.set(session_id or "N/A")


def get_logger(name: str):
    child_logger = logging.getLogger("evchat." + name)
    child_logger.setLevel(logging.DEBUG)
    return child_logger


def _safe_repr(obj: Any, max_len: int = 500) -> str:
    """Safe string repr for log messages; truncate long values."""
    if obj is None:
        return "None"
    if isinstance(obj, (dict, list)):
        try:
            s = json.dumps(obj, default=str, ensure_ascii=False)
        except Exception:
            s = str(obj)
    else:
        s = str(obj)
    s = s.replace("\n", " ").strip()
    return s[:max_len] + ("..." if len(s) > max_len else "")


def log_request(log: logging.Logger, endpoint: str, input_data: Dict[str, Any], session_id: Optional[str] = None):
    """Log incoming request with session_id and input. Call after set_session_id(session_id)."""
    if session_id:
        set_session_id(session_id)
    msg = f"[INPUT] endpoint={endpoint} | {_safe_repr(input_data)}"
    log.info(msg)


def log_response(log: logging.Logger, endpoint: str, output_data: Dict[str, Any], session_id: Optional[str] = None):
    """Log response/output. Call before returning."""
    if session_id:
        set_session_id(session_id)
    msg = f"[OUTPUT] endpoint={endpoint} | {_safe_repr(output_data)}"
    log.info(msg)
