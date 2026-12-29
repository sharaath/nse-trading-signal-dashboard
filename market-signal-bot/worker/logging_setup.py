import logging
import os
import sys
import threading
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
_LOG_SETUP_LOCK = threading.Lock()
_ACTIVE_WORKER_HANDLER: Optional[RotatingFileHandler] = None
_ACTIVE_WORKER_DATE: Optional[str] = None
_ORIGINAL_STDOUT = None
_ORIGINAL_STDERR = None


class _DailyRotatingWorkerFileHandler(RotatingFileHandler):
    """RotatingFileHandler that writes to logs/YYYY-MM-DD/worker.log and rolls over on IST date change."""

    def __init__(
        self,
        base_logs_dir: Path,
        max_bytes: int = 10 * 1024 * 1024,
        backup_count: int = 5,
    ):
        self.base_logs_dir = Path(base_logs_dir)
        self.current_date_ist = datetime.now(timezone.utc).astimezone(IST).strftime("%Y-%m-%d")
        target = self._target_path(self.current_date_ist)
        target.parent.mkdir(parents=True, exist_ok=True)
        super().__init__(
            str(target),
            mode="a",
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )

    def _target_path(self, date_str: str) -> Path:
        return self.base_logs_dir / date_str / "worker.log"

    def emit(self, record: logging.LogRecord) -> None:
        today_str = datetime.now(timezone.utc).astimezone(IST).strftime("%Y-%m-%d")
        if today_str != self.current_date_ist:
            try:
                self.acquire()
                if today_str != self.current_date_ist:
                    self.current_date_ist = today_str
                    target = self._target_path(today_str)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if self.stream:
                        self.stream.close()
                        self.stream = None
                    self.baseFilename = os.path.abspath(str(target))
                    self.stream = self._open()
            finally:
                self.release()
        super().emit(record)


class _StreamToLogger:
    """Tees stdout/stderr writes into the worker logger while still echoing to the original stream."""

    def __init__(self, orig_stream, target_logger: logging.Logger, level: int):
        self._orig = orig_stream
        self._logger = target_logger
        self._level = level
        self._buf = ""
        self._lock = threading.Lock()
        self._local = threading.local()

    def write(self, data: str) -> int:
        if getattr(self._local, "writing", False):
            return self._orig.write(data) if self._orig else len(data)
        self._local.writing = True
        try:
            written = 0
            if self._orig is not None:
                try:
                    written = self._orig.write(data)
                except Exception:
                    written = len(data)
            else:
                written = len(data)
            if data:
                with self._lock:
                    self._buf += data
                    while "\n" in self._buf:
                        line, self._buf = self._buf.split("\n", 1)
                        clean = line.rstrip("\r")
                        if clean.strip():
                            self._logger.log(self._level, clean)
            return written
        finally:
            self._local.writing = False

    def flush(self) -> None:
        if getattr(self._local, "writing", False):
            return
        self._local.writing = True
        try:
            if self._orig is not None:
                try:
                    self._orig.flush()
                except Exception:
                    pass
            with self._lock:
                clean = self._buf.rstrip("\r\n")
                self._buf = ""
            if clean.strip():
                self._logger.log(self._level, clean)
        finally:
            self._local.writing = False

    def isatty(self) -> bool:
        return bool(getattr(self._orig, "isatty", lambda: False)())

    @property
    def encoding(self) -> str:
        return getattr(self._orig, "encoding", "utf-8")


def setup_worker_logging(
    base_logs_dir: Optional[Path] = None,
    tee_stdio: bool = True,
    max_bytes: int = 10 * 1024 * 1024,
    backup_count: int = 5,
) -> Path:
    """
    Configures root logging + optional stdout/stderr tee to logs/YYYY-MM-DD/worker.log
    with daily IST directory rollover and size-based rotation.
    """
    global _ACTIVE_WORKER_HANDLER, _ACTIVE_WORKER_DATE, _ORIGINAL_STDOUT, _ORIGINAL_STDERR

    if base_logs_dir is None:
        base_logs_dir = Path(__file__).resolve().parent.parent / "logs"
    else:
        base_logs_dir = Path(base_logs_dir)

    with _LOG_SETUP_LOCK:
        root_logger = logging.getLogger()
        if root_logger.level == logging.NOTSET or root_logger.level > logging.INFO:
            root_logger.setLevel(logging.INFO)

        if _ACTIVE_WORKER_HANDLER is not None:
            try:
                root_logger.removeHandler(_ACTIVE_WORKER_HANDLER)
                _ACTIVE_WORKER_HANDLER.close()
            except Exception:
                pass

        handler = _DailyRotatingWorkerFileHandler(
            base_logs_dir=base_logs_dir,
            max_bytes=max_bytes,
            backup_count=backup_count,
        )
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s IST [%(levelname)s] %(name)s: %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        root_logger.addHandler(handler)
        _ACTIVE_WORKER_HANDLER = handler
        _ACTIVE_WORKER_DATE = handler.current_date_ist

        if tee_stdio:
            if _ORIGINAL_STDOUT is None:
                _ORIGINAL_STDOUT = sys.stdout
            if _ORIGINAL_STDERR is None:
                _ORIGINAL_STDERR = sys.stderr
            stdout_logger = logging.getLogger("worker.stdout")
            stderr_logger = logging.getLogger("worker.stderr")
            sys.stdout = _StreamToLogger(_ORIGINAL_STDOUT, stdout_logger, logging.INFO)  # type: ignore[assignment]
            sys.stderr = _StreamToLogger(_ORIGINAL_STDERR, stderr_logger, logging.ERROR)  # type: ignore[assignment]

        return Path(handler.baseFilename)
