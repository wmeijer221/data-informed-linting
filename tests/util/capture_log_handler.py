from contextlib import contextmanager
import logging

import regex as re


class CaptureLogHandler(logging.Handler):
    ALL = -1

    def __init__(self, levelno: int, ignore_pattern: str | re.Pattern | None = None):
        self._levelno = levelno
        self._ignore_pattern = ignore_pattern
        self.messages = []
        super().__init__()

    def emit(self, record):
        if self._levelno == CaptureErrorHandler.ALL or record.levelno == self._levelno:
            msg = self.format(record)
            if isinstance(self._ignore_pattern, str) and self._ignore_pattern in msg:
                return
            elif self._ignore_pattern is not None and re.match(self._ignore_pattern, msg):
                return
            if self._levelno == CaptureErrorHandler.ALL:
                self.messages.append((record.levelno, msg))
            else:
                self.messages.append(msg)

    @contextmanager
    def listen(self, logger):
        logger.addHandler(self)
        yield
        logger.removeHandler(self)


class CaptureErrorHandler(CaptureLogHandler):
    def __init__(self, ignore_pattern: str | re.Pattern | None = None):
        super().__init__(logging.ERROR, ignore_pattern)


class CaptureWarningHandler(CaptureLogHandler):
    def __init__(self, ignore_pattern: str | re.Pattern | None = None):
        super().__init__(logging.WARNING, ignore_pattern)
