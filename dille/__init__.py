"""Data-informed static analysis of data science and machine learning code."""

from __future__ import absolute_import

import logging

LOG_FORMAT = "%(levelname)s:%(name)s:%(lineno)d:%(message)s"

logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)

logger = logging.getLogger(__name__)

__version__ = "0.14.4"

logger.info(f"Initializing dille v{__version__}")
