"""Plugin for the pylint package which allows static code analysis on data science code."""

from __future__ import absolute_import

import logging

from dille import plugin

LOG_FORMAT = "%(levelname)s:%(name)s:%(lineno)d:%(message)s"

logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)

logger = logging.getLogger(__name__)

__version__ = "0.12.0"

logger.info(f"Initializing dille v{__version__}")

register = plugin.register  # pylint: disable=invalid-name
