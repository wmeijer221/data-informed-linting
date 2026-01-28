"""Plugin for the pylint package which allows static code analysis on data science code."""

from __future__ import absolute_import
import logging

from dille import plugin


logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(lineno)d:%(message)s")

logger = logging.getLogger(__name__)

__version__ = "0.9.0"

logger.info(f"Initializing dille v{__version__}")

register = plugin.register  # pylint: disable=invalid-name
