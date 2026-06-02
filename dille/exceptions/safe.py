from functools import wraps
import logging

logger = logging.getLogger(__name__)


def safe(func):
    """
    A decorator that wraps a method in a try-except block. Logs the exception.
    NOTE: Using this is an antipattern, so you really shouldn't; however, it
    helps when "the show must go on..."
    """

    @wraps(func)
    def __safe_call(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            # Log the specific function name and the error encountered
            logger.error(f"Error in method '{func.__name__}': {e}", exc_info=True)
            return None

    return __safe_call
