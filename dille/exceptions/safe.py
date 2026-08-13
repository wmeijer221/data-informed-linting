import logging
from functools import wraps
from typing import Callable

logger = logging.getLogger(__name__)


_RUN_SAFE_STATUS = dict()


def set_run_safe(target_method: str, run_safe: bool):
    _RUN_SAFE_STATUS[target_method] = run_safe
    logger.debug(f"Updating run safe status of {target_method} to {run_safe}.")


def set_global_run_safe(run_safe: bool):
    for key in _RUN_SAFE_STATUS.keys():
        set_run_safe(key, run_safe)


def safe[TReturn](func: Callable[..., TReturn]):
    """
    A decorator that wraps a method in a try-except block. Logs the exception.
    NOTE: Using this is an antipattern, so you really shouldn't; however, it
    helps when "the show must go on..."
    """

    func_tag = f"{func.__module__}.{func.__qualname__}"
    set_run_safe(func_tag, True)

    @wraps(func)
    def __safe_call(*args, **kwargs) -> TReturn | None:
        try:
            return func(*args, **kwargs)
        except Exception as ex:
            # Log the specific function name and the error encountered
            logger.error((f"Error in method '{func.__name__}': {ex}",), exc_info=True)
            run_safe = _RUN_SAFE_STATUS.get(func_tag, False)
            if not run_safe:
                logger.warning(f"`RUN_SAFE` is set to False, so `{func}` will now raise exceptions.")
                raise ex
            return None

    return __safe_call
