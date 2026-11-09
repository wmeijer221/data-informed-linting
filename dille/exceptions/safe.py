import datetime
import logging
import tempfile
import traceback
from functools import wraps
from typing import Any, Callable, Concatenate, TextIO, overload

logger = logging.getLogger(__name__)


_SHARED_SAFETY_STATE: dict = {"file_handle": None, "run_safe_status": dict()}


def set_run_safe(target_method: str, run_safe: bool):
    status = get_run_safe_status()
    status[target_method] = run_safe
    logger.debug(f"Updating run safe status of {target_method} to {run_safe}.")


def set_global_run_safe(run_safe: bool):
    status = get_run_safe_status()

    for key in status.keys():
        set_run_safe(key, run_safe)


def get_run_safe_status() -> dict:
    status = _SHARED_SAFETY_STATE["run_safe_status"]
    return status


def create_shared_log_file() -> TextIO:
    temp_file = tempfile.NamedTemporaryFile(mode="a", delete=False, suffix=".log", prefix="error_log_")
    _SHARED_SAFETY_STATE["file_handle"] = temp_file
    logger.info(f"Created new error log at: {temp_file.name}")
    return temp_file  # type: ignore


def get_shared_log_file() -> TextIO:
    """Lazy initialization of a single global temp file."""
    if _SHARED_SAFETY_STATE["file_handle"] is None:
        create_shared_log_file()
    handle = _SHARED_SAFETY_STATE["file_handle"]
    return handle  # type: ignore


@overload
def safe[TObject, **TParams, TReturn](
    func: Callable[Concatenate[TObject, TParams], TReturn],
) -> Callable[Concatenate[TObject, TParams], TReturn | None]:
    """Overload method for `safe` used to decorate class methods."""
    ...


@overload
def safe[**TParams, TReturn](func: Callable[TParams, TReturn]) -> Callable[TParams, TReturn | None]:
    """Overload method for `safe` used to decorate standalone methods."""
    ...


def safe(func: Callable[..., Any]) -> Callable[..., Any | None]:
    """
    A decorator that wraps a method in a try-except block. Logs the exception.
    NOTE: Using this is an antipattern, so you really shouldn't; however, it
    helps when "the show must go on..."
    """

    func_tag = f"{func.__module__}.{func.__qualname__}"
    set_run_safe(func_tag, True)

    @wraps(func)
    def __safe_call_wrapper(*args, **kwargs) -> Any | None:
        try:
            return func(*args, **kwargs)
        except Exception as ex:
            return _handle_exception(func, func_tag, ex)

    return __safe_call_wrapper


def _handle_exception(func: Callable, func_tag: str, ex: Exception) -> None:
    status = get_run_safe_status()
    run_safe = status.get(func_tag, False)
    if not run_safe:
        logger.warning(f"`RUN_SAFE` is set to False, so `{func}` will now raise exceptions.")
        raise ex
    # Log the specific function name and the error encountered.
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_file = get_shared_log_file()
    logger.error(f"Method `{func.__name__}` raised `{repr(ex)}` (details in {log_file.name}).")
    lines = [
        f"--- Error Log [{timestamp}] ---\n",
        f"Function: {func.__name__}\n",
        f"Exception: {repr(ex)}\n",
        "Stack Trace:\n",
        traceback.format_exc(),
        "\n\n",
    ]
    log_file.writelines(lines)
    log_file.flush()
    return None
