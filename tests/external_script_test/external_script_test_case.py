import logging
import os
import shutil
from pathlib import Path

SCRIPT_PATH = Path(__file__).parent.joinpath("data")
SCRIPT_PATH = SCRIPT_PATH.joinpath("my_test_file.py")
SCRIPT_PATH = SCRIPT_PATH.absolute().resolve()


logger = logging.getLogger(__name__)


def _purge_all_siblings(keep_file: Path):
    folder_path = keep_file.parent

    for name in os.listdir(folder_path):
        path = os.path.join(folder_path, name)
        if os.path.abspath(path) == str(keep_file):
            continue
        if os.path.isdir(path):
            shutil.rmtree(path)
        else:
            os.remove(path)


def only_when_file_exists(func):
    """
    Wrapper that automatically skips a test when the SCRIPT_PATH does not exist.
    It deletes all files in the target folder if the file exists (i.e., deleting
    stale files).
    """

    def wrapper(*args, **kwargs):
        if not SCRIPT_PATH.exists() or SCRIPT_PATH.is_dir():
            logger.info("Skipping test because the testing target file does not exist.")
            return
        _purge_all_siblings(SCRIPT_PATH)
        return func(*args, **kwargs)

    return wrapper
