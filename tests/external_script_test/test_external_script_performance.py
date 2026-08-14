import cProfile
import logging
import os
import signal
import subprocess
from contextlib import contextmanager
from pathlib import Path

from dille.api import analyze, extract
from tests.external_script_test.external_script_test_case import SCRIPT_PATH, only_when_file_exists

logger = logging.getLogger(__name__)


class TestExternalScript:
    """
    Utility test case that allows you to run the linter with a specific external script.
    If you want to use this, either don't push the changes to this script, or copy it to
    `test_external_script_copy.py`. That file is ignored by the .gitignore.
    """

    class _TimeoutException(Exception):
        pass

    @staticmethod
    def _timeout_handler(signum, frame):
        raise TestExternalScript._TimeoutException("The analyze function timed out.")

    TIMEOUT_TIME = 10

    @contextmanager
    def _run_with_timeout(self, timeout: int):
        signal.signal(signal.SIGALRM, TestExternalScript._timeout_handler)
        signal.alarm(timeout)
        try:
            yield
        except TimeoutError as ex:
            print(ex)
            raise ex

    @contextmanager
    def _run_with_profiler(self, output_path: Path):
        output_path_ = str(output_path)
        if not output_path.parent.exists():
            os.makedirs(output_path.parent, exist_ok=True)

        profiler = cProfile.Profile()
        profiler.enable()

        yield

        profiler.disable()
        profiler.dump_stats(output_path_)

        # Generates an SVG with the results.
        gprof_cmd = ["gprof2dot", "-f", "pstats", output_path]
        svg_output_path = str(output_path.with_suffix(".svg"))
        dot_cmd = ["dot", "-Tsvg", "-o", svg_output_path]

        gprof_proc = subprocess.Popen(gprof_cmd, stdout=subprocess.PIPE)
        dot_proc = subprocess.Popen(dot_cmd, stdin=gprof_proc.stdout)

        if gprof_proc.stdout:
            gprof_proc.stdout.close()

        dot_proc.communicate()

    @only_when_file_exists
    def test_extract_with_timeout(self):
        with self._run_with_timeout(self.TIMEOUT_TIME):
            extract(str(SCRIPT_PATH), verbose=True, export_format="puml")
        pass

    @only_when_file_exists
    def test_analyze_with_timeout(self):
        with self._run_with_timeout(self.TIMEOUT_TIME):
            detected_faults = analyze([str(SCRIPT_PATH)], verbose=True, dille_only=True)
            print(detected_faults)

    @only_when_file_exists
    def test_profile_analyze_with_timeout(self):
        output_path = Path("./prof/test_profile_analyze_with_timeout.prof").absolute().resolve()
        logger.info(output_path)
        with self._run_with_profiler(output_path):
            self.test_analyze_with_timeout()

    @only_when_file_exists
    def test_profile_extract_with_timeout(self):
        output_path = Path("./prof/test_profile_extract_with_timeout.prof").absolute().resolve()
        logger.info(output_path)
        with self._run_with_profiler(output_path):
            self.test_extract_with_timeout()
