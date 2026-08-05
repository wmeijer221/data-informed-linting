import astroid
from pathlib import Path
import signal
import cProfile
import subprocess

from dille.base.dataset_api_conflict_checker import DatasetApiConflictCheckerConfig
from dille.api import analyze

from tests.util.checker_test_case_with_args import DilleCheckerTestCase


class TimeoutException(Exception):
    pass


def timeout_handler(signum, frame):
    raise TimeoutException("The analyze function timed out.")


SCRIPT = """
"""

SCRIPT_PATH = Path(__file__).parent.joinpath("files")
SCRIPT_PATH = SCRIPT_PATH.joinpath("my_test_file.py")


class TestExternalScript(DilleCheckerTestCase):
    """
    Utility test case that allows you to run the linter with a specific external script.
    If you want to use this, either don't push the changes to this script, or copy it to
    `test_external_script_copy.py`. That file is ignored by the .gitignore.
    """

    CHECKER_KWARGS = {
        "config": DatasetApiConflictCheckerConfig(
            data_backend="complete_dataset",
            create_precomputed_files_on_close=True,
            global_precomputed_output_file_path=None,
            load_depricated_guarantees=False,
            load_depricated_rules=False,
        )
    }

    def test_extenal_script_from_code(self):
        if SCRIPT.strip() == "":
            return
        body = astroid.parse(SCRIPT)
        self.walk(body)

    def test_extenal_script_from_file(self):
        if not SCRIPT_PATH.exists() or SCRIPT_PATH.is_dir():
            return
        with open(SCRIPT_PATH, "r", encoding="utf-8") as script_file:
            pycode = script_file.read()
        body = astroid.parse(pycode)
        self.walk(body)

    def test_external_script_with_api(self):
        if not SCRIPT_PATH.exists() or SCRIPT_PATH.is_dir():
            return
        config = {"load_depricated_guarantees": True}
        detected_faults = analyze([str(SCRIPT_PATH)], config=config, dille_only=True, verbose=True)
        print(detected_faults)
        pass

    def test_external_slow_script(self):
        if not SCRIPT_PATH.exists() or SCRIPT_PATH.is_dir():
            return
        config = {"load_depricated_guarantees": True}

        timeout_time = 10

        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(timeout_time)

        try:
            detected_faults = analyze([str(SCRIPT_PATH)], config=config, dille_only=True, verbose=True)
        except TimeoutError as ex:
            print(ex)
        print(detected_faults)

    def test_external_slow_script_profile(self):
        if not SCRIPT_PATH.exists() or SCRIPT_PATH.is_dir():
            return
        file_path = str(SCRIPT_PATH)
        code = f"""
import signal
from dille.api import analyze

class TimeoutException(Exception):
    pass

def timeout_handler(signum, frame):
    raise TimeoutException(f"The analyze function timed out.")

timeout_time = 30

signal.signal(signal.SIGALRM, timeout_handler)
signal.alarm(timeout_time)

analyze([r'{file_path}'], dille_only=True, verbose=True)
"""
        print(code)
        output_path = Path("./prof/test_external_slow_script_profile.prof").absolute().resolve()
        output_path = str(output_path)
        print(f"{output_path}")
        cProfile.run(code, output_path)

        # Generates an SVG with the results.
        gprof_cmd = ["gprof2dot", "-f", "pstats", output_path]
        svg_output_path = Path("./prof/test_external_slow_script_profile.svg").absolute().resolve()
        svg_output_path = str(svg_output_path)
        dot_cmd = ["dot", "-Tsvg", "-o", svg_output_path]

        gprof_proc = subprocess.Popen(gprof_cmd, stdout=subprocess.PIPE)
        dot_proc = subprocess.Popen(dot_cmd, stdin=gprof_proc.stdout)

        if gprof_proc.stdout:
            gprof_proc.stdout.close()

        dot_proc.communicate()
