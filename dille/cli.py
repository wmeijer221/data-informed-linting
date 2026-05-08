"""Main module for the CLI app"""

import logging
from typing import List

import typer
from pylint.lint import PyLinter
from pylint.lint import Run

from dille import LOG_FORMAT
from dille.base.dataset_api_conflict_checker import DatasetApiConflictChecker
from dille.base.config_loading import load_config


app = typer.Typer(help="dille: Data-Informed Static Analysis")


@app.callback()
def callback():
    pass


@app.command()
def analyze(
    paths: List[str] = typer.Argument(..., help="Files or directories to lint"),
    dille_only: bool = typer.Option(False, "--dille-only", help="Disable all non-dille pylint messages"),
    verbose: bool = typer.Option(False, "--verbose", help="Show verbose logs"),
):
    """
    Run the dille linter on the specified files or directories.
    This acts as a wrapper around pylint, automatically loading the dille plugin.
    """

    # TODO: Add option to analyze notebooks, parsing them automatically.

    if verbose:
        logging.basicConfig(level=logging.DEBUG, force=True, format=LOG_FORMAT)
    else:
        logging.basicConfig(level=logging.FATAL, force=True, format=LOG_FORMAT)

    args = ["--load-plugins=dille"] + paths

    if dille_only:
        # Instantiate checker to get the dynamically generated message prefixes
        config = load_config()
        linter = PyLinter()
        checker = DatasetApiConflictChecker(linter=linter, config=config)
        enable_names = list(checker.msgs.keys())

        args.append("--disable=all")
        args.append("--enable=" + ",".join(enable_names))

    Run(args)


if __name__ == "__main__":
    app()
