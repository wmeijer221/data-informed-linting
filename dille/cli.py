"""Main module for the CLI app"""

from typing import List, Literal

import typer

from dille.api import analyze as api_analyze
from dille.api import extract as api_extract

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
    The code is preprocessed by dille and then analyzed with dille's Pylint-based checker.
    """

    messages = api_analyze(paths, dille_only, verbose)
    # TODO: `message.path` and `message.line` currently refer to the transformed copy of the
    # analyzed file, not the original file. See the TODO in `dille.api._do_analysis`.
    for message in messages:
        typer.echo(f"{message.path}:{message.line}:{message.column}: {message.msg_id} ({message.symbol}) {message.msg}")
    typer.echo(f"Found {len(messages)} issue(s).")


@app.command()
def extract(
    path: str = typer.Argument(..., help="File to extract a data pipeline from"),
    export_format: Literal["json", "puml", "html"] = typer.Option("puml", "--format", help="Export format"),
    verbose: bool = typer.Option(False, "--verbose", help="Show verbose logs"),
):
    """Extract and export the data pipeline from a Python file."""

    api_extract(path, export_format, verbose)


if __name__ == "__main__":
    app()
