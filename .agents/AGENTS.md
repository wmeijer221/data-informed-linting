# Project Context

## Technology Stack

- This is a Python project named `dille`, a data-informed linter built on Pylint. It is run through its own CLI/API (`dille analyze`, `dille.api.analyze`); running it as a Pylint plugin (`pylint --load-plugins=dille`) is not supported.
- Python support starts at 3.12.
- Dependency management and command execution use [uv](https://docs.astral.sh/uv/).
- The project environment is the repository-local `.venv`.
- `pyproject.toml` defines the project metadata, dependencies, development dependency group, and pytest configuration.
- `uv.lock` records the resolved dependency set.
- The package uses Hatchling as its build backend.
- Tests use pytest.

## Common Commands

```bash
uv sync --dev
uv run pytest
uv run python <script>
```

Use the repository's uv-managed environment and lockfile when installing dependencies or running Python tooling.
