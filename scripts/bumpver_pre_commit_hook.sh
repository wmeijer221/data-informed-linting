#! /bin/bash

# Exports the current requirements to a requirements.txt file,
# for anyone who doesn't want to use uv for dependency management.
uv pip compile pyproject.toml -o requirements.txt

# Updates the complexity metrics.
python ./scripts/project_complexity/update_complexity_metrics.py

# Runs the full test suite with coverage and updates the coverage badge.
python ./scripts/code_coverage/update_code_coverage.py

# Formats and lints the Python files changed on this branch. Lint failures are
# reported but don't stop the version bump.
make clean lint || echo "Lint reported issues (see above); continuing."

# Stages changes, so it's added to the automatic bumpver commit.
git add -A
