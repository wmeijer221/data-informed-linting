# Dille 🍃

[![CI](https://github.com/wmeijer221/data-informed-linting/actions/workflows/ci.yml/badge.svg)](https://github.com/wmeijer221/data-informed-linting/actions/workflows/ci.yml)
[![GitHub release](https://img.shields.io/badge/Release-0.13.2-8A2BE2)](https://github.com/wmeijer221/data-informed-linting/releases/tag/0.13.2)
[![Project size](https://img.shields.io/badge/Project_size-15435_LOC,_11064_SLOC-146ab5)](./scripts/project_complexity/complexity_over_time.pdf)
[![Maintainability index](https://img.shields.io/badge/Maintainability-A_(70.3_±_21.5)-44cc11)](./scripts/project_complexity/complexity_over_time.pdf)
[![Code coverage](https://img.shields.io/badge/Coverage-72%25-yellow)](https://github.com/wmeijer221/data-informed-linting/actions/workflows/ci.yml)


Dille is a static analysis prototype for machine learning and statistical software that detects semantic faults by leveraging data characteristics. It is built on top of [Pylint](https://pylint.pycqa.org/).

## Features

Dille focuses on detecting semantic faults that standard linters miss, specifically in three categories:

- **Hyperparameter Faults**: Detects invalid or suboptimal hyperparameter configurations (e.g., initializing a `KNearestNeighborsClassifier` with $k < 1$).
- **Data-related Faults**: Identifies inconsistencies between the model and the data (e.g., training a `RandomForestClassifier` with a mix of continuous and categorical variables without proper handling).
- **Structural Faults**: Catches pipeline issues, such as preprocessing training data but neglecting to apply the same transformations to test data.

## Installation

You can install `dille` using pip:

```bash
pip install dille
```

Or using uv:

```bash
uv pip install dille
```

## Usage

You can use `dille` as a standalone command-line interface (CLI) tool or programmatically via `dille.api`.

### Standalone CLI

The easiest way to use `dille` is via its standalone CLI, which preprocesses your code and runs dille's Pylint-based checker on it.

```bash
dille analyze your_script.py
```

**CLI Flags:**
- `--dille-only`: Suppresses all standard Pylint messages (e.g., missing docstrings) and only reports `dille`-specific data-informed linting rules. This is highly recommended if you only want to see data-related faults.
- `--verbose`: Enables verbose debug logging to help troubleshoot rule evaluation and parsing.

Example:
```bash
dille analyze your_script.py --dille-only --verbose
```

### Configuration

Rule and guarantee sets can be selected independently in `pyproject.toml`. Empty
include lists leave all entries eligible; excluded tags default to
`["not implemented"]`.

```toml
[tool.dille]
rule_include_prefixes = ["RFC-0102"]
rule_include_tags = ["data"]
rule_exclude_tags = ["not implemented"]
guarantee_include_prefixes = []
guarantee_include_tags = []
guarantee_exclude_tags = ["not implemented"]
```


## Development

This project uses [uv](https://docs.astral.sh/uv/) for dependency management.

1.  Clone the repository:
    ```bash
    git clone https://github.com/wmeijer221/data-informed-linting.git
    cd data-informed-linting
    ```

2.  Install dependencies:
    ```bash
    uv sync --dev
    ```

3.  Run tests:
    ```bash
    make test
    # or
    uv run pytest
    ```

## Troubleshooting

### Tests etc. are not working in vscode

When, e.g., the tests fail to load in the vscode "Testing" panel, this might be because vscode uses the global Python installation rather than the virtual environment.
This project uses the repository's `.venv` for both `uv` and VS Code. Run `uv sync --dev` to create/update it, then run `Ctrl+Shift+P` (to open the VS Code command panel), select `Python: Select Interpreter`, and choose the Python interpreter in the repository's `.venv` folder. Do not select a separate environment under `/home/vscode`.

## License

This project is licensed under the MIT License.

## Related pubications

- Willem Meijer, Kristian Sandahl, and Dániel Varró. 2026. Data-aware Static Analysis: Improving Detection of Semantic Faults in Machine Learning Code Using Data Characteristics. In _Proceedings of IEEE/ACM 48th International Conference on Software Engineering: New Ideas and Emerging Results (ICSE-NIER ’26)._ ACM, New York, NY, USA, 5 pages. https://doi.org/10.1145/3786582.3786805
- Willem Meijer, Louis Ohl, Kristian Sandahl, and Dániel Varró. 2026. Are we lost in the woods? Detecting silent semantic faults for random forest classifiers with data-informed static analysis. _arXiv._ https://doi.org/10.48550/arXiv.2606.07709
