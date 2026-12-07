# Dille 🍃

[![CI](https://github.com/wmeijer221/data-informed-linting/actions/workflows/ci.yml/badge.svg)](https://github.com/wmeijer221/data-informed-linting/actions/workflows/ci.yml)
[![GitHub release](https://img.shields.io/badge/Release-0.14.2-8A2BE2)](https://github.com/wmeijer221/data-informed-linting/releases/tag/0.14.2)
[![Project size](https://img.shields.io/badge/Project_size-29047_LOC,_20495_SLOC-146ab5)](./scripts/project_complexity/complexity_over_time.pdf)
[![Maintainability index](https://img.shields.io/badge/Maintainability-A_(71.7_±_20.1)-44cc11)](./scripts/project_complexity/complexity_over_time.pdf)
[![Code coverage](https://img.shields.io/badge/Coverage-72%25-yellow)](https://github.com/wmeijer221/data-informed-linting/actions/workflows/ci.yml)


Dille is a static analysis prototype for machine learning and statistical software that detects semantic faults by leveraging data characteristics. It is built on top of [Pylint](https://pylint.pycqa.org/).

Dille reads the datasets that a script loads, so it can tell that the same script is fine for one dataset and faulty for another.

## Demos

The [demo notebooks](demos/) show what Dille finds in short scripts that train a random forest, and why. Each takes about five minutes:

1. [Same code, different data](demos/01_same_code_different_data.ipynb): the core idea. If you only have time for one, pick this one.
2. [Data faults](demos/02_data_faults.ipynb): data that breaks the assumptions of a random forest, such as a wrong label, missing values, duplicate features, and an ID column.
3. [Pipeline faults](demos/03_pipeline_faults.ipynb): data leakage, evaluating on training data, a regression metric for a classifier, and model selection on test data.
4. [Hyperparameter faults](demos/04_hyperparameter_faults.ipynb): configurations that are wrong regardless of the data, and configurations that are only wrong for some data.

See [demos/README.md](demos/README.md) for how to run them.

## Features

Dille detects semantic faults that standard linters miss: code that runs without errors, but trains or evaluates a model in a way that doesn't suit its data. It detects three kinds of faults, shown here for scikit-learn's `RandomForestClassifier`:

- **Hyperparameter faults**: configurations that are unsuitable on their own or for the data. For example, a forest of 1,000 or more trees (`n_estimators`), a bootstrap sample (`max_samples`) of 80% or more of the training data, or trees without a size limit on 100,000 or more rows.
- **Data faults**: data that breaks the assumptions of a random forest. For example, imbalanced classes in `y` that are fitted without `sample_weight`, missing values in `X` while the forest splits on the Gini index (`criterion="gini"`, the default), or features with a Spearman correlation of 0.8 or more.
- **Structural faults**: mistakes in the pipeline around the forest. For example, fitting a `SimpleImputer` or `SelectKBest` before `train_test_split` (data leakage), preprocessing the train and test data differently, evaluating the forest on its training data, or scoring it with a regression metric.

The random forest rules are the subject of [our study](https://doi.org/10.48550/arXiv.2606.07709); the [demos README](demos/README.md#the-tosem-rules) lists them. Dille also has rules for other scikit-learn estimators, transformers, and model selection utilities, such as `LogisticRegression`, `StandardScaler`, and `GridSearchCV`.

## Installation

Dille requires Python 3.12 or later. You can install it using pip:

```bash
pip install dille
```

Or using uv:

```bash
uv pip install dille
```

## Usage

You can use Dille from the command line or from Python. Either way, run it from the directory that your script runs from: Dille loads the datasets that the script reads (e.g., with `pandas.read_csv`), and resolves their paths relative to the working directory.

### Command line

`dille analyze` lints Python scripts. For example, this script trains a random forest on `datasets/loans.csv`, in which only about 10% of the loans default:

```python
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

loans = pd.read_csv("datasets/loans.csv")
X = loans[["age", "income", "loan_amount", "credit_score", "years_employed"]]
y = loans["defaulted"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

model = RandomForestClassifier(n_estimators=200, max_samples=0.7, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.1%}")
```

```console
$ dille analyze loan_model.py
loan_model.py:13:0: W5240 (RFC-0102) No Class Imbalance On Fit
loan_model.py:13:0: W5249 (RFC-0201) Use Cross Validation
Found 2 issue(s).
```

Dille reports that the forest is fitted on imbalanced classes without `sample_weight` (`RFC-0102`), and that it isn't trained with cross-validation (`RFC-0201`). With a dataset in which both classes are equally common, the same script only gets the second finding.

Each finding has the format `<file>:<line>:<column>: <message ID> (<rule ID>) <rule name>`. The message IDs (`W52xx`) are numbered when the rules are loaded, so they change with the selected rules: refer to a rule by its rule ID instead. The rule ID starts with a code for the API that the rule checks, such as `RFC` for `RandomForestClassifier`. The command exits with status 0, also when it finds issues.

`dille analyze` takes the following arguments and options:

| Argument or option | Description |
|---|---|
| `PATHS...` | The Python files to lint (not directories). The analysis state currently leaks from one file into the next ([#87](https://github.com/wmeijer221/data-informed-linting/issues/87)), so for reliable results, lint one file per run. |
| `--dille-only` | Has no visible effect: it disables all Pylint messages other than Dille's, but Dille doesn't run Pylint's standard checkers anyway (e.g., for missing docstrings or unused imports; run `pylint` for those). It's a remnant of when Dille ran as a Pylint plugin, and will be removed ([#142](https://github.com/wmeijer221/data-informed-linting/issues/142)). |
| `--verbose` | Shows Dille's debug logs, such as the data properties that it calculates and the errors that it recovers from. These help to find out why a finding is missing or unexpected (see [Debugging](#debugging)). |

`dille extract` exports the data pipeline that Dille extracts from a script: the calls that load, transform, and model the data, their arguments (including defaults), and how the data flows between them. It writes the pipeline to `dille_v<version>_export_<script name>.<format>` next to the script. `dille extract` is experimental: parts of the export are unfinished ([#107](https://github.com/wmeijer221/data-informed-linting/issues/107)), and the exported pipeline refers to lines of the script as Dille transformed it, rather than to the original script ([#88](https://github.com/wmeijer221/data-informed-linting/issues/88)).

| Argument or option | Description |
|---|---|
| `PATH` | The Python script to extract the pipeline from. |
| `--format` | The export format: `puml` (PlantUML, the default), `json`, or `html`. |
| `--verbose` | Shows Dille's debug logs. |

### Python

`dille.api.analyze` takes the same arguments as the command line, and returns the findings as Pylint `Message` objects:

```python
from dille.api import analyze

messages = analyze(["loan_model.py"], config=dict(rule_include_tags=["tosem"]))
for message in messages:
    print(message.line, message.symbol, message.msg)
```

Its `config` takes the same settings as the [configuration](#configuration) file. When you pass it, Dille doesn't read the configuration file. `dille.api.extract(path, export_format)` exports a pipeline like `dille extract` does, and returns the path of the exported file.

### Configuration

Dille reads its configuration from the `[tool.dille]` table of the `pyproject.toml` in the working directory (not in the directory of the linted script). To use another file, set the `DILLE_CONFIG` environment variable to its path. That file can hold the configuration in a `[tool.dille]` table or in a top-level `[dille]` table:

```bash
DILLE_CONFIG=configs/dille.toml dille analyze loan_model.py
```

Without a configuration, Dille checks all its rules, except those tagged `not implemented`. Most often, you'll want to select fewer rules:

| Setting | Default | Description |
|---|---|---|
| `rule_include_prefixes` | `[]` | Only checks the rules whose ID starts with one of these prefixes, such as `"RFC-"` for all random forest rules. An empty list includes all rules. |
| `rule_include_tags` | `[]` | Only checks the rules that have **all** of these tags. An empty list includes all rules. |
| `rule_exclude_tags` | `["not implemented"]` | Skips the rules that have any of these tags. Your list replaces the default, so keep `"not implemented"` in it. |

Each rule is tagged with the kind of fault that it detects (`hyperparameter`, `data`, or `structural`). The rules of our study on random forests are also tagged `tosem`, and with the code of their fault (e.g., `tosem-d1` for imbalanced classes). For example, this configuration only checks the random forest rules of the study, without the structural ones:

```toml
[tool.dille]
rule_include_prefixes = ["RFC-"]
rule_include_tags = ["tosem"]
rule_exclude_tags = ["not implemented", "structural"]
```

Dille has many more settings, such as for selecting guarantees, sampling large datasets, and adding rules of your own. [docs/configuration.md](docs/configuration.md) groups and describes them all.

### Debugging

When a rule fails, for example because Dille can't find a dataset or trace a call, Dille continues the analysis, but the rule doesn't report anything. So when a finding is missing, check whether its rule failed. Two files help with that, which you can enable in your configuration:

```toml
[tool.dille]
write_safe_error_logs = true
write_invocation_counts_on_close = true
```

- **The invocation counts** show, per rule, guarantee, and dataset, how often Dille used it and how often that failed. Dille writes them as JSON to `dille_v<version>_invocation_counts.json` in the working directory when the analysis ends (set `invocation_counts_output_file_path` to change the path).
- **The error log** holds the stack trace of every error that Dille recovered from. Dille writes it to `dille_v<version>_error_log_<random>.log` in the system's temporary directory (`$TMPDIR`, usually `/tmp`). With `--verbose`, Dille logs the path of the error log, and a line for each error.

For example, when `loan_model.py` reads a dataset that doesn't exist, Dille only reports `RFC-0201`. The invocation counts (here with only `RFC-0102` and `RFC-0201` selected) show that the dataset couldn't be read, and that `RFC-0102` failed:

```json
{
    "dataset_access": {
        "/home/me/loans/datasets/missing.csv": {"failed_with_error": 1, "no_error": 0}
    },
    "guarantee": {
        "PRC-0001": {"failed_with_error": 1, "no_error": 0},
        "SUB-0001": {"failed_with_error": 0, "no_error": 1},
        "TTS-0001": {"failed_with_error": 1, "no_error": 1}
    },
    "rule": {
        "RFC-0102": {"failed_with_error": 1, "no_error": 0},
        "RFC-0201": {"failed_with_error": 0, "no_error": 1}
    }
}
```

The error log then shows where each failure happened. Dille analyzes a normalized copy of the script, in which, for example, the arguments of calls are extracted into variables such as `_dil_cae_1`, so the code in the error log can differ from yours. To see how Dille traced the data through the script, export its data pipeline with `dille extract` (experimental).

#### `F0001` and `E0001` errors

Dille transforms each script before it analyzes it. In some cases, the transformation fails or produces code with a syntax error, even when the script itself is syntactically correct. Dille then doesn't analyze the script, and reports one of these errors about its transformed copy, `dille_v<version>_transformed_<script>`, instead:

- `F0001` (`fatal`): the transformation failed, so there is no transformed copy, which Pylint reports as a missing module ([#89](https://github.com/wmeijer221/data-informed-linting/issues/89)). A syntax error in the script itself also leads to this error. The error log shows why the transformation failed.
- `E0001` (`syntax-error`): the transformed copy has a syntax error. The reported line refers to the transformed copy, which Dille deletes after the analysis, rather than to your script.

If your script is syntactically correct, please [report the error](https://github.com/wmeijer221/data-informed-linting/issues) with the script.

## Contributing

Contributions are welcome, from bug reports to new rules.

- **Issues**: Report bugs and propose features in the [issue tracker](https://github.com/wmeijer221/data-informed-linting/issues). Start the title with `[Bug]`, `[Feature]`, or `[Refactor]`. For a bug, include a minimal script, a description of its data, and what Dille reported compared to what you expected.
- **Target branch**: If a release branch is open (named `release-x-y-z`, e.g., `release-0-14-3`), it is likely the most reasonable branch to target with your pull request, as it collects the changes for the next release. Otherwise, target `develop`. Don't target `main`, which only receives releases.
- **Setup**: Dille uses [uv](https://docs.astral.sh/uv/) for dependency management. Clone the repository and install the dependencies with `uv sync --dev`.
- **Tests**: Add tests for your change, and run them with `make test` (or `uv run pytest`). When you mark a test as `xfail` or `skip`, or leave a `TODO`, reference its issue (e.g., `(#87)`).
- **Formatting**: Dille is formatted with Black, with a line length of 128, and its imports are sorted with isort. `make clean` sorts and formats the Python files that changed on your branch, and `make lint` checks them with Black and Flake8, as CI does.
- **Conventions**: The skills in [`.agents/skills/`](.agents/skills/) describe the project's code style, test structure, and architecture. They are written for coding agents, but are just as useful to read yourself.

## License

This project is licensed under the MIT License.

## Related publications

- Willem Meijer, Louis Ohl, Kristian Sandahl, and Dániel Varró. 2026. Are we lost in the woods? Detecting silent semantic faults for random forest classifiers with data-informed static analysis. _arXiv._ https://doi.org/10.48550/arXiv.2606.07709
- Willem Meijer, Kristian Sandahl, and Dániel Varró. 2026. Data-aware Static Analysis: Improving Detection of Semantic Faults in Machine Learning Code Using Data Characteristics. In _Proceedings of IEEE/ACM 48th International Conference on Software Engineering: New Ideas and Emerging Results (ICSE-NIER ’26)._ ACM, New York, NY, USA, 5 pages. https://doi.org/10.1145/3786582.3786805
