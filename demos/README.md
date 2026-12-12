# Dille demos

Four short Jupyter notebooks that show what dille finds, and why. Each takes about five minutes to walk through.

| Notebook | What it shows | TOSEM rules |
|---|---|---|
| [01 · Same code, different data](01_same_code_different_data.ipynb) | The core idea: the same script is fine for one dataset and faulty for another. | D1 |
| [02 · Data faults](02_data_faults.ipynb) | Data that breaks the assumptions of a random forest: a wrong label, missing values, duplicate features, and an ID column. | D1, D2, D5, D6, D7 |
| [03 · Pipeline faults](03_pipeline_faults.ipynb) | Data leakage, evaluating on training data, a regression metric for a classifier, and model selection on test data. | S1, S3, S4, S5, S6 |
| [04 · Hyperparameter faults](04_hyperparameter_faults.ipynb) | Configurations that are wrong regardless of the data, and configurations that are only wrong for some data. | H1, H2, D3 |

If you only have time for one, pick the first.

## Running the notebooks

Install the dependencies (from the repository root):

```bash
uv sync --group demos
```

Then open a notebook in VS Code and select the Python interpreter in `.venv` as its kernel, or run `uv run --group demos --with jupyterlab jupyter lab demos/`.

The notebooks must run with this folder as their working directory, which is the default in VS Code and JupyterLab: dille resolves the paths passed to `pandas.read_csv` relative to the working directory.

## How the demos work

Each notebook writes a short ML script to `scripts/` (with `%%writefile`) and lints it with dille. The data is synthetic, generated with fixed seeds by [`make_datasets.py`](make_datasets.py) into `datasets/` the first time a notebook runs. Each dataset contains the characteristics that its demo is about, such as rare loan defaults or missing values.

[`demo_helpers.py`](demo_helpers.py) provides two functions:

- `lint(script)` runs dille through its Python API (`dille.api.analyze`) with only the TOSEM rules enabled, and shows each finding next to its line of code, with the rationale of the rule. This is equivalent to `dille analyze <script>` with the following configuration in `pyproject.toml`:

  ```toml
  [tool.dille]
  rule_include_tags = ["tosem"]
  ```

- `derive(script, new_script, replacements)` writes a copy of a script with a few strings replaced, and shows the diff. The notebooks use it to show that a single changed line (e.g., the dataset) changes dille's verdict.

## The TOSEM rules

The demos focus on the rules for scikit-learn's `RandomForestClassifier` from the study *Are we lost in the woods? Detecting silent semantic faults for random forest classifiers with data-informed static analysis* ([arXiv:2606.07709](https://doi.org/10.48550/arXiv.2606.07709)). In dille, these rules are tagged `tosem`, and each has a code for its fault: H for hyperparameter faults, D for data faults, and S for structural faults.

| Code | Rule | Flags | Demo |
|---|---|---|---|
| H1 | `RFC-0104` | A bootstrap sample size (`max_samples`) of 90% or more of the training data, given as a fraction or left at its default (all rows). | 04 |
| H2 | `RFC-0017` | 1,000 or more trees (`n_estimators`). | 04 |
| D1 | `RFC-0102` | Imbalanced classes in `y`, without `sample_weight`. | 01, 02 |
| D2 | `RFC-0108` | Features with a Spearman correlation of 0.8 or more, or of -0.8 or less. | 02 |
| D3 | `RFC-0106` | Trees without a size limit, on 100,000 or more rows. | 04 |
| D4 | `RFC-0107` | `max_features` outside 50–70% of the features, on data with 500 or more columns. | — |
| D5 | `RFC-0105` | Missing values in `X`, when the forest splits on the Gini index (`criterion="gini"`, the default). | 02 |
| D6 | `RFC-0109` | Features with very unequal numbers of distinct values. | 02 |
| D7 | `RFC-0101` | Labels of which half or more are unique. | 02 |
| S1 | `TTS-0201` | A stateful transformation (e.g., `SelectKBest` or `SimpleImputer`) fitted before `train_test_split`. | 03 |
| S2 | `RFC-0203` | Train and test data that were not split randomly. | — |
| S3 | `SKM-0201` | Test data that is used to compare several models. | 03 |
| S4 | `RFC-0206`, `RFC-0208` | Metrics or `scoring` values that do not suit classification. | 03 |
| S5 | `RFC-0202` | Train and test data that are preprocessed differently. | 03 |
| S6 | `RFC-0207` | A model that is evaluated on its training data. | 03 |

H1 only reads the code, so it doesn't judge a `max_samples` given as a number of rows. `RFC-0111`, which isn't part of the study, compares that number to the training data (demo 04).

D2, D6, and D7 are also checked when a forest is trained through a scikit-learn wrapper, such as `cross_val_score`, `GridSearchCV`, or `RFE` (e.g., rules `CVS-0101`, `GCV-0108`, and `RFE-0109`). See [`RandomForestClassifier.py`](../dille/rules/definitions/sklearn/ensemble/RandomForestClassifier.py) for the full list.
