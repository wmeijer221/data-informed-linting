# Configuring Dille

Dille reads its configuration from the `[tool.dille]` table of the `pyproject.toml` in the working directory. To use another file, set the `DILLE_CONFIG` environment variable to its path; that file can hold the configuration in a `[tool.dille]` table or in a top-level `[dille]` table. When you call `dille.api.analyze` with a `config` dictionary, Dille uses that dictionary instead of a file.

Dille has many settings, but most projects need at most the first two groups:

| Group | Settings | When you need it |
|---|---|---|
| [Selecting rules and guarantees](#selecting-rules-and-guarantees) | `rule_include_prefixes`, `rule_include_tags`, `rule_exclude_tags`, and the same for guarantees | To check only some of Dille's rules. |
| [Debugging](#debugging) | `write_safe_error_logs`, `write_invocation_counts_on_close`, `invocation_counts_output_file_path` | When a finding is missing or unexpected. |
| [Loading data](#loading-data) | `data_backend`, `sample_size` | When your datasets take long to load. |
| [Precomputed properties](#precomputed-properties) | `create_precomputed_files_on_close`, `global_precomputed_output_file_path`, `global_precomputed_input_file_path`, `local_precomputed_properties_file_name_format`, `precompute_loader_type`, `precompute_writer_type` | To analyze scripts without access to their datasets. |
| [Adding rules](#adding-rules-and-guarantees) | `rule_definition_packages`, `guarantee_definition_packages` | To check rules of your own. |

Dille stops with an error when the configuration contains a setting that it doesn't know, such as a misspelled one.

## Selecting rules and guarantees

Rules check the properties of the data and the code. Guarantees calculate the properties of the data that an API call returns; for example, `PRC-0001` calculates those of the data that `pandas.read_csv` reads. You'll usually only select rules: a rule can't check data whose guarantees aren't selected.

| Setting | Default | Description |
|---|---|---|
| `rule_include_prefixes` | `[]` | Only checks the rules whose ID starts with one of these prefixes, such as `"RFC-"` for all `RandomForestClassifier` rules. An empty list includes all rules. |
| `rule_include_tags` | `[]` | Only checks the rules that have **all** of these tags. An empty list includes all rules. |
| `rule_exclude_tags` | `["not implemented"]` | Skips the rules that have any of these tags. Your list replaces the default, so keep `"not implemented"` in it. |
| `guarantee_include_prefixes` | `[]` | The same as `rule_include_prefixes`, for guarantees. |
| `guarantee_include_tags` | `[]` | The same as `rule_include_tags`, for guarantees. |
| `guarantee_exclude_tags` | `["not implemented"]` | The same as `rule_exclude_tags`, for guarantees. |

A rule is checked only when it passes all three settings. Each rule is tagged with the kind of fault that it detects: `hyperparameter`, `data`, or `structural`. The rules of the study on random forests are also tagged `tosem`, and with the code of their fault, such as `tosem-d1` (see the [demos README](../demos/README.md#the-tosem-rules)). For example, this configuration checks the random forest rules of the study, without the structural ones:

```toml
[tool.dille]
rule_include_prefixes = ["RFC-"]
rule_include_tags = ["tosem"]
rule_exclude_tags = ["not implemented", "structural"]
```

## Debugging

These settings write files that show what went wrong during an analysis. The [README](../README.md#debugging) shows how to use them.

| Setting | Default | Description |
|---|---|---|
| `write_safe_error_logs` | `false` | Writes the stack trace of every error that Dille recovers from to an error log, `dille_v<version>_error_log_<random>.log` in the system's temporary directory (`$TMPDIR`, usually `/tmp`). Each run writes a log of its own; with `--verbose`, Dille logs its path. |
| `write_invocation_counts_on_close` | `false` | Writes, when the analysis ends, how often each rule, guarantee, and dataset was used, and how often that failed, as JSON. |
| `invocation_counts_output_file_path` | `dille_v<version>_invocation_counts.json` | The file that the invocation counts are written to, relative to the working directory. |

## Loading data

Dille calculates the properties of the datasets that a script reads with `pandas.read_csv`. It resolves their paths relative to the working directory.

| Setting | Default | Description |
|---|---|---|
| `data_backend` | `"complete_dataset"` | How Dille loads datasets: `"complete_dataset"` loads each dataset in full; `"sampled_dataset"` loads a random sample of `sample_size` rows, which is faster for large datasets; `"precomputed"` loads properties that an earlier analysis stored, to analyze a script without access to its datasets (see [below](#precomputed-properties)). |
| `sample_size` | `400` | The number of rows that `"sampled_dataset"` samples from each dataset, without replacement. It must not exceed the number of rows of a dataset: otherwise, Dille can't load that dataset, and the rules that check its data report nothing. |

With `"sampled_dataset"`, the properties of the data are estimated from a random sample, so findings on data that is close to a rule's threshold can differ between runs.

## Precomputed properties

With precomputed properties, Dille can analyze scripts without access to their datasets. An analysis with access to the datasets stores the properties that it calculates from them, and later analyses load these properties instead of the datasets (with `data_backend = "precomputed"`). For example, to analyze a script again without its datasets:

```toml
# An analysis with access to the datasets:
[tool.dille]
create_precomputed_files_on_close = true
global_precomputed_output_file_path = "properties.pickle"
```

```toml
# Later analyses, without access to the datasets:
[tool.dille]
data_backend = "precomputed"
global_precomputed_input_file_path = "properties.pickle"
```

Only `pandas.read_csv` loads stored properties; the properties of data derived from it, such as the outputs of `train_test_split`, are derived from them as usual. Stored properties currently only serve analyses of the same, unchanged script, as they're stored per `read_csv` call, by its location in the script. And as only the properties that the storing analysis calculated are stored, a later analysis can only check the rules whose properties were stored.

With a global properties file, the script must currently read its datasets by absolute path: the file stores each dataset by its absolute path, but the `"precomputed"` backend looks it up by the path as the script passes it to `read_csv` ([#145](https://github.com/wmeijer221/data-informed-linting/issues/145)). Local properties files don't have this problem. When a lookup fails, the rules that check that data report nothing, and the [error log](../README.md#debugging) shows a `KeyError`.

| Setting | Default | Description |
|---|---|---|
| `create_precomputed_files_on_close` | `false` | Stores the properties of the loaded datasets when the analysis ends. |
| `global_precomputed_output_file_path` | `data/dille_v<version>_precomputed_global.pickle`, in the folder that contains the `dille` package | The file in which the properties of all datasets are stored. In a clone of the repository, the default is in its `data/` folder; set your own path otherwise. |
| `global_precomputed_input_file_path` | None | The file from which `"precomputed"` loads properties. Without it, or when it doesn't exist, Dille loads them from the local file next to each dataset. |
| `local_precomputed_properties_file_name_format` | `.dille_v<version>_precomputed_{file_name}.pickle` | The name of the local file next to each dataset; `{file_name}` is replaced with the dataset's file name. Dille only writes local files when `global_precomputed_output_file_path` is `None`, which is only possible through `dille.api.analyze`. |
| `precompute_writer_type` | `"pickle"` | The format in which properties are stored: `"pickle"` or `"json"`. |
| `precompute_loader_type` | `"pickle"` | The format from which properties are loaded: `"pickle"` or `"json"`. |

## Adding rules and guarantees

| Setting | Default | Description |
|---|---|---|
| `rule_definition_packages` | `["dille.rules.definitions"]` | The Python packages from which Dille loads rules. Your list replaces the default, so keep `"dille.rules.definitions"` in it to keep Dille's own rules. |
| `guarantee_definition_packages` | `["dille.guarantees.definitions"]` | The same, for guarantees. |

The packages must be importable, so install them or add their folder to `PYTHONPATH`. A rule is a function decorated with `@rule` that returns whether a call satisfies the rule. For example, with this rule in `my_rules/__init__.py`:

```python
from dille.rules.decorators import rule
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.evaluators.hyperparameters.hyperparameters import hyperparameter_must_be_less_than


@rule(rule_id="MY-0001", api_endpoint="sklearn.ensemble.RandomForestClassifier", tags=["hyperparameter"])
def small_forest(context: RuleEvaluationContext) -> bool:
    """Our cluster can't train forests of 100 or more trees."""
    return hyperparameter_must_be_less_than(context, parameter="n_estimators", threshold=100, inclusive=False)
```

and this configuration:

```toml
[tool.dille]
rule_definition_packages = ["dille.rules.definitions", "my_rules"]
```

`PYTHONPATH=. dille analyze loan_model.py` also reports `MY-0001` for a forest of 200 trees. The rules in [`dille/rules/definitions/`](../dille/rules/definitions/) show more of what rules can check.

Dille evaluates a rule when it reaches the rule's call, before it has traced the code below that call, so a rule may only look at the code above it. A rule that depends on the code below its call, such as whether a fitted model is evaluated later, passes `requires_look_ahead=True` to `@rule`. Dille then evaluates it once it has traced the whole file, and reports it at its call, after the file's other messages.

A rule that returns `False` is reported at its call. When the cause of a fault lies elsewhere, such as the constructor that sets a hyperparameter that a rule checks at `fit`, the rule can return a `RuleResult` from `dille.rules.rule_result` instead, which is reported at each of its `related_nodes`. For example, `RuleResult(passed=False, related_nodes=(context.call_node, constructor), involvements=("detected", "cause"))` is reported at the call, and then at the constructor. A result without `related_nodes` is reported at the call, like `False`.
