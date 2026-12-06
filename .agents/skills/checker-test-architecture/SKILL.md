---
name: checker-test-architecture
description: "Use when writing or changing repository tests for Dille checkers, structuring test modules into test classes, understanding the custom Checker test harness, testing tracers or resolvers on a walked script without rules, managing test resources, or adding generated test datasets."
---

# Checker Test Architecture

Use this skill when adding or changing tests in this repository, especially tests
for individual Dille checkers and tests that need generated datasets.

## Test Name Conventions

Use descriptive `snake_case` names that begin with `test_` and describe the
observable behavior. Prefer a present-tense, verb-first phrase after the
prefix:

- `test_allows_legal_transformation_before_split`
- `test_reports_illegal_transformation_before_legal_transformation`
- `test_rejects_missing_target_column`
- `test_returns_empty_result_for_no_matches`
- `test_raises_value_error_for_invalid_input`

Use an active verb such as `allows`, `reports`, `rejects`, `returns`, `raises`,
`detects`, or `preserves`, followed by the relevant scenario or condition.
Prefer this over noun-first names and passive constructions such as
`test_illegal_transformation_before_legal_transformation_is_reported`.
Use the third-person singular form (`reports`, not `report`) when the test name
describes what the system does.

This convention is a project readability preference, not a pytest requirement.
Pytest and `unittest` require the `test_` discovery prefix, while Python
style guidance generally recommends descriptive lowercase names separated by
underscores; neither framework requires a noun-first or verb-first structure.
Keep names specific enough to distinguish the behavior under test, but avoid
encoding implementation details or the full test setup.

## Parametrized Tests and Test Classes

Use `@pytest.mark.parametrize` only for module-level test functions. Do not use
it on methods inside a test class because the resulting cases do not render
properly in the IDE, making it difficult to keep track of individual tests.
This IDE limitation is not a reason to avoid class-level tests: class-based
tests are the preferred structure when using
`DilleCheckerTestCase`. For a class-level test that covers multiple parameter
sets, define the parameter values inside the test method and iterate over them
there instead of using the parametrization decorator.

## Separating Test Classes by Theme

Keep all tests of one rule in one test module, but split them across several
test classes, one per theme, instead of collecting them in a single class. A
theme is an overarching aspect of the behavior under test, such as the impact
of preprocessing, selections of rows of one dataset, or a K-fold
cross-validation setup. Every test in a class should belong to its theme, so
that each class is coherent on its own. For example, do not mix K-fold tests
with tests that do not use K-fold.

[`test_use_validation_data.py`](../../../tests/dille/rules/evaluators/structural/test_use_validation_data.py)
is a good example, both of the separation and of the size of each class:

- `TestUseValidationData`: the basic cases, which evaluate on the training data
  and on distinct data.
- `TestUseValidationDataWithPreprocessing`: the same comparisons after the data
  is preprocessed.
- `TestUseValidationDataWithRowSelections`: selections of rows of one dataset,
  and concatenations of datasets.
- `TestUseValidationDataInKFoldCrossValidation`: evaluation in a manual K-fold
  loop.

When structuring the classes:

- Name each class after the rule, followed by its theme, and give the class
  with the basic cases the plain rule name. Add a short class docstring that
  states the theme and any design decision that its tests pin.
- Keep classes small: a few tests each, where every test iterates over a list
  of related cases. When a class starts to mix themes, split it.
- Order tests from simple to complex. For example, test the same data with
  preprocessing before distinct data with preprocessing.
- Do not let tests overlap. When tests differ only in their data, their
  preprocessing, or the method they call, merge them into one test that
  iterates over those cases instead of writing a test per variant (such as one
  for distinct files and one for the same file). Share the script template
  between tests and classes through module-level helpers, such as a `_source`
  function with placeholders.
- After grouping the tests, review each theme for missing cases. A grouped list
  of cases shows gaps that scattered tests hide: for example, preprocessing
  that is applied to the training data only suggests the case where it is
  applied to the evaluated data only. When a missing case exposes a defect
  outside the scope of the change, do not pin the wrong behavior in a test;
  report it instead.

## Custom Checker Test Cases

The test harness is in
[`tests/util/checker_test_case_with_args.py`](../../../tests/util/checker_test_case_with_args.py).
`DilleCheckerTestCase` extends Pylint's `CheckerTestCase` and centralizes checker
setup so individual tests can configure the checker rather than repeat the
harness.

When adding a checker test:

1. Find the corresponding test module under
   `tests/dille/rules/test_individual_rules/`. Follow the closest existing
   checker test, such as
   [`test_sklearn_rf.py`](../../../tests/dille/rules/test_individual_rules/test_sklearn_rf.py).
2. Rule tests must use a test class based on `DilleCheckerTestCase`. Configure
   its `CHECKER_CLASS`; supply `CHECKER_ARGS` and/or `CHECKER_KWARGS` when the
   checker needs constructor arguments; and set `TARGET_RULES` to the rule
   prefixes under test so only those rules are enabled.
3. Define test-only rules and guarantees in the same test module as the test
   class. Store them in the class-level list attributes `TEST_RULES` and
   `TEST_GUARANTEES`:

   ```python
   from dille.rules.decorators import rule
   from dille.rules.evaluator import RuleEvaluationContext

   @rule(
       rule_id="TEST-HP-0001",
       api_endpoint="sklearn.neighbors.KNeighborsClassifier",
       tags=["hyperparameter", "test"],
   )
   def hyperparameter_must_be_even(context: RuleEvaluationContext) -> bool:
       return not hyperparameter_is_odd(context, "n_neighbors")

   class TestOddAndPairedHyperparameters(DilleCheckerTestCase):
       TEST_RULES = [hyperparameter_must_be_even]
       TEST_GUARANTEES = []
   ```

   Use the analogous `@guarantee` decorator and
   `GuaranteeCalculationContext` for test-only guarantees. Each list may
   contain decorated functions or `Rule`/`Guarantee` definition instances.
   `DilleCheckerTestCase` injects the supplied definitions into the
   corresponding registries during checker setup. It calls
   `refresh_registries()` only when either list is non-empty, so registry
   filtering, checker message registration, and API alias setup are repeated
   after injection. Do not add test definitions to `tests.resources.rules` or
   another discovery package.
4. Set `RUN_SAFE = False` for tests of individual rules. This makes a rule
   crash fail the test instead of being swallowed by the safe-mode wrapper.
   For other checker tests, choose the setting based on whether detecting a
   crash is part of the test; bulk tests that check consistency across many
   rules use safe mode.
5. Use `walk_script(source)` to parse the source and walk the resulting Astroid
   tree through the checker. It parses once with Astroid transforms disabled
   and once with them enabled, walks the latter, and returns the former for
   finding expected diagnostic locations. It does **not** run Dille's
   source-preprocessing pipeline described below.
6. Write individual-rule test snippets in the normalized shape that the
   production preprocessing pipeline presents to the checker, rather than
   relying on that pipeline to rewrite the snippet. Production analysis calls
   [`preprocess_pycode`](../../../dille/ast_transformation/transform.py)
   before Pylint; `walk_script` does not. In particular:
   - Expand import aliases in uses (for example, use
     `sklearn.ensemble.RandomForestClassifier()` rather than an alias imported
     with `from ... import ... as ...`).
   - Extract non-name call arguments into preceding assignments, and split
     chained calls, attributes, or subscripts into intermediate assignments
     where needed.
   - Express in-place operations as assignments without the `inplace` keyword
     (for example, `df = df.dropna()` rather than `df.dropna(inplace=True)`).
   - Write known, statically iterable loops as the repeated statements they
     become after unrolling. Inline self-defined helper-function behavior
     where the test is about a rule, not about function unfolding; local
     function and class definitions are extracted from the analyzed module.
   - Write bare call expression statements as assignments (for example,
     `_result = model.fit(X, y)`).

   For example, source such as:

   ```python
   from pandas import read_csv as load
   df = load("data.csv")
   df.dropna(inplace=True)
   model.fit(transform(df), y)
   ```

   is presented to the checker in a shape like:

   ```python
   import pandas
   _path = "data.csv"
   df = pandas.read_csv(_path)
   df = df.dropna()
   _transformed = transform(df)
   _result = model.fit(_transformed, y)
   ```

   The temporary variable names above are illustrative; test the normalized
   operations and data flow, not the exact generated counter values. If the
   transformation itself is the behavior under test, use the dedicated AST
   transformation tests instead.
7. Assert diagnostics with `RegexMessageTest` from
   [`tests/util/regex_message_test.py`](../../../tests/util/regex_message_test.py).
   Use its node-based constructor to associate the expectation with a source
   location. Message IDs are matched as regular expressions using a full match;
   `assert_adds_messages` checks that each expected diagnostic is present at
   its expected location, but allows additional messages and does not enforce
   their order. Prefer `assert_adds_messages_strict` when the exact diagnostics
   and their order are deterministic; it checks exact count and order. If
   multiple messages may be emitted in arbitrary order, use the more lenient
   helper. Preserve position checks unless the test specifically needs to opt
   out.
   Do not define or assert a version-specific full rule ID such as
   `FUNCTION_SHAPE_RULE_ID = "SVC-0201-1"`. The numeric suffix is not stable
   across versions. Define the stable prefix instead and match any suffix, for
   example:

   ```python
   FUNCTION_SHAPE_RULE_PREFIX = "SVC-0201"
   expected = RegexMessageTest.from_node(
       msg_id_pattern=f"{FUNCTION_SHAPE_RULE_PREFIX}-.*",
       node=call.value,
   )
   ```

   Because message IDs use a full regular-expression match, checking only
   `"SVC-0201"` would not match a suffixed variant.
8. Cover both the expected diagnostic and nearby non-diagnostic cases when
   relevant. Prefer existing script templates and registered dataset
   generators when a test needs data-backed source. Keep each test focused on
   the rule behavior.
9. When a test uses an inline source script, build it with
   `textwrap.dedent()` so the Python source remains readable at the indentation
   level of the test method. Keep the source itself aligned consistently: the
   common indentation removed by `dedent()` must be shared by all lines.
   If additional lines do not naturally have the same leading indentation,
   concatenate a separate string instead of adding artificial whitespace to
   the generated source merely to satisfy `dedent()`. For example:

   ```python
   from textwrap import dedent

   source = dedent(
       """
       import sklearn.metrics

       predictions = model.predict(X)
       """
   )
   source += "\n".join(f"sklearn.metrics.{metric}(y, predictions)" for metric in metrics)
   ```

   Check the resulting source shape when composing strings, because
   concatenated fragments need appropriate newline boundaries.

## Walking a Script Without Rules

Tests of tracers and resolvers (e.g., `DataTracer`, `CallTracer`,
`CallNameResolver`, or `PipelineExtracter`) need the state that the checker
builds while it walks a script, but no rule evaluation. Select no rules with
`NO_RULES` from [`tests/util/no_rules.py`](../../../tests/util/no_rules.py),
and query the state with nodes of the walked tree:

```python
from tests.util.no_rules import NO_RULES


class TestCallTracerThroughAliases(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = NO_RULES

    def test_finds_calls_made_through_an_alias(self) -> None:
        source = dedent("""
            ...
            """)
        ast = astroid.parse(source)
        self.walk(ast)
        predict_call = find_node(ast.body, string_match("rf.predict(")).value

        last_fit = self.checker.state.call_tracer.get_last_call_of_type(predict_call, "*.fit")
        ...
```

- Use `NO_RULES` rather than an empty list: an empty `TARGET_RULES` selects
  every rule. `NO_RULES` holds a rule ID prefix that no rule has, which
  [`test_no_rules.py`](../../../tests/util/test_no_rules.py) checks for the
  rule definition packages and for the rules that tests define. Don't combine
  it with `TEST_RULES`, as injected rules are pruned by the same selection.
- Parse the script yourself and pass the tree to `walk`, rather than using
  `walk_script`. `walk_script` walks one parse and returns another, so the
  nodes that it returns are not the ones in the traces.
- Keep `RUN_SAFE = False`, so that a failure while tracing fails the test. The
  checker still resolves the name of every call while it looks for rules, so a
  call that can't be resolved fails the test too (e.g., a call on a name that
  a value is unpacked into, #137).

## Test Resource Management

Test resource generation lives under
[`tests/resources/`](../../../tests/resources/). The registry and loading
helpers are in
[`resource_management.py`](../../../tests/resources/resource_management.py);
generator registration is defined in
[`data_generator_decorator.py`](../../../tests/resources/data_generators/data_generator_decorator.py).

> **Important lifecycle:** The resource manager imports generator modules,
> discovers decorated functions, and caches the registry as a singleton. On
> first registry initialization it removes the existing generated-data
> directory; missing dataset files are then generated lazily. Do not assume a
> previously generated file survives initialization or rely on unrelated state
> in that directory.

Use the resource helpers instead of hard-coding generated-file paths:

- `get_dataset_path(...)` resolves a registered dataset and returns its path.
- `load_data_based_script_and_path(...)` resolves dataset keys, generates
  missing files, and substitutes paths into a script template.
- `load_data_based_script(...)` returns the script source, while
  `load_data_based_script_as_ast(...)` provides its AST form.

### Adding a test dataset generator

Here, “endpoint” means an entry in the test dataset-generator registry, not an
HTTP route or a Dille guarantee API endpoint.

1. Put the generator in the appropriate module under
   `tests/resources/data_generators/`. Reuse the closest existing generator
   module and its conventions.
2. Register the function with `@is_data_generator("unique_key")`. Keys must be
   unique. The decorator supports an optional output filename; without one,
   the filename defaults to `<name>.csv`.
3. Follow the existing generator signature and behavior: accept the output
   path, honor the optional `write_to_file` argument where applicable, and
   write the dataset to that path when file output is requested.
4. In tests, refer to the registered key through the resource helpers. For
   Checker tests, use the script-loading helper when a source template needs
   the generated path substituted into it.
5. Add or update a focused test that exercises the generated data or its use.
   Do not manually invoke a generator at import time; let resource management
   handle discovery and lazy generation.

Existing examples include
[`generate_datasets.py`](../../../tests/resources/data_generators/generate_datasets.py)
and
[`generate_data_labels.py`](../../../tests/resources/data_generators/generate_data_labels.py).
For a real API/guarantee endpoint, follow the separate guarantee definitions
under `dille/guarantees/definitions/`; that is a different registration system
and is outside the test dataset-generator workflow described here.

## Validation

Run the narrowest relevant tests first. For example:

```bash
uv run pytest tests/dille/rules/test_individual_rules/test_sklearn_rf.py
uv run pytest tests/dille/data_loading/test_complete_database.py
```

If the change affects shared Checker setup, generator discovery, or resource
loading, run the broader relevant test selection or the full test suite with
`uv run pytest tests`.
