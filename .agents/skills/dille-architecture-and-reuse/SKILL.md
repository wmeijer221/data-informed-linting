---
name: dille-architecture-and-reuse
description: "Use when developing Dille, deciding where new functionality belongs, tracing analysis flow, adding rules or guarantees, debugging data flow or unexpected diagnostics, predicting what Dille reports for a script, or looking for reusable repository modules and state/context objects. Dille never analyzes a script as written: it first rewrites it into a canonical form, and every rule, guarantee, and tracer sees only that form."
---

# Dille Architecture and Reuse

Use this skill before implementing Dille functionality. The primary goal is to
preserve the architecture and reuse the existing analysis state, tracers,
resolvers, registries, evaluators, calculators, and helpers instead of creating
parallel mechanisms.

## The analysis never sees the source as written

`dille.api.analyze` and `extract` rewrite every input file with
[`preprocess_pyfile`](../../../dille/ast_transformation/transform.py) and let
Pylint analyze the rewritten copy. Every Astroid node that reaches the checker,
a rule evaluator, a guarantee calculator, a tracer, or the pipeline extractor
comes from that rewritten tree. When you reason about a rule, a trace, a false
positive, or a crash, reason about the transformed code, not the user's
script. A script such as:

```python
import pandas as pd
from sklearn.ensemble import RandomForestClassifier as RFC

def load(path):
    return pd.read_csv(path).dropna()

df = load("data.csv")
df.drop(columns=["id"], inplace=True)
model = RFC(n_estimators=10)
for data in [X_train]:
    model.fit(data, y_train)
print(model.score(X_test, y_test))
```

is analyzed as:

```python
import dille_v0_14_2_auxiliary          # `load` was moved here
import pandas
import sklearn.ensemble
_dil_sdf_path_0 = 'data.csv'            # `load` inlined
_dil_cs_0 = pandas.read_csv(_dil_sdf_path_0)
_dil_sdf_return_1 = _dil_cs_0.dropna()  # chain split
df = _dil_sdf_return_1
_dil_cae_0 = ['id']
df = df.drop(columns=_dil_cae_0)        # in-place call made explicit
_dil_cae_1 = 10                         # even literals are hoisted
model = sklearn.ensemble.RandomForestClassifier(n_estimators=_dil_cae_1)
_dil_wdl_data_0 = X_train               # loop unrolled
_dil_eta_0 = model.fit(_dil_wdl_data_0, y_train)
_dil_cae_2 = model.score(X_test, y_test)
_dil_eta_1 = print(_dil_cae_2)          # bare expression assigned
```

Downstream code may rely on this canonical form:

- Imports are plain `import a.b`; call names are fully qualified and never go
  through an import alias or a `from` import.
- Every call is a statement of its own, assigned to a name. Its receiver is a
  name, and each of its arguments is a name, literals included. Resolve values
  through `EnrichedKwargs.get`/`get_const` or the `DataTracer`, never by
  expecting a `nodes.Const` in `call.args` or `call.keywords`.
- `inplace=True` calls are reassignments; statically known `for` loops are
  unrolled; calls to self-defined functions are inlined (definitions move to
  the auxiliary module) and self-defined classes are removed.
- Generated names carry the prefix of the step that made them: `_dil_cae_`
  (`CallArgumentExtractor`), `_dil_cs_` (`ChainSplitter`), `_dil_eta_`
  (`ExpressionToAssignment`), `_dil_sdf_` (`SelfDefinedFunctionUnfolder`),
  `_dil_wdl_` (`WellDefinedLoopUnroller`). They show up in traces and pipeline
  nodes.

Consequences:

- Do not handle these syntactic variants in a rule, guarantee, tracer, or
  resolver. If a consumer meets a shape that the canonical form should have
  removed, the fix belongs in the transformation step and its tests.
- Name-to-name aliases (`b = a`) are the exception: preprocessing does not
  remove them, and inlining and loop unrolling even create them
  (`_dil_sdf_frame_0 = X_test`, `_dil_wdl_data_0 = X_train`). Tracers and
  resolvers handle them, for example through
  `DataTracer.resolve_to_canonical_name_node`; fix an alias problem in the
  tracer or resolver that meets it. Changing data through one name and
  reading it through another is an unsupported antipattern (#130), which
  preprocessing must not produce itself: when an unrolled body changes an
  element through the loop variable, the unroller assigns the loop variable
  back to the element's name (`X_train = _dil_wdl_data_0`) while both still
  refer to the element (#180). Function inlining doesn't do so for its
  parameters yet. Changing estimator state through an alias, such as `fit`
  on an unrolled loop name, must work (#94). `CallTracer` therefore keys its traces by the canonical
  name of the receiver, so the calls made through every alias of an object,
  including tuple aliases (`a, b = x, y`), end up in one trace.
- Dille's diagnostics are mapped back to the original source through the
  source map ([`origin.py`](../../../dille/ast_transformation/origin.py),
  [`source_map.py`](../../../dille/ast_transformation/source_map.py)). Pylint's
  own messages and `extract` exports still point into the transformed copy
  (#88).
- The checker test harness (`walk_script`) does not preprocess. Rule tests are
  written directly in the canonical shape; see the `checker-test-architecture`
  skill. Only `dille.api.analyze` and the tests that call `preprocess_pycode`
  or `preprocess_pyfile` exercise the full pipeline.

The canonical form is incomplete in known places; check these before assuming
a shape is impossible:

- Calls nested in operators or subscript slices (`(m.predict(X) > 0.5)`,
  `df[df["a"].isna()]`) are not extracted (#92).
- Only some loop shapes are unrolled (#95).
- A file whose transformation fails is not analyzed at all; Pylint reports it
  as a missing file, F0001 (#89).

To see what the checker sees, print the transformed code. The auxiliary
module is written to the given directory, so use a temporary one:

```bash
uv run python - path/to/script.py <<'EOF'
import sys, tempfile
from pathlib import Path
from dille.ast_transformation.transform import preprocess_pycode

with tempfile.TemporaryDirectory() as directory:
    code, _ = preprocess_pycode(Path(sys.argv[1]).read_text(), Path(directory))
print(code)
EOF
```

## Repository role and entry points

Dille is a Pylint-based tool for data-informed static analysis of machine-learning
and statistical Python code.

- [`dille/api.py`](../../../dille/api.py) provides the programmatic `analyze`
  and `extract` entry points. It preprocesses the source, creates a
  `PyLinter`, and registers the checker. Dille is not loadable as a Pylint
  plugin, because plugin mode would skip the preprocessing step.
- [`dille/cli.py`](../../../dille/cli.py) exposes the command-line interface.
- [`dille/base/dataset_api_conflict_checker.py`](../../../dille/base/dataset_api_conflict_checker.py)
  is the orchestration boundary. It owns checker lifecycle methods, receives
  AST visits, updates tracing state, evaluates rules, and reports violations.

Do not put feature-specific rule, guarantee, tracing, or data-property logic
directly into the checker merely because the checker sees every AST node.
Extend the appropriate subsystem and let the checker coordinate it.

## General analysis flow

The analysis is a staged pipeline:

1. Incoming source is rewritten into the canonical form described above by
   the transformer list in
   [`preprocess_pycode`](../../../dille/ast_transformation/transform.py),
   whose order matters (for example, `CallArgumentExtractor` runs again after
   `ChainSplitter`, and loops are unrolled before in-place calls are made
   explicit, as `d = d.dropna()` rebinds a loop variable that
   `d.dropna(inplace=True)` changes). Source identity metadata is retained so diagnostics can
   refer back to the original code.
2. Pylint walks the canonical Astroid tree. The checker observes assignments,
   annotated assignments, and calls. It updates the data and call traces while
   evaluating applicable rules at calls.
3. The tracing structures represent the analyzed program's data and call
   relationships. Together they form the effective directed acyclic data-flow
   view of the ML pipeline: a consumer can be related to the operations and
   input roots from which its values originate. The dedicated pipeline
   extraction code under [`dille/extract_pipeline/`](../../../dille/extract_pipeline)
   materializes this view as `PipelineNode` objects for export and inspection.
4. Rule evaluation happens while the AST is traversed, after the relevant
   latest assignments and trace entries are available. A rule can therefore
   inspect the current call, its arguments, constructor history, data lineage,
   and calculated properties rather than relying only on the call's syntax.
   The code below the call isn't traced yet, so a rule must not look at it. A
   rule that depends on it (e.g., on every evaluation of a fitted model)
   declares `requires_look_ahead=True` on `@rule`/`@multi_rule`: the checker
   then evaluates it in `leave_module`, once the whole module is traced, and
   reports it at its call, after the module's other messages (#177).
5. Rules enforce three broad kinds of constraints:
   - **Hyperparameter rules** apply simple refinement-type-like constraints to
     API arguments and constructor configuration.
   - **Structural rules** inspect the shape and relationships of the traced
     pipeline, such as how training and prediction data are connected.
   - **Data rules** follow lineage toward source data, calculate high-level
     properties, account for transformations through guarantees, and evaluate
     the resulting properties against data-informed heuristics.

When changing this flow, preserve the distinction between canonicalization,
tracing, property calculation, guarantee semantics, and rule decisions. A
syntactic normalization problem belongs in AST transformation; a reusable
data fact belongs in property/guarantee machinery; a violation predicate
belongs in a rule evaluator.

## Core state and context objects

These objects are central integration points. Before adding a new parameter,
cache, resolver, or cross-cutting service, inspect whether it belongs in or is
already reachable from one of them.

### `CheckerState`

[`CheckerState`](../../../dille/base/checker_state.py) is the checker-wide
service container. The checker initializes it once and exposes:

- `config`: [`DatasetApiConflictCheckerConfig`](../../../dille/base/dataset_api_conflict_checker_config.py)
  and rule/guarantee selection settings.
- `data_tracer`: assignment lineage and named-object data traces.
- `call_tracer`: calls associated with assigned objects, including constructor
  and method history.
- `call_name_resolver`: canonical API endpoint names and aliases.
- `property_resolver`: recursive property lookup through data lineage.
- `rule_registry`: discovered and pruned rule definitions.
- `guarantee_registry`: discovered and pruned guarantee definitions.
- `guarantee_calculator`: selection and calculation of exactly one applicable
  guarantee for a property request.

`CheckerState` uses set-once properties. Do not replace services during
evaluation or introduce a second ad-hoc state container. If a subsystem needs
another shared service, first determine whether it belongs in this state and
whether checker initialization order must change.

### `RuleEvaluationContext`

[`RuleEvaluationContext`](../../../dille/rules/evaluator.py) is the input to a
rule evaluator:

- `state` gives access to all shared subsystems.
- `call_node` is the current Astroid call being evaluated.
- `rule` is the rule metadata and identity.
- `kwargs` is the [`EnrichedKwargs`](../../../dille/astroid_tools/kwargs/enriched_kwargs.py)
  view of the call's arguments.

Rule evaluators should use this context and existing state services. Reuse
`call_name_resolver`, `call_tracer`, `data_tracer`, `property_resolver`, and
`guarantee_calculator` instead of reconstructing call names, assignment
history, lineage, or argument interpretation locally. Keep the evaluator
focused on deciding whether its rule passes; do not mutate shared state or
duplicate registry selection.

An evaluator returns a `bool` when a failure is reported only at its call. When
the cause of a fault lies elsewhere (e.g., the constructor that sets a
hyperparameter that a rule checks at `fit`), it returns a
[`RuleResult`](../../../dille/rules/rule_result.py) instead (#154). A rule
supplies only whether it passed, its `related_nodes`, and optionally their
`involvements` (e.g., `"detected"` or `"cause"`), which
`related_nodes_with_involvements()` pairs with them, with `"unspecified"` when
the result names none. The `RuleEvaluator` returns each failure as a
`RuleFailure`, which holds the rule's result with what only the evaluator knows:
the `rule`, the `evaluated_node`, and an `id`, the nth failure n, so the
failure's messages can be traced to each other. The checker reports a failure at
each of its related nodes, in order, all with the rule's ID and mapped back to
the original source. Name `context.call_node` among them to report the call too.
`related_nodes` are optional: the checker reports a result that names none at
its evaluated call, like `False`. The messages show neither the involvements nor
the id yet. The checker doesn't deduplicate related nodes: a node that several
failures relate is reported once for each.

### `GuaranteeCalculationContext`

[`GuaranteeCalculationContext`](../../../dille/guarantees/calculator.py)
extends `GuaranteeRequest` with:

- `state`
- the requested AST `node`
- `property_name`
- `output_idx`
- `target_column`
- the selected `guarantee`
- enriched call/subscript `kwargs`

Guarantees calculate semantic properties for a specific API operation and
property request. Their calculators should model how an operation produces or
transforms a property. Use `applies_to`, `applies_not_to`, and `precondition`
to express applicability; do not silently select among multiple candidates.
The calculator requires exactly one eligible guarantee and raises a selection
error otherwise.

When a rule needs a data property, request it through
`state.property_resolver` or `state.guarantee_calculator` as appropriate.
Do not embed a one-off property calculation inside the rule evaluator if the
fact can be reused by another rule or represents an API transformation.

Request the properties of a call's argument, in rules and guarantees alike,
of the argument as it appears at the call (`EnrichedKwargs.get_node`). The
property resolver resolves a name where it is used, which includes the
columns assigned to it before the call (e.g., `df["a"] = ...`, which is also
what an in-place call on a column becomes) and follows aliases.
`EnrichedKwargs.get` replaces a name with the `AssignName` of the object it
refers to: use it to tell whether arguments refer to the same data, not to
request properties, which would then ignore the column assignments after that
`AssignName` (#157). Both accessors exist because the data tracer keeps a name
and its columns in separate traces (#168). To look up the value assigned to an
argument instead, start from `get`: `DataTracer.resolve_to_assigned_value_node`
(and so `EnrichedKwargs.get_value`) doesn't follow a tuple alias
(`a, b = x, y`) from the name at the call (#167).

## Subsystem boundaries and reuse

Before creating code, search the following areas and follow the closest
existing pattern:

- [`dille/rules/`](../../../dille/rules): `Rule`, decorators, discovery,
  filtering, evaluators, and rule definitions.
- [`dille/guarantees/`](../../../dille/guarantees): `Guarantee`, decorators,
  discovery, applicability, calculation, and guarantee definitions.
- [`dille/tracing/`](../../../dille/tracing): call history, assignment
  lineage, timestamps, data traces, and property resolution.
- [`dille/astroid_tools/`](../../../dille/astroid_tools): API-name resolution,
  enriched arguments, node utilities, and Astroid dispatch helpers.
- [`dille/ast_transformation/`](../../../dille/ast_transformation/):
  canonical source transformations used before checker analysis.
- [`dille/extract_pipeline/`](../../../dille/extract_pipeline): explicit
  pipeline graph extraction and exporters.
- [`dille/data_loading/`](../../../dille/data_loading): data sampling,
  precomputed properties, and persistence.
- [`tests/util/`](../../../tests/util) and [`tests/resources/`](../../../tests/resources):
  checker harnesses, diagnostic assertions, scripts, and generated datasets.

Use this decision sequence:

1. Is the behavior purely source normalization, or would a consumer otherwise
   have to special-case a syntactic variant (an import alias, a nested call, a
   chain, an in-place call, a loop)? Extend the relevant AST transformation and
   its transformation tests. Name-to-name aliases are not such a variant; see
   above.
2. Is it a reusable relationship or lineage fact? Use or extend tracing.
3. Is it a reusable property of a value or an operation's effect on a
   property? Add or reuse a guarantee/calculator and expose it through the
   property resolver.
4. Is it a violation predicate over existing facts? Add or reuse a rule
   evaluator and register its rule definition.
5. Is it shared orchestration or lifecycle behavior? Only then consider the
   checker or `CheckerState`.

Do not add a new helper until repository search has ruled out an existing
helper with the same responsibility. Prefer extending a shared helper when
the semantics are genuinely shared; avoid broadening a helper with
feature-specific behavior that belongs in a rule or guarantee.

## Registries and configuration

Rules and guarantees are discovered by scanning decorated functions:

- [`RuleRegistry`](../../../dille/rules/rule_registry.py) collects
  `@rule`/`@multi_rule` metadata.
- [`GuaranteeRegistry`](../../../dille/guarantees/guarantee_registry.py)
  collects `@guarantee`/`@multi_guarantee` metadata.

The checker discovers both registries, then prunes them independently using
configuration. Empty include lists leave entries eligible; include prefixes
use prefix matching; include tags require all requested tags; exclude tags
remove entries carrying any excluded tag. Do not confuse rule IDs with API
endpoint names, and do not assume rule filtering also filters guarantees.

After rule and guarantee discovery, the checker derives API alias sources from
the retained entries and configures `CallNameResolver`. Changes to discovery,
IDs, endpoints, tags, or pruning can therefore affect both evaluation and
canonical call resolution.

## Development checklist

Before editing:

1. If the work involves a concrete script (a bug report, a demo, a false
   positive), print its transformed code and reason about that.
2. Identify which phase and subsystem owns the behavior.
3. Search for analogous rules, guarantees, calculators, resolvers, tracers,
   helpers, and tests.
4. Inspect the relevant context object and use its existing services.
5. Check whether configuration filtering or registry discovery changes the
   behavior.

After editing:

1. Add focused tests at the affected subsystem boundary.
2. For rule changes, use the repository checker-test architecture and test
   both violating and non-violating cases.
3. For AST or tracing changes, test canonicalization/lineage as well as the
   affected rule or property.
4. Run the narrowest relevant tests, then broaden when shared state,
   registries, tracing, or transformations changed.
5. Do not hide new failures behind `@safe`; use safe mode only where the
   intended behavior is to continue analysis after an error.
