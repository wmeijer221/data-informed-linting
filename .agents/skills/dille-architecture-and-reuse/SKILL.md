---
name: dille-architecture-and-reuse
description: "Use when developing Dille, deciding where new functionality belongs, tracing analysis flow, adding rules or guarantees, debugging data flow, or looking for reusable repository modules and state/context objects."
---

# Dille Architecture and Reuse

Use this skill before implementing Dille functionality. The primary goal is to
preserve the architecture and reuse the existing analysis state, tracers,
resolvers, registries, evaluators, calculators, and helpers instead of creating
parallel mechanisms.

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

1. Incoming source is preprocessed by
   [`dille/ast_transformation/old/transform.py`](../../../dille/ast_transformation/old/transform.py).
   The old transformation pipeline canonicalizes code before Pylint sees it:
   it expands imports, extracts and unfolds local functions/classes where
   applicable, rewrites in-place operations, unrolls statically known loops,
   extracts call arguments, splits chains, removes classes, and turns bare
   expressions into assignments. Source identity metadata is retained so
   diagnostics can refer back to the original code.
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
- [`dille/ast_transformation/old/`](../../../dille/ast_transformation/old):
  canonical source transformations used before checker analysis.
- [`dille/extract_pipeline/`](../../../dille/extract_pipeline): explicit
  pipeline graph extraction and exporters.
- [`dille/data_loading/`](../../../dille/data_loading): data sampling,
  precomputed properties, and persistence.
- [`tests/util/`](../../../tests/util) and [`tests/resources/`](../../../tests/resources):
  checker harnesses, diagnostic assertions, scripts, and generated datasets.

Use this decision sequence:

1. Is the behavior purely source normalization? Extend the relevant AST
   transformation and its transformation tests.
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

1. Identify which phase and subsystem owns the behavior.
2. Search for analogous rules, guarantees, calculators, resolvers, tracers,
   helpers, and tests.
3. Inspect the relevant context object and use its existing services.
4. Check whether configuration filtering or registry discovery changes the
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
