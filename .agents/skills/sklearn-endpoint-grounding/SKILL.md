---
name: sklearn-endpoint-grounding
description: "Ground new Dille rules and guarantees in the installed scikit-learn API. Use when defining api_endpoint values, endpoint sets, evaluator defaults, metric/scoring endpoint lists, or any rule/guarantee that targets sklearn estimators, transformers, model-selection functions, or their methods."
argument-hint: "[rule or guarantee task]"
---

# Grounding Dille rules and guarantees in scikit-learn endpoints

Use this skill before editing a rule, guarantee, evaluator, or endpoint constant that targets scikit-learn. Do not reconstruct estimator or method names from memory.

## Procedure

1. Read the relevant existing definitions, evaluator sets, and tests to determine the endpoint shape already used by the repository. Reuse existing constants when they are correct.
2. Generate a fresh endpoint inventory from the active Python environment:

   ```bash
   python .agents/skills/sklearn-endpoint-grounding/scripts/list_sklearn_endpoints.py
   ```

   The command writes a uniquely named JSON file below the system temporary directory, never the repository, and prints its path. Use `uv run` instead of `python` when the repository environment is not active.
3. Read the generated JSON file. Treat it as the source of truth for estimator class names, modules, public callable methods, and fully qualified `Estimator.method` endpoint candidates. The inventory reflects the installed scikit-learn version, so record or report that version when it affects the decision.
4. Filter the inventory for the current task before changing code. Start with the relevant estimator family, method name, module prefix, or endpoint substring. For example:

   ```bash
   python -c 'import json, sys; data=json.load(open(sys.argv[1])); print({name: value for name, value in data["estimators"].items() if any("score" in method for method in value["methods"])})' /tmp/path-from-previous-command.json
   ```

   Prefer a small, explicit filtered set over copying the full inventory into a rule or guarantee.
5. Cross-check every selected endpoint against the repository's existing naming conventions and the actual call sites. Pay particular attention to:
   - inherited methods included by `dir()` versus methods that the rule can actually observe;
   - estimator class names versus import/module names;
   - callable methods versus attributes or constructor parameters;
   - endpoint lists that serve as evaluator defaults, where omissions and false positives change analysis behavior.
6. Implement the rule or guarantee using the filtered, verified endpoints. Update directly related tests and documentation. For evaluator defaults, add tests that demonstrate both a selected endpoint and a nearby non-selected endpoint.
7. Keep the generated inventory in the temporary directory. Do not add it, the attached example script, or a generated JSON snapshot to the repository unless the task explicitly requires a fixture.

## Resource

- [Endpoint inventory generator](./scripts/list_sklearn_endpoints.py)

