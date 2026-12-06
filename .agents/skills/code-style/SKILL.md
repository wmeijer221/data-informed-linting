---
name: code-style
description: "Use when writing, reviewing, or refactoring Python in this repository. Follow project preferences for collection construction, explicit annotations, and named return values."
---

# Project Code Style

Use this skill for Python changes in this repository. The preferences below are
the standard for new and modified code, even where older code follows a
different convention. Do not make unrelated changes just to bring legacy code
into compliance.

Apply these styling rules only to code you add or alter for the requested
change. Do not restyle or otherwise modify unaffected existing code unless the
user explicitly asks you to refactor it.

## Collection construction

- Create empty collections with constructors: use `list()`, `dict()`,
  `set()`, or `tuple()` rather than the empty literals `[]`, `{}`, or `()`.
- Use `dict()` to create populated dictionaries. Use keyword arguments when
  the keys are valid identifiers; otherwise pass an iterable of key-value
  pairs.
- Populated lists, sets, and tuples may use their literal syntax.
- Comprehensions may use their natural literal syntax, such as
  `[item for item in items]`, `{key: value for key, value in pairs}`, or
  `{item for item in items}`; do not wrap these in `list()`, `dict()`, or
  `set()`.
- Do not merge or combine collections with the `|` or `&` operators. These
  operators are unintuitive for this project, especially when used for set
  union or intersection. Use explicit standard collection operations instead,
  such as `list.extend()` for lists, `set.update()` for set union, or
  `set.intersection_update()` for set intersection. When a new collection is
  required, construct it explicitly and populate it with those operations.

## Paths

- Join paths with `Path.joinpath()`, never with the `/` operator. Pass every
  part to one call: write `tests_directory.joinpath("util", "no_rules.py")`
  rather than `tests_directory / "util" / "no_rules.py"`.

## Return values

- Assign a computed return value to a clearly named local variable, then
  return the variable. This applies to expressions, conditional results, and
  function or method calls whenever the current function or method implements
  any logic of its own. It keeps the result easy to inspect while debugging.
- Constant values such as string, numeric, boolean, or `None` literals may be
  returned directly without first assigning them to a variable.
- Add a short explanatory comment alongside every direct return of a constant
  value (for example, `True`, `False`, or `None). Explain why that value is
  returned and, where relevant, the assumptions or design decision behind it.
- Apart from constants and pure delegation, return a name or a tuple of
  names. Do not return an inline expression such as a string operation or
  conditional expression.
- A function or method may directly return another function or method's result
  only when it exclusively calls that function or method and implements no
  logic itself. If it performs any logic, assign the call's result to a
  clearly named local variable before returning it.

For example, assign the joined string before returning it:

```python
result = ".".join(reversed(parts))
return result
```

A method that only delegates and implements no logic may return the call:

```python
return no_invalid_regression_scoring_metric(
    context,
    predictor_constructors=PREDICTOR_CONSTRUCTORS,
)
```

## Type annotations

- Explicitly annotate every function and method parameter and return type,
  including private helpers. Use `-> None` for functions that do not return a
  value.
- Use precise types and follow the project's supported Python version. Avoid
  adding annotations to local variables unless they improve clarity or resolve
  ambiguity.
- For public methods with an optional parameter defaulting to `None`, use
  `Optional[SomeType]` to annotate the parameter. Reserve this `Optional[]`
  style for public-facing methods.
- Private methods should generally avoid default parameter values. If a
  private method's parameter may be `None`, annotate it as
  `SomeType | None`, using the actual underlying type.
- Make parameters keyword-only with `*` when they are very likely to be
  constant configuration options rather than computed or data-bearing values.
  This commonly applies to boolean flags and string options; it prevents
  positional calls from obscuring what the option means.
- When a function relies on a module-level constant or other static global
  value, prefer exposing a corresponding parameter so callers can override
  that value. Make the parameter keyword-only when it is configuration, and
  default it to the global constant to preserve existing behavior. Apply this
  when the value is a meaningful variation point, not merely to expose every
  implementation detail.
- When passing a constant value to a method or function, pass it as a keyword
  argument whenever the signature allows it. This includes strings, numbers,
  booleans, `None`, and other literal or fixed configuration values. Keyword
  arguments make the meaning of the value explicit at the call site. Positional
  passing is acceptable when the API requires positional arguments, the
  parameter is positional-only, or using a keyword is not possible.

For example:

```python
def use_cross_validation(
    context: RuleEvaluationContext,
    *,
    cross_validation_endpoints: Collection[str] = CROSS_VALIDATION_ENDPOINTS,
) -> bool:
    ...


result = use_cross_validation(
    context,
    cross_validation_endpoints=CROSS_VALIDATION_ENDPOINTS,
)
```

## Naming and formatting

- Use `snake_case` for functions and variables, `CapWords` for classes, and
  `UPPER_SNAKE_CASE` for module-level constants.
- For methods that implement decorators, name nested helper methods with a
  double-underscore prefix and include both the decorator method's name and
  the helper's purpose. For example, helpers inside a method named `safe`
  should be named `__safe_wrapper` or `__safe_decorator`, rather than the
  generic `wrapper` or `decorator`. This preserves semantic information in
  stack traces.
- Use four-space indentation and format Python with Black. The project
  configures Black with a 128-character line length.
- Use concise triple-double-quoted docstrings for functions or modules where
  they clarify purpose or behavior.
- Group imports into standard-library, third-party, and project imports,
  separated by blank lines, following nearby code where practical.
- Avoid the assignment expression operator `:=`; it is generally less readable
  than assigning to a name in a separate statement.
- Prefer early returns to reduce nesting. When a conditional has a main body
  followed by an `else` branch that immediately returns a constant, invert the
  condition, return that constant early, and leave the main body unindented:

  ```python
  if not is_valid(value):
      return False

  process(value)
  ```

  Prefer this over:

  ```python
  if is_valid(value):
      process(value)
  else:
      return False
  ```

  Apply this when it preserves the logic and readability; do not force early
  returns when the branches are genuinely symmetric or the inversion makes
  the condition harder to understand.
- Name pytest tests with the `test_` prefix and keep tests focused on the
  behavior they verify.

## Applying and validating the style

1. Check nearby code and the relevant tests for project context, but treat
   deviations in existing code as legacy when they conflict with this guide.
2. Apply the return-value and annotation rules consistently across every
   function changed.
3. After the script or module is functional, review method and function order.
   Prefer a top-to-bottom layout where a caller appears before the definitions
   of the methods or functions it calls, so readers can follow the flow into
   the implementation. Keep exceptions where this ordering is impractical or
   misleading, such as recursion or calls made at module level.
4. For Python changes, run the relevant tests. Use the project's configured
   formatter check when appropriate: `uv run black --check dille tests`.
