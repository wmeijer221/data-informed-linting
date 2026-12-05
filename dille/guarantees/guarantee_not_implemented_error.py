class GuaranteeNotImplementedError(NotImplementedError):
    """
    Raised by a guarantee when a property could be calculated exactly for the requested configuration with the current
    framework, or with minor changes to it, but this has not been implemented yet (e.g., because the configuration is a
    rare edge case).

    This differs from two other failures:
    - `GuaranteeNotDerivableError` marks properties that cannot be calculated at all, because no well-defined
      transformation rule exists for them, or because calculating them would require an overhaul of the framework
      (e.g., tracking individual rows, whereas properties summarize columns).
    - A `ValueError` (or `TypeError`/`KeyError`) marks requests that are invalid or that we do not want to support,
      e.g., because resolving them would amount to executing the analyzed program.

    Its type also distinguishes unfinished guarantees from `NotImplementedError`s that are raised by the framework.
    """
