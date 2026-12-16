"""
The result of a rule evaluation. A rule that only reports the call it is evaluated at returns a `bool`. A rule that
also reports other nodes, such as the cause of a fault besides the call that detects it, returns a `RuleResult` (#154).
"""

from dataclasses import dataclass

import astroid.nodes as nodes


@dataclass(kw_only=True, frozen=True)
class RuleResult:
    passed: bool
    # The nodes that a failed rule is reported at besides the call it is evaluated at, such as the constructor that sets
    # a hyperparameter that a rule checks at `fit`. They are reported after the call, in this order, and ignored when
    # the rule passes.
    related_nodes: tuple[nodes.NodeNG, ...] = tuple()
    # Identifies a failure among all failures that the evaluator found, so the messages that report one failure can be
    # traced to each other: the nth failure gets id n. The evaluator assigns it to a failed result; a rule leaves it
    # unset, and a passed result has none.
    id: int | None = None
