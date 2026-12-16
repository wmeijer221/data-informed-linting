"""
The result that a rule returns. A rule that only reports the call it is evaluated at returns a `bool`. A rule that
reports other nodes, such as the cause of a fault besides the call that detects it, returns a `RuleResult` (#154).
"""

from dataclasses import dataclass

import astroid.nodes as nodes

# The involvement of a related node whose result doesn't name the involvements of its nodes.
UNSPECIFIED_INVOLVEMENT = "unspecified"


@dataclass(kw_only=True, frozen=True)
class RuleResult:
    """
    Whether a rule passed, and which nodes are involved in its failure and how. The rule supplies only these; the
    evaluator records the rule, the call it was evaluated at, and the id of a failure in a `RuleFailure`.
    """

    passed: bool
    # The nodes that a failed rule is reported at, in this order, such as the call that detects a fault and the
    # constructor that causes it. They are optional: a rule that names none is reported at the call it is evaluated at.
    related_nodes: tuple[nodes.NodeNG, ...] = tuple()
    # The involvement of each related node in the failure, such as "detected" or "cause": either one for each related
    # node, or none, which leaves the involvement of every node unspecified.
    involvements: tuple[str, ...] = tuple()

    def __post_init__(self) -> None:
        if len(self.involvements) > 0 and len(self.involvements) != len(self.related_nodes):
            raise ValueError(
                f"Expected one involvement for each of the {len(self.related_nodes)} related nodes, "
                f"received {len(self.involvements)}."
            )

    def related_nodes_with_involvements(self) -> tuple[tuple[nodes.NodeNG, str], ...]:
        """Pairs each related node with its involvement, which is `UNSPECIFIED_INVOLVEMENT` if the result names none."""
        involvements = self.involvements
        if len(involvements) == 0:
            involvements = tuple(UNSPECIFIED_INVOLVEMENT for _ in self.related_nodes)
        pairs = tuple(zip(self.related_nodes, involvements, strict=True))
        return pairs
