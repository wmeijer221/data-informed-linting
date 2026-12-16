import logging
from typing import Callable, Iterable, Optional, Sequence, Tuple, TypeAlias

from dille.rules.rule import Rule
from dille.rules.rule_result import RuleResult

_RuleMethod: TypeAlias = Callable[..., bool | RuleResult]

logger = logging.getLogger(__name__)


def rule(
    *,
    rule_id: str,
    api_endpoint: str,
    tags: Optional[Sequence[str]] = None,
    inherit_description_from: Optional[_RuleMethod] = None,
    requires_look_ahead: bool = False,
):
    """
    Registers the decorated function as a rule evaluated at every call to a single API endpoint.

    The decorated function receives a `RuleEvaluationContext` for the call and returns `True` when
    the call satisfies the rule, or `False` when it violates it, in which case the rule is reported
    at that call. To report a violation at other nodes, such as the cause of a fault besides the
    call that detects it, the function returns a `RuleResult` instead: the rule is then reported at
    each of the result's `related_nodes`, in order, or at the call if the result names none. The
    function is returned unchanged; the rule is attached to it, so the rule registry can discover it.

    A rule is evaluated when the checker visits its call, so it may only look at what precedes the call:
    the code below it isn't traced yet. A rule that depends on the calls below it (e.g., on every evaluation
    of a fitted model) must declare `requires_look_ahead`.

    :param rule_id: Unique identifier of the rule (e.g., `"RFC-0101"`), also used as the reported message ID.
        It consists of a prefix and any four-digit number from `0000` to `9999`. The number need not encode
        the rule's fault category; tag the rule with its category (`hyperparameter`, `data`, or
        `structural`) instead.
    :param api_endpoint: Fully qualified name of the API endpoint at which the rule is evaluated
        (e.g., `"sklearn.ensemble.RandomForestClassifier.fit"`).
    :param tags: Tags used to select or filter rules (e.g., `["data", "tosem-d7", "tosem"]`).
    :param inherit_description_from: Another rule function whose description this rule reuses, instead of
        the decorated function's own docstring. Useful for rules that forward to another rule at a different
        endpoint. Raises `ValueError` if that function isn't decorated as a rule.
    :param requires_look_ahead: Whether the rule needs the calls below its call. If so, the checker evaluates it
        after it has traced the whole module, instead of at the call, and reports it at the call. Its message then
        comes after the module's other messages.
    """

    def __rule_wrapper(func: _RuleMethod) -> _RuleMethod:
        rule_tags = set() if tags is None else set(tags)
        description = _get_description(func, inherit_description_from)
        new_rule = Rule(
            id=rule_id,
            name=func.__name__,
            api_endpoint=api_endpoint,
            evaluator=func,
            tags=rule_tags,
            # Extracting the description from the doc is a lot cleaner
            # than grabbing it from a string parameter.
            # TODO: We might want to remove parameter info etc. using regex.
            description=description,
            requires_look_ahead=requires_look_ahead,
        )
        _tattoo_evaluator_with_rules(func, new_rule)
        return func

    return __rule_wrapper


def multi_rule(
    *,
    rule_id: str,
    api: str,
    endpoints: Iterable[str],
    tags: Optional[Sequence[str]] = None,
    inherit_description_from: Optional[_RuleMethod] = None,
    requires_look_ahead: bool = False,
):
    """
    Registers the decorated function as one rule per endpoint of an API, all sharing the same evaluator,
    tags, and description.

    The generated rules are evaluated at calls to `f"{api}.{endpoint}"` for each endpoint, and have the IDs
    `f"{rule_id}-1"`, `f"{rule_id}-2"`, and so on. The numeric suffix is not stable across runs when
    `endpoints` is unordered (e.g., a set), so refer to these rules by the `rule_id` prefix only. The
    decorated function follows the same contract as for `rule`, and is returned unchanged.

    :param rule_id: Prefix of the generated rule IDs (e.g., `"RFC-0202"`), in the same format as the
        `rule_id` of `rule`.
    :param api: Fully qualified name of the module or class that the endpoints belong to
        (e.g., `"sklearn.ensemble.RandomForestClassifier"`).
    :param endpoints: Names of the endpoints within `api` (e.g., `["predict", "score"]`).
    :param tags: Tags used to select or filter rules, applied to every generated rule.
    :param inherit_description_from: Another rule function whose description the generated rules reuse,
        instead of the decorated function's own docstring. If that function defines multiple rules, the
        description of its first rule is used. Raises `ValueError` if that function isn't decorated as a rule.
    :param requires_look_ahead: Whether the generated rules need the calls below their call, as for `rule`. Each
        generated rule is still evaluated once for every call to its endpoint.
    """

    def __multi_rule_wrapper(func: _RuleMethod) -> _RuleMethod:
        rule_tags = set() if tags is None else set(tags)
        new_rules = list()
        description = _get_description(func, inherit_description_from)
        # NOTE: The numeric suffix of the generated rule IDs is not stable: when `endpoints` is a set
        # (e.g., the frozensets in `sklearn_endpoint_sets`), its iteration order depends on string hash
        # randomization, so `RULE-ID-N` can refer to a different endpoint between runs. This is by design;
        # rule IDs only need to be unique within a run. Select or reference these rules by their prefix
        # (`rule_id`), never by a full suffixed ID.
        for idx, endpoint in enumerate(endpoints, start=1):
            rule_endpoint = ".".join((api, endpoint))
            new_rule = Rule(
                id=f"{rule_id}-{idx}",
                name=func.__name__,
                api_endpoint=rule_endpoint,
                evaluator=func,
                tags=rule_tags,
                description=description,
                requires_look_ahead=requires_look_ahead,
            )
            new_rules.append(new_rule)
        _tattoo_evaluator_with_rules(func, new_rules)
        return func

    return __multi_rule_wrapper


def _get_description(func: _RuleMethod, other: _RuleMethod | None) -> str | None:
    if other is None:
        return func.__doc__
    rules = get_rules_from_object(other)
    if rules is None or len(rules) == 0:
        raise ValueError("Trying to inherit description from method without any defined rules.")
    if len(rules) > 1:
        logger.warning("Trying to inherit description from method with multiple defined rules." "Picking the first one.")
    source_rule = rules[0]
    description = source_rule.description
    return description


_RULE_ATTR = "__dille_rule_meta"


def get_rules_from_object(func) -> Tuple[Rule, ...] | None:
    guarantees = getattr(func, _RULE_ATTR, None)
    return guarantees


def _tattoo_evaluator_with_rules(func, rule: Rule | Iterable[Rule]):
    if isinstance(rule, Rule):
        rule = (rule,)
    rule = tuple(rule)
    setattr(func, _RULE_ATTR, rule)
