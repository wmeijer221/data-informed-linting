"""
S2: the training and test data of an estimator must be random, non-overlapping samples of the data.

S2 is evaluated at a predict-like call (e.g., `predict` or `score`) of an estimator. It compares the data passed to that
call (the test data) to the data passed to the estimator's last `fit` call (the training data). Without a predict-like
call, S2 can't be violated. Unless the test data contains the training data, the two must be certainly distinct:

1. **Test data that equals or contains the training data is allowed by S2.** Evaluating an estimator on its training
   data, or on data that the training rows were selected from (e.g., `predict(X)` after `fit(X_train)`), is missing
   validation, which S6 reports. S2 uses the same check as S6 (`contains_training_data`), so the two rules don't overlap.
2. **Otherwise, the data must be distinct.** Wherever the training data and the test data have a shared origin, the
   data must be separated on its way to the two calls by
   a. **different outputs of the same random split**: the training and test outputs of a `train_test_split` call
      (e.g., `X_train` and `X_test`), or the training and test indices of a cross-validation splitter that is iterated
      in a loop around the evaluated call, selecting rows from the same data (e.g., `X[train_indices]` and
      `X[test_indices]`). These are certainly disjoint. Each `train_test_split` call is a split of its own, even when
      another call splits the same data with the same `random_state`. Outputs of a split can be split again (e.g., into
      training and validation data), and `train_test_split(..., shuffle=False)` isn't random, so it doesn't separate
      the data.

   Data from origins that only one side uses is distinct as well:
   b. **separate origins**, e.g., files that are loaded separately. These are assumed to be random and disjoint, which
      defers the responsibility to whoever created them.
3. **Everything else is an S2 fault.** For example, data with a shared origin that is separated by other means (e.g.,
   slicing, `DataFrame.sample`, or resampling), test data that is taken from the training output of a split, or
   training data that combines the outputs of a split again (e.g., `fit(pandas.concat([X_train, X_test]))` before
   `predict(X_test)`).

Only rows are compared. An estimator's method (e.g., `scaler.transform(X_test)`) returns rows of its arguments, so the
estimator that it is called on passes no rows between the two sides, whatever it was fitted on. Which data an estimator
was fitted on is a question of leakage, which S2 doesn't check.

Cross-validation elsewhere in the module (e.g., `cross_val_score(model, X, y)`) doesn't change this, as it doesn't
change the data of the evaluated call. Wrappers that cross-validate internally (e.g., `GridSearchCV`) are evaluated in
the same way at their own predict-like calls. When an origin can't be traced and could hide an overlap, the rule can't
be decided, and raises a `DilleException`.
"""

import logging
from collections.abc import Collection, Hashable
from dataclasses import dataclass, field
from typing import TypeAlias

from astroid import nodes

from dille.astroid_tools.types import AstroidName
from dille.exceptions.dille_exception import DilleException
from dille.extract_pipeline.pipeline_extracter import BrokenPipelineNode, PipelineCallNode, PipelineExtracter, PipelineNode
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.evaluators.structural.cross_validation import get_fold_target
from dille.rules.evaluators.structural.dataset_signatures import (
    DatasetSignatureCache,
    dataset_signature,
    is_estimator_method,
)
from dille.rules.evaluators.structural.use_validation_data import (
    DEFAULT_ROW_LINEAGE_CONFIG,
    RowLineageConfig,
    contains_training_data,
)
from dille.util.check_type import check_type

logger = logging.getLogger(__name__)

# TODO: Make the API names more generic (#97).
TRAIN_TEST_SPLIT_ENDPOINT = "sklearn.model_selection.train_test_split"
# Calls that load data from a file, or from another source outside of the script.
DATA_LOADER_ENDPOINT_PREFIXES = (
    "pandas.read_",
    "numpy.load",
    "numpy.genfromtxt",
    "numpy.fromfile",
    "sklearn.datasets.load_",
    "sklearn.datasets.fetch_",
)

_SHUFFLE_PARAMETER = "shuffle"
_SPLIT_ARRAYS_PARAMETER = "arrays"
_SUBSCRIPT_VALUE_PARAMETER = "self"
_METHOD_RECEIVER_PARAMETER = "self"

# A part of a split that data passes through: the identity of the split, and the index of the part (e.g., 0 for the
# training output and 1 for the test output).
SplitPart: TypeAlias = tuple[Hashable, int]
# The parts of splits that data passes through on its way from a node to the call that uses it.
SplitParts: TypeAlias = frozenset[SplitPart]


def use_random_train_and_test_data(
    context: RuleEvaluationContext,
    *,
    fit_endpoints: Collection[str],
    train_data_parameter: str,
    test_data_parameter: str,
    train_test_split_endpoint: str = TRAIN_TEST_SPLIT_ENDPOINT,
    data_loader_endpoint_prefixes: Collection[str] = DATA_LOADER_ENDPOINT_PREFIXES,
    row_lineage: RowLineageConfig = DEFAULT_ROW_LINEAGE_CONFIG,
) -> bool:
    """
    Check whether the test data passed to the evaluated call contains, or is certainly distinct from, the training data
    passed to the last call to one of `fit_endpoints` on the same object (see the module docstring). `row_lineage` is
    passed to S6's check of whether the test data contains the training data.
    """
    # TODO: The last fit isn't always what the estimator learned from. With `warm_start=True`, a forest keeps the trees
    # of its earlier fits, so it learned from the data of all of them. Estimators taken from an attribute (e.g.,
    # `grid.best_estimator_`), loaded from a file, or copied have no fit of their own, so they aren't evaluated.
    fit_call = context.state.call_tracer.get_last_call_of_type(context.call_node, fit_endpoints)
    if not isinstance(fit_call, nodes.Call):
        raise DilleException(f"Could not find a previous fit call for {fit_endpoints}.")
    fit_kwargs = context.state.node_kwarg_resolver.get(fit_call, set_defaults=False)
    train_data = fit_kwargs.get_node(keyword=train_data_parameter)
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    test_data = kwargs.get_node(keyword=test_data_parameter)

    if contains_training_data(context, train_data, test_data, row_lineage=row_lineage):
        return True  # Evaluating on data that contains the training data is missing validation, which S6 reports instead.

    tracer = _DataFlowTracer(
        context,
        train_test_split_endpoint=train_test_split_endpoint,
        data_loader_endpoint_prefixes=data_loader_endpoint_prefixes,
    )
    train_flows = tracer.trace(train_data)
    test_flows = tracer.trace(test_data)
    if _have_overlapping_flows(train_flows, test_flows):
        return False  # Data with a shared origin reaches both calls without being separated by a random split.
    if _may_hide_overlap(train_flows, test_flows):
        raise DilleException("Could not trace the origin of the training or test data, which could hide an overlap.")
    return True  # All data with a shared origin is separated by a random split, and all other data has separate origins.


@dataclass
class _DataFlows:
    """How the data of one side (training or test) flows from the nodes of its pipeline to the call that uses it."""

    # The parts of splits that the data of each node passes through, keyed by the identity of the node.
    split_parts_by_node: dict[Hashable, set[SplitParts]] = field(default_factory=dict)
    # The parts of splits that the data of each origin passes through, including origins that couldn't be traced.
    origin_split_parts: set[SplitParts] = field(default_factory=set)
    # The parts of splits that the data of each origin that couldn't be traced passes through.
    unknown_origin_split_parts: set[SplitParts] = field(default_factory=set)


class _DataFlowTracer:
    """
    Traces the data passed to a call back to its origins, and records which parts of which splits it passes through.
    Nodes are identified by their AST node, except for the origins, which are identified by what they load (e.g., the
    path of a file), so that loading the same data twice counts as the same origin.
    """

    def __init__(
        self,
        context: RuleEvaluationContext,
        *,
        train_test_split_endpoint: str,
        data_loader_endpoint_prefixes: Collection[str],
    ) -> None:
        self._context = context
        # Shared between all origin signatures, so that common ancestors are computed once.
        self._signature_cache: DatasetSignatureCache = dict()
        self._train_test_split_endpoint = train_test_split_endpoint
        self._data_loader_endpoint_prefixes = tuple(data_loader_endpoint_prefixes)
        # Nodes that can't be extracted become `BrokenPipelineNode`s instead of raising, as not every node in a pipeline
        # carries data (e.g., the untraced loop variable in `X[train_indices]`). Those that do are unknown origins.
        self._extracter = PipelineExtracter(context.state, raise_on_exception=False)

    def trace(self, data: nodes.NodeNG) -> _DataFlows:
        pipeline = self._extracter.extract_for(data)
        flows = _DataFlows()
        visited: set[tuple[int, int | None, SplitParts]] = set()
        # Each entry is a node, the output of the node that the data comes from (for nodes that return a tuple), and the
        # parts of splits that the data passes through between the node and the call that uses it.
        pending: list[tuple[PipelineNode, int | None, SplitParts]] = [(pipeline, None, frozenset())]
        while len(pending) > 0:
            node, output_index, split_parts = pending.pop()
            visit_key = (id(node), output_index, split_parts)
            if visit_key in visited:
                continue
            visited.add(visit_key)
            parents = self._visit(node, output_index, split_parts, flows)
            pending.extend(parents)
        return flows

    def _visit(
        self, node: PipelineNode, output_index: int | None, split_parts: SplitParts, flows: _DataFlows
    ) -> list[tuple[PipelineNode, int | None, SplitParts]]:
        """Records the data flow through `node`, and returns the parents of `node` to visit next."""
        if isinstance(node, BrokenPipelineNode):
            flows.unknown_origin_split_parts.add(split_parts)
            flows.origin_split_parts.add(split_parts)
            return list()  # The extraction failed here, so this is the furthest that the data can be traced.

        split_part = self._split_part(node, output_index)
        if split_part is not None:
            split_parts = frozenset((*split_parts, split_part))

        if self._is_data_loader(node):
            origin = self._data_loader_origin(node)
            _add_origin(flows, origin, split_parts)
            return list()  # The data is loaded here, so it has no other origin within the script.

        flows.split_parts_by_node.setdefault(node.ast_node, set()).add(split_parts)
        parents = self._data_parents(node, output_index)
        if len(parents) == 0:
            origin = self._origin(node)
            if origin is None:
                flows.unknown_origin_split_parts.add(split_parts)
                flows.origin_split_parts.add(split_parts)
            else:
                _add_origin(flows, origin, split_parts)

        parent_output_index = _output_index_of(node)
        next_visits = [(parent, parent_output_index, split_parts) for parent in parents]
        return next_visits

    def _split_part(self, node: PipelineNode, output_index: int | None) -> SplitPart | None:
        """Returns the part of a split that the data of `node` is, if `node` splits its data."""
        if isinstance(node, PipelineCallNode) and isinstance(node.ast_node, nodes.Subscript):
            fold = self._fold_split_part(node.ast_node)
            return fold
        if not self._is_train_test_split(node) or output_index is None:
            return None  # The node doesn't split data, or it isn't known which of its outputs is used.
        split = check_type(node, PipelineCallNode)
        if not self._shuffles(split):
            return None  # Without shuffling, the split isn't random (e.g., the test data are the last rows of the data).
        # Each call is a split of its own. Its outputs alternate between the training and the test part of each input array.
        split_part = (split.ast_node, output_index % 2)
        return split_part

    def _shuffles(self, split: PipelineCallNode) -> bool:
        """Whether a call to `train_test_split` shuffles the data before splitting it, which makes the split random."""
        if not split.kwargs.has(keyword=_SHUFFLE_PARAMETER):
            return True  # `train_test_split` shuffles the data by default.
        try:
            value = split.kwargs.get_const(keyword=_SHUFFLE_PARAMETER)
        except NotImplementedError as error:
            # The argument isn't assigned a constant (e.g., `shuffle=config.shuffle`).
            raise DilleException("Could not determine whether the split shuffles the data.", split.ast_node) from error
        shuffles = bool(value)
        return shuffles

    def _fold_split_part(self, subscript: nodes.Subscript) -> SplitPart | None:
        """
        Returns the part of a cross-validation split that `subscript` selects, if it selects the rows of a fold
        (e.g., `X[train_indices]` in `for train_indices, test_indices in splitter.split(X):`).
        """
        index = subscript.slice
        if not isinstance(index, nodes.Name):
            return None  # Folds are selected with the indices that the splitter yields.
        fold = self._enclosing_fold(subscript, index)
        if fold is None:
            return None  # The index isn't one of the indices yielded by a cross-validation splitter.
        loop, part = fold
        # The indices of the folds are positions, so they only separate rows that they select from the same data.
        selected_data = self._fold_data_identity(subscript.value)
        if selected_data is None:
            return None  # It's unknown which data the indices select rows from, so they can't be shown to separate it.
        split_part = ((loop, selected_data), part)
        return split_part

    def _enclosing_fold(self, subscript: nodes.Subscript, index: nodes.Name) -> tuple[nodes.For, int] | None:
        """
        Returns the loop over the folds of a cross-validation splitter that yields `index`, and the position of `index`
        among the indices it yields (e.g., 0 for the training indices), if `subscript` is inside such a loop.
        """
        # NOTE: Loop variables aren't traced, so they are matched by name.
        current: nodes.NodeNG | None = subscript.parent
        while current is not None:
            fold_target = get_fold_target(self._context, current) if isinstance(current, nodes.For) else None
            if isinstance(fold_target, nodes.Tuple):
                target_names = [element.name if isinstance(element, nodes.AssignName) else None for element in fold_target.elts]
                if index.name in target_names:
                    fold = (current, target_names.index(index.name))
                    return fold
            current = current.parent
        return None  # No enclosing loop over the folds of a cross-validation splitter yields the index.

    def _fold_data_identity(self, data: nodes.NodeNG) -> Hashable | None:
        """
        Returns an identity of the data that fold indices select rows from, which is equal for the same data (e.g., `X`
        or `X.iloc` in `X.iloc[train_indices]` and `X.iloc[test_indices]`), or `None` if the data can't be identified.
        """
        if isinstance(data, nodes.Attribute):
            expression_identity = self._fold_data_identity(data.expr)
            if expression_identity is None:
                return None  # The data that the attribute belongs to can't be identified.
            identity = (expression_identity, data.attrname)
            return identity
        if not isinstance(data, AstroidName) or not self._context.state.data_tracer.trace_exists(data):
            return None  # Only data that is assigned to a name can be identified.
        canonical_name = self._context.state.data_tracer.resolve_to_canonical_name_node(data)
        return canonical_name

    def _data_parents(self, node: PipelineNode, output_index: int | None) -> list[PipelineNode]:
        """Returns the parents of `node` that its data comes from, leaving out constants such as file paths."""
        if isinstance(node, PipelineCallNode) and isinstance(node.ast_node, nodes.Subscript):
            # The rows of a subscript come from the subscripted value; its index only selects them.
            value = node.get_parent_from_keyword(_SUBSCRIPT_VALUE_PARAMETER)
            parents = list() if value is None else [value]
        elif self._is_train_test_split(node):
            # Each output of a split holds the rows of one of its input arrays only.
            arrays = self._split_inputs(check_type(node, PipelineCallNode))
            parents = arrays if output_index is None else [arrays[output_index // 2]]
        elif isinstance(node, PipelineCallNode) and is_estimator_method(node.imported_name):
            # The rows that an estimator's method returns (e.g., `scaler.transform(X)`) come from its arguments; the
            # estimator itself holds no data of either side (see the module docstring).
            receiver = node.get_parent_from_keyword(_METHOD_RECEIVER_PARAMETER)
            parents = [parent for parent in node.parents if parent is not receiver]
        else:
            parents = node.parents
        data_parents = [parent for parent in parents if not _is_constant(parent)]
        return data_parents

    def _split_inputs(self, split: PipelineCallNode) -> list[PipelineNode]:
        arrays = split.keyword_to_parent_mapping.get(_SPLIT_ARRAYS_PARAMETER, list())
        if isinstance(arrays, PipelineNode):
            arrays = [arrays]
        # NOTE: The extracter only follows arguments that are names, which preprocessing ensures; otherwise, the inputs
        # can't be matched to the outputs.
        call = check_type(split.ast_node, nodes.Call)
        if len(arrays) != len(call.args):
            raise DilleException("Could not match the outputs of the split to its input arrays.", call)
        return arrays

    def _origin(self, node: PipelineNode) -> Hashable | None:
        """Returns the identity of `node` as an origin of data, or `None` if its origin is unknown."""
        if isinstance(node, PipelineCallNode) and isinstance(node.ast_node, nodes.Call):
            # E.g., data that is generated (`make_classification(...)`) or built from constants. Calls with the same
            # arguments are assumed to produce the same data.
            origin = ("data source", node.imported_name, dataset_signature(node.ast_node, self._context, self._signature_cache))
            return origin
        if node.is_root_node:
            origin = node.ast_node
            return origin
        return None  # The node has no data parents, but doesn't create data either.

    def _data_loader_origin(self, node: PipelineNode) -> Hashable:
        call = check_type(node.ast_node, nodes.Call)
        if len(call.args) > 0:
            # Loaders take the file (or its path) as their first argument. Reading the same file with other options
            # (e.g., other columns) reads the same rows.
            origin = ("file", dataset_signature(call.args[0], self._context, self._signature_cache))
            return origin
        origin = (
            "data loader",
            check_type(node, PipelineCallNode).imported_name,
            dataset_signature(call, self._context, self._signature_cache),
        )
        return origin

    def _is_train_test_split(self, node: PipelineNode) -> bool:
        is_split = isinstance(node, PipelineCallNode) and node.imported_name == self._train_test_split_endpoint
        return is_split

    def _is_data_loader(self, node: PipelineNode) -> bool:
        is_loader = (
            isinstance(node, PipelineCallNode)
            and isinstance(node.ast_node, nodes.Call)
            and isinstance(node.imported_name, str)
            and node.imported_name.startswith(self._data_loader_endpoint_prefixes)
        )
        return is_loader


def _add_origin(flows: _DataFlows, origin: Hashable, split_parts: SplitParts) -> None:
    flows.split_parts_by_node.setdefault(origin, set()).add(split_parts)
    flows.origin_split_parts.add(split_parts)


def _output_index_of(node: PipelineNode) -> int | None:
    """Returns the index of the output that `node` is assigned in a tuple assignment (e.g., 1 for `b` in `a, b = ...`)."""
    target = node.ast_node
    if not isinstance(target, nodes.AssignName) or not isinstance(target.parent, nodes.Tuple | nodes.List):
        return None  # The node isn't one of the names that a tuple is unpacked into.
    output_index = target.parent.elts.index(target)
    return output_index


def _is_constant(node: PipelineNode) -> bool:
    """Whether `node` holds a constant (e.g., a hoisted argument such as `_dil_cae_0 = "data.csv"`) rather than data."""
    if isinstance(node, BrokenPipelineNode | PipelineCallNode):
        return False  # Calls produce data, and the value of a broken node is unknown.
    if node.is_root_node:
        return True  # Roots that aren't calls are constants (e.g., literals, or module attributes like `numpy.nan`).
    is_constant = len(node.parents) > 0 and all(_is_constant(parent) for parent in node.parents)
    return is_constant


def _have_overlapping_flows(train_flows: _DataFlows, test_flows: _DataFlows) -> bool:
    """Whether the data of a node reaches both sides without passing through different parts of the same split."""
    for node, train_split_parts in train_flows.split_parts_by_node.items():
        test_split_parts = test_flows.split_parts_by_node.get(node)
        if test_split_parts is None:
            continue
        for train_parts in train_split_parts:
            for test_parts in test_split_parts:
                if not _are_separated(train_parts, test_parts):
                    return True  # The same data reaches both sides without being split randomly.
    return False  # No data reaches both sides without being split randomly.


def _may_hide_overlap(train_flows: _DataFlows, test_flows: _DataFlows) -> bool:
    """Whether an origin that couldn't be traced could be shared by both sides without the data being split."""
    train_may_hide = any(
        not _are_separated(unknown_parts, origin_parts)
        for unknown_parts in train_flows.unknown_origin_split_parts
        for origin_parts in test_flows.origin_split_parts
    )
    test_may_hide = any(
        not _are_separated(origin_parts, unknown_parts)
        for origin_parts in train_flows.origin_split_parts
        for unknown_parts in test_flows.unknown_origin_split_parts
    )
    may_hide = train_may_hide or test_may_hide
    return may_hide


def _are_separated(train_parts: SplitParts, test_parts: SplitParts) -> bool:
    """Whether data that passes through `train_parts` and data that passes through `test_parts` are disjoint."""
    are_separated = any(
        train_split == test_split and train_part != test_part
        for train_split, train_part in train_parts
        for test_split, test_part in test_parts
    )
    return are_separated
