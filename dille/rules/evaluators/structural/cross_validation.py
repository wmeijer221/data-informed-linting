"""Reusable checks for sklearn cross-validation usage."""

from typing import Collection

import astroid.nodes as nodes
from astroid.util import safe_infer

from dille.astroid_tools.types import AstroidName
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.evaluators.sklearn_endpoint_sets import (
    CROSS_VALIDATION_ENDPOINTS,
    CROSS_VALIDATION_SPLITTER_ENDPOINTS,
    GRID_SEARCH_ENDPOINTS,
)

# The built-in that numbers the items of an iterable, as the call name resolver names it.
_ENUMERATE = "enumerate"


def use_cross_validation(
    context: RuleEvaluationContext,
    *,
    cross_validation_endpoints: Collection[str] = CROSS_VALIDATION_ENDPOINTS,
    cross_validation_splitter_endpoints: Collection[str] = CROSS_VALIDATION_SPLITTER_ENDPOINTS,
    grid_search_endpoints: Collection[str] = GRID_SEARCH_ENDPOINTS,
) -> bool:
    """Check whether the fitted estimator is also evaluated through sklearn cross-validation."""
    evaluator = CrossValidationFinder(
        context, cross_validation_endpoints, cross_validation_splitter_endpoints, grid_search_endpoints
    )
    uses_cv = evaluator.evaluate()
    return uses_cv


def get_fold_target(
    context: RuleEvaluationContext,
    loop: nodes.For,
    *,
    cross_validation_splitter_endpoints: Collection[str] = CROSS_VALIDATION_SPLITTER_ENDPOINTS,
) -> nodes.NodeNG | None:
    """
    Returns the target that `loop` assigns the training and test indices of each fold to, if it iterates over the folds
    of an sklearn cross-validation splitter (e.g., `train_indices, test_indices` in
    `for train_indices, test_indices in splitter.split(X):`), or `None` otherwise.
    """
    finder = CrossValidationFinder(
        context,
        cross_validation_endpoints=CROSS_VALIDATION_ENDPOINTS,
        cross_validation_splitter_endpoints=cross_validation_splitter_endpoints,
        grid_search_endpoints=GRID_SEARCH_ENDPOINTS,
    )
    fold_target = finder.get_fold_target(loop)
    return fold_target


class CrossValidationFinder:
    def __init__(
        self,
        context: RuleEvaluationContext,
        cross_validation_endpoints: Collection[str],
        cross_validation_splitter_endpoints: Collection[str],
        grid_search_endpoints: Collection[str],
    ) -> None:
        self._context = context

        self._cross_validation_endpoints = cross_validation_endpoints
        self._cross_validation_splitter_endpoints = cross_validation_splitter_endpoints
        self._grid_search_endpoints = grid_search_endpoints

        self._known_endpoints = (*cross_validation_endpoints, *cross_validation_splitter_endpoints, *grid_search_endpoints)
        self._endpoints_by_name = {endpoint.rsplit(".", 1)[-1]: endpoint for endpoint in self._known_endpoints}

    def evaluate(self) -> bool:
        """Check whether the fitted estimator is also evaluated through sklearn cross-validation."""

        module = self._context.call_node.root()
        if self._uses_manual_cross_validation():
            return True

        fit_receiver = self._fit_receiver()
        canonical_fit_receiver = self._context.state.data_tracer.resolve_to_canonical_name_node(fit_receiver)

        has_validation_call = self._uses_cross_validation_endpoint(module, canonical_fit_receiver)
        if has_validation_call:
            return True
        has_fitted_grid_search = self._uses_fitted_grid_search(module, canonical_fit_receiver)
        return has_fitted_grid_search

    def _uses_cross_validation_endpoint(
        self,
        module: nodes.Module,
        canonical_fit_receiver: AstroidName,
    ) -> bool:
        for call in module.nodes_of_class(nodes.Call):
            endpoint = self._context.state.call_name_resolver.resolve(call)
            if endpoint not in self._cross_validation_endpoints:
                continue
            estimator = self._estimator_argument(call)
            if estimator is not None and self._canonical_estimator(estimator) is canonical_fit_receiver:
                return True
        return False

    def _uses_fitted_grid_search(
        self,
        module: nodes.Module,
        canonical_fit_receiver: nodes.NodeNG,
    ) -> bool:
        for call in module.nodes_of_class(nodes.Call):
            endpoint = self._context.state.call_name_resolver.resolve(call)
            if endpoint not in self._grid_search_endpoints:
                continue
            if not self._grid_search_is_fitted(call, module):
                continue
            estimator = self._estimator_argument(call)
            if estimator is not None and self._canonical_estimator(estimator) is canonical_fit_receiver:
                return True
        return False

    def _get_endpoint(self, call: nodes.Call) -> str | None:
        """Resolve a call using the checker resolver, supporting statically inferred aliases."""
        endpoint = self._context.state.call_name_resolver.resolve(call)
        if endpoint in self._known_endpoints or (isinstance(endpoint, str) and endpoint.endswith((".fit", ".split"))):
            return endpoint
        inferred_function = safe_infer(call.func)
        if inferred_function is None:
            return None
        if not hasattr(inferred_function, "qname"):
            raise AttributeError("Expected object with `qname` attribute, received", type(inferred_function))
        qname = inferred_function.qname()  # type: ignore
        if qname is None or not qname.startswith("sklearn.model_selection."):
            return None
        endpoint_name = qname.rsplit(".", 1)[-1]
        canonical_endpoint = self._endpoints_by_name.get(endpoint_name)
        return canonical_endpoint

    def _grid_search_is_fitted(
        self,
        search_call: nodes.Call,
        module: nodes.Module,
    ) -> bool:
        search_target = _assigned_search_target(search_call)
        for call in module.nodes_of_class(nodes.Call):
            fit_function = call.func
            # Checked before resolving the call, as resolving every call in the module is expensive, and some
            # unrelated calls can't be resolved (#119).
            if not isinstance(fit_function, nodes.Attribute) or fit_function.attrname != "fit":
                continue
            endpoint = self._context.state.call_name_resolver.resolve(call)
            if not isinstance(endpoint, str) or not endpoint.endswith(".fit"):
                # In safe mode, the resolver returns `None` for calls it can't resolve.
                continue
            receiver = fit_function.expr
            if receiver is search_call:
                return True
            if search_target is not None:
                if not isinstance(receiver, AstroidName):
                    raise TypeError("Expected AstroidName, received", type(receiver))
                canonical_receiver = self._context.state.data_tracer.resolve_to_canonical_name_node(receiver)
                canonical_target = self._context.state.data_tracer.resolve_to_canonical_name_node(search_target)
                if canonical_receiver is canonical_target:
                    return True
        return False

    def _uses_manual_cross_validation(self) -> bool:
        current: nodes.NodeNG | None = self._context.call_node
        while current is not None:
            if isinstance(current, nodes.For) and self.get_fold_target(current) is not None:
                return True
            current = current.parent
        return False

    def get_fold_target(self, loop: nodes.For) -> nodes.NodeNG | None:
        """
        Returns the target that `loop` assigns the indices of each fold to, if it iterates over the folds of a
        cross-validation splitter (e.g., `splitter.split(X)`), or `None` otherwise.
        """
        iterable = self._resolve_iterable(loop.iter)
        target = loop.target
        if isinstance(iterable, nodes.Call) and self._context.state.call_name_resolver.resolve(iterable) == _ENUMERATE:
            # `enumerate` numbers the folds, e.g., `for fold, (train_indices, test_indices) in enumerate(splitter.split(X)):`.
            # It takes the iterable first; the number that it starts at (e.g., `enumerate(splitter.split(X), 1)`) doesn't
            # change the folds. The call is read as written, as the kwarg resolver can't import built-ins.
            if len(iterable.args) == 0 or not isinstance(target, nodes.Tuple) or len(target.elts) != 2:
                return None  # The folds aren't unpacked from the numbered pairs that `enumerate` yields.
            iterable = self._resolve_iterable(iterable.args[0])
            target = target.elts[1]
        if not self._is_splitter_split(iterable):
            return None  # The loop doesn't iterate over the folds of a splitter.
        return target

    def _resolve_iterable(self, iterable: nodes.NodeNG) -> nodes.NodeNG:
        """Returns the value that `iterable` is assigned, if it is a traced name (e.g., `folds = splitter.split(X)`)."""
        if not isinstance(iterable, AstroidName) or not self._context.state.data_tracer.trace_exists(iterable):
            return iterable
        value = self._context.state.data_tracer.resolve_to_assigned_value_node(iterable)
        resolved = iterable if value is None else value
        return resolved

    def _is_splitter_split(self, split_call: nodes.NodeNG) -> bool:
        """Check whether `split_call` yields the folds of a cross-validation splitter (e.g., `splitter.split(X)`)."""
        if not isinstance(split_call, nodes.Call) or not isinstance(split_call.func, nodes.Attribute):
            # All known splitters are calls, and all known splitters are calls to
            # attributes of an object (e.g., `splitter.split(X)`).
            return False
        if split_call.func.attrname != "split":
            # TODO: This should be generalized in the future (#97).
            return False
        splitter = split_call.func.expr
        if isinstance(splitter, nodes.Call):
            splitter_constructor = splitter
        elif isinstance(splitter, AstroidName):
            splitter_key = self._context.state.data_tracer.get_singular_key(splitter)
            if not self._context.state.data_tracer.trace_exists(splitter_key):
                return False
            splitter_constructor = self._context.state.data_tracer.resolve_to_assigned_value_node(splitter)
        else:
            return False
        if not isinstance(splitter_constructor, nodes.Call):
            return False
        endpoint = self._get_endpoint(splitter_constructor) in self._cross_validation_splitter_endpoints
        return endpoint

    def _fit_receiver(self) -> AstroidName:
        fit_function = self._context.call_node.func
        if not isinstance(fit_function, nodes.Attribute):
            # We expect the evaluated method to be a call to an estimator object,
            # like `clf.fit()`, which is standard in sklearn; hence, if it's not
            # an attribute, it's not such a call.
            raise TypeError("Expected nodes.Attribute, received", type(fit_function))
        receiver = fit_function.expr
        if not isinstance(receiver, AstroidName):
            raise TypeError("Expected AstroidName, recieved", type(receiver))
        return receiver

    def _canonical_estimator(self, estimator: nodes.NodeNG) -> nodes.NodeNG:
        if isinstance(estimator, AstroidName):
            canonical_estimator = self._context.state.data_tracer.resolve_to_canonical_name_node(estimator)
            return canonical_estimator
        return estimator

    def _estimator_argument(self, call: nodes.Call) -> nodes.NodeNG | None:
        kwargs = self._context.state.node_kwarg_resolver.get(call, set_defaults=False)
        if kwargs.has(keyword="estimator"):
            estimator = kwargs.get(keyword="estimator")
            return estimator
        return None  # No statically explicit estimator argument is available.


def _assigned_search_target(search_call: nodes.Call) -> nodes.AssignName | None:
    assignment = search_call.parent
    if isinstance(assignment, nodes.Assign) and len(assignment.targets) == 1:
        target = assignment.targets[0]
        if not isinstance(target, nodes.AssignName):
            raise TypeError("Expected nodes.AssignName, received", type(target))
        return target
    if isinstance(assignment, nodes.AnnAssign):
        if not isinstance(assignment.target, nodes.AssignName):
            raise TypeError("Expected nodes.AssignName, received", type(assignment.target))
        return assignment.target
    return None
