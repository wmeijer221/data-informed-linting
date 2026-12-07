from dataclasses import dataclass, field
from typing import Optional, TypeAlias, overload

from astroid import nodes

from dille.astroid_tools.types import AstroidName
from dille.extract_pipeline.pipeline_extracter import PipelineCallNode, PipelineExtracter, PipelineNode
from dille.rules.evaluator import RuleEvaluationContext
from dille.util.command_helper import CommandHelper

_DEFAULT_TRAIN_TRANSFORMATIONS = {"fit_transform", "transform"}
_DEFAULT_TEST_TRANSFORMATIONS = {"transform"}
_DEFAULT_PIPELINE_SPLIT_CALLS = {"sklearn.model_selection.train_test_split"}
_DEFAULT_DATA_PARAMETERS = ["X", "data", "self", "x", "x1"]


Pipeline: TypeAlias = "list[PipelineCallNode | list[Pipeline]]"


@dataclass(frozen=True)
class PipelineConsistencyEvaluatorConfig:
    train_transformations: set[str] = field(default_factory=lambda: _DEFAULT_TRAIN_TRANSFORMATIONS)
    test_transformations: set[str] = field(default_factory=lambda: _DEFAULT_TEST_TRANSFORMATIONS)
    pipeline_split_calls: set[str] = field(default_factory=lambda: _DEFAULT_PIPELINE_SPLIT_CALLS)
    data_parameters: list[str] = field(default_factory=lambda: _DEFAULT_DATA_PARAMETERS)


class PipelineConsistencyEvaluator(CommandHelper[PipelineCallNode, bool]):
    def __init__(self, context: RuleEvaluationContext, config: PipelineConsistencyEvaluatorConfig) -> None:
        super().__init__(command_prefix="_are_equivalent_", command_suffix_resolver=_get_command_suffix_from_pipeline_call_node)
        self._context = context
        self._config = config
        self._pipeline_extracter = PipelineExtracter(self._context.state)
        # Internal cache that's used to prevent path explosion
        # during pipeline discovery AND analysis.
        self._steps_cache: dict[int, Pipeline] = dict()
        self._equivalence_cache: dict[tuple[int, int], bool] = dict()

    def evaluate(self) -> bool:
        xtrain, xtest = self._get_train_test_data()
        pipelines: list[Pipeline] = list()
        for data_node in [xtrain, xtest]:
            # NOTE: The extracted pipeline's leaf is the data's pipeline node. Don't look it up by the data's canonical
            # name: the extracter and canonical name resolution still differ on names unpacked from a value (e.g.,
            # `a, b = pair`) and on names with column assignments (#115).
            data_leaf = self._pipeline_extracter.extract_for(data_node)
            data_steps = self._get_pipeline_steps_cached(data_leaf)
            pipelines.append(data_steps)
        train_steps, test_steps = pipelines
        are_equivalent = self._are_equivalent_pipelines_cached(train_steps, test_steps)
        return are_equivalent

    def _get_train_test_data(self) -> tuple[AstroidName, AstroidName]:
        kwargs = self._context.state.node_kwarg_resolver.get(self._context.call_node, set_defaults=False)
        # TODO: This assumes that the data parameter is "X", although the methods are supposedly arbitrary (#97).
        xtest = kwargs.get_node(keyword="X")
        last_fit = self._context.state.call_tracer.get_last_call_of_type(self._context.call_node, method_name="*.fit")
        if not isinstance(last_fit, nodes.Call):
            raise TypeError(f"Expected Call, received {type(last_fit)}")
        fit_kwargs = self._context.state.node_kwarg_resolver.get(last_fit, set_defaults=False)
        xtrain = fit_kwargs.get_node(keyword="X")
        if not isinstance(xtrain, AstroidName) or not isinstance(xtest, AstroidName):
            raise TypeError("Train and test data must be names.")
        return xtrain, xtest

    def _get_pipeline_steps_cached(self, node: PipelineNode) -> Pipeline:
        """
        Helper method that caches results to avoid visiting
        the same pipeline nodes multiple times.
        """
        node_id = id(node)
        if node_id in self._steps_cache:
            return self._steps_cache[node_id]
        result = self._get_pipeline_steps(node)
        self._steps_cache[node_id] = result
        return result

    def _get_pipeline_steps(self, node: PipelineNode) -> Pipeline:
        """Returns all data transformation nodes in the pipeline preceeding the specified node."""
        steps: Pipeline = list()
        current: PipelineNode | None = node
        while current is not None:
            if isinstance(current, PipelineCallNode):
                # We check whether it's a Call object, because subscripts are also PipelineCallNode objects.
                if isinstance(current.ast_node, nodes.Call):
                    # If it's a split call, we've reached the end of the unshared preprocessing line.
                    func_name = self._context.state.call_name_resolver.resolve(current.ast_node)
                    if func_name in self._config.pipeline_split_calls:
                        break
                # If it's not a split call, we continue to add it to our list.
                steps.append(current)
                parent = None
                # TODO: We're guessing with the most common parameter names here; this should be API-specific (#97).
                for parameter in self._config.data_parameters:
                    parent = current.get_parent_from_keyword(parameter)
                    if parent is not None:
                        break
                current = parent
            elif len(current.parents) == 0:
                # We ran out of parents for some reason (probably a downstream bug/limitation).
                current = None
            elif len(current.parents) == 1:
                # Regular case, where we continue with the node's parent.
                current = current.parents[0]
            else:
                # When preprocessing steps are applied to specific columns of
                # the dataset, their paths diverge.
                sub_pipelines = [self._get_pipeline_steps_cached(parent) for parent in current.parents]
                # We generate empty pipelines when the only object in the pipeline was the train_test_split call.
                sub_pipelines = [pipeline for pipeline in sub_pipelines if len(pipeline) > 0]
                steps.append(sub_pipelines)
                # We can break as any preceding step is contained in one of the sub_pipelines.
                break
        return steps

    def _are_equivalent_pipelines_cached(self, train_pipeline: Pipeline, test_pipeline: Pipeline) -> bool:
        """
        Helper method to avoid comparing the same pipelines multiple times.
        """
        key = (id(train_pipeline), id(test_pipeline))
        if key in self._equivalence_cache:
            return self._equivalence_cache[key]
        result = self._are_equivalent_pipelines(train_pipeline, test_pipeline)
        self._equivalence_cache[key] = result
        return result

    def _are_equivalent_pipelines(self, train_pipeline: Pipeline, test_pipeline: Pipeline) -> bool:
        if len(train_pipeline) != len(test_pipeline):
            # A different number of steps means that one step is
            # applied to one but not the other.
            return False

        for train_step, test_step in zip(train_pipeline, test_pipeline, strict=True):
            train_is_sub_pipeline = isinstance(train_step, list)
            test_is_sub_pipeline = isinstance(test_step, list)
            if train_is_sub_pipeline and test_is_sub_pipeline:
                are_equal = self._are_equivalent_pipelines_cached(train_step, test_step)  # type: ignore
            elif not train_is_sub_pipeline and not test_is_sub_pipeline:
                are_equal = self._are_equivalent_steps(train_step, test_step)
            else:
                # If one is a sub pipeline and the other isn't, they're not the same.
                are_equal = False
            if not are_equal:
                return False

        return True

    def _are_equivalent_steps(self, train_step: PipelineCallNode, test_step: PipelineCallNode) -> bool:
        if type(train_step.ast_node) is not type(test_step.ast_node):
            return False
        are_equal = self.invoke_command(command=train_step, train_step=train_step, test_step=test_step)
        return are_equal

    def _are_equivalent_subscripts(self, train_step: PipelineCallNode, test_step: PipelineCallNode) -> bool:
        train_slice = train_step.kwargs.get_node(keyword="slice")
        if isinstance(train_slice, AstroidName):
            train_slice = self._context.state.data_tracer.resolve_to_assigned_value_node(train_slice)
            if train_slice is None:
                raise TypeError("Received unexpected None object")

        test_slice = test_step.kwargs.get_node(keyword="slice")
        if isinstance(test_slice, AstroidName):
            test_slice = self._context.state.data_tracer.resolve_to_assigned_value_node(test_slice)
            if test_slice is None:
                raise TypeError("Received unexpected None object")

        if train_slice is test_slice:
            return True
        if type(train_slice) is not type(test_slice):
            return False

        if isinstance(train_slice, nodes.Const):
            # A single label (e.g., `X["a"]`), which selects a series.
            train_slice_str = train_slice.as_string()
            test_slice_str = test_slice.as_string()
            are_equal = test_slice_str == train_slice_str
            return are_equal

        if isinstance(train_slice, nodes.List):
            # TODO: This is a VERY rough approximation of equivalence, which only holds for lists of constants (#97).
            train_slice_str = train_slice.as_string()
            test_slice_str = test_slice.as_string()
            are_equal = test_slice_str == train_slice_str
            return are_equal

        return False

    def _are_equivalent_calls(self, train_step: PipelineCallNode, test_step: PipelineCallNode) -> bool:
        if not (isinstance(train_step.ast_node, nodes.Call) and isinstance(test_step.ast_node, nodes.Call)):
            raise TypeError(f"Expected Call, received {type(train_step.ast_node)} and {type(test_step.ast_node)}")
        train_name = self._context.state.call_name_resolver.resolve(train_step.ast_node)
        test_name = self._context.state.call_name_resolver.resolve(test_step.ast_node)
        if train_name is None or test_name is None:
            raise TypeError(f"Expected str, received {type(train_name)} and {type(test_name)}")
        train_is_stateful = any(train_name.endswith(trans) for trans in self._config.train_transformations)
        test_is_stateful = any(test_name.endswith(trans) for trans in self._config.train_transformations)
        if train_is_stateful != test_is_stateful:
            return False
        if train_is_stateful or test_is_stateful:
            are_equal = self._are_equivalent_stateful_calls(train_step, test_step)
        else:
            are_equal = self._are_equivalent_non_stateful_calls(train_step, test_step)
        return are_equal

    def _are_equivalent_stateful_calls(self, train_step: PipelineCallNode, test_step: PipelineCallNode) -> bool:
        train_model = train_step.get_parent_from_keyword("self")
        test_model = test_step.get_parent_from_keyword("self")
        if train_model is None or test_model is None:
            raise TypeError(f"Expected PipelineCallNode, received {type(train_model)} and {type(test_model)}")
        if not isinstance(train_model.ast_node, AstroidName) or not isinstance(test_model.ast_node, AstroidName):
            raise TypeError(f"Expected AstroidName, received {type(train_model.ast_node)} and {type(test_model.ast_node)}")

        # If their canonical names are not the same object in memory, they're certainly not the same object.
        canon_train_model = self._context.state.data_tracer.resolve_to_canonical_name_node(train_model.ast_node)
        canon_test_model = self._context.state.data_tracer.resolve_to_canonical_name_node(test_model.ast_node)
        if canon_train_model is not canon_test_model:
            return False

        # If they're the same canonical name, they might still be fitted on different data.
        if not (isinstance(test_step.ast_node, nodes.Call) and isinstance(train_step.ast_node, nodes.Call)):
            raise TypeError("Expected test step and train step to be nodes.Call")
        train_fit_call = self._context.state.call_tracer.get_last_call_of_type(
            train_step.ast_node, method_name=("*.fit", "*.fit_transform"), inclusive=True
        )
        test_fit_call = self._context.state.call_tracer.get_last_call_of_type(
            test_step.ast_node, method_name=("*.fit", "*.fit_transform"), inclusive=True
        )
        if train_fit_call is not test_fit_call:
            return False

        return True

    def _are_equivalent_non_stateful_calls(self, train_step: PipelineCallNode, test_step: PipelineCallNode) -> bool:
        if not (isinstance(train_step.ast_node, nodes.Call) and isinstance(test_step.ast_node, nodes.Call)):
            raise TypeError(f"Expected Call, not {type(train_step.ast_node)} {type(test_step.ast_node)}")

        # If they're different methods, the pipelines diverged.
        train_func_name = self._context.state.call_name_resolver.resolve(train_step.ast_node)
        test_func_name = self._context.state.call_name_resolver.resolve(test_step.ast_node)
        if train_func_name != test_func_name:
            return False

        have_the_same_parameters = True
        for parameter in train_step.kwargs.keywords():
            # If the parameter is the dataset, we don't have to compare, as the data should always be different.
            # TODO: This guard depends on the list of data parameters being complete; otherwise, data is compared as a
            # hyperparameter (#97).
            if parameter in self._config.data_parameters:
                continue

            train_arg = train_step.kwargs.get_value(keyword=parameter)
            test_arg = test_step.kwargs.get_value(keyword=parameter)

            # If they're the same object, they're the same.
            if train_arg is test_arg:
                continue

            if isinstance(train_arg, nodes.Const) and isinstance(test_arg, nodes.Const):
                if train_arg.as_string() == test_arg.as_string():
                    continue

            have_the_same_parameters = False
            break

        return have_the_same_parameters


def _get_command_suffix_from_pipeline_call_node(node: PipelineCallNode) -> str:
    # We grab the first because they should be the same.
    clz = node.ast_node.__class__.__name__.lower()
    clz += "s"  # turns it into a plural.
    return clz


@overload
def no_unequal_data_preprocessing_between_pipelines(
    context: RuleEvaluationContext, config: Optional[PipelineConsistencyEvaluatorConfig] = None
) -> bool: ...


@overload
def no_unequal_data_preprocessing_between_pipelines(context: RuleEvaluationContext, config: Optional[dict] = None) -> bool: ...


def no_unequal_data_preprocessing_between_pipelines(
    context: RuleEvaluationContext, config: Optional[PipelineConsistencyEvaluatorConfig] | Optional[dict] = None
) -> bool:
    if config is None:
        config = PipelineConsistencyEvaluatorConfig()
    elif isinstance(config, dict):
        config = config = PipelineConsistencyEvaluatorConfig(**config)
    evaluator = PipelineConsistencyEvaluator(context, config=config)
    result = evaluator.evaluate()
    return result
