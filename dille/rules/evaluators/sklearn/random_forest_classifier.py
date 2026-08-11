import itertools
import logging
from typing import List, Mapping, Tuple

import astroid.nodes as nodes
import numpy as np

from dille.astroid.enriched_kwargs import EnrichedKwargs, extract_call_arguments_from_call
from dille.exceptions.dille_exception import DilleException
from dille.exceptions.dille_not_implemented import DilleNotImplementedError
from dille.extract_pipeline.pipeline_extracter import PipelineCallNode, PipelineExtracter, PipelineNode, get_semantic_node_id
from dille.rules.evaluator import RuleEvaluationContext
from dille.util.command_helper import CommandHelper

logger = logging.getLogger(__name__)


def _map_max_features_to_number(max_features: str | int | float | None, column_count: int) -> int:
    """Helper method to parse the max_features hyperparameter to a number."""
    MAPPING1 = {"sqrt": lambda x: np.sqrt(x), "log2": lambda x: np.log2(x), None: column_count}
    MAPPING2 = {int: lambda x: x, float: lambda x: x * column_count}
    if max_features in MAPPING1:
        f = MAPPING1[max_features]
        max_features = f(column_count)
    elif type(max_features) in MAPPING2:
        f = MAPPING2[type(max_features)]
        max_features = f(type(max_features))
    max_features = int(np.ceil(max_features))  # type: ignore
    return max_features


def no_large_max_features(context: RuleEvaluationContext) -> bool:
    hyperparams = context.call_tracer.get_constructor_kwargs_of_unsafe(context.call_node)
    max_features = hyperparams.get_const("max_features")
    input_data = context.kwargs.get("X")
    if not isinstance(input_data, nodes.NodeNG):
        raise ValueError("input_data must be astroid.nodes.NodeNG")
    column_count = context.property_helper.get_properties(node=input_data, properties="column_count")
    max_features = _map_max_features_to_number(max_features, column_count)
    minimum_number_of_features = context.rule.get_variable("minimum_number_of_features")
    if max_features <= minimum_number_of_features:
        # This range captures where sqrt(max_features) >= 0.5 * max_features.
        # I don't have real evidence why we should do this, but it solves a lot of false flags
        # with narrow data frames and default hyperparameters.
        return True
    max_fraction_of_features = context.rule.get_variable("max_fraction_of_features")
    reasonably_small = max_features < max_fraction_of_features * column_count
    wide_data_threshold = context.rule.get_variable("wide_data_threshold")
    # If the data is wide, you risk losing information when you limit the number of random features,
    # meaning we don't have to test it. If the data is not wide, it should be reasonably small to
    # avoid correlation.
    no_wide_data = column_count < wide_data_threshold
    return reasonably_small and no_wide_data


def no_large_max_samples(context: RuleEvaluationContext) -> bool:
    max_fraction_of_rows = context.rule.get_variable("max_fraction_of_rows")
    hyperparams = context.call_tracer.get_constructor_kwargs_of_unsafe(context.call_node)
    max_samples = hyperparams.get_const("max_samples")
    if max_samples is None:
        max_samples = 1.0  # i.e., the maximum ratio.
    elif isinstance(max_samples, int):
        labels = context.kwargs.get("y")
        if not isinstance(labels, nodes.NodeNG):
            raise ValueError("labels must be astroid.nodes.NodeNG")
        row_count = context.property_helper.get_properties(node=labels, properties="row_count")
        if not isinstance(row_count, float | int):
            raise ValueError("row_count must be a float or integer.")
        row_count = int(row_count)
        max_samples = max_samples / row_count
    reasonably_small = max_samples < max_fraction_of_rows
    return reasonably_small


def no_high_uniqueness(context: RuleEvaluationContext) -> bool:
    labels = context.kwargs.get("y")
    if not isinstance(labels, nodes.NodeNG):
        raise ValueError("labels must be astroid.nodes.NodeNG")
    nunique, row_count = context.property_helper.get_properties(
        node=labels, properties=["nunique", "row_count"], column_name=None
    )
    minimum_rows_threshold = context.rule.get_variable("minimum_rows_threshold")
    uniqueness_threshold = context.rule.get_variable("uniqueness_threshold")
    uniqueness = nunique / row_count
    low_enough = row_count <= minimum_rows_threshold or uniqueness < uniqueness_threshold
    return low_enough


def active_tree_size_management(context: RuleEvaluationContext) -> bool:
    labels = context.kwargs.get("y")
    if not isinstance(labels, nodes.NodeNG):
        raise ValueError("labels must be astroid.nodes.NodeNG")
    row_count = context.property_helper.get_properties(node=labels, properties="row_count")
    minimum_row_count = context.rule.get_variable("minimum_row_count")
    if row_count < minimum_row_count:
        return True
    hyperparams = context.call_tracer.get_constructor_kwargs_of_unsafe(context.call_node)
    # These were taken from sklearn docs.
    target_params = ["max_leaf_nodes", "max_depth", "min_samples_leaf"]
    is_managed = any(not hyperparams.is_default_kwarg(p) for p in target_params)
    return is_managed


def proportional_feature_count(context: RuleEvaluationContext) -> bool:
    labels = context.kwargs.get("y")
    if not isinstance(labels, nodes.NodeNG):
        raise ValueError("labels must be astroid.nodes.NodeNG")
    column_count = context.property_helper.get_properties(node=labels, properties="column_count")
    min_column_count = context.rule.get_variable("min_column_count")
    if column_count < min_column_count:
        return True
    hyperparams = context.call_tracer.get_constructor_kwargs_of_unsafe(context.call_node)
    max_features = hyperparams.get_const("max_features")
    max_features = _map_max_features_to_number(max_features, column_count)
    mf_ratio = max_features / column_count
    min_prop_ratio = context.rule.get_variable("min_prop_ratio")
    max_prop_ratio = context.rule.get_variable("max_prop_ratio")
    high_enough = min_prop_ratio <= mf_ratio and mf_ratio <= max_prop_ratio
    return high_enough


def low_feature_correlation(context: RuleEvaluationContext) -> bool:
    data = context.kwargs.get("X")
    corr_matrix = dict()
    columns = context.property_helper.get_properties(node=data, properties="columns")
    for feature in columns:
        corr = context.property_helper.get_properties(node=data, properties="spearman", column_name=feature)
        corr_matrix[feature] = corr
    max_correlation_threshold = context.rule.get_variable("max_correlation_threshold")
    low_enough_pairwise = all(
        corr_matrix[col_a][col_b] < max_correlation_threshold for col_a, col_b in itertools.combinations(columns, 2)
    )
    return low_enough_pairwise
    # TODO: Interesting follow-up, but it doesn't work with the way we currently handle upstream columns.
    # if not low_enough_pairwise:
    #     return low_enough_pairwise
    # vif_data = context.property_helper.get_property_unsafe(x, 'vif', None)
    # # NOTE: I've got no empirical evidence for these thresholds.
    # SOME_THRESHOLD = 5
    # low_enough_vif = all(vif_data['VIF'] < SOME_THRESHOLD)
    # return low_enough_vif


class PipelineConsistencyEvaluator:
    # NOTE: Please, in this class, keep everything in the order: train, test. Otherwise, it'll get confusing.

    _TRAIN_TRANSFORMATIONS = {"fit_transform", "transform"}
    _TEST_TRANSFORMATIONS = {"transform"}
    _COMMAND_PREFIX = "_evaluate_pipeline_"

    def __init__(self, context: RuleEvaluationContext) -> None:
        self._context = context

        self._train_pipeline: Mapping[str, PipelineNode]
        self._test_pipeline: Mapping[str, PipelineNode]

        # Initial population; tuple = (train_node, test_node)
        self._work_queue: List[Tuple[PipelineNode, PipelineNode]] = list()

        self._evaluate_pipeline = CommandHelper(
            invoker=self,
            command_prefix=self._COMMAND_PREFIX,
            command_resolver=self._get_command_key_from_pipeline_node
        )

    def _get_command_key_from_pipeline_node(self, node: PipelineNode) -> str:
        # This is more or less copied from `AstroidCommandHelper._astroid_object_to_key`
        clz = node.ast_node.__class__.__name__.lower()
        method_key = f"{self._COMMAND_PREFIX}{clz}"
        return method_key

    def evaluate(self):
        """
        Evaluates the structural consistency of the code's pipeline.
        """
        res = self._evaluate()
        return res

    def _evaluate(self):
        """
        Template method managing the general evaluation logic.
        """

        train_leaf, test_leaf = self._build_pipelines()

        if not self._have_identical_internal_structure(train_leaf, test_leaf):
            return False

        self._update_work_queue(train_leaf, test_leaf)

        while len(self._work_queue) > 0:
            is_correct = self._evaluate_pipeline_step()
            if not is_correct:
                return False

        return True

    def _build_pipelines(self):
        xtest: nodes.Name = self._context.kwargs.get("X")  # type: ignore
        last_fit = self._context.call_tracer.get_last_call_of_type(
            self._context.call_node, "sklearn.ensemble.RandomForestClassifier.fit"
        )
        fit_kwargs: EnrichedKwargs = extract_call_arguments_from_call(last_fit, self._context.data_tracer, set_defaults=False)
        xtrain: nodes.Name = fit_kwargs.get("X")  # type: ignore
        pe = PipelineExtracter(self._context.data_tracer)
        # We extract the train and test pipelines pipelines.
        # Note that this pipeline does not include the random forest model and the fit call.
        # We're querying its input data; i.e., up until and including the penultimate step.
        try:
            train_pipeline = pe.extract_for(xtrain)
        except Exception as ex:
            raise DilleException(f"Failed constructing pipeline for {xtrain}", ex)
        try:
            test_pipeline = pe.extract_for(xtest)
        except Exception as ex:
            raise DilleException(f"Failed constructing pipeline for {xtest}", ex)

        if train_pipeline is None or test_pipeline is None:
            raise DilleException("Could not extract train/test pipelines.")

        train_pipeline = train_pipeline.as_mapping()
        test_pipeline = test_pipeline.as_mapping()

        # We remove their intersect, as that's identical by definition.
        shared_pipeline = {key for key in test_pipeline.keys() if key in train_pipeline}
        self._train_pipeline = {key: value for key, value in train_pipeline.items() if key not in shared_pipeline}
        self._test_pipeline = {key: value for key, value in test_pipeline.items() if key not in shared_pipeline}

        # We grab the leaves so we can traverse backwards through the DAG.
        train_leaf = train_pipeline[get_semantic_node_id(xtrain)]
        test_leaf = test_pipeline[get_semantic_node_id(xtest)]

        return train_leaf, test_leaf

    def _update_work_queue(self, train_node: PipelineNode, test_node: PipelineNode):
        """Adds entries to the work queue based on the type of AST node that is address."""
        # We skip names because the pipeline represents both the data and control flow, where
        # names are data flow elements, which we do not care about in this context, as
        if isinstance(train_node.ast_node, nodes.Name):
            # and isinstance(test_leaf.node, nodes.Name) # redundant check as we know they're the same type.
            # parents are always the same length, as we tested that before.
            for train_parent, test_parent in zip(train_node.parents, test_node.parents):
                self._add_to_work_queue(train_parent, test_parent)
        else:
            self._add_to_work_queue(train_node, test_node)

    def _add_to_work_queue(self, train_node: PipelineNode, test_node: PipelineNode):
        """
        Adds the specified nodes to the work queue, if they are not identical.
        Typically, this is exclusvely used by `_update_work_queue`.
        """
        train_id = get_semantic_node_id(train_node.ast_node)
        test_id = get_semantic_node_id(test_node.ast_node)
        if train_id == test_id:
            # We skip these, as they are identical by definition.
            # We do this using semantic IDs, as these are unique enough
            # and faster than field-by-field comparison,
            # while literal memory comparison is impossible as they're copied
            # objects.
            return
        pair = (train_node, test_node)
        self._work_queue.append(pair)

    def _evaluate_pipeline_step(self):
        train_step, test_step = self._work_queue.pop()  # type: ignore
        # We are looking at isomorphisms in terms of transformations.
        # NOTE: Requiring an isomorphic relation might be too strict.

        if not self._have_identical_internal_structure(train_step, test_step):
            return False

        # We can choose train_step, as we know their ast_nodes are the same type. This is the only
        # thing that matters when resolving the command.

        result = self._evaluate_pipeline(command=train_step, train_step=train_step, test_step=test_step)

        return result

    def _evaluate_pipeline_call(self, train_step: PipelineCallNode, test_step: PipelineCallNode):
        # We can make the assumption that the train_step and test_step are
        # `PipelineCallNode` objects here, as that's always the case for calls.

        # We can always get these properties, as we transform the AST to
        # only do these calls on objects.
        train_name = train_step.ast_node.func.attrname  # type: ignore
        test_name = test_step.ast_node.func.attrname  # type: ignore
        if (train_name in self._TRAIN_TRANSFORMATIONS) ^ (test_name in self._TEST_TRANSFORMATIONS):
            # We don't know one of them, but we know the other, so they're certainly not consistent.
            return False
        if not (train_name in self._TRAIN_TRANSFORMATIONS and test_name in self._TEST_TRANSFORMATIONS):
            raise DilleNotImplementedError(f"Unsupported transformation {train_name}, {test_name}")
        # This is currently restricted to sklearn-like transformations, which all specify `self`.
        train_model_name = train_step.get_parent_from_keyword("self")
        test_model_name = test_step.get_parent_from_keyword("self")

        if not self._have_identical_internal_structure(train_model_name, test_model_name):
            return False

        if train_model_name.ast_node.name != test_model_name.ast_node.name:  # type: ignore
            logger.info("Train and test data are not transformed using the same model.")
            return False

        # Verifies if the test data was transformed using the training data.
        fit_call = self._context.call_tracer.get_last_call_of_type(test_step.ast_node, ["*.fit", "*.fit_transform"])
        fit_kwargs: EnrichedKwargs = extract_call_arguments_from_call(fit_call, self._context.data_tracer, set_defaults=False)
        if not fit_kwargs.has("X"):
            raise DilleNotImplementedError("No support for transforms with data argument names other than 'X'")
        # TODO: It's not the standard that this argument is called `X`. Some libraries use another
        # argument name; e.g., `TfidfVectorizer.fit`
        fit_dataset: nodes.Name = fit_kwargs.get("X")  # type: ignore
        train_dataset = train_step.get_parent_from_keyword("X")
        if fit_dataset.name != train_dataset.ast_node.name:  # type: ignore
            # It should be trained on the train dataset.
            return False

        # The fitting of this transformation must have happened either at the transformation step of the
        # training data (fit_transform), or before that, but not during or before the previous
        # transformation on the training data.
        # We make the assumption here
        if len(train_dataset.parents) > 1:
            raise DilleNotImplementedError("No support for data flow object with more than one parent.")
        previous_train_step = train_dataset.parents[0]
        is_before_prev_transform = fit_dataset.lineno <= previous_train_step.ast_node.end_lineno  # type: ignore
        is_after_fit = fit_dataset.end_lineno >= train_step.ast_node.lineno and train_name != "fit_transform"  # type: ignore
        is_after_fit_transform = (
            fit_dataset.end_lineno > train_step.ast_node.lineno and train_name == "fit_transform"  # type: ignore
        )
        if is_before_prev_transform or is_after_fit or is_after_fit_transform:
            # If it's out of place, it's wrong.
            return False

        for train_parent, test_parent in zip(train_step.parents, test_step.parents):
            self._update_work_queue(train_parent, test_parent)

        return True

    @staticmethod
    def _have_identical_internal_structure(node_a: PipelineNode, node_b: PipelineNode) -> bool:
        """
        Checks if the internal structure of a node is equal to another in terms
        of AST types and the number of parents.
        """
        if type(node_a.ast_node) is not type(node_b.ast_node):
            logger.info(
                "Structural test failed: train and test leaves do not have" f"same type {node_a.ast_node=}, {node_b.ast_node}"
            )
            return False
        if len(node_a.parents) != len(node_b.parents):
            logger.info(
                "Structural test failed: Train and test leaves do not have"
                f"the same number of parents {len(node_a.parents)=}, {len(node_b.parents)=}."
            )
            return False
        return True


def identical_train_an_test_pipelines(context: RuleEvaluationContext) -> bool:
    evaluator = PipelineConsistencyEvaluator(context)
    result = evaluator.evaluate()
    return result


def random_training_and_validation_data(context: RuleEvaluationContext) -> bool:
    xtest: nodes.Name = context.kwargs.get("X")  # type: ignore
    last_fit = context.call_tracer.get_last_call_of_type(context.call_node, "sklearn.ensemble.RandomForestClassifier.fit")
    if last_fit is None:
        raise DilleException("Could not find a last fit call.")
    if not isinstance(last_fit, nodes.Call):
        raise DilleException("Last fit was not a Call object.")
    fit_kwargs: EnrichedKwargs = extract_call_arguments_from_call(last_fit, context.data_tracer, set_defaults=False)
    xtrain: nodes.Name = fit_kwargs.get("X")  # type: ignore
    pe = PipelineExtracter(context.data_tracer)
    # We extract the train and test pipelines pipelines.
    # Note that this pipeline does not include the random forest model and the fit call.
    # We're querying its input data; i.e., up until and including the penultimate step.
    train_pipeline = pe.extract_for(xtrain)
    test_pipeline = pe.extract_for(xtest)
    if train_pipeline is None or test_pipeline is None:
        raise DilleException("Train and test pipelines cannot be None")
    pe.set_children()
    train_pipeline = train_pipeline.as_mapping()
    test_pipeline = test_pipeline.as_mapping()

    if len(train_pipeline) == 0 or len(test_pipeline) == 0:
        raise DilleException("There is no pipeline.")

    train_split = _get_function_with_name(train_pipeline, func_name="train_test_split")
    test_split = _get_function_with_name(test_pipeline, func_name="train_test_split")
    has_no_train_test_split = len(train_split) == 0 or len(test_split) == 0

    different_files = False
    if has_no_train_test_split:
        has_same_csv_path = _has_same_csv_path(context, train_pipeline, test_pipeline)
        different_files = not has_same_csv_path

    if has_no_train_test_split and not different_files:
        return False

    # What does it mean when they have multiple splits in a single pipeline? Does this happen.
    if len(train_split) > 1 or len(test_split) > 1:
        logger.info("Found an instance with multiple train_test splits in the pipeline.")

    shared_train_test_split = [(trs, tes) for trs, tes in itertools.product(train_split, test_split) if _is_same_node(trs, tes)]

    # If they have different splits, they could still yield the
    # same results if their seeds are the same.
    if len(shared_train_test_split) == 0 and not has_no_train_test_split:
        train_kwargs = extract_call_arguments_from_call(train_split[0].ast_node, context.data_tracer)
        test_kwargs = extract_call_arguments_from_call(test_split[0].ast_node, context.data_tracer)
        train_seed = train_kwargs.get_const("random_state")
        test_seed = test_kwargs.get_const("random_state")
        if train_seed != test_seed:
            return False
        # When the seeds are te same, the input pipeline pairs need to be equivalent.
        # TODO: It would be the preferred way to use `get_parent_from_keyword`; however,
        # it currently doesn't return an array of elements properly
        train_pipelines = train_kwargs.get("arrays")
        test_pipelines = test_kwargs.get("arrays")
        train_pipeline = next(ele for ele in train_split[0].parents if _is_same_node(ele, train_pipeline))
        test_pipeline = next(ele for ele in test_split[0].parents if _is_same_node(ele, test_pipeline))
        weakly_equivalent = _are_weakly_equivalent_pipelines(train_pipelines, test_pipelines)
        if not weakly_equivalent:
            return False

    if len(shared_train_test_split) > 1:
        raise DilleNotImplementedError("No support for multiple train test split calls.")

    return True


def _get_function_with_name(train_pipeline: Mapping, func_name: str) -> List[PipelineCallNode]:
    func_with_name = [
        node
        for node in train_pipeline.values()
        # type: ignore
        if isinstance(node.ast_node, nodes.Call) and node.ast_node.func.attrname == func_name
    ]
    return func_with_name


def _are_weakly_equivalent_pipelines(train_pipelines, test_pipelines) -> bool:
    are_equivalent = all(
        _is_weakly_equivalent_pipeline(train_pipeline, test_pipeline)
        for train_pipeline, test_pipeline in zip(train_pipelines, test_pipelines)
    )
    return are_equivalent


def _is_weakly_equivalent_pipeline(train_pipeline, test_pipeline) -> bool:
    is_equivalent = all(
        _is_same_node(train_parent, test_parent)
        for train_parent, test_parent in zip(train_pipeline.parents, test_pipeline.parents)
    )
    return is_equivalent


def _is_same_node(node_a: PipelineNode | nodes.NodeNG, node_b: PipelineNode | nodes.NodeNG) -> bool:
    """Weak comparison of being the same node based on the location the node represents."""
    if isinstance(node_a, PipelineNode):
        node_a = node_a.ast_node
    if isinstance(node_b, PipelineNode):
        node_b = node_b.ast_node
    is_same = (
        node_a.lineno == node_b.lineno
        and node_a.end_lineno == node_b.end_lineno
        and node_a.col_offset == node_b.col_offset
        and node_a.end_col_offset == node_b.end_col_offset
    )
    return is_same


def _has_same_csv_path(context: RuleEvaluationContext, train_pipeline, test_pipeline) -> bool:
    # We compare file paths, assuming that loading different
    # files is equivalent to separate, randomf splits.
    train_file = _get_function_with_name(train_pipeline, func_name="read_csv")
    test_file = _get_function_with_name(test_pipeline, func_name="read_csv")
    if len(train_file) > 1 or len(test_file) > 1:
        raise DilleNotImplementedError("No support for multiple read_csv calls")
    if len(train_file) == 0 or len(test_file) == 0:
        return False
    train_file_kwargs = extract_call_arguments_from_call(train_file[0].ast_node, context.data_tracer)
    test_file_kwargs = extract_call_arguments_from_call(test_file[0].ast_node, context.data_tracer)
    test_file_path = train_file_kwargs.get_const("filepath_or_buffer")
    train_file_path = test_file_kwargs.get_const("filepath_or_buffer")
    are_same = test_file_path == train_file_path
    return are_same
