import logging
import numpy as np
import itertools
from typing import Tuple, List, Mapping
import astroid.nodes as nodes

from dille.exceptions.dille_not_implemented import DilleNotImplementedError
from dille.rules.evaluator import RuleEvaluationContext
from dille.astroid.enriched_kwargs import EnrichedKwargs, extract_call_arguments_from_call
from dille.tracing.pipeline_extracter import PipelineExtracter, PipelineNode, PipelineCallNode, get_semantic_node_id
from dille.util.command_helper import CommandHelper

logger = logging.getLogger(__name__)


def _map_max_features_to_number(max_features: str | int | float | None, column_count: int) -> int:
    """Helper method to parse the max_features hyperparameter to a number."""
    MAPPING1 = {"sqrt": lambda x: np.sqrt(
        x), "log2": lambda x: np.log2(x), None: column_count}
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
    hyperparams = context.call_tracer.get_constructor_kwargs_of_unsafe(
        context.call_node)
    max_features = hyperparams.get_const("max_features")
    X = context.kwargs.get("X")
    column_count = context.property_helper.get_property_unsafe(
        X, "column_count", None)
    max_features = _map_max_features_to_number(max_features, column_count)
    if max_features <= 4:
        # This range captures where sqrt(max_features) >= 0.5 * max_features.
        # I don't have real evidence why we should do this, but it solves a lot of false flags
        # with narrow data frames and default hyperparameters.
        return True
    # NOTE: I've got no real evidence for this threshold.
    SOME_THRESHOLD = 0.5
    reasonably_small = max_features < SOME_THRESHOLD * column_count
    # NOTE: I've got no real evidence for this threshold.
    SOME_THRESHOLD = 500
    no_wide_data = column_count < SOME_THRESHOLD
    return reasonably_small and no_wide_data


def no_large_max_samples(context: RuleEvaluationContext) -> bool:
    hyperparams = context.call_tracer.get_constructor_kwargs_of_unsafe(
        context.call_node)
    max_samples = hyperparams.get_const("max_samples")
    if max_samples is None:
        max_samples = 1.0
    y = context.kwargs.get("y")
    row_count = context.property_helper.get_property_unsafe(
        y, "row_count", None)
    if isinstance(max_samples, float):
        max_samples = max_samples * row_count
    # NOTE: I've got no real evidence for this threshold.
    SOME_THRESHOLD = 0.8
    reasonably_small = max_samples < SOME_THRESHOLD * row_count
    return reasonably_small


def no_high_uniqueness(context: RuleEvaluationContext) -> bool:
    y = context.kwargs.get("y")
    nunique, row_count = context.property_helper.get_many_properties_unsafe(
        y, ["nunique", "row_count"], None)
    # These thresholds are based on the sklearn implementation.
    MINIMUM_ROWS_THRESHOLD = 20
    UNIQUENESS_THRESHOLD = 0.5
    uniqueness = nunique / row_count
    low_enough = row_count <= MINIMUM_ROWS_THRESHOLD or uniqueness < UNIQUENESS_THRESHOLD
    return low_enough


def active_tree_size_management(context: RuleEvaluationContext) -> bool:
    y = context.kwargs.get("y")
    row_count = context.property_helper.get_property_unsafe(
        y, "row_count", None)
    SOME_THRESHOLD = 100_000
    if row_count < SOME_THRESHOLD:
        return True
    hyperparams = context.call_tracer.get_constructor_kwargs_of_unsafe(
        context.call_node)
    # These were taken from sklearn docs.
    target_params = ["max_leaf_nodes", "max_depth", "min_samples_leaf"]
    is_managed = any(not hyperparams.is_default_kwarg(p)
                     for p in target_params)
    return is_managed


def proportional_feature_count(context: RuleEvaluationContext) -> bool:
    y = context.kwargs.get("y")
    column_count = context.property_helper.get_property_unsafe(
        y, "column_count", None)
    # NOTE: I've got no real evidence for this threshold.
    SOME_THRESHOLD = 500
    if column_count < SOME_THRESHOLD:
        return True
    hyperparams = context.call_tracer.get_constructor_kwargs_of_unsafe(
        context.call_node)
    max_features = hyperparams.get_const("max_features")
    max_features = _map_max_features_to_number(max_features, column_count)
    mf_ratio = max_features / column_count
    # NOTE: I've got no real evidence for these thresholds.
    SOME_LB = 0.5
    SOME_UB = 0.7
    high_enough = SOME_LB <= mf_ratio and mf_ratio <= SOME_UB
    return high_enough


def low_feature_correlation(context: RuleEvaluationContext) -> bool:
    x = context.kwargs.get("X")
    corr_matrix = dict()
    columns = context.property_helper.get_property_unsafe(x, "columns", None)
    for feature in columns:
        corr = context.property_helper.get_property_unsafe(
            x, "spearman", feature)
        corr_matrix[feature] = corr
    # NOTE: I've got no real evidence for this threshold.
    SOME_THRESHOLD = 0.8
    low_enough_pairwise = all(
        corr_matrix[col_a][col_b] < SOME_THRESHOLD for col_a, col_b in itertools.combinations(columns, 2)
    )
    return low_enough_pairwise
    # TODO: Interesting follow-up, but it doesn't work with the way we currently handle upstream columns.
    # if not low_enough_pairwise:
    #     return low_enough_pairwise
    # vif_data = context.property_helper.get_property_unsafe(x, 'vif', None)
    # # NOTE: I've got no real evidence for these thresholds.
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

        self._command_helper = CommandHelper(
            self, self._COMMAND_PREFIX, command_resolver=self._get_command_key_from_pipeline_node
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
        fit_kwargs: EnrichedKwargs = extract_call_arguments_from_call(
            last_fit, self._context.data_tracer, set_defaults=False
        )
        xtrain: nodes.Name = fit_kwargs.get("X")  # type: ignore
        pe = PipelineExtracter(self._context.data_tracer)
        # We extract the train and test pipelines pipelines.
        # Note that this pipeline does not include the random forest model and the fit call.
        # We're querying its input data; i.e., up until and including the penultimate step.
        train_pipeline = pe.extract_for(xtrain)
        test_pipeline = pe.extract_for(xtest)

        train_pipeline = train_pipeline.as_mapping()
        test_pipeline = test_pipeline.as_mapping()

        # We remove their intersect, as that's identical by definition.
        shared_pipeline = {
            key for key in test_pipeline.keys() if key in train_pipeline}
        self._train_pipeline = {
            key: value for key, value in train_pipeline.items() if key not in shared_pipeline}
        self._test_pipeline = {
            key: value for key, value in test_pipeline.items() if key not in shared_pipeline}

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

        result = self._command_helper.call(
            command=train_step, train_step=train_step, test_step=test_step)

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
            raise DilleNotImplementedError(
                f"Unsupported transformation {train_name}, {test_name}")
        # This is currently restricted to sklearn-like transformations, which all specify `self`.
        train_model_name = train_step.get_parent_from_keyword("self")
        test_model_name = test_step.get_parent_from_keyword("self")

        if not self._have_identical_internal_structure(train_model_name, test_model_name):
            return False

        if train_model_name.ast_node.name != test_model_name.ast_node.name:  # type: ignore
            logger.info(
                "Train and test data are not transformed using the same model.")
            return False

        # Verifies if the test data was transformed using the training data.
        fit_call = self._context.call_tracer.get_last_call_of_type(
            test_step.ast_node, ["*.fit", "*.fit_transform"])
        fit_kwargs: EnrichedKwargs = extract_call_arguments_from_call(
            fit_call, self._context.data_tracer, set_defaults=False
        )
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
            raise DilleNotImplementedError(
                "No support for data flow object with more than one parent.")
        previous_train_step = train_dataset.parents[0]
        is_before_prev_transform = fit_dataset.lineno <= previous_train_step.ast_node.end_lineno  # type: ignore
        is_after_fit = fit_dataset.end_lineno >= train_step.ast_node.lineno and train_name != "fit_transform"  # type: ignore
        is_after_fit_transform = fit_dataset.end_lineno > train_step.ast_node.lineno and train_name == "fit_transform"  # type: ignore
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
        if type(node_a.ast_node) != type(node_b.ast_node):
            logger.info(
                f"Structural test failed: train and test leaves do not have same type {node_a.ast_node=}, {node_b.ast_node}"
            )
            return False
        if len(node_a.parents) != len(node_b.parents):
            logger.info(
                f"Structural test failed: Train and test leaves do not have the same number of parents {len(node_a.parents)=}, {len(node_b.parents)=}."
            )
            return False
        return True


def identical_train_an_test_pipelines(context: RuleEvaluationContext) -> bool:
    evaluator = PipelineConsistencyEvaluator(context)
    result = evaluator.evaluate()
    return result


def random_training_and_validation_data(context: RuleEvaluationContext) -> bool:
    xtest: nodes.Name = context.kwargs.get("X")  # type: ignore
    last_fit = context.call_tracer.get_last_call_of_type(
        context.call_node, "sklearn.ensemble.RandomForestClassifier.fit"
    )
    fit_kwargs: EnrichedKwargs = extract_call_arguments_from_call(
        last_fit, context.data_tracer, set_defaults=False)
    xtrain: nodes.Name = fit_kwargs.get("X")  # type: ignore
    pe = PipelineExtracter(context.data_tracer)
    # We extract the train and test pipelines pipelines.
    # Note that this pipeline does not include the random forest model and the fit call.
    # We're querying its input data; i.e., up until and including the penultimate step.
    train_pipeline = pe.extract_for(xtrain)
    test_pipeline = pe.extract_for(xtest)
    pe.set_children()
    train_pipeline = train_pipeline.as_mapping()
    test_pipeline = test_pipeline.as_mapping()

    train_split = [
        node
        for node in train_pipeline.values()
        if isinstance(node.ast_node, nodes.Call)
        and node.ast_node.func.attrname == "train_test_split"  # type: ignore
    ]
    test_split = [
        node
        for node in test_pipeline.values()
        if isinstance(node.ast_node, nodes.Call)
        and node.ast_node.func.attrname == "train_test_split"  # type: ignore
    ]

    if len(train_split) == 0 or len(test_split) == 0:
        return False

    # What does it mean when they have multiple splits in a single pipeline? Does this happen.
    if len(train_split) > 1 or len(test_split) > 1:
        logger.info(
            "Found an instance with multiple train_test splits in the pipeline.")

    def _is_same_node(node_a: PipelineNode, node_b: PipelineNode) -> bool:
        return (
            node_a.ast_node.lineno == node_b.ast_node.lineno
            and node_a.ast_node.end_lineno == node_b.ast_node.end_lineno
            and node_a.ast_node.col_offset == node_b.ast_node.col_offset
            and node_a.ast_node.end_col_offset == node_b.ast_node.end_col_offset
        )

    shared_train_test_split = [
        (trs, tes) for trs, tes in itertools.product(train_split, test_split) if _is_same_node(trs, tes)
    ]
    if len(shared_train_test_split) == 0:
        return False

    if len(shared_train_test_split) > 1:
        raise DilleNotImplementedError(
            "No support for multiple shared train test splits.")

    shared_split = shared_train_test_split[0]

    children = list()
    # TODO: I do this weird merge of the shared splits because of a caching bug in the PipelineExtracter
    children.extend(shared_split[0].children)  # type: ignore
    children.extend(shared_split[1].children)  # type: ignore

    assigned_names = shared_split[0].ast_node.\
        parent.targets[0].elts  # type: ignore

    picked_names = set()
    for child in children:
        name = child.ast_node.name
        for ass_name in assigned_names:
            ass_name = ass_name.name
            if name == ass_name:
                if ass_name in picked_names:
                    return False
                picked_names.add(ass_name)

    return True
