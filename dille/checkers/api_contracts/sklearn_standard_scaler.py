
from dille.checkers.api_contracts.rule_evaluation import EvaluationContext
from dille.checkers.properties.supported import PropertyKey
from dille.util.astroid_utils import build_kwargs


def preserve_column_order_between_predict_and_transform(context: EvaluationContext) -> bool:
    # TODO: Implement this once dataframes are accessible.
    # label_key = context.rule.variables["dataset"]
    # kwargs = build_kwargs(context.evaluated_ast_node, context.rule.parameters)
    # labels_name = kwargs[label_key]
    # properties = context.dataset_tracker.get_properties_of(labels_name)
    # current_columns = properties[PropertyKey.Columns]
    return True
