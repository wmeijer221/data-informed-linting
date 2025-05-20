import astroid
from dataclasses import dataclass

from dille.guarantees.guarantee import Guarantee
from dille.tracing.data_tracing.data_tracer import DataTracer
from dille.tracing.call_tracing.object_call_tracer import ObjectCallTracer


@dataclass
class GuaranteeContext:
    guarantee: Guarantee
    evaluated_ast_node: astroid.NodeNG
    dataset_tracker: DataTracer
    call_tracer: ObjectCallTracer
