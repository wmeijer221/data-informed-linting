from collections.abc import Sequence, Mapping, Callable
from collections.abc import Mapping
from dataclasses import dataclass
import logging
from typing import Optional, Any, Tuple

import astroid

from dille.guarantees.guarantee import Guarantee
from dille.util.astroid.name import _resolve_named_object, SUBSCRIPT_NAME_FORMAT
from dille.util.command_helper.astroid_command_helper import AstroidCommandHelper
from dille.util.dynamic_imports import import_object
from dille.util.astroid.call_name import get_function_id_from_call
from dille.util.astroid.call_interface import extract_call_arguments_from_node
from dille.tracing.data_tracer import DataTracer, DataTrace
from dille.tracing.call_tracer import CallTracer

logger = logging.getLogger(__name__)


class GuaranteeCalculator:
    CalcMethod = Callable[["GuaranteeCalculator.GuaranteeRequest"], Any]

    @dataclass
    class GuaranteeRequest:
        call_node: astroid.Call
        property_helper: "PropertyHelper"
        property_name: str
        output_idx: Optional[int]
        target_column: Optional[str]

        def __str__(self):
            return f'{self.call_node.lineno}: {self.property_name} (idx={self.output_idx})'

    @dataclass
    class GuaranteeCalculationContext(GuaranteeRequest):
        kwargs: Mapping

    def __init__(self, guarantees: Mapping[str, Sequence[Guarantee]]):
        self._guarantees = guarantees

    def calculate(self, request: GuaranteeRequest) -> Tuple[bool, Any]:
        # Find method guarantees
        func_id = get_function_id_from_call(request.call_node)
        if func_id not in self._guarantees:
            return False, None
        guarantees = self._guarantees[func_id]

        # Find relevant guarantee
        keys = ["*", request.property_name]
        guarantees = [guarantee for guarantee in guarantees
                      if any(key in guarantee.variables['applies_to'] for key in keys)]
        if len(guarantees) == 0:
            return False, None
        # TODO: We don't account for constructor / hyperparameter prerequisites yet.
        if len(guarantees) > 1:
            raise Exception(f"Function '{func_id}' has multiple guarantees "
                            + f"addressing property '{request.property_name}'")
        guarantee = guarantees[0]

        # Return from static variable.
        if guarantee.calculator is None:
            prop = guarantee.value
            return True, prop

        # Return from calculated variable
        calculate: GuaranteeCalculator.CalcMethod = import_object(
            guarantee.calculator)
        try:
            kwargs = extract_call_arguments_from_node(request.call_node)
            context = GuaranteeCalculator.GuaranteeCalculationContext(
                request.call_node,
                request.property_helper,
                request.property_name,
                request.output_idx,
                request.target_column,
                kwargs
            )
            prop = calculate(context)
            return True, prop
        except Exception as e:
            logger.error(f"Could not calculate guarantee '{guarantee}' "
                         + f"for request {request}: {e}")
            return False, None


class PropertyHelper:
    class NoSuchProperty:
        def __init__(self):
            pass

    @dataclass
    class CalculatePropertyContext:
        property_name: str
        node_idx: Optional[int] = None
        column_name: Optional[str] = None

    def __init__(self, data_tracer: DataTracer, call_tracer: CallTracer, guarantee_calculator: GuaranteeCalculator):
        self._data_tracer = data_tracer
        self._call_tracer = call_tracer
        self._guarantee_calculator = guarantee_calculator
        self._calculate_property_from_ast = AstroidCommandHelper(
            self, command_prefix="_calculate_property_from_ast_")

    def get_property(self, node: astroid.NodeNG, prop_name: str) -> Tuple[bool, Any]:
        context = PropertyHelper.CalculatePropertyContext(prop_name)
        prop = self._get_property_from_node(node, context)
        if isinstance(prop, PropertyHelper.NoSuchProperty):
            return False, None
        return True, prop

    def get_property_unsafe(self, node: astroid.NodeNG, prop_name: str, column_name: str | None = None) -> Any:
        context = PropertyHelper.CalculatePropertyContext(
            prop_name, column_name=column_name)
        prop = self._get_property_from_node(node, context)
        return prop

    def _get_property_from_node(self, node: astroid.NodeNG, context: CalculatePropertyContext) -> Any | "PropertyHelper.NoSuchProperty":
        trace = self._data_tracer.get_trace(node)
        if trace is None:
            return PropertyHelper.NoSuchProperty()

        if isinstance(trace, Mapping):
            assert context.column_name is not None
            assert isinstance(node, astroid.Subscript)
            base_key = _resolve_named_object(node.value)
            key = SUBSCRIPT_NAME_FORMAT.format(context.column_name)
            key = (*base_key, key)
            trace = trace[key]

        properties = trace.get_properties_at(node)
        if properties is None:
            if not isinstance(node, astroid.Subscript):
                return PropertyHelper.NoSuchProperty()
            root_node = node.value
            prop = self._get_property_from_node(root_node, context)
            return prop
        else:
            prop_key = (context.column_name,
                        context.node_idx,
                        context.property_name)
            if prop_key in properties:
                prop = properties[prop_key]
            else:
                prop = self._calculate_property_from_source(
                    node, trace, context)
                properties[prop_key] = prop

            return prop

    def _calculate_property_from_source(self, node: astroid.NodeNG, trace: DataTrace, context: CalculatePropertyContext):
        # Finds the source
        last_prop = trace.get_properties_at(node)
        if last_prop is None:
            return PropertyHelper.NoSuchProperty()
        assign_node = last_prop._node.parent
        node_idx = -1
        if isinstance(assign_node, astroid.Tuple):
            node_idx = assign_node.elts.index(last_prop._node)
            assign_node = assign_node.parent
        if not isinstance(assign_node, (astroid.Assign, astroid.AssignName, astroid.AssignAttr)):
            return PropertyHelper.NoSuchProperty()

        # Finds source call
        context.node_idx = node_idx
        success, prop = self._calculate_property_from_ast.safe_call(
            assign_node.value, context=context)
        # TODO: Resolve this weird open-close stuff. It's messy and error-prone.
        context.node_idx = None
        if not success:
            return PropertyHelper.NoSuchProperty()
        return prop

    def _calculate_property_from_ast_call(self, call_node: astroid.Call, context: CalculatePropertyContext) -> Any | "PropertyHelper.NoSuchProperty":
        request = GuaranteeCalculator.GuaranteeRequest(
            call_node, self, context.property_name, context.node_idx, context.column_name)
        success, prop = self._guarantee_calculator.calculate(request)
        if not success:
            return PropertyHelper.NoSuchProperty()
        return prop

    def _calculate_property_from_ast_subscript(self, subscript_node: astroid.Subscript, context: CalculatePropertyContext) -> Any | "PropertyHelper.NoSuchProperty":
        if not isinstance(subscript_node.slice, (astroid.Const, astroid.List)):
            return PropertyHelper.NoSuchProperty()

        if isinstance(subscript_node.slice, astroid.List) and context.column_name is not None:
            if not all(isinstance(ele, astroid.Const) for ele in subscript_node.slice.elts):
                raise NotImplementedError()
            assert any(context.column_name == ele.value for ele in subscript_node.slice.elts), \
                "Specified column is not present in slice."
            column = context.column_name
        elif isinstance(subscript_node.slice, astroid.Const):
            column = subscript_node.slice.value
        else:
            logger.warning(
                f'Cannot resolve subscript {subscript_node.slice} of type {type(subscript_node.slice)}')
            return PropertyHelper.NoSuchProperty()

        base_key = _resolve_named_object(subscript_node.value)
        col_key = SUBSCRIPT_NAME_FORMAT.format(column)
        col_key = (*base_key, col_key)
        trace = self._data_tracer.get_trace_from_key(col_key)
        if trace is None:
            logger.warning(
                f"Could not find trace for column '{col_key}' in subscript {subscript_node}")
            return PropertyHelper.NoSuchProperty()
        context.column_name = column
        # last_props = trace.get_properties_at(subscript_node)
        prop = self._get_property_from_node(subscript_node, context)
        # TODO: Resolve this weird open-close stuff. It's messy and error-prone.
        context.column_name = None
        return prop
