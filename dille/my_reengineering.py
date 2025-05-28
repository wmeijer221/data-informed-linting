import pandas
from dille.data_loading.rapid_csv import get_loader_from_key
from dille.config import get_setting, ConfigKeys
from scipy import stats
from types import FunctionType, MethodType
from typing import Union
import importlib
import inspect
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
from dille.util.safe_dict import SafeDict
from dataclasses import dataclass
import logging
from pathlib import Path
from collections.abc import Generator, Sequence, Mapping, Callable
from pylint.interfaces import UNDEFINED
from typing import Any, Optional

import astroid
from pylint.checkers import BaseChecker

from dille.util.command_helper.astroid_command_helper import AstroidCommandHelper
from typing import Tuple
from dille.util.astroid_utils import get_function_id_from_call

from dille.util.dynamic_imports import load_function_from_name
from dille.util.json_directory_reader import JsonDirectoryReader
from dille.rules.loading import RuleLoader
from dille.guarantees.loading import GuaranteeLoader
from dille.rules.rule import Rule
from dille.guarantees.guarantee import Guarantee
from dille.util.pylint_id_counter import PylintIDCounter

# TODO: We could actively consider sklearn's pipelines somehow:
# https://scikit-learn.org/1.5/modules/generated/sklearn.pipeline.Pipeline.html#pipeline
# it does not seem to be very actively used, however.

logger = logging.getLogger(__name__)

RULE_ID_FORMAT = "dille-{id}-{name}"
SUBSCRIPT_NAME_FORMAT = "[{}]"


def import_object(dotted_path: str):
    parts = dotted_path.split('.')

    # Try progressively longer module names from left to right
    for i in range(len(parts), 0, -1):
        module_path = '.'.join(parts[:i])
        try:
            module = importlib.import_module(module_path)
            attr_path = parts[i:]
            break
        except ImportError:
            continue
    else:
        raise ImportError(f"Could not import any module from '{dotted_path}'")

    # Resolve remaining attributes (e.g., class names, methods)
    obj = module
    for attr in attr_path:
        try:
            obj = getattr(obj, attr)
        except AttributeError:
            raise ImportError(f"Attribute '{attr}' not found in '{obj}'")

    return obj


@dataclass
class FunctionInterface:
    args: List[str] = field(default_factory=list)
    kwonlyargs: List[str] = field(default_factory=list)
    varargs: Optional[str] = None
    varkw: Optional[str] = None
    defaults: Dict[str, Any] = field(default_factory=dict)


def get_function_interface(func: Union[FunctionType, MethodType]) -> FunctionInterface:
    sig = inspect.signature(func)
    interface = FunctionInterface()

    parameters = list(sig.parameters.items())

    # Detect if the function is a method defined in a class (by checking the qualname)
    qualname_parts = getattr(func, '__qualname__', '').split('.')
    if len(qualname_parts) > 1:
        # Likely a method defined inside a class -> skip the first parameter
        parameters = parameters[1:]

    for name, param in parameters:
        if param.kind in (param.POSITIONAL_ONLY, param.POSITIONAL_OR_KEYWORD):
            interface.args.append(name)
        elif param.kind == param.VAR_POSITIONAL:
            interface.varargs = name
        elif param.kind == param.VAR_KEYWORD:
            interface.varkw = name
        elif param.kind == param.KEYWORD_ONLY:
            interface.kwonlyargs.append(name)

        if param.default is not param.empty:
            interface.defaults[name] = param.default

    return interface


def is_astroid_kwarg_entry(val):
    return isinstance(val, astroid.NodeNG) \
        or (isinstance(val, Sequence)
            and all(isinstance(ele, astroid.NodeNG) for ele in val))


class Kwargs:
    def __init__(self, kwargs: dict):
        self._kwargs = kwargs
        assert all(isinstance(key, str) for key in kwargs.keys()), \
            "kwargs must be string indexed"

    def get(self, key: str) -> astroid.NodeNG | Sequence[astroid.NodeNG]:
        assert isinstance(key, str), "Passed key must be a string"
        val = self._kwargs[key]
        assert is_astroid_kwarg_entry(val), \
            "Returned value is not an astroid object."
        return val

    def get_const(self, key: str) -> Any:
        assert isinstance(key, str), "Passed key must be a string"
        val = self._kwargs[key]
        if is_astroid_kwarg_entry(val):
            raise NotImplementedError("Cannot resolve astroid objects yet")
        else:
            return val


def extract_call_arguments(call_node: astroid.Call, interface: FunctionInterface) -> Kwargs:
    result = {}

    # Handle positional arguments
    for i, arg_node in enumerate(call_node.args):
        if i < len(interface.args):
            result[interface.args[i]] = arg_node
        else:
            # Could be part of *args
            if interface.varargs:
                result.setdefault(interface.varargs, []).append(arg_node)
            else:
                # Too many positional arguments
                pass  # Optionally raise an error or warning

    # Handle keyword arguments
    for keyword in call_node.keywords:
        if keyword.arg is None:
            # This is a **kwargs usage: func(**some_dict)
            if interface.varkw:
                result.setdefault(interface.varkw, []).append(keyword.value)
        elif keyword.arg in interface.kwonlyargs or keyword.arg in interface.args:
            result[keyword.arg] = keyword.value
        else:
            # Possibly belongs to **kwargs
            if interface.varkw:
                result.setdefault(interface.varkw, []).append(keyword.value)

    # Handle default arguments
    for keyword, value in interface.defaults.items():
        if keyword in result:
            continue
        result[keyword] = value

    kwargs = Kwargs(result)

    return kwargs


def extract_call_arguments_from_node(node: astroid.Call) -> Dict[str, astroid.NodeNG]:
    assert isinstance(node, astroid.Call), \
        f"Expected astroid.Call, got {type(node)}"
    func_id = get_function_id_from_call(node)
    func = import_object(func_id)
    func_interface = get_function_interface(func)
    kwargs = extract_call_arguments(node, func_interface)
    return kwargs


@dataclass(frozen=True)
class DatasetApiConflictCheckerConfig:
    data_backend: str = "rapid_csv"
    store_final_state: bool = False
    store_intermediary_results: bool = False

    data_state_storage_path: Path = Path(
        __file__).parent.parent.joinpath("data").joinpath("state_storage")
    precomputed_properties_path: Path | None = None
    rule_definition_path: Path = Path(__file__).parent.joinpath(
        "rules").joinpath("definitions2")
    guarantee_definition_path: Path = Path(__file__).parent.joinpath(
        "guarantees").joinpath("definitions2")

    def __post_init__(self):
        if self.data_backend == "precomputed":
            assert self.precomputed_properties_path is not None


class PropertyContainer:
    def __init__(self, node: astroid.NodeNG):
        self._properties = dict()
        self._node = node

    def __getitem__(self, key: str):
        return self._properties[key]

    def __setitem__(self, key: str, value: Any):
        if key in self._properties:
            raise ValueError(f"Property '{key}' already exists.")
        self._properties[key] = value

    def __contains__(self, key: str):
        return key in self._properties


def get_timestamp_from(node: astroid.NodeNG) -> int:
    timestamp = node.lineno
    return timestamp


class DataTrace:
    def __init__(self, node: astroid.NodeNG):
        self._node = node
        self._trace = dict()

    def add_timestamp(self, node: astroid.NodeNG):
        timestamp = get_timestamp_from(node)
        if timestamp in self._trace:
            raise ValueError(f'Duplicate timestamp {timestamp}.')
        self._trace[timestamp] = PropertyContainer(node)

    def get_properties_at(self, node: astroid.NodeNG) -> PropertyContainer:
        if isinstance(node, astroid.AssignName):
            e = 1
        else:
            e = 0
        timestamp = get_timestamp_from(node)
        last_t = None
        for t in self._trace.keys():
            # NOTE: This assumption (>) is highly dependent on the granularity of time.
            if (t - e) >= timestamp:
                break
            last_t = t
        if last_t is None:
            return None
        trace = self._trace[last_t]
        return trace


class DataTracer:
    def __init__(self):
        self._data = dict()
        self._add_trace = AstroidCommandHelper(
            self, command_prefix="_add_trace_for_")
        self._get_trace = AstroidCommandHelper(
            self, command_prefix="_get_trace_of_")

    def add_trace_from_key(self, key: str | Tuple[str], node: astroid.NodeNG, overwrite: bool = False) -> DataTrace:
        if isinstance(key, str):
            key = (key,)
        if key in self._data and not overwrite:
            return self._data[key]
        trace = DataTrace(node)
        self._data[key] = trace
        return trace

    def _add_trace_for_name(self, name_node: astroid.Name):
        # NOTE: We assume there's only one. i.e., we ignore `del` clauses for now.
        _name = name_node.name
        if _name in self._data:
            raise ValueError(f"Duplicate assignname {name_node}")
        trace = self.add_trace_from_key(_name, name_node)
        self._add_properties_at(name_node)
        return trace

    def _add_trace_for_assignname(self, assign_name_node: astroid.AssignName) -> DataTrace:
        trace = self._add_trace_for_name(assign_name_node)
        return trace

    def _add_trace_for_subscript(self, subscript_node: astroid.Subscript) -> DataTrace:
        key = _resolve_named_object(subscript_node)
        trace = self.add_trace_from_key(key, subscript_node)
        self._add_properties_at(subscript_node)
        return trace

    def _add_trace_for_tuple(self, tuple: astroid.Tuple):
        traces = list()
        for ele in tuple.elts:
            res = self._add_trace.call(ele)
            traces.append(res)
        return traces

    def add_trace(self, target_node: (astroid.Name | astroid.AssignName | astroid.Subscript | astroid.Tuple)) -> DataTrace | None:
        success, trace = self._add_trace.safe_call(target_node)
        if not success:
            logger.warning(f"Could not add data for node {type(target_node)}")
        return trace

    def _get_trace_of_name(self, name: astroid.Name) -> DataTrace:
        name = name.name
        key = (name,)
        trace = self._data[key]
        return trace

    def _get_trace_of_assignname(self, assign_name: astroid.AssignName):
        trace = self._get_trace_of_name(assign_name)
        return trace

    def _get_trace_of_subscript(self, subscript: astroid.Subscript) -> DataTrace | Mapping[Tuple[str], DataTrace]:
        if isinstance(subscript.slice, astroid.Const):
            key = _resolve_named_object(subscript)
            trace = self._data[key]
        elif isinstance(subscript.slice, astroid.List):
            assert all(isinstance(ele, astroid.Const)
                       for ele in subscript.slice.elts)
            base_key = _resolve_named_object(subscript.value)
            keys = ((*base_key, SUBSCRIPT_NAME_FORMAT.format(ele.value))
                    for ele in subscript.slice.elts)
            trace = {key: self._data[key] for key in keys}
        return trace

    def get_trace(self, node: astroid.NodeNG) -> DataTrace | None:
        success, trace = self._get_trace.safe_call(node)
        if not success:
            logger.warning(f"Could not add data for node {type(node)}")
        return trace

    def get_trace_from_key(self, key: str | Tuple[str]) -> DataTrace | None:
        if isinstance(key, str):
            key = (key,)
        if key not in self._data:
            return None
        trace = self._data[key]
        return trace

    def _add_properties_at(self, node: astroid.NodeNG):
        trace: DataTrace = self._get_trace.call(node)
        trace.add_timestamp(node)


class CallTracer:
    def __init__(self):
        self._call_trace = SafeDict(default_value=list)
        self._add_trace = AstroidCommandHelper(
            self, command_prefix="_add_trace_for_")

    def _add_trace_for_call(self, call_node: astroid.Call):
        try:
            source_node = get_function_id_from_call(
                call_node, search_globals=False, cache_result=False)
        except ValueError as e:
            logger.error(f"Failed tracing call {call_node}: {e}")
        obj_name = source_node.split(".")
        key = (*obj_name[:-1],)
        self._call_trace[key].append(call_node)

    def _add_trace_for_assign(self, assign_node: astroid.Assign):
        call_node = assign_node.value
        if not isinstance(call_node, astroid.Call):
            return
        for target in assign_node.targets:

            if isinstance(target, astroid.Tuple):
                real_targets = target.elts
            else:
                real_targets = [target]

            for targ in real_targets:
                key = _resolve_named_object(targ)
                self._call_trace[key].append(call_node)

    def _add_trace_for_annassign(self, ann_assign_node: astroid.AnnAssign):
        self._add_trace_for_assign(ann_assign_node)

    def add_trace(self, node: astroid.Call | astroid.Assign | astroid.AnnAssign):
        success, _ = self._add_trace.safe_call(node)
        if not success:
            logger.warning(f'Could not add trace for {node}')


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
        calculate: GuaranteeCalculator.CalcMethod = load_function_from_name(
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


def _resolve_named_object(node: astroid.Subscript | astroid.Name | astroid.AssignName | astroid.AssignAttr | astroid.Attribute) -> Tuple:
    def __get_named_object(node: astroid.Subscript | astroid.Name | astroid.AssignName | astroid.AssignAttr | astroid.Attribute) -> Generator[str, None, None]:
        match(type(node)):
            case astroid.Subscript:
                if not isinstance(node.slice, astroid.Const):
                    raise ValueError(
                        f"Cannot build name with slice {type(node.slice)}")
                keys = _resolve_named_object(node.value)
                yield from keys
                yield SUBSCRIPT_NAME_FORMAT.format(node.slice.value)
            case (astroid.Attribute | astroid.AssignAttr):
                keys = _resolve_named_object(node.expr)
                yield from keys
                yield node.attrname
            case (astroid.Name | astroid.AssignName):
                yield node.name
            case _:
                raise ValueError(f'Cannot build name with {type(node)}')

    name = __get_named_object(node)
    name = tuple(name)
    return name


class RuleEvaluator:
    @dataclass
    class RuleEvaluationContext:
        property_helper: PropertyHelper
        call_node: astroid.Call
        rule: Rule
        kwargs: Kwargs

    def __init__(self, data_tracer: DataTracer, call_tracer: CallTracer, property_helper: PropertyHelper, rules: Mapping[str, Sequence[Rule]]):
        self._data_tracer = data_tracer
        self._call_tracer = call_tracer
        self._property_helper = property_helper
        self._rules = rules

    def evaluate_rules_for_call(self, call_node: astroid.Call) -> Sequence[Rule]:
        func_id = get_function_id_from_call(call_node)
        # func_id2 = call_node.inferred()

        if func_id not in self._rules:
            logger.warning(f"Could not find rules for function id '{func_id}'")
            return []

        logger.info(f"Evaluating contract for '{func_id}'")
        rules = self._rules[func_id]

        failed_rules = [rule for rule in rules
                        if not self.evaluate(call_node, rule)]

        return failed_rules

    def evaluate(self, node: astroid.Call, rule: Rule) -> bool:
        eval_method = load_function_from_name(rule.evaluator_function)
        kwargs = extract_call_arguments_from_node(node)
        context = RuleEvaluator.RuleEvaluationContext(
            self._property_helper, node, rule, kwargs)
        try:
            passed = eval_method(context)
        except Exception as e:
            logger.error(f"Failed evaluating rule '{rule}' "
                         + f"for line {node.lineno}: {e}")
            passed = False
        return passed


class DatasetApiConflictChecker(BaseChecker):
    """
    General checker interface that is responsible for propagating checker interface methods
    (i.e., visiting a specific AST node) to control logic. This includes tracing method
    calls, dataset properties, evaluating rules, and evaluating API guarantees.
    """

    # TODO: We probably want to separate BaseChecker interface methods and control logic into different classes (MVC-like).

    name = "data-api-conflict"
    priority = -1
    msgs = {}
    options = ()

    def __init__(self, linter, config: DatasetApiConflictCheckerConfig | None = None):
        self._config = config if config else DatasetApiConflictCheckerConfig()
        self._data_tracer = DataTracer()
        self._call_tracer = CallTracer()

        guarantee_reader = JsonDirectoryReader(
            self._config.guarantee_definition_path)
        guarantees = GuaranteeLoader(guarantee_reader).load_per_api_endpoint()
        self._guarantee_evaluator = GuaranteeCalculator(guarantees)

        self._property_helper = PropertyHelper(
            self._data_tracer, self._call_tracer, self._guarantee_evaluator)

        # # TODO: Build the directory reader somewhere else and make it configurable.
        rule_reader = JsonDirectoryReader(self._config.rule_definition_path)
        self._rules = RuleLoader(rule_reader).load_per_api_endpoint()
        self._rule_evaluator = RuleEvaluator(
            self._data_tracer,
            self._call_tracer,
            self._property_helper,
            self._rules
        )

        self._set_rules_as_msgs()
        # # NOTE: `super` MUST be called after our initialization as it caches `msgs` etc.
        # # This means we have to set those properly upfront and cannot update them afterwards.
        super().__init__(linter)

    def _set_rules_as_msgs(self):
        counter = PylintIDCounter(id_type="W", id_number=5200)
        msgs = dict()
        for _, method_rules in self._rules.items():
            for rule in method_rules:
                key = counter.get_next()
                msgs[key] = (
                    # Entry name
                    rule.rule_name,
                    # Entry ID (we use this to reference the entry)
                    self._rule_to_msg_key(rule),
                    # Entry message
                    f"{rule.api}.{rule.endpoint}: {rule.description}",
                )
        self.msgs = msgs

    def _rule_to_msg_key(self, rule: Rule) -> str:
        encoded_name = RULE_ID_FORMAT.format(id=rule.id, name=rule.rule_name)
        encoded_name = encoded_name.lower().replace(" ", "-")
        return encoded_name

    # def close(self):
        # super().close()
        # if self._config.store_final_state:
        #     store_path = save_data_state_to_file(
        #         self._data_context, self._config.data_state_storage_path)
        #     logger.info(f"Stored final data state at '{store_path}'")

    def visit_assign(self, assign_node: astroid.Assign) -> None:
        for target in assign_node.targets:
            _ = self._data_tracer.add_trace(target)
        self._call_tracer.add_trace(assign_node)

    def visit_annassign(self, annassign_node: astroid.AnnAssign) -> None:
        self.visit_assign(annassign_node)

    def visit_call(self, call_node: astroid.Call) -> None:
        self._evaluate_rules_on(call_node)
        self._call_tracer.add_trace(call_node)

    def visit_subscript(self, subscript_node: astroid.Subscript) -> None:
        obj = subscript_node.value
        parent_trace = self._data_tracer.get_trace(obj)
        if parent_trace is None:
            return
        if isinstance(subscript_node.slice, astroid.Const):
            cols = [subscript_node.slice]
        elif isinstance(subscript_node.slice, astroid.List):
            cols = subscript_node.slice.elts
        else:
            logger.warning(
                f'Cannot resolve subscript {subscript_node.slice} of type {type(subscript_node.slice)}')
        base_key = _resolve_named_object(subscript_node.value)
        base_node = self._data_tracer.get_trace(subscript_node.value)._node
        for col in cols:
            if not isinstance(col, astroid.Const):
                continue
            col_name = SUBSCRIPT_NAME_FORMAT.format(col.value)
            key = (*base_key, col_name)
            self._data_tracer.add_trace_from_key(key, base_node)

    def _evaluate_rules_on(self, call_node: astroid.Call):
        failed_rules = self._rule_evaluator.evaluate_rules_for_call(call_node)
        for rule in failed_rules:
            self._report_failed_contract(call_node, rule)

    def _report_failed_contract(self, call_node: astroid.Call, failed_rule: Rule) -> None:
        # TODO: specify confidence level somehow. This is likely
        # rule-dependent, so likely should be propagated to the
        # specific functions.
        encoded_name = self._rule_to_msg_key(failed_rule)
        self.add_message(encoded_name, node=call_node, confidence=UNDEFINED)


def no_class_imbalance(context: RuleEvaluator.RuleEvaluationContext) -> bool:
    target_class = "y"
    target_input = context.kwargs.get(target_class)
    value_counts = context.property_helper.get_property_unsafe(
        target_input, 'value_counts')

    observed = list(value_counts)
    expected = [sum(observed) / len(observed)] * len(observed)
    _, p_value = stats.chisquare(observed, f_exp=expected)
    max_p_value = get_setting(ConfigKeys.PValue)
    has_significant_difference = p_value < max_p_value
    if has_significant_difference:
        ratio = value_counts[0] / value_counts[1]
        if ratio < 1:
            ratio = 1 / ratio
        has_significant_difference = ratio >= 1.65

    uses_sample_weight = context.kwargs.get_const('sample_weight')
    uses_sample_weight = uses_sample_weight is not None

    # Evaluates whether the imbalance is properly accounted for.
    correct_balance_consideration = uses_sample_weight == has_significant_difference

    return correct_balance_consideration


def train_test_split_inherit_all_features(context: GuaranteeCalculator.GuaranteeCalculationContext) -> Any:
    input_idx = context.output_idx // 2
    input = context.kwargs.get('arrays')
    input = input[input_idx]
    prop = context.property_helper.get_property_unsafe(
        input, context.property_name)
    return prop


def same_value_counts_as_input(context: GuaranteeCalculator.GuaranteeCalculationContext) -> Any:
    input = context.kwargs.get('y')
    prop = context.property_helper.get_property_unsafe(
        input, "value_counts", column_name=context.target_column)
    return prop


def inherit_length(context: GuaranteeCalculator.GuaranteeCalculationContext) -> Any:
    return None


def calculate_properties_with_shadow(context: GuaranteeCalculator.GuaranteeCalculationContext) -> Any:
    SHADOW_DS_KEY = '_dille_shadow_dataset'
    if hasattr(context.call_node, SHADOW_DS_KEY):
        shadow_dataset = getattr(context.call_node, SHADOW_DS_KEY)
    else:
        func_id = get_function_id_from_call(context.call_node)
        loader = get_loader_from_key(func_id)
        shadow_dataset: pandas.DataFrame = loader(context.call_node)
        setattr(context.call_node, SHADOW_DS_KEY, shadow_dataset)

    if context.target_column is None:
        match(context.property_name):
            case "shape":
                prop = shadow_dataset.shape
            case "columns":
                prop = shadow_dataset.columns
            case "dtypes":
                prop = shadow_dataset.dtypes
            case _:
                raise ValueError(
                    f"Cannot calculate property '{context.property_name}' for shadow dataset")
    else:
        match(context.property_name):
            case "value_counts":
                prop = shadow_dataset[context.target_column].value_counts()
                return prop
            case _:
                raise ValueError(
                    f"Cannot calculate property '{context.property_name}' for shadow dataset")

    return prop
