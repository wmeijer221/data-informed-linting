from typing import Optional, TypeAlias, Union, Iterable, List, Tuple
from itertools import chain
import logging

import astroid.nodes as nodes

from dille.ast_transformation.base_transformers.astroid_transformer import AstroidTransformer
from dille.ast_transformation.base_transformers.body_injection_transformer import BodyInjectionTransformer
from dille.ast_transformation.node_identity import safe_deepcopy
from dille.ast_transformation.node_factories import build_pass, build_const, build_tuple, build_assign
from dille.ast_transformation.types import NodeWithBody, TransformerRegistration
from dille.ast_transformation.util import get_body_and_root_statement

_Assignment: TypeAlias = Union[nodes.Assign, nodes.AnnAssign]
_WellDefinedIterable: TypeAlias = Union[nodes.Dict, nodes.List, nodes.Tuple]
_LoopBreakStatement: TypeAlias = Union[nodes.Continue, nodes.Break]


logger = logging.getLogger(__name__)


class WellDefinedLoopUnroller(BodyInjectionTransformer, AstroidTransformer):
    """
    Unwraps well-defined for-loops that iterate over a literal or tracked sequence.
    """

    def __init__(self):
        super().__init__(add_root_node_to_injection=False, purge_root_node=True)
        self.__well_defined_iterables: dict[str, _WellDefinedIterable] = dict()
        self.__known_constants: dict[str, nodes.Const] = dict()

    def get_initial_registrations(self) -> List[TransformerRegistration]:
        body_injection_registration = self._get_body_injection_registration()
        registrations = [
            (_Assignment, self.__register_assignment),
            (_LoopBreakStatement, self.__remove_loop_breaks),
            body_injection_registration,
            (nodes.For, self.__unroll_for_loop),
        ]
        return registrations

    def __register_assignment(self, node: _Assignment) -> _Assignment:
        # TODO: This could be expanded with tracking name to name assignments.
        # TODO: This could be expanded with list concatenations: x = [1] + [2]
        # TODO: This could be expanded with removing names of which the contents
        # are altered, invalidating how well-defined it is.

        # Figures out what's being assigned.
        if isinstance(node, nodes.AnnAssign):
            targets = [node.target]
            values = [node.value]
        else:
            # NOTE: targets are [x, y] in statements like
            # `x = y = 3`, so this has nothing to do with
            # assigning to tuples and such.
            targets = node.targets
            values = [node.value for _ in targets]

        # Collects the well-defined sequences.
        registrations: List[Tuple[nodes.NodeNG, _WellDefinedIterable]] = list()
        for target, value in zip(targets, values):
            if isinstance(target, nodes.Tuple) and not isinstance(value, nodes.Tuple):
                # Splitting some variable: `a, b = x`
                # We ignore this, as it's non-obvious what to do.
                continue
            elif isinstance(target, nodes.Tuple) and isinstance(value, nodes.Tuple):
                # Tuple to tuple assignment: `a, b = q, p`
                registrations.extend(
                    (subtarget, subvalue) for subtarget, subvalue in zip(target.elts, value.elts)  # type: ignore
                )
            else:
                # this is the iterator itself.
                registrations.append((target, value))  # type: ignore

        # Filter the prospective registrations
        for target, value in registrations:
            if isinstance(value, _WellDefinedIterable) and isinstance(target, (nodes.Name, nodes.AssignName)):
                self.__well_defined_iterables[target.name] = value
            elif isinstance(value, nodes.Const) and isinstance(target, (nodes.Name, nodes.AssignName)):
                self.__known_constants[target.name] = value

        return node

    def __unroll_for_loop(self, node: nodes.For) -> nodes.For:
        assert isinstance(node.target, (nodes.AssignName, nodes.Tuple))

        node_with_body, statement_root = get_body_and_root_statement(node)
        value_iterator = self.__get_iterable_from_iterable_reference(node.iter)

        new_assignments = self.__build_assignments(value_iterator, node.target, node_with_body)

        # The body is unfolded for EACH assignment.
        new_statements = list()
        for assignments in new_assignments:
            assignments = list(assignments)
            new_statements.extend(assignments)
            for body_ele in node.body:
                body_ele_copy = safe_deepcopy(body_ele)
                body_ele_copy.parent = node_with_body
                new_statements.append(body_ele_copy)

        self._register_new_nodes_and_affected_bodies(node_with_body, statement_root, new_statements)

        return node

    def __remove_loop_breaks(self, node: _LoopBreakStatement) -> nodes.Pass:
        assert node.parent is not None
        # These statements break syntax when they're outside a loop.
        stub = build_pass(parent=node.parent)
        return stub

    def __get_iterable_from_iterable_reference(self, reference: Optional[nodes.NodeNG]) -> Iterable[nodes.NodeNG]:
        elements_iter: Optional[Iterable[nodes.NodeNG]] = None
        if isinstance(reference, _WellDefinedIterable):
            elements_iter = self.__build_well_defined_iterator_elements(reference)
        elif isinstance(reference, nodes.Name) and reference.name in self.__well_defined_iterables:
            # Creates list from the well-defined iterable.
            well_defined_iterable = self.__well_defined_iterables[reference.name]
            elements_iter = self.__build_well_defined_iterator_elements(well_defined_iterable)
        elif isinstance(reference, nodes.Call):
            # Forwards the list creation to the respective object.
            if isinstance(reference.func, nodes.Attribute) and reference.func.attrname in {"items", "keys", "values"}:
                elements_iter = self.__build_dict_method_elements(reference)
            elif isinstance(reference.func, nodes.Name):
                match (reference.func.name):
                    # TODO:  This could be expanded with `sort`, `reversed`, etc.
                    case "range":
                        elements_iter = self.__build_range_elements(reference)
                    case "enumerate":
                        elements_iter = self.__build_enumerate_elements(reference)
                    case "zip":
                        elements_iter = self.__build_zip_elements(reference)

        if elements_iter is None:
            logger.warning(f"Unsupported iterable reference {reference}")
            return

        yield from elements_iter

    def __build_well_defined_iterator_elements(self, well_defined_iterable: _WellDefinedIterable) -> Iterable[nodes.NodeNG]:
        # Itered iterates over keys for  dicts, and the respective
        # elements for lists and tuples.
        for ele in well_defined_iterable.itered():
            assert isinstance(ele, nodes.NodeNG)
            ele_copy = safe_deepcopy(ele)
            ele_copy.parent = nodes.SYNTHETIC_ROOT
            yield ele_copy

    def __build_range_elements(self, call: nodes.Call) -> Iterable[nodes.Const]:
        # Figures out the stop value.
        stop_value = None
        stop_value_node = find_call_argument(call, position=0)
        if isinstance(stop_value_node, nodes.Name):
            stop_value = self.__known_constants.get(stop_value_node.name, None)
        elif isinstance(stop_value_node, nodes.Const):
            stop_value = stop_value_node.value
        if stop_value is None:
            stop_value = 0
        assert isinstance(stop_value, int)
        # creates the range.
        for idx in range(stop_value):
            new_const = build_const(parent=nodes.SYNTHETIC_ROOT, value=idx)
            yield new_const

    def __build_enumerate_elements(self, call: nodes.Call) -> Iterable[nodes.Tuple]:
        # Figures out start value
        start_value_node = find_call_argument(call, keyword="start", position=1)
        start_value = None
        if isinstance(start_value_node, nodes.Const):
            start_value = start_value_node.value
        elif isinstance(start_value_node, nodes.Name):
            start_value = self.__known_constants.get(start_value_node.name, None)
        if start_value is None:
            start_value = 0
        assert isinstance(start_value, int)
        # Figures out the series
        iterable_node = find_call_argument(call, keyword="iterable", position=0)
        iterable_ = self.__get_iterable_from_iterable_reference(iterable_node)
        # Creates the enumerated list
        for num, ele in enumerate(iterable_, start=start_value):
            new_tuple = build_tuple(parent=nodes.SYNTHETIC_ROOT)
            num_node = build_const(parent=new_tuple, value=num)
            new_tuple.postinit(elts=[num_node, ele])
            ele.parent = new_tuple
            yield new_tuple

    def __build_zip_elements(self, call: nodes.Call) -> Iterable[nodes.Tuple]:
        strict_node = find_call_argument(call, keyword="strict")
        strict_value = None
        if isinstance(strict_node, nodes.Name):
            strict_value = self.__known_constants.get(strict_node.name, None)
        elif isinstance(strict_node, nodes.Const):
            strict_value = strict_node.value
        if strict_value is None:
            strict_value = False
        assert isinstance(strict_value, bool)
        iterable_references = [self.__get_iterable_from_iterable_reference(arg) for arg in call.args]
        for elements in zip(*iterable_references, strict=strict_value):
            new_tuple = build_tuple(parent=nodes.SYNTHETIC_ROOT)
            new_tuple.postinit(elts=[*elements])
            for ele in elements:
                ele.parent = new_tuple
            yield new_tuple

    def __build_dict_method_elements(self, call: nodes.Call) -> Iterable[nodes.Tuple]:
        assert isinstance(call.func, nodes.Attribute) and isinstance(call.func.expr, nodes.Name)
        dict_keys = self.__get_iterable_from_iterable_reference(call.func.expr)
        my_dict = self.__well_defined_iterables[call.func.expr.name]
        for key in dict_keys:
            assert isinstance(key, nodes.Const)
            new_tuple = build_tuple(parent=nodes.SYNTHETIC_ROOT)
            value = my_dict.getitem(index=key)
            value_copy = safe_deepcopy(value)
            new_tuple.postinit(elts=[key, value_copy])
            key.parent = new_tuple
            value_copy.parent = new_tuple
            yield new_tuple

    def __build_assignments(
        self, values: Iterable[nodes.NodeNG], target: Union[nodes.AssignName, nodes.Tuple], parent: NodeWithBody
    ) -> Iterable[Iterable[nodes.Assign]]:
        values = list(values)

        # there's nothing to unpack.
        if len(values) == 0:
            return

        # We use the first element as a prototye to infer
        # structure from the data; after, we assume all
        # entries are structured the same.
        proto_value = values[0]

        if (
            isinstance(target, nodes.Tuple)
            and isinstance(proto_value, nodes.Tuple)
            and len(target.elts) == len(proto_value.elts)
        ):
            # Many to many assignment with equal length; i.e., we separate the assignments.
            # Restructures the iterators, s.t., their first elements are together, etc.
            inner_iterators = (value_iter.elts for value_iter in values)  # type: ignore
            inner_iterators = zip(*inner_iterators)
            all_assignments = list()
            for inner_values, inner_target in zip(inner_iterators, target.elts):
                assert isinstance(inner_target, (nodes.AssignName, nodes.Tuple))
                sub_assignments = self.__build_assignments(inner_values, inner_target, parent)
                all_assignments.append(sub_assignments)
            # Restructures the output, such that the first values of
            # each assignment to a key are together .
            all_assignments = (chain(*eles) for eles in zip(*all_assignments))
            yield from all_assignments
        else:
            # Figure out target
            if isinstance(target, nodes.AssignName):
                # Single/Many to one assignment.
                assign_target = target
            elif len(target.elts) == 1:
                # Also single/many to one assignment.
                assign_target = target.elts[0]
                assert isinstance(assign_target, nodes.NodeNG)
            else:
                # Single to many assignment
                assign_target = target

            # Figure out target
            if isinstance(proto_value, nodes.Tuple) and len(proto_value.elts) == 1:
                # Many to single/many assignment.
                assign_value = list(value.elts[0] for value in values)  # type: ignore
            else:
                # Single to many assignment
                assign_value = values

            for value in assign_value:
                new_arg_assignment = build_assign(parent=parent)
                new_arg_assignment.postinit(targets=[assign_target], value=value, type_annotation=None)
                assign_target.parent = new_arg_assignment
                value.parent = new_arg_assignment
                assignments = [new_arg_assignment]
                yield assignments


def find_call_argument(
    call: nodes.Call, *, keyword: Optional[str] = None, position: Optional[int] = None
) -> Optional[nodes.NodeNG]:
    """Helper method to deal with calls."""
    assert keyword is not None or position is not None
    assert call.args is not None
    value_node: Optional[nodes.NodeNG] = None
    if keyword is not None:
        for kw in call.keywords:
            if kw.arg == keyword:
                value_node = kw.value
    if value_node is None and position is not None and position < len(call.args):
        value_node = call.args[position]
    if isinstance(value_node, (nodes.Const, nodes.Name)):
        return value_node
    return None
