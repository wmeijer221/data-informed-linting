import astroid.nodes as nodes
from collections.abc import Sequence
from typing import Optional, Any

from dille.ast_transformation.util.safe_deepcopy import safe_deepcopy
from dille.ast_transformation.astroid_transformer import AstroidTransformer
from dille.ast_transformation.util.trace_origin_decorator import link_new_nodes_to_origin
from dille.ast_transformation.util.node_factory import *


class WellDefinedLoopUnroller(AstroidTransformer):
    """
    Unwraps well-defined for-loops that iterate over a literal or tracked sequence.

    Example:
        for x in [1, 2]:
            print(x)
        ->
        _dil_wdl_x_0 = 1
        print(_dil_wdl_x_0)
        _dil_wdl_x_1 = 2
        print(_dil_wdl_x_1)
    """

    def __init__(self):
        self._well_defined_sequences = dict()
        self._counter = 0

    def get_registrations(self):
        return [
            (nodes.Assign, self.visit_assign),
            (nodes.AnnAssign, self.visit_ann_assign),
            (nodes.AugAssign, self.visit_aug_assign),
            (nodes.For, self.visit_for),
            (nodes.Expr, self.visit_expr),
        ]

    def _next_name(self, infix: str) -> str:
        name = f"_dil_wdl_{infix}_{self._counter}"
        self._counter += 1
        return name

    @link_new_nodes_to_origin
    def visit_assign(self, node: nodes.Assign):
        self._prune_sequences(node)
        self._handle_assignment(node.targets, node.value)
        return node

    @link_new_nodes_to_origin
    def visit_ann_assign(self, node: nodes.AnnAssign):
        self._prune_sequences(node)
        self._handle_assignment([node.target], node.value)
        return node

    @link_new_nodes_to_origin
    def visit_aug_assign(self, node: nodes.AugAssign):
        self._prune_sequences(node)
        return node

    @link_new_nodes_to_origin
    def visit_expr(self, node: nodes.Expr):
        self._prune_sequences(node)
        return node

    @link_new_nodes_to_origin
    def visit_for(self, node: nodes.For):
        self._prune_sequences(node)

        # Safety check: avoid unrolling if there is a break or continue in this loop
        if self._has_unsafe_control_flow(node):
            return node

        elts = self._get_elts_to_unroll(node.iter)
        if elts is not None and len(elts) > 0:
            unrolled = self._unroll(node, elts)
            if hasattr(node.parent, "body") and isinstance(node.parent.body, list):
                body = node.parent.body
                try:
                    idx = body.index(node)
                    # Replace the original node with the unrolled statements
                    body[idx: idx + 1] = unrolled
                    for child in unrolled:
                        child.parent = node.parent
                    return unrolled[0]
                except ValueError:
                    pass
        return node

    def _has_unsafe_control_flow(self, loop_node: nodes.For) -> bool:
        """Detects break or continue statements that apply to this loop."""
        for child in loop_node.nodes_of_class((nodes.Break, nodes.Continue)):
            curr = child.parent
            while curr and not isinstance(curr, (nodes.For, nodes.While)):
                curr = curr.parent
            if curr == loop_node:
                return True
        return False

    def _handle_assignment(self, targets: Sequence[nodes.NodeNG], value: nodes.NodeNG):
        real_value = value
        if isinstance(value, nodes.Name) and value.name in self._well_defined_sequences:
            real_value = self._well_defined_sequences[value.name]

        if isinstance(real_value, (nodes.List, nodes.Tuple, nodes.Set, nodes.Dict)):
            for target in targets:
                if isinstance(target, nodes.AssignName):
                    self._well_defined_sequences[target.name] = real_value

    def _prune_sequences(self, node: nodes.NodeNG):
        # Remove sequences from tracking if they are reassigned or potentially modified
        if isinstance(node, (nodes.Assign, nodes.AnnAssign, nodes.AugAssign)):
            targets = node.targets if hasattr(node, "targets") else [node.target]
            for target in targets:
                for name_node in target.nodes_of_class(nodes.AssignName):
                    if name_node.name in self._well_defined_sequences:
                        del self._well_defined_sequences[name_node.name]

        if isinstance(node, nodes.Expr) and isinstance(node.value, nodes.Call):
            call = node.value
            if isinstance(call.func, nodes.Attribute) and isinstance(call.func.expr, nodes.Name):
                name = call.func.expr.name
                if name in self._well_defined_sequences:
                    if call.func.attrname not in ("items", "keys", "values"):
                        del self._well_defined_sequences[name]

    def _get_elts_to_unroll(self, iter_node: nodes.NodeNG) -> Optional[Sequence]:
        # Directly literal
        if isinstance(iter_node, (nodes.List, nodes.Tuple, nodes.Set)):
            return iter_node.elts
        if isinstance(iter_node, nodes.Dict):
            return [k for k, v in iter_node.items]

        # Named reference
        if isinstance(iter_node, nodes.Name) and iter_node.name in self._well_defined_sequences:
            seq = self._well_defined_sequences[iter_node.name]
            if isinstance(seq, (nodes.List, nodes.Tuple, nodes.Set)):
                return seq.elts
            if isinstance(seq, nodes.Dict):
                return [k for k, _ in seq.items]

        # Sequence concatenation
        if isinstance(iter_node, nodes.BinOp) and iter_node.op == "+":
            left_elts = self._get_elts_to_unroll(iter_node.left)
            right_elts = self._get_elts_to_unroll(iter_node.right)
            if left_elts is not None and right_elts is not None:
                return list(left_elts) + list(right_elts)

        # Call logic extracted to separate methods
        if isinstance(iter_node, nodes.Call):
            if isinstance(iter_node.func, nodes.Attribute):
                return self._get_elts_from_dict_method(iter_node)

            if isinstance(iter_node.func, nodes.Name):
                func_name = iter_node.func.name
                if func_name == "range":
                    return self._get_elts_from_range(iter_node)
                if func_name == "reversed":
                    return self._get_elts_from_reversed(iter_node)
                if func_name == "sorted":
                    return self._get_elts_from_sorted(iter_node)
                if func_name == "enumerate":
                    return self._get_elts_from_enumerate(iter_node)
                if func_name == "zip":
                    return self._get_elts_from_zip(iter_node)

        return None

    def _get_elts_from_dict_method(self, call: nodes.Call) -> Optional[Sequence]:
        attr = call.func.attrname
        seq = self._get_sequence_from_expr(call.func.expr)
        if isinstance(seq, nodes.Dict):
            if attr == "items":
                return seq.items
            if attr == "keys":
                return [k for k, v in seq.items]
            if attr == "values":
                return [v for k, v in seq.items]
        return None

    def _get_elts_from_range(self, call: nodes.Call) -> Optional[Sequence]:
        assert call.parent is not None
        args = [a.value for a in call.args if isinstance(a, nodes.Const)]
        if len(args) == len(call.args) and 1 <= len(args) <= 3:
            r = range(*args)
            new_args = [build_const(parent=call.parent, value=v) for v in r]
            return new_args
        return None

    def _get_elts_from_reversed(self, call: nodes.Call) -> Optional[Sequence]:
        if call.args:
            inner_elts = self._get_elts_to_unroll(call.args[0])
            if inner_elts is not None:
                return list(reversed(inner_elts))
        return None

    def _get_elts_from_sorted(self, call: nodes.Call) -> Optional[Sequence]:
        if call.args:
            inner_elts = self._get_elts_to_unroll(call.args[0])
            if inner_elts is not None:
                if all(isinstance(e, nodes.Const) for e in inner_elts):
                    return sorted(inner_elts, key=lambda e: e.value)
        return None

    def _get_elts_from_enumerate(self, call: nodes.Call) -> Optional[Sequence]:
        if call.args:
            inner_elts = self._get_elts_to_unroll(call.args[0])
            if inner_elts:
                start = 0
                if len(call.args) > 1 and isinstance(call.args[1], nodes.Const):
                    start = call.args[1].value
                assert call.parent is not None
                new_args = [
                    (build_const(parent=call.parent, value=i + start), elt) for i, elt in enumerate(inner_elts)
                ]
                return new_args
        return None

    def _get_elts_from_zip(self, call: nodes.Call) -> Optional[Sequence]:
        if call.args:
            all_inner_elts = [self._get_elts_to_unroll(arg) for arg in call.args]
            if all(e is not None for e in all_inner_elts):
                return list(zip(*all_inner_elts))
        return None

    def _get_sequence_from_expr(self, expr: nodes.NodeNG) -> Optional[nodes.NodeNG]:
        if isinstance(expr, (nodes.List, nodes.Tuple, nodes.Set, nodes.Dict)):
            return expr
        if isinstance(expr, nodes.Name) and expr.name in self._well_defined_sequences:
            return self._well_defined_sequences[expr.name]
        return None

    def _unroll(self, node: nodes.For, elts: Sequence) -> Sequence[nodes.NodeNG]:
        unrolled = list()
        for i, elt in enumerate(elts):
            mapping = dict()
            target_assigns = list()

            if isinstance(node.target, nodes.AssignName):
                new_name = self._next_name(node.target.name)
                mapping[node.target.name] = new_name
                assert node.parent is not None
                target_assigns.append(self._make_assign(new_name, elt, node.parent))
            elif isinstance(node.target, nodes.Tuple):
                targets = node.target.elts
                if isinstance(elt, (tuple, list)):
                    for target, sub_elt in zip(targets, elt):
                        if isinstance(target, nodes.AssignName):
                            new_name = self._next_name(target.name)
                            mapping[target.name] = new_name
                            assert node.parent is not None
                            target_assigns.append(self._make_assign(new_name, sub_elt, node.parent))
                elif isinstance(elt, (nodes.Tuple, nodes.List)):
                    for target, sub_elt in zip(targets, elt.elts):
                        if isinstance(target, nodes.AssignName):
                            new_name = self._next_name(target.name)
                            mapping[target.name] = new_name
                            assert node.parent is not None
                            assign = self._make_assign(new_name, sub_elt, node.parent)
                            target_assigns.append(assign)

            unrolled.extend(target_assigns)

            for body_node in node.body:
                body_copy = safe_deepcopy(body_node)
                self._replace_names(body_copy, mapping)
                unrolled.append(body_copy)

        return unrolled

    def _make_assign(self, name: str, value: Any, parent: nodes.NodeNG) -> nodes.Assign:
        assign = build_assign(parent=parent)
        target = build_assign_name(parent=assign, value=name)

        if isinstance(value, (tuple, list)):
            val_node = build_tuple(parent=assign)
            val_node.postinit(
                elts=[
                    (
                        safe_deepcopy(v)
                        if isinstance(v, nodes.NodeNG)
                        else build_const(parent=val_node, value=v)
                    )
                    for v in value
                ]
            )
        else:
            val_node = (
                safe_deepcopy(value)
                if isinstance(value, nodes.NodeNG)
                else build_const(parent=assign, value=value)
            )

        assign.postinit(targets=[target], value=val_node, type_annotation=None)
        return assign

    def _replace_names(self, node: nodes.NodeNG, mapping: dict):
        """Implementation of NameReplacer logic as a recursive method."""
        if isinstance(node, (nodes.Name, nodes.AssignName)) and node.name in mapping:
            node.name = mapping[node.name]

        for child in node.get_children():
            self._replace_names(child, mapping)
