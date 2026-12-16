import ast
from collections.abc import Collection, Sequence
from copy import deepcopy
from typing import Optional, Tuple

from dille.ast_transformation.steps.helpers.name_replacer import NameReplacer
from dille.ast_transformation.steps.trace_decorator import trace_new_nodes
from dille.util.dicts.safe_dict import SafeDict


class WellDefinedLoopUnroller(ast.NodeTransformer):
    """
    Unwraps well-defined for-loops that iterate over a list's items.
    Well-defined means that we know the length of the array as well as
    it's contents. We consider dicts, lists, sets, and tuples as such
    well-defined loops.

    We assume that elements in a set etc. are outputted in the order
    in which they're defined, which is almost never actually the case,
    so keep that in mind when using this parser.

    Each iteration binds the element to a generated loop variable (e.g.,
    `_dil_wdl_d_0 = df_train`). When the body changes the element through it,
    the loop variable is assigned back to the element's name (e.g.,
    `df_train = _dil_wdl_d_0`), so that the element's name sees the changes
    (#180). This step must run before the in-place calls are made explicit:
    `d.fillna(0, inplace=True)` changes the element, while what it becomes,
    `d = d.fillna(0)`, rebinds the loop variable instead.

    For now, we don't account for iteration builtins like enumerate.
    We also don't account for the ForElse clause as I've never seen it
    being used. We also don't account for `break` and `continue` clauses
    in loops.
    """

    def __init__(self):
        super().__init__()
        self._well_defined_sequences = dict[str, ast.AST]()
        self._name_mappings = SafeDict[str, set[str]](default_value=set)
        self.counter = 0

    def _next_name(self, infix: str) -> str:
        name = f"_dil_wdl_{infix}_{self.counter}"
        self.counter += 1
        return name

    @trace_new_nodes
    def visit_Assign(self, node: ast.Assign):
        self._prune_well_defined_sequences(node)
        self._handle_assignment(node.targets, node.value)
        return node

    @trace_new_nodes
    def visit_AnnAssign(self, node: ast.AnnAssign):
        self._prune_well_defined_sequences(node)
        self._handle_assignment([node.target], node.value)
        return node

    def _handle_assignment(self, targets: Sequence[ast.AST], value: ast.AST):
        if isinstance(value, (ast.List, ast.Dict, ast.Set, ast.Tuple)):
            value = value
        elif isinstance(value, ast.Name) and value.id in self._well_defined_sequences:
            # In some cases a well defined sequence is referenced by proxy;
            # i.e., `x = [1, 2]; y = x; for e in y: ...`. This is particularly
            # common when the well-defined sequence is passed to a self-defined
            # function (which we unwrap).
            for target in targets:
                if isinstance(target, ast.Name) and value.id != target.id:
                    self._name_mappings[value.id].add(target.id)
            value = self._well_defined_sequences[value.id]
        else:
            return
        # Assigns the values.
        for target in targets:
            if not isinstance(target, ast.Name):
                continue
            self._well_defined_sequences[target.id] = value

    @trace_new_nodes
    def visit_For(self, node: ast.For):
        self._prune_well_defined_sequences(node)
        if isinstance(node.iter, ast.Name) and node.iter.id in self._well_defined_sequences:
            sequence = self._well_defined_sequences[node.iter.id]
            elts = _get_default_elts(sequence)
            unwrapped = self._unwrap_with_sequence(node, elts)
            return unwrapped
        elif isinstance(node.iter, ast.Call):
            if (
                isinstance(node.iter.func, ast.Attribute)
                and isinstance(node.iter.func.value, ast.Name)
                and node.iter.func.value.id in self._well_defined_sequences
            ):
                sequence = self._well_defined_sequences[node.iter.func.value.id]
                if isinstance(sequence, ast.Dict) and node.iter.func.attr in {
                    "items",
                    "keys",
                    "values",
                }:
                    # handles built-in functions for dictionaries.
                    if node.iter.func.attr == "items":
                        elts = list(zip(sequence.keys, sequence.values))
                        unwrapped = self._unwrap_with_sequence(node, elts)
                        return unwrapped
                    elif node.iter.func.attr == "keys":
                        elts = sequence.keys
                        unwrapped = self._unwrap_with_sequence(node, elts)
                        return unwrapped
                    elif node.iter.func.attr == "values":
                        elts = sequence.values
                        unwrapped = self._unwrap_with_sequence(node, elts)
                        return unwrapped
            elif isinstance(node.iter.func, ast.Name) and node.iter.func.id in {
                "enumerate",
                "iter",
                "zip",
                "reversed",
                "sorted",
            }:
                # Addresses iterations using builtins.
                # TODO: we could include filter here, but we can't really apply the filter (#95).
                # TODO: None of this supports nested calls, nor sequences specified inside the call (#95).
                # By design, `reversed` and `sorted` keep the elements in the order in which they're defined,
                # rather than reversing or sorting them.
                kw: ast.Name  # put this here for type hints.
                if (
                    node.iter.func.id == "reversed"
                    and (kw := _get_name_from_kw_arg(node.iter, 0, "seq")) is not None
                    and kw.id in self._well_defined_sequences
                ):
                    elts = _get_default_elts(self._well_defined_sequences[kw.id])
                elif (
                    node.iter.func.id == "sorted"
                    and (kw := _get_name_from_kw_arg(node.iter, 0, "iterable")) is not None
                    and kw.id in self._well_defined_sequences
                ):
                    elts = _get_default_elts(self._well_defined_sequences[kw.id])
                elif (
                    node.iter.func.id == "iter"
                    and (kw := _get_name_from_kw_arg(node.iter, 0, "object")) is not None
                    and kw.id in self._well_defined_sequences
                ):
                    elts = _get_default_elts(self._well_defined_sequences[kw.id])
                elif (
                    node.iter.func.id == "enumerate"
                    and (kw := _get_name_from_kw_arg(node.iter, 0, "iterable")) is not None
                    and kw.id in self._well_defined_sequences
                ):
                    elts = _get_default_elts(self._well_defined_sequences[kw.id])
                    start = _get_int_constant(_get_kw_arg(node.iter, 1, "start"), default=0)
                    if start is None:
                        # The start index is not statically known, so we cannot unroll it.
                        return node
                    numbers = [ast.Constant(value=i) for i in range(start, start + len(elts))]
                    elts = [[num, elt] for num, elt in zip(numbers, elts)]
                elif node.iter.func.id == "zip" and all(
                    # TODO: this doesn't support dict's items() etc. (#95).
                    isinstance(ele, ast.Name) and ele.id in self._well_defined_sequences
                    for ele in node.iter.args
                ):
                    strict = _get_kw_arg(node.iter, keyword="strict")
                    strict = strict.value if strict is not None and isinstance(strict, ast.Constant) else False

                    sources = [_get_default_elts(self._well_defined_sequences[ele.id]) for ele in node.iter.args]
                    elts = list(zip(*sources, strict=strict))
                else:
                    return node
                unwrapped = self._unwrap_with_sequence(node, elts)
                return unwrapped
        elif isinstance(node.iter, (ast.List, ast.Set, ast.Dict, ast.Tuple)):
            # The well-defined sequence is defined inline; e.g., `for i in [1, 2]:`.
            elts = _get_default_elts(node.iter)
            unwrapped = self._unwrap_with_sequence(node, elts)
            return unwrapped
        return node

    @trace_new_nodes
    def generic_visit(self, node: ast.AST):
        self._prune_well_defined_sequences(node)
        node = super().generic_visit(node)
        return node

    def _remove_entry(self, node: ast.Name):
        if node.id in self._well_defined_sequences:
            del self._well_defined_sequences[node.id]
        if node.id in self._name_mappings:
            del self._name_mappings[node.id]

        altered_source = None
        for source, proxies in self._name_mappings.items():
            if node.id in proxies:
                altered_source = source
                break
        if altered_source is not None:
            self._prune_well_defined_sequences(altered_source)

    def _prune_well_defined_sequences(self, node: ast.AST):
        # Removes the well-defined list from the known catalogue, when it's
        # tainted through some operation.
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Del, ast.Store)):
            self._remove_entry(node)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and not (
                # Prevents the dict from from being removed when its
                # one of the iterator methods.
                node.func.value.id in self._well_defined_sequences
                and isinstance(self._well_defined_sequences[node.func.value.id], ast.Dict)
                and node.func.attr in {"items", "keys", "values"}
            )
        ):
            # e.g., when `list.append()` is called.
            self._remove_entry(node.func.value)
        elif isinstance(node, ast.Assign):
            for targ in node.targets:
                if isinstance(targ, ast.Name):
                    # When it's re-assigned.
                    self._remove_entry(targ)
                elif isinstance(targ, ast.Subscript) and isinstance(targ.value, ast.Name):
                    # when part of it is overwritten through a subscript.
                    # TODO: support this? In principle, it's still well-defined (#95).
                    self._remove_entry(targ.value)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            if isinstance(node.target, ast.Name):
                # when it's reassigned.
                self._remove_entry(node.target)
            elif isinstance(node.target, ast.Subscript) and isinstance(node.target.value, ast.Name):
                # when it's subscript is updated.
                self._remove_entry(node.target.value)

    def _unwrap_with_sequence(self, node: ast.For, sequence: Sequence[ast.AST | Tuple[ast.AST]]) -> list[ast.AST]:
        if len(sequence) == 0:
            # The loop body never runs. A `pass` keeps the parent body syntactically valid.
            empty_unwrapped = [ast.Pass()]
            return empty_unwrapped
        if isinstance(node.target, ast.Tuple):
            old_ivar_names = node.target.elts
            # TODO: this assumes the inner elements are named variables; i.e., not tuples (#95).
            new_ivar_names = [self._next_name(infix=var.id) for var in node.target.elts]
        elif isinstance(node.target, ast.Name):
            old_ivar_names = [node.target]
            new_ivar_names = [self._next_name(infix=node.target.id)]
            if isinstance(sequence[0], tuple):
                # case where we're assigning the entire tuple to a single named variable.
                sequence = [[ast.Tuple(elts=eles)] for eles in sequence]
            else:
                # Case where each value in the tuple maps to a separate named variable.
                sequence = [[ele] for ele in sequence]
        # Replaces references to the iterator variables with refs to the new named variable.
        replacer = NameReplacer(old_names=old_ivar_names, new_names=new_ivar_names)
        all_unwrapped = list()
        for seq_ele in sequence:
            # Sets the target vars to their new values
            if isinstance(seq_ele, ast.Tuple):
                raise NotImplementedError("Unrolling a well-defined list that contains Tuple elements.")
            # The assignments of the target vars back to the elements' names, by the index of the body
            # statement that they precede (the length of the body when they follow it).
            write_backs = SafeDict[int, list[ast.Assign]](default_value=list)
            for old_ivar_name, ivar_name, loop_ele in zip(old_ivar_names, new_ivar_names, seq_ele):
                seq_ele_value = deepcopy(loop_ele)
                unwrapped_ivar_assign = ast.Assign(
                    targets=[ast.Name(id=ivar_name, ctx=ast.Store())],
                    value=seq_ele_value,
                )
                unwrapped_ivar_assign = self.visit(unwrapped_ivar_assign)
                all_unwrapped.append(unwrapped_ivar_assign)
                write_back_index = _get_write_back_index(node.body, loop_variable=old_ivar_name.id, element=loop_ele)
                if write_back_index is not None:
                    write_backs[write_back_index].append(_create_write_back(loop_ele, ivar_name))
            # unwraps the body
            iteration = list()
            for index, part in enumerate(node.body):
                iteration.extend(write_backs[index])
                # Copies the part, as the replacer alters it in-place, and each
                # iteration must have its own nodes. Otherwise, iterations share
                # (and overwrite) each other's nodes; e.g., in nested loops.
                part_copy = deepcopy(part)
                renamed_part = replacer.visit(part_copy)
                iteration.append(renamed_part)
            iteration.extend(write_backs[len(node.body)])
            for part in iteration:
                unwrapped_part = self.visit(part)
                if isinstance(unwrapped_part, ast.AST):
                    all_unwrapped.append(unwrapped_part)
                else:
                    all_unwrapped.extend(unwrapped_part)

        return all_unwrapped


def _get_write_back_index(body: Sequence[ast.stmt], *, loop_variable: str, element: ast.AST) -> int | None:
    """
    Returns the index of the statement in `body` before which the loop variable is assigned back to the element's
    name (the length of `body` to assign it after the body), or `None` if it isn't assigned back (#180).

    The unrolled body changes the element through the loop variable, a name that refers to the same object, which the
    element's name doesn't see: the data tracer keys traces by name (#130). Assigning the loop variable back to the
    element's name lets it see these changes. This is only correct while both names refer to the element; i.e., until
    the first statement that rebinds either name (e.g., `d = d.dropna()`, which doesn't change the element). Only names
    are assigned back, as other elements (e.g., `df.copy()`) have no name that refers to the same object. And only
    when the body may change the element through the loop variable, as rebinding a name that doesn't need it can break
    the canonical form; e.g., the name of an imported class, which the import expansion then leaves as it is.
    """
    if not isinstance(element, ast.Name):
        return None  # No name refers to the same object as the element.
    rebound_names = {loop_variable, element.id}
    rebinding_index = next(
        (index for index, statement in enumerate(body) if _rebinds_any(statement, rebound_names)),
        len(body),
    )
    changes_element = any(_may_change_through(statement, loop_variable) for statement in body[:rebinding_index])
    if not changes_element:
        return None  # The element's name sees the element as it is, as it isn't changed through the loop variable.
    return rebinding_index


def _rebinds_any(statement: ast.stmt, names: Collection[str]) -> bool:
    """Whether the statement, or any statement nested in it, binds one of the names to an object or deletes it."""
    rebinds = any(
        isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)) and node.id in names
        for node in ast.walk(statement)
    )
    return rebinds


def _may_change_through(statement: ast.stmt, name: str) -> bool:
    """
    Whether the statement, or any statement nested in it, may change the object that `name` refers to: by assigning
    or deleting its items or attributes (e.g., `d["a"] = ...`), or by calling one of their methods (e.g.,
    `d.fillna(0, inplace=True)`, `d["a"].fillna(0, inplace=True)`, or `model.fit(X, y)`).
    """
    for node in ast.walk(statement):
        if isinstance(node, (ast.Subscript, ast.Attribute)) and isinstance(node.ctx, (ast.Store, ast.Del)):
            changed_node = node.value
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            changed_node = node.func.value
        else:
            continue
        if _get_root_name(changed_node) == name:
            return True  # Calls that don't change their object (e.g., `d.head()`) are not told apart.
    return False  # Nothing that the statement changes is reached through the name.


def _get_root_name(node: ast.AST) -> str | None:
    """Returns the name that the item or attribute is reached through (e.g., `d` of `d.loc["a"]`), if any."""
    while isinstance(node, (ast.Subscript, ast.Attribute)):
        node = node.value
    if not isinstance(node, ast.Name):
        return None  # The item or attribute is reached through another expression (e.g., the result of a call).
    root_name = node.id
    return root_name


def _create_write_back(element: ast.Name, loop_variable: str) -> ast.Assign:
    """Assigns the loop variable back to the element's name (e.g., `df_train = _dil_wdl_d_0`)."""
    # Copies the element, such that the assigned name traces back to the element in the sequence.
    target = deepcopy(element)
    target.ctx = ast.Store()
    write_back = ast.Assign(targets=[target], value=ast.Name(id=loop_variable, ctx=ast.Load()))
    return write_back


def _get_name_from_kw_arg(node: ast.Call, arg_index: int, keyword: str) -> ast.Name | None:
    kw = _get_kw_arg(node, arg_index, keyword)
    if isinstance(kw, ast.Name):
        return kw
    return None


def _get_kw_arg(node: ast.Call, arg_index: Optional[int] = None, keyword: Optional[str] = None) -> ast.AST | None:
    if arg_index is not None and len(node.args) > arg_index:
        # when it's specified as an arg
        return node.args[arg_index]
    elif keyword is not None and len(node.keywords) > 0:
        kw = next((_kw for _kw in node.keywords if isinstance(_kw, ast.keyword) and _kw.arg == keyword), None)
        if kw is None:
            # The keyword is not specified.
            return None
        kw_value = kw.value
        return kw_value
    return None


def _get_int_constant(node: ast.AST | None, *, default: int) -> int | None:
    """Resolves an optional argument to an int; `None` when it's specified but not a constant int."""
    if node is None:
        return default
    if not isinstance(node, ast.Constant) or not isinstance(node.value, int) or isinstance(node.value, bool):
        # The value cannot be statically determined.
        return None
    value = node.value
    return value


def _get_default_elts(sequence):
    # The standard case, when we iterate directly over a sequence.
    if isinstance(sequence, (ast.List, ast.Set, ast.Tuple)):
        elts = sequence.elts
    elif isinstance(sequence, ast.Dict):
        # When you iterate over a plain dictionary (without e.g. .items()),
        # you'll iterate over its keys.
        elts = sequence.keys
    return elts
