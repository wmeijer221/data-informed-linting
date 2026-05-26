import astroid.nodes as nodes
from typing import Union

from dille.ast_transformation.astroid_transformer import AstroidTransformer
from dille.ast_transformation.util.safe_deepcopy import safe_deepcopy
from dille.ast_transformation.util.trace_origin_decorator import link_new_nodes_to_origin
from dille.ast_transformation.util.node_factory import *

_VARNAME_FORMAT = "_dil_sdf_{infix}_{counter}"


class SelfDefinedFunctionUnfolder(AstroidTransformer):
    """
    Identifies and unwraps self-defined functions, such that their logic is
    executed in-line rather than through a function call.
    """

    def __init__(self, counter_start: int = 0):
        self._self_defined_functions = dict()
        self._counter = counter_start

        # State for the custom visitor
        self._current_name_mapping = dict()
        self._current_root_element = None

    def get_registrations(self):
        """Registers callbacks for AST nodes that may contain function calls."""
        return [
            (nodes.FunctionDef, self.visit_functiondef),
            (nodes.Assign, self.visit_statement),
            (nodes.AugAssign, self.visit_statement),
            (nodes.AnnAssign, self.visit_statement),
            (nodes.Expr, self.visit_statement),
        ]

    def _next_name(self, infix):
        """Generates a unique variable name to avoid collisions."""
        name = _VARNAME_FORMAT.format(infix=infix, counter=self._counter)
        self._counter += 1
        return name

    @link_new_nodes_to_origin
    def visit_functiondef(self, node: nodes.FunctionDef):
        """Stores self-defined functions for later inlining."""
        # We safe_deepcopy the node to ensure we keep a pristine version of the function
        # body that isn't modified by in-place tree transformations.
        self._self_defined_functions[node.name] = node
        # We replace FuncDef with EmptyNode in the module's body.
        # Note that `node.parent.body.remove(node)` does not work,
        # as that causes astroid to skip the following node in the
        # module's body...
        assert node.parent is not None
        empty_node = build_empty_node(node.parent)
        return empty_node

    @link_new_nodes_to_origin
    def visit_statement(self, node: Union[nodes.Assign, nodes.AugAssign, nodes.AnnAssign, nodes.Expr]):
        """Unfolds self-defined function calls and replaces the node in the parent's body."""
        if not (
            isinstance(node.value, nodes.Call)
            and isinstance(node.value.func, nodes.Name)
            and node.value.func.name in self._self_defined_functions
        ):
            return node

        func = self._self_defined_functions[node.value.func.name]
        unfolded = self._unfold_function(node.value, func, node)

        # After unfolding, we must apply the current mapping context (if any)
        # to the unfolded nodes to ensure names from the caller's scope are renamed.
        unfolded = self._visit_node(unfolded)

        if hasattr(node.parent, "body"):
            body = node.parent.body
            try:
                idx = body.index(node)
                # Replace the original node with the unfolded statements
                body[idx: idx + 1] = unfolded
                for child in unfolded:
                    child.parent = node.parent
                return unfolded[0]
            except ValueError:
                pass
        return node

    def _get_kwargs_and_defaults(self, func: nodes.FunctionDef):
        """Extracts default values for function arguments."""
        arg_defaults = dict()
        args = func.args

        pos_and_normal_args = list()
        if getattr(args, "posonlyargs", None):
            pos_and_normal_args.extend(args.posonlyargs)
        if args.args:
            pos_and_normal_args.extend(args.args)

        num_args = len(pos_and_normal_args)
        num_defaults = len(args.defaults) if args.defaults else 0
        pad_len = num_args - num_defaults

        if pos_and_normal_args:
            for i, arg in enumerate(pos_and_normal_args):
                if i >= pad_len:
                    default_idx = i - pad_len
                    arg_defaults[arg.name] = safe_deepcopy(args.defaults[default_idx])
                else:
                    arg_defaults[arg.name] = None

        if args.kwonlyargs:
            for i, arg in enumerate(args.kwonlyargs):
                if args.kw_defaults and args.kw_defaults[i] is not None:
                    arg_defaults[arg.name] = safe_deepcopy(args.kw_defaults[i])
                else:
                    arg_defaults[arg.name] = None

        return arg_defaults

    def _get_kwargs_and_specified(self, call: nodes.Call, func: nodes.FunctionDef):
        """Matches provided call arguments against the function signature."""
        args = func.args

        pos_and_normal_args = list()
        if getattr(args, "posonlyargs", None):
            pos_and_normal_args.extend(args.posonlyargs)
        if args.args:
            pos_and_normal_args.extend(args.args)

        all_arg_names = list()
        all_arg_names.extend(a.name for a in pos_and_normal_args)
        if args.kwonlyargs:
            all_arg_names.extend(a.name for a in args.kwonlyargs)

        specified_args = {name: None for name in all_arg_names}
        kwargs = dict()

        if call.keywords:
            # Apply explicit keyword arguments
            for keyword in call.keywords:
                val_copy = safe_deepcopy(keyword.value)
                if keyword.arg in specified_args:
                    specified_args[keyword.arg] = val_copy
                else:
                    kwargs[keyword.arg] = val_copy

        if call.args:
            # Apply positional arguments
            for i, argument in enumerate(call.args):
                if i < len(pos_and_normal_args):
                    specified_args[pos_and_normal_args[i].name] = safe_deepcopy(argument)

        varargs = list()
        # Extract remaining varargs
        if call.args and len(call.args) > len(pos_and_normal_args):
            varargs = call.args[len(pos_and_normal_args):]

        return specified_args, varargs, kwargs

    def _unfold_function(self, call: nodes.Call, func: nodes.FunctionDef, root_element: nodes.NodeNG):
        """Unrolls function calls by creating variable assignments and inlining the body."""
        # Merge defaults and specified arguments
        specified = self._get_kwargs_and_defaults(func)
        actually_specified, varargs, kwargs = self._get_kwargs_and_specified(call, func)
        for arg, value in actually_specified.items():
            if value is not None:
                specified[arg] = value

        # Create explicit assignment nodes for each argument
        assigns = list()
        new_names = list()
        for arg, value in specified.items():
            new_name = self._next_name(infix=arg)
            assert root_element.parent is not None
            assigns.append(make_assign(new_name, value, root_element.parent))
            new_names.append(new_name)

        # Assign varargs to a tuple
        if varargs and func.args.vararg:
            vararg_name = self._next_name(infix=func.args.vararg)
            assert root_element.parent is not None
            tup = build_tuple(parent=root_element.parent)
            tup.postinit(elts=varargs)
            assigns.append(make_assign(vararg_name, tup, root_element.parent))
            new_names.append(vararg_name)

        # Assign kwargs to a dict
        if kwargs and func.args.kwarg:
            kwarg_name = self._next_name(infix=func.args.kwarg)
            assert root_element.parent is not None
            dict_node = build_dict(parent=root_element.parent)
            dict_node.postinit(items=[(build_const(parent=dict_node, value=k), v) for k, v in kwargs.items()])
            assigns.append(make_assign(kwarg_name, dict_node, root_element.parent))
            new_names.append(kwarg_name)

        # Build old-to-new variable name mapping
        old_names = list(specified.keys())
        if varargs and func.args.vararg:
            old_names.append(func.args.vararg)
        if kwargs and func.args.kwarg:
            old_names.append(func.args.kwarg)

        name_mapping = dict(zip(old_names, new_names))

        # Also map any local variables assigned in the function to unique names.
        # We use func.locals to find all names defined in this function scope.
        for name in func.locals.keys():
            if name not in name_mapping:
                name_mapping[name] = self._next_name(infix=name)

        # Save old visitor state and apply new mapping context
        old_mapping = self._current_name_mapping
        old_root = self._current_root_element

        self._current_name_mapping = name_mapping
        self._current_root_element = root_element

        # Traverse the function body using the active mappings
        all_rewritten = list()
        try:
            for part in func.body:
                part_copy = safe_deepcopy(part)
                rewritten_parts = self._visit_node(part_copy)
                if isinstance(rewritten_parts, list):
                    all_rewritten.extend(rewritten_parts)
                elif rewritten_parts is not None:
                    all_rewritten.append(rewritten_parts)
        finally:
            # Restore state
            self._current_name_mapping = old_mapping
            self._current_root_element = old_root

        # Restore state
        self._current_name_mapping = old_mapping
        self._current_root_element = old_root

        # Return the argument assignments followed by the unrolled body
        # (Recursive calls are already handled by _visit_node)
        return assigns + all_rewritten

    def _visit_node(self, node):
        """Custom visitor for walking through the body and applying transformations."""
        if node is None:
            return None

        # Handle lists of nodes (e.g., node.body)
        if isinstance(node, list):
            new_list = list()
            for item in node:
                res = self._visit_node(item)
                # Flatten nodes if multiple were returned
                if isinstance(res, list):
                    new_list.extend(res)
                elif res is not None:
                    new_list.append(res)
            return new_list

        # Ignore primitives (str, int)
        if not isinstance(node, nodes.NodeNG):
            return node

        # Dispatch specific visitor method
        method_name = f"_visit_{node.__class__.__name__}"
        if hasattr(self, method_name):
            return getattr(self, method_name)(node)

        # Recursively walk astroid fields
        astroid_fields = getattr(node, "_astroid_fields", ())
        other_fields = getattr(node, "_other_fields", ())

        for field in astroid_fields + other_fields:
            value = getattr(node, field, None)

            if isinstance(value, list):
                new_val = list()
                for child in value:
                    res = self._visit_node(child)
                    if isinstance(res, list):
                        new_val.extend(res)
                    elif res is not None:
                        new_val.append(res)
                setattr(node, field, new_val)

            elif isinstance(value, nodes.NodeNG):
                res = self._visit_node(value)
                if isinstance(res, list):
                    setattr(node, field, res[0] if res else None)
                else:
                    setattr(node, field, res)

        return node

    def _visit_Name(self, node: nodes.Name):
        """Renames variable usages based on the mapping."""
        if node.name in self._current_name_mapping:
            new_name = self._current_name_mapping[node.name]
            # Replace the name but keep the context
            assert node.parent is not None
            name = build_name(parent=node.parent, value=new_name)
            return name
        return node

    def _visit_AssignName(self, node: nodes.AssignName):
        """Renames variable assignments based on the mapping."""
        if node.name in self._current_name_mapping:
            new_name = self._current_name_mapping[node.name]
            assert node.parent is not None
            assign_name = build_assign_name(parent=node.parent, value=new_name)
            return assign_name
        return node

    def _visit_Return(self, node: nodes.Return):
        """Rewrites a return statement into a local assignment and emits the updated parent statement."""
        method_name = self._next_name("return")

        assert self._current_root_element is not None
        assert self._current_root_element.parent is not None
        assign = build_assign(parent=self._current_root_element.parent)
        target = build_assign_name(parent=assign, value=method_name)
        val_copy = self._visit_node(node.value) if node.value else build_const(parent=assign, value=None)
        assign.postinit(targets=[target], value=val_copy, type_annotation=None)

        self._current_root_element.value = build_name(parent=self._current_root_element, value=method_name)

        return [assign, self._current_root_element]

    def _visit_FunctionDef(self, node: nodes.FunctionDef):
        return node


def make_assign(target_name: str, value_node: nodes.NodeNG, parent: nodes.NodeNG) -> nodes.Assign:
    assign = build_assign(parent=parent)
    target = build_assign_name(parent=assign, value=target_name)
    if value_node is None:
        value_node = build_const(parent=assign, value=None)
    assign.postinit(targets=[target], value=value_node, type_annotation=None)
    return assign
