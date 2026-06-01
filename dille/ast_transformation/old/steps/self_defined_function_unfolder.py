import ast
from collections.abc import Callable
from copy import deepcopy
from typing import Optional

from dille.ast_transformation.old.steps.helpers.name_replacer import NameReplacer

from .trace_decorator import trace_new_nodes


class SelfDefinedFunctionUnfolder(ast.NodeTransformer):
    """
    Identifies and unwraps self-defined functions, such that their logic is
    executed in-line rather than through a function call. Function definitions
    are kept so they still be passed as e.g., an argument somewhere (e.g.,
    `DataFrame.apply`).
    """

    def __init__(self, counter_function: Optional[Callable[[str], str]] = None):
        self._self_defined_functions = dict()
        self._counter_function = counter_function
        self._counter = 0

    def _next_name(self, infix):
        if self._counter_function is not None:
            name = self._counter_function(infix)
        else:
            name = f"_dil_sdf_{infix}_{self._counter}"
            self._counter += 1
        return name

    @trace_new_nodes
    def visit_FunctionDef(self, node: ast.FunctionDef):
        self._self_defined_functions[node.name] = node
        # For our context, we don't need to keep function definitions,
        # so we return nothing.
        # return node

    @trace_new_nodes
    def visit_Assign(self, node):
        if not (
            isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id in self._self_defined_functions
        ):
            return node
        func = self._self_defined_functions[node.value.func.id]
        unfolded = self._unfold_function(node.value, func, node)
        return unfolded

    @trace_new_nodes
    def visit_AugAssign(self, node):
        if not (
            isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id in self._self_defined_functions
        ):
            return node
        func = self._self_defined_functions[node.value.func.id]
        unfolded = self._unfold_function(node.value, func, node)
        return unfolded

    @trace_new_nodes
    def visit_AnnAssign(self, node):
        if not (
            isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id in self._self_defined_functions
        ):
            return node
        func = self._self_defined_functions[node.value.func.id]
        unfolded = self._unfold_function(node.value, func, node)
        return unfolded

    @trace_new_nodes
    def visit_Expr(self, node):
        if not (
            isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id in self._self_defined_functions
        ):
            return node
        func = self._self_defined_functions[node.value.func.id]
        unfolded = self._unfold_function(node.value, func, node)
        return unfolded

    def _unfold_function(
        self, call: ast.Call, func: ast.FunctionDef, root_element: ast.AST
    ):
        # Figures out the function parameters.
        specified = self._get_kwargs_and_defaults(func)
        actually_specified, varargs, kwargs = self._get_kwargs_and_specified(call, func)
        for arg, value in actually_specified.items():
            if value is None:
                continue
            specified[arg] = value
        # Transforms any non-name parameter to an assignment.
        assigns = list()
        new_names = list()
        for arg, value in specified.items():
            name = ast.Name(id=self._next_name(infix=arg), ctx=ast.Store())
            assign = ast.Assign(
                targets=[name],
                value=(value if value is not None else ast.Constant(value=None)),
            )
            assigns.append(assign)
            new_names.append(name)
        # Deals with kwargs and varargs if there are any.
        if len(varargs) > 0:
            # creates an assignment, parsing the args to a tuple.
            vararg_name = ast.Name(
                id=self._next_name(infix=func.args.vararg.arg), ctx=ast.Store()
            )
            vararg_assign = ast.Assign(
                targets=[vararg_name],
                value=ast.Tuple(elts=varargs),
            )
            new_names.append(vararg_name)
            assigns.append(vararg_assign)
        if len(kwargs) > 0:
            # creates an assignment, parsing the kwargs to a dict.
            kwarg_name = ast.Name(
                id=self._next_name(infix=func.args.kwarg.arg), ctx=ast.Store()
            )
            kwarg_assign = ast.Assign(
                targets=[kwarg_name],
                value=ast.Dict(
                    keys=[ast.Constant(ele) for ele in kwargs.keys()],
                    values=[ele for ele in kwargs.values()],
                ),
            )
            new_names.append(kwarg_name)
            assigns.append(kwarg_assign)
        # Unfolds function and rewrites variable names.
        # and rewrites returns to become an assignment followed by whatever the original root was.
        all_rewritten = list()
        old_names = [ast.Name(id=key, ctx=None) for key in specified.keys()]
        if len(varargs) > 0:
            old_names.append(ast.Name(id=func.args.vararg.arg, ctx=None))
        if len(kwargs) > 0:
            old_names.append(ast.Name(id=func.args.kwarg.arg, ctx=None))
        new_names = [name.id for name in new_names]
        replacer = NameReplacer(old_names=old_names, new_names=new_names)
        rewriter = ReturnRewriter(self._next_name, root_element)
        for part in func.body:
            part_copy = deepcopy(part)
            rewritten_part = replacer.visit(part_copy)
            rewritten_part = rewriter.visit(rewritten_part)
            if isinstance(rewritten_part, ast.AST):
                all_rewritten.append(rewritten_part)
            else:
                all_rewritten.extend(rewritten_part)
        # Visits all elements in the rewritten method to capture inner methods.
        unfolder = SelfDefinedFunctionUnfolder(counter_function=self._next_name)
        all_rewritten_twice = list()
        for rewritten in all_rewritten:
            rewritten = unfolder.visit(rewritten)
            if rewritten is None:
                continue
            if isinstance(rewritten, ast.AST):
                all_rewritten_twice.append(rewritten)
            else:
                all_rewritten_twice.extend(rewritten)
        # Combines the two
        unfolded = [*assigns, *all_rewritten_twice]
        return unfolded

    def _get_kwargs_and_defaults(self, func: ast.FunctionDef):
        # Returns a dict with the default values of the function's parameters.
        args = [*func.args.posonlyargs, *func.args.args]
        defaults = func.args.defaults
        pad = [None] * (len(args) - len(defaults))
        defaults = [*pad, *defaults]
        arg_defaults = {
            name.arg: deepcopy(default) for name, default in zip(args, defaults)
        }
        kw_defaults = {
            name.arg: deepcopy(default)
            for name, default in zip(func.args.kwonlyargs, func.args.kw_defaults)
        }
        # Merges them
        arg_defaults.update(kw_defaults)
        return arg_defaults

    def _get_kwargs_and_specified(self, call: ast.Call, func: ast.FunctionDef):
        # Returns a dictionary of function parameters and their specified arguments.
        args = [*func.args.posonlyargs, *func.args.args, *func.args.kwonlyargs]
        specified_args = {arg.arg: None for arg in args}
        kwargs = dict()
        # Apply keyword args.
        for keyword in call.keywords:
            val_copy = deepcopy(keyword.value)
            if keyword.arg in specified_args:
                specified_args[keyword.arg] = val_copy
            else:
                kwargs[keyword.arg] = val_copy
        # Apply relevant positional args.
        pos_args = [*func.args.posonlyargs, *func.args.args]
        for parameter, argument in zip(pos_args, call.args):
            argument_copy = deepcopy(argument)
            specified_args[parameter.arg] = argument_copy
        # specify varargs and kwargs
        var_args_start = len(pos_args)
        varargs = call.args[var_args_start:]
        return specified_args, varargs, kwargs


class ReturnRewriter(ast.NodeTransformer):
    """
    Rewrites returns to an assignmed followed by some other statement;
    presumably the statement that used the return value.
    """

    def __init__(self, name_method: Callable[[str], str], root_element: ast.AST):
        super().__init__()
        self._name_method = name_method
        self._root_element = root_element

    def generic_visit(self, node):
        if isinstance(node, ast.FunctionDef):
            return node
        return super().generic_visit(node)

    @trace_new_nodes
    def visit_Return(self, _return: ast.Return):
        # Makes an assignment.
        method_name = self._name_method("return")
        name = ast.Name(id=method_name, ctx=ast.Store())
        val_copy = deepcopy(_return.value)
        assign = ast.Assign(
            targets=[name],
            value=val_copy if val_copy is not None else ast.Constant(value=None),
        )
        # Builds a new root object based on the specified template.
        kwargs = {
            key: deepcopy(getattr(self._root_element, key))
            for key in self._root_element._fields
        }
        kwargs["value"] = ast.Name(id=method_name, ctx=ast.Load())
        new_root = type(self._root_element)(**kwargs)
        # Returns the assignment and the new root.
        return [assign, new_root]
