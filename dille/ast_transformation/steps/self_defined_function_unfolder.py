import astroid.nodes as nodes
from typing import Union, List, Optional, Dict

from dille.ast_transformation.astroid_transformer import AstroidTransformer
from dille.ast_transformation.util.safe_deepcopy import uncached_safe_deepcopy
from dille.ast_transformation.util.trace_origin_decorator import link_new_nodes_to_origin
from dille.ast_transformation.util.node_factory import build_empty_node, build_name, build_assign, build_const, build_assign_name, build_dict, build_tuple
from dille.ast_transformation.util.body import *

_VARNAME_FORMAT = "_dil_sdf_{counter}"

_FunctionArguments: TypeAlias = Dict[str, Optional[nodes.NodeNG | List[nodes.NodeNG] | Dict[str, nodes.NodeNG]]]


class SelfDefinedFunctionUnfolder(AstroidTransformer):
    """
    Identifies and unwraps self-defined functions, such that their logic is
    executed in-line rather than through a function call.
    """

    def __init__(self):
        self._name_counter: int = 0
        self._self_defined_functions: Dict[str, nodes.FunctionDef] = dict()
        self._processed_call_nodes: set[int] = set()
        self._to_be_removed_assignments: set[int] = set()

    def get_registrations(self):
        """Registers callbacks for AST nodes that may contain function calls."""
        return [
            (nodes.FunctionDef, self._collect_function_definition),
            (nodes.Call, self._unfold_call_to_sdf),
            (nodes.Assign, self._remove_assignmentlike_when_purged),
            (nodes.AnnAssign, self._remove_assignmentlike_when_purged),
            (nodes.AugAssign, self._remove_assignmentlike_when_purged),
            (nodes.Expr, self._remove_assignmentlike_when_purged),
            (nodes.With, self._remove_assignmentlike_when_purged),
        ]

    @link_new_nodes_to_origin
    def _collect_function_definition(self, node: nodes.FunctionDef):
        """Stores self-defined functions for later inlining."""
        self._self_defined_functions[node.name] = node
        # We replace FuncDef with EmptyNode in the module's body.
        # Note that `node.parent.body.remove(node)` does not work,
        # as that causes astroid to skip the following node in the
        # module's body...
        assert node.parent is not None
        empty_node = build_empty_node(node.parent)
        return empty_node

    def _remove_assignmentlike_when_purged(self, node: AssignmentLike):
        """
        Purges statements from the body if their call_arguments were extracted.
        if we don't do this, the statement will be added twice: before and after
        the created variable assignments.
        """
        if id(node) in self._to_be_removed_assignments:
            assert node.parent is not None
            stub = build_empty_node(parent=node.parent)
            self._to_be_removed_assignments.remove(id(node))
            return stub
        else:
            return node

    @link_new_nodes_to_origin
    def _unfold_call_to_sdf(self, node: nodes.Call):
        """Unfolds self-defined function calls and replaces the node in the parent's body."""

        # If we dealt with it before, we ignore it to not process it twice.
        if id(node) in self._processed_call_nodes:
            return node

        # If the function is not self-defined, we don't care.
        if not isinstance(node.func, nodes.Name) or node.func.name not in self._self_defined_functions:
            return node

        # Constructs call argument mapping
        sdf_template = self._self_defined_functions[node.func.name]
        call_arguments = self._get_default_arguments(sdf_template)
        self._apply_specified_arguments(call_arguments, sdf_template, node)

        # Creates corresponding assignments.
        node_with_body, statement_root = get_body_and_root_statement(node)
        mapping_to_new_assignments = self._create_assignments(call_arguments, node_with_body)

        # Unpacks the function body, and creates a variable for the returned value.
        unfolded_function_body, return_variable_name = self._unfold_sdf(
            mapping_to_new_assignments, node_with_body, sdf_template)

        assert isinstance(node.parent, AssignmentLike)
        call_replacement = build_name(parent=node.parent, value=return_variable_name)
        node.parent.value = call_replacement

        # Injects the new statements into the encapsulating body,
        # including the current call node, as it needs to be added
        # at the end of the new statements.
        new_statements = [
            *mapping_to_new_assignments.values(),
            *unfolded_function_body,
            node.parent
        ]
        inject_into_body(node_with_body, statement_root, new_statements)

        self._processed_call_nodes.add(id(node))
        self._to_be_removed_assignments.add(id(node.parent))
        return node

    def _get_default_arguments(self, func: nodes.FunctionDef) -> _FunctionArguments:
        """Helper method to extract default arguments from the function definition."""
        default_arguments: _FunctionArguments = {arg: None for arg in func.argnames()}
        arguments = func.args

        # If there are specified positional arguments and
        # positional defaults, we update them.
        if arguments.defaults is not None:
            # We collect all the positional arguments; posonly args
            # always come first.
            positional_args = list()
            if arguments.posonlyargs is not None:
                positional_args.extend(arguments.posonlyargs)
            if arguments.args is not None:
                positional_args.extend(arguments.args)
            # The defaults are the last n elements of the positional arguments.
            defaults_offset = len(positional_args) - len(arguments.defaults)
            for arg, default in zip(positional_args[defaults_offset:], arguments.defaults):
                default_arguments[arg.name] = default

        # Updates the keyword only arguments.
        if arguments.kw_defaults is not None and arguments.kwonlyargs is not None:
            for arg, default in zip(arguments.kwonlyargs, arguments.kw_defaults):
                default_arguments[arg.name] = default

        # Adds entries for vararg and kwarg.
        if arguments.vararg_node is not None:
            default_arguments[arguments.vararg_node.name] = None

        if arguments.kwarg_node is not None:
            default_arguments[arguments.kwarg_node.name] = None

        return default_arguments

    def _apply_specified_arguments(self, default_arguments: _FunctionArguments, func: nodes.FunctionDef, call: nodes.Call):
        arguments = func.args

        # We grab all the positional arguments.
        posarg_names: List[nodes.AssignName] = list()
        if arguments.posonlyargs is not None:
            posarg_names.extend(arguments.posonlyargs)
        if arguments.args is not None:
            posarg_names.extend(arguments.args)
        # The first N arguments, correspond to non-varargs entries.
        args_offset = len(posarg_names)
        args = call.args[:args_offset]
        # Sets the known positional arguments.
        for arg_name, arg in zip(posarg_names, args):
            default_arguments[arg_name.name] = arg
        # Sets the varargs
        if isinstance(arguments.vararg_node, nodes.AssignName):
            default_arguments[arguments.vararg_node.name] = call.args[args_offset:]

        # We set the keyword arguments.
        kwargs = dict()
        for keyword in call.keywords:
            if keyword.arg in default_arguments:
                default_arguments[keyword.arg] = keyword.value
            else:
                kwargs[keyword.arg] = keyword.value
        # We set the kwargs
        if arguments.kwarg_node is not None:
            default_arguments[arguments.kwarg_node.name] = kwargs

    def _create_assignments(self, call_arguments: _FunctionArguments, node_with_body: NodeWithBody) -> Dict[str, nodes.Assign]:
        new_assignments = dict()
        args_key: Optional[str] = None
        kwargs_key: Optional[str] = None
        for key, value in call_arguments.items():
            # We skip these for now to handle them separately.
            if isinstance(value, list):
                args_key = key
                continue
            elif isinstance(value, dict):
                kwargs_key = key
                continue
            # We construct assignments for the rest.
            new_name = self._next_name()
            new_arg_assignment = build_assign(parent=node_with_body)
            if value is None:
                value = build_const(parent=new_arg_assignment, value=None)
            new_arg_assign_name = build_assign_name(parent=new_arg_assignment, value=new_name)
            new_arg_assignment.postinit(targets=[new_arg_assign_name], value=value, type_annotation=None)
            value.parent = new_arg_assignment
            new_assignments[key] = new_arg_assignment

        # Add the assignment for the args entry.
        if args_key is not None:
            new_args_name = self._next_name()
            new_args_assignment = build_assign(parent=node_with_body)
            new_args_assign_name = build_assign_name(parent=new_args_assignment, value=new_args_name)
            args_value = build_tuple(parent=new_args_assignment)
            elts: List[nodes.NodeNG] = call_arguments[args_key]  # type: ignore
            args_value.postinit(elts=elts)  # type: ignore
            new_args_assignment.postinit(targets=[new_args_assign_name], value=args_value, type_annotation=None)
            new_assignments[args_key] = new_args_assignment

        # Add the assignment for the kwargs entry
        if kwargs_key is not None:
            new_kwargs_name = self._next_name()
            new_kwargs_assignment = build_assign(parent=node_with_body)
            new_kwargs_assign_name = build_assign_name(parent=new_kwargs_assignment, value=new_kwargs_name)
            kwargs_value = build_dict(parent=new_kwargs_assignment)
            kw_items = [
                (
                    build_const(parent=kwargs_value, value=key),
                    value
                )
                for key, value in call_arguments[kwargs_key].items()  # type: ignore
            ]
            kwargs_value.postinit(items=kw_items)  # type: ignore
            new_kwargs_assignment.postinit(targets=[new_kwargs_assign_name], value=kwargs_value, type_annotation=None)
            new_assignments[kwargs_key] = new_kwargs_assignment

        return new_assignments

    def _unfold_sdf(self, mapping_to_new_assignments: Dict[str, nodes.Assign], node_with_body: NodeWithBody, func: nodes.FunctionDef) -> Tuple[List[nodes.NodeNG], str]:
        # This must be uncached, as otherwise multiple calls to the
        # same SDF will return the same body, which we'll end up manipulating.
        func_copy = uncached_safe_deepcopy(func)  # type: ignore

        for node in func_copy.body:
            node.parent = node_with_body

        # Creates a task list with nodes to visit and works on it.
        todo_list: set[nodes.NodeNG] = set()
        todo_list.add(func_copy)

        # TODO: We _might_ want to consider replacing function-local
        # variables as well... Alternatively, we might be able to get
        # away without replacing ANY variable names as well...
        while len(todo_list) > 0:
            current = todo_list.pop()
            # Add new tasks.
            todo_list.update(current.get_children())
            # Updates names if relevant.
            if isinstance(current, Union[nodes.Name, nodes.AssignName]) and current.name in mapping_to_new_assignments:
                new_name_node = mapping_to_new_assignments[current.name].targets
                assert len(new_name_node) == 1
                new_name_node = new_name_node[0]
                assert isinstance(new_name_node, nodes.AssignName)
                # We can simply change the name as we copied the funcdef.
                current.name = new_name_node.name

        # We reconstruct the return statement if it exists,
        # or build one if it doesn't.
        new_return_name = self._next_name()
        new_return_assignment = build_assign(parent=node_with_body)
        new_return_assign_name = build_assign_name(parent=new_return_assignment, value=new_return_name)
        return_value = None
        if len(func_copy.body) > 0:
            return_statement = func_copy.body[-1]
            if isinstance(return_statement, nodes.Return):
                return_value = return_statement.value
        has_return_value = return_value is not None
        if not has_return_value:
            return_value = build_const(parent=new_return_assignment, value=None)

        new_return_assignment.postinit(targets=[new_return_assign_name], value=return_value, type_annotation=None)
        return_value.parent = new_return_assignment

        if has_return_value:
            func_copy.body[-1] = new_return_assignment
        else:
            func_copy.body.append(new_return_assignment)

        new_body = func_copy.body
        return new_body, new_return_name

    def _next_name(self) -> str:
        """Generates a unique variable name to avoid collisions."""
        name = _VARNAME_FORMAT.format(counter=self._name_counter)
        self._name_counter += 1
        return name
