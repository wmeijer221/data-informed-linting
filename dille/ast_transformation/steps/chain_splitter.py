import astroid.nodes as nodes
from copy import deepcopy
from typing import Optional, List, Union

from dille.ast_transformation.astroid_transformer import AstroidTransformer
from dille.ast_transformation.util.trace_decorator import trace_new_nodes
from dille.ast_transformation.util.copy import safe_deepcopy

class ChainSplitter(AstroidTransformer):
    """
    Transformer module that splits chains of subscripts, attribute and function calls.
    For example, statements like `x = q.att1.att2.a()` are transformed to the multi-liner
    `_dilc_0 = q.attr1.attr2; x = _dilc_0.a()` thus splitting the logic across multiple lines.

    Note: it exclusively does this when the chain's parent node is an
    expression or an assignment other cases (e.g., in function calls) are ignored.
    """

    def __init__(self, counter: Optional[int] = None):
        self._counter = 0 if counter is None else counter

    def get_registrations(self):
        """Registers callbacks for AST nodes that may contain chains."""
        return [
            (nodes.Assign, self.visit_statement),
            (nodes.AnnAssign, self.visit_statement),
            (nodes.AugAssign, self.visit_statement),
            (nodes.Expr, self.visit_statement),
        ]

    def _next_name(self) -> str:
        """Generates a unique variable name to avoid collisions."""
        name = f"_dil_cs_{self._counter}"
        self._counter += 1
        return name

    @trace_new_nodes
    def visit_statement(self, node: Union[nodes.Assign, nodes.AnnAssign, nodes.AugAssign, nodes.Expr]):
        """Identifies chains and splits them into multiple statements."""
        if not (hasattr(node, "value") and isinstance(node.value, (nodes.Call, nodes.Subscript, nodes.Attribute))):
            return node

        chain_assigns = self._build_chain(node.value)
        if len(chain_assigns) <= 1:
            return node

        # The last assignment in the list contains the final expression.
        final_assign = chain_assigns.pop()
        
        new_node = safe_deepcopy(node)
        new_node.value = final_assign.value
        
        output = [*chain_assigns, new_node]

        # Replace the original node in the parent's body
        if hasattr(node.parent, "body") and isinstance(node.parent.body, list):
            body = node.parent.body
            try:
                idx = body.index(node)
                body[idx : idx + 1] = output
                for stmt in output:
                    stmt.parent = node.parent
                return output[0]
            except ValueError:
                pass
        
        return output

    def _build_chain(self, node: nodes.NodeNG) -> List[nodes.Assign]:
        """
        Decomposes a chain of calls/subscripts/attributes into a list of assignments.
        Matches the logic of the original AST-based implementation.
        """
        chain_name = None
        assigns = list()
        curr_iter_node = node
        
        while curr_iter_node is not None:
            node_copy = safe_deepcopy(curr_iter_node)
            curr = previous = node_copy
            
            # Traverse down the chain
            if isinstance(node_copy, nodes.Subscript):
                curr = node_copy.value
            elif isinstance(node_copy, nodes.Call):
                curr = node_copy.func
            
            while isinstance(curr, nodes.Attribute):
                previous = curr
                curr = curr.expr
            
            if not isinstance(curr, (nodes.Call, nodes.Subscript)):
                # Base case (e.g. a Name)
                previous = curr
                curr_iter_node = None
            else:
                curr_iter_node = curr

            # Updates intermediate chains to use the "previous" assignment
            prev_chain_name = chain_name
            new_id = self._next_name()
            chain_name = nodes.Name(
                name=new_id, 
                lineno=None, 
                col_offset=None, 
                parent=None, 
                end_lineno=None, 
                end_col_offset=None
            )
            
            if isinstance(previous, nodes.Call):
                # If the call's function was an attribute, we keep the attribute name
                # and only replace its expression with the new chain name.
                if isinstance(previous.func, nodes.Attribute):
                    previous.func.postinit(expr=chain_name)
                else:
                    previous.postinit(func=chain_name, args=previous.args, keywords=previous.keywords)
            elif isinstance(previous, nodes.Subscript):
                previous.postinit(value=chain_name, slice=previous.slice)
            elif isinstance(previous, nodes.Attribute):
                previous.postinit(expr=chain_name)
            
            # Builds assignment.
            target_id = prev_chain_name.name if prev_chain_name is not None else self._next_name()
            target = nodes.AssignName(
                name=target_id, 
                lineno=None, 
                col_offset=None, 
                parent=None, 
                end_lineno=None, 
                end_col_offset=None
            )
            new_assign = nodes.Assign(lineno=None, col_offset=None, parent=None, end_lineno=None, end_col_offset=None)
            new_assign.postinit(targets=[target], value=node_copy, type_annotation=None)
            assigns.append(new_assign)
            
        assigns.reverse()
        return assigns
