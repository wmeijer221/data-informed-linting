from typing import Any, Mapping, Sequence, Tuple
import json
import astroid.nodes as nodes

from dille.extract_pipeline.formatters.base_formatter import BaseFormatter
from dille.extract_pipeline.pipeline_extracter import PipelineNode, PipelineCallNode
from dille.util.pylint_id_counter import PylintIDCounter
from dille.util.command_helper import CommandHelper
from dille.exceptions.dille_exception import DilleException
from dille.extract_pipeline.pipeline_extracter import get_semantic_node_id

_REFERENCES_KEY = "references"


class JSONFormatter(CommandHelper, BaseFormatter):
    KEY = "json"

    def __init__(self, **json_kwargs) -> None:
        CommandHelper.__init__(
            self,
            subject=self,
            command_prefix="extract_from_",
            command_resolver=self._transform_pipeline_node_to_command,
            pass_key_to_command=True,
        )
        self._counter = PylintIDCounter(id_type="C")
        self._key_to_id_mapping = dict()
        self._nodes = dict()
        self._json_kwargs = json_kwargs
        try:
            json.dumps({"test_value": [{"inner_test_value": 1}]})
        except json.JSONDecodeError:
            raise DilleException(f"Passed Json keyword arguments are invalid: {json_kwargs}")

    def export(self, pipelines: Mapping[str, PipelineNode]) -> str:
        for key, value in pipelines.items():
            base_extract = self._extract_from_pipeline_node(value)
            id = base_extract["id"]
            self._nodes[id] = base_extract
            self._key_to_id_mapping[key] = id
        j_result = json.dumps(self._nodes, **self._json_kwargs)
        return j_result

    def _extract_from_pipeline_node(self, node: PipelineNode) -> dict:
        ast_node = node.ast_node
        extract = {
            "id": self._counter.get_next(),
            "type": str(type(ast_node).__qualname__),
            "semantic_name": _get_semantic_name(ast_node),
            "col_offset": ast_node.col_offset,
            "end_col_offset": ast_node.end_col_offset,
            "lineno": ast_node.lineno,
            "end_lineno": ast_node.end_lineno,
        }
        is_success, enriched_extract = self.safe_call(node)
        if is_success:
            extract.update(enriched_extract)
        return extract

    def _transform_pipeline_node_to_command(self, command: PipelineNode) -> str:
        node = command.ast_node
        clz = node.__class__.__name__.lower()
        method_key = f"{self._command_prefix}{clz}"
        return method_key

    def extract_from_call(self, node: PipelineCallNode) -> dict:
        kwargs = dict()
        all_references = list()
        for keyword in node.kwargs.keywords():
            value = node.kwargs.get(keyword)
            references, value = self._parameter_to_value(value)
            kwargs[keyword] = value
            if references is not None:
                all_references.extend(references)
                for reference in references:
                    referenced_node = self._nodes[reference]
                    # HACK: if the referenced name node has no references itself,
                    # it might just be a constant, so we can set that as a value
                    # to that node. I can't do it in extract_from_name, as I don't
                    # have access to a kwargs object there.
                    if len(referenced_node['references']) == 0:
                        try:
                            const_value = node.kwargs.get_const(keyword)
                            referenced_node['value'] = const_value
                        except Exception:
                            # This is a best effort attempt.
                            continue
        enriched: dict = {"parameters": kwargs}
        if len(all_references) > 0:
            enriched[_REFERENCES_KEY] = all_references
        return enriched

    def extract_from_subscript(self, node: PipelineNode) -> dict:
        ast_node = node.ast_node
        assert isinstance(ast_node, nodes.Subscript)
        all_references = list()
        value_references, value = self._parameter_to_value(ast_node.value)
        if value_references is not None:
            all_references.extend(value_references)
        slice_references, slice_value = self._parameter_to_value(ast_node.slice)
        if slice_references is not None:
            all_references.extend(slice_references)
        enriched: dict = {
            "value": value,
            "slice": slice_value,
        }
        if len(all_references) > 0:
            enriched[_REFERENCES_KEY] = all_references
        return enriched

    def extract_from_name(self, node: PipelineNode) -> dict:
        references = list()
        for parent in node.parents:
            value = get_semantic_node_id(parent.ast_node)
            id_ = self._key_to_id_mapping[value]
            references.append(id_)
        enriched = {"references": references}
        
        return enriched

    def extract_from_assignname(self, node: PipelineNode) -> dict:
        return self.extract_from_name(node)

    def extract_from_const(self, node: PipelineNode) -> dict:
        return {}

    def _parameter_to_value(self, node: nodes.NodeNG | Sequence[nodes.NodeNG]) -> Tuple[Sequence[Any] | None, Any]:
        def _single_parameter_to_value(node: nodes.NodeNG) -> Tuple[bool, Any]:
            if isinstance(node, nodes.Const):
                return False, node.value
            key = get_semantic_node_id(node)
            value = self._key_to_id_mapping[key]
            return True, value

        if isinstance(node, list):
            parts = [_single_parameter_to_value(ele) for ele in node]
            references = [ele[1] for ele in parts if ele[0]]
            if len(references) == 0:
                references = None
            values = [part[1] for part in parts]
            return references, values
        elif isinstance(node, nodes.List):
            parts = [_single_parameter_to_value(ele) for ele in node.elts]
            references = [ele[1] for ele in parts if ele[0]]
            if len(references) == 0:
                references = None
            values = [part[1] for part in parts]
            return references, values
        else:
            is_reference, value = _single_parameter_to_value(node)
            reference = [value] if is_reference else None
            return reference, value


def _get_semantic_name(node: nodes.NodeNG):
    suffix = None
    if isinstance(node, (nodes.Name, nodes.AssignName)):
        suffix = node.name
    elif isinstance(node, nodes.Attribute):
        suffix = node.attrname
    elif isinstance(node, (nodes.FunctionDef, nodes.ClassDef)):
        suffix = node.name
    elif isinstance(node, nodes.Call):
        if isinstance(node.func, (nodes.Name, nodes.AssignName)):
            suffix = node.func.name
        elif isinstance(node.func, nodes.Attribute):
            suffix = node.func.attrname
    return suffix
