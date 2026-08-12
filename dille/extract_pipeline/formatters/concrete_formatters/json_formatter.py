import json
import logging
from typing import Any, Mapping, Sequence, Tuple

import astroid.nodes as nodes
from astroid import nodes

from dille.exceptions.dille_exception import DilleException
from dille.exceptions.dille_not_implemented import DilleNotImplementedError
from dille.extract_pipeline.formatters.base_formatter import BaseFormatter
from dille.extract_pipeline.pipeline_extracter import BrokenPipelineNode, PipelineCallNode, PipelineNode, get_semantic_node_id
from dille.util.command_helper import CommandHelper
from dille.util.pylint_id_counter import PylintIDCounter

_REFERENCES_KEY = "references"

logger = logging.getLogger(__name__)

# TODO: There is a bug in this script such that we use the nodes.Name
# object rather than the nodes.AssignName object. This makes it seem
# as if two different calls to the same object are to unique instances
# of that name.


class JSONFormatter(CommandHelper[PipelineNode, dict], BaseFormatter):
    KEY = "json"

    def __init__(self, **json_kwargs) -> None:
        CommandHelper.__init__(
            self,
            invoker=self,
            command_prefix="_extract_from_",
            command_suffix_resolver=self._pipeline_node_to_suffix,
            pass_command_to_invoker=True,
        )
        self._counter = PylintIDCounter(id_type="C")
        self._counter_broken = PylintIDCounter(id_type="E")
        self._key_to_id_mapping: dict[str, str] = dict()
        self._nodes: dict[str, dict] = dict()
        self._json_kwargs = json_kwargs
        _test_json_kwargs(self._json_kwargs)

    def export(self, pipelines: Mapping[str, PipelineNode]) -> str:
        for key, value in pipelines.items():
            base_extract = self._extract_from_pipeline_node(value)
            id = base_extract["id"]
            self._nodes[id] = base_extract
            self._key_to_id_mapping[key] = id
        self._nodes = {
            key: value for key, value in self._nodes.items() if not ("__delete_node" in value and value["id"] == key)
        }
        j_result = json.dumps(self._nodes, **self._json_kwargs)
        return j_result

    def _pipeline_node_to_suffix(self, command: PipelineNode) -> str:
        """Helper method for the `CommandHelper` interface."""
        if isinstance(command, BrokenPipelineNode):
            return "broken_node"
        node = command.ast_node
        clz = node.__class__.__name__.lower()
        return clz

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
            "is_root_node": node.is_root_node,
        }
        is_success, enriched_extract = self.safe_invoke_command(node)
        if is_success:
            if enriched_extract is None:
                raise DilleException("`enriched_extract` is None, is This should not happen.")
            # Enforces that all referenced broken nodes
            # are stored separately.
            if "references" in enriched_extract:
                enriched_extract["references"] = self._replace_broken_references(enriched_extract["references"])
            extract.update(enriched_extract)
        return extract

    def _replace_broken_references(self, references: list[str]) -> list[str]:
        dropped = set()
        for idx in range(len(references)):
            reference_id = references[idx]
            node = self._nodes[reference_id]
            if "is_broken_node" not in node:
                continue
            dropped.add(reference_id)
            broken_id = self._counter_broken.get_next()
            references[idx] = broken_id
            self._nodes[broken_id] = node
        for id in dropped:
            self._nodes[id]["__delete_node"] = True
        return references

    def _extract_from_call(self, node: PipelineCallNode) -> dict[str, Any]:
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
                    if len(referenced_node["references"]) == 0:
                        try:
                            const_value = node.kwargs.get_const(keyword)
                            referenced_node["value"] = const_value
                        except Exception:
                            # This is a best effort attempt.
                            continue
        enriched: dict = {"parameters": kwargs}
        if len(all_references) > 0:
            enriched[_REFERENCES_KEY] = all_references
        # NOTE: This line is unrelated to keywords the whole keywords
        # extraction thing.
        enriched["imported_name"] = node.imported_name
        return enriched

    def _extract_from_subscript(self, node: PipelineNode) -> dict:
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

    def _extract_from_name(self, node: PipelineNode) -> dict:
        references = list()
        for parent in node.parents:
            value = str(parent)
            id_ = self._key_to_id_mapping[value]
            references.append(id_)
        enriched = {"references": references}

        return enriched

    def _extract_from_assignname(self, node: PipelineNode) -> dict:
        return self._extract_from_name(node)

    def _extract_from_const(self, node: PipelineNode) -> dict:
        assert isinstance(node.ast_node, nodes.Const)
        return {"value": node.ast_node.value}

    def _extract_from_list(self, node: PipelineNode) -> dict:
        assert isinstance(node.ast_node, nodes.List)
        # TODO: Right now, we don't support non-constant values
        if not all(isinstance(ele, nodes.Const) for ele in node.ast_node.elts):
            raise DilleNotImplementedError("List with non-constant elements is not supported.")
        elements = [ele.value for ele in node.ast_node.elts]  # type: ignore
        enriched = {"elements": elements}
        return enriched

    def _extract_from_broken_node(self, node: BrokenPipelineNode) -> dict:
        return {"is_broken_node": True, "reason": node.reason}

    def _parameter_to_value(self, node: nodes.NodeNG | Sequence[nodes.NodeNG]) -> Tuple[Sequence[Any] | None, Any]:
        def _single_parameter_to_value(node: nodes.NodeNG) -> Tuple[bool, Any]:
            if isinstance(node, nodes.Const):
                return False, node.value
            key = get_semantic_node_id(node)
            if key not in self._key_to_id_mapping:
                logger.warning(f"Could not find ID for semantic key: {key}")
                return False, None
            value_id = self._key_to_id_mapping[key]
            return True, value_id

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


def _get_semantic_name(node: nodes.NodeNG) -> str | None:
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


def _test_json_kwargs(json_kwargs: dict) -> None:
    try:
        test_entry = {"test_value": [{"inner_test_value": 1}]}
        json.dumps(test_entry, **json_kwargs)
    except json.JSONDecodeError:
        raise DilleException(f"Passed Json keyword arguments are invalid: {json_kwargs}")
