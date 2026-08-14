import itertools
from graphlib import TopologicalSorter
from pathlib import Path
from typing import Optional

import astroid.nodes as nodes

from dille.astroid.astroid_command_helper import AstroidVisitor
from dille.astroid.types import AstroidName
from dille.base.dataset_api_conflict_checker import DatasetApiConflictChecker
from dille.exceptions import DilleException
from dille.exceptions.safe import safe
from dille.extract_pipeline.formatters.factory import get_formatter_from_string
from dille.extract_pipeline.pipeline_extracter import PipelineCallNode, PipelineExtracter, PipelineNode
from dille.util.dicts.safe_dict import SafeDict

_PIPELINE_METHODS = {"fit", "predict", "transform", "fit_predict", "fit_transform"}
# TODO: Not sure if this should be done here or in the PipelineExtracter;
# did it here because we made assumptions about `fit` etc. already.
_ORDERED_METHODS = {("fit", "predict"), ("fit", "transform"), ("fit_predict", "predict"), ("fit_transform", "transform")}


class PipelineExporter(AstroidVisitor):
    pipeline: Optional[dict] = None

    def __init__(self, checker: DatasetApiConflictChecker, export_format: str = "puml") -> None:
        super().__init__()
        self._checker = checker
        self._extracter = PipelineExtracter(checker._data_tracer, use_cache=True, raise_on_exception=False)
        # TODO: We should add some logic that allows you to pass export_format-
        # specific settings from the config file to the formatter.
        self._formatter = get_formatter_from_string(export_format)

    def export(self, output_path: Path):
        self._output_path = output_path
        self._set_module()
        self.visit(self._module)
        pipeline_nodes = self._extracter.get_all_pipeline_nodes()
        sorted_pipelines = _sort_pipeline_by_call_order(pipeline_nodes)
        formatted_pipelines = self._formatter.export(sorted_pipelines)
        self._write_to_file(formatted_pipelines)

    def visit_call(self, node: nodes.Call):
        if not isinstance(node.func, nodes.Attribute):
            return
        name = node.func.attrname
        if name not in _PIPELINE_METHODS:
            return
        if isinstance(node.parent, nodes.Assign):
            for target in node.parent.targets:
                self._extracter.extract_for(target)
        elif isinstance(node.parent, nodes.AnnAssign):
            self._extracter.extract_for(node.parent.target)
        elif isinstance(node.parent, nodes.Expr):
            self._extracter.extract_for(node.parent)

    def _set_module(self):
        # Finds
        trace_data = self._checker._data_tracer._data
        if len(trace_data) == 0:
            raise DilleException("Cannot export pipeline if there is no pipeline...")
        some_key = next(iter(trace_data))
        some_node = trace_data[some_key]
        some_node = some_node.get_node()
        self._module = some_node.root()

    def _write_to_file(self, formatted_pipelines: str):
        with open(self._output_path, "w+", encoding="utf-8") as output_file:
            output_file.write(formatted_pipelines)


@safe
def export_pipeline(checker: DatasetApiConflictChecker, output_path: Path, export_format: str = "puml"):
    exporter = PipelineExporter(checker, export_format)
    exporter.export(output_path)


def _sort_pipeline_by_call_order(pipeline_nodes: list[PipelineNode]) -> dict[str, PipelineNode]:
    pipeline = {str(node): node for node in pipeline_nodes}
    dependency_graph = SafeDict(default_value=set)
    for dependent, dependencies in _extract_parental_dependencies(pipeline).items():
        dependency_graph[dependent].update(dependencies)
    for dependent, dependencies in _extract_call_order_dependencies(pipeline).items():
        dependency_graph[dependent].update(dependencies)
    dependency_graph = dict(dependency_graph)
    ts = TopologicalSorter(dependency_graph)
    ordered_pipeline = {key: pipeline[key] for key in ts.static_order()}
    return ordered_pipeline


def _extract_parental_dependencies(pipeline: dict[str, PipelineNode]) -> dict[str, list[str]]:
    dependency_graph = dict()
    for key, node in pipeline.items():
        parent_ids = [str(parent) for parent in node.parents]
        dependency_graph[key] = parent_ids
    return dependency_graph


def _extract_call_order_dependencies(pipeline: dict[str, PipelineNode]) -> dict[str, list[str]]:
    """
    Returns ordered dict of the pipeline nodes' semantic names (key)
    and the pipeline node (value).
    """
    pl = {
        key: (value, value.imported_name.split(".")[-1])
        for key, value in pipeline.items()
        if isinstance(value, PipelineCallNode) and value.imported_name is not None
    }
    pl = {key: (value, method_name) for key, (value, method_name) in pl.items() if method_name in _PIPELINE_METHODS}
    possible_matches = [
        (key_a, value_a, key_b, value_b)
        for (key_a, (value_a, method_name_a)), (key_b, (value_b, method_name_b)) in itertools.product(pl.items(), pl.items())
        if (method_name_a, method_name_b) in _ORDERED_METHODS
    ]
    dependencies = SafeDict(default_value=set)
    for key_a, value_a, key_b, value_b in possible_matches:
        self_a = value_a.kwargs.get("self")
        self_b = value_b.kwargs.get("self")
        assert isinstance(self_a, AstroidName) and isinstance(self_b, AstroidName)
        # NOTE: I'm making the assumption here that no variable is reused at any given point.
        if self_a.name == self_b.name:
            dependencies[key_b].add(key_a)
    dependencies = {key: list(value) for key, value in dependencies.items()}
    return dependencies
