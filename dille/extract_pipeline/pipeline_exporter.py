from graphlib import TopologicalSorter
from pathlib import Path
from typing import Mapping, Optional

import astroid.nodes as nodes

from dille.astroid.astroid_command_helper import AstroidVisitor
from dille.base.dataset_api_conflict_checker import DatasetApiConflictChecker
from dille.exceptions.dille_exception import DilleException
from dille.extract_pipeline.formatters.factory import get_formatter_from_string
from dille.extract_pipeline.pipeline_extracter import PipelineExtracter, PipelineNode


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
        pipelines = self._extracter._all_pipelines
        sorted_pipelines = _topological_sort(pipelines)
        formatted_pipelines = self._formatter.export(sorted_pipelines)
        self._write_to_file(formatted_pipelines)

    def visit_call(self, node: nodes.Call):
        if not isinstance(node.func, nodes.Attribute):
            return
        name = node.func.attrname
        if name not in {"fit", "predict", "transform", "fit_predict", "fit_transform"}:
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


def export_pipeline(checker: DatasetApiConflictChecker, output_path: Path, export_format: str = "puml"):
    exporter = PipelineExporter(checker, export_format)
    exporter.export(output_path)


def _topological_sort(pipeline: Mapping[str, PipelineNode]) -> dict[str, PipelineNode]:
    dependency_graph = dict()
    for key, node in pipeline.items():
        parent_ids = [str(parent) for parent in node.parents]
        dependency_graph[key] = parent_ids
    ts = TopologicalSorter(dependency_graph)
    sorted_dict = {key: pipeline[key] for key in ts.static_order()}
    return sorted_dict
