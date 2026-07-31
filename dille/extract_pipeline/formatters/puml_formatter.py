from typing import Mapping

from dille.extract_pipeline.formatters.base_formatter import BaseFormatter
from dille.extract_pipeline.pipeline_extracter import PipelineNode, get_semantic_node_id

_PREFIX = """
"@startuml"
<style>
stateDiagram {
  .transformNode {
    RoundCorner 0
    BackgroundColor #EBF8FF
  }
  .name_node {
    LineStyle 4
    BackgroundColor #FEFCBF
  }
}
</style>
"""

_SUFFIX = "@enduml"


class PUMLFormatter(BaseFormatter):
    def export(self, pipelines: Mapping[str, PipelineNode]) -> str:
        lines = [_PREFIX]

        names = set()
        relations = set()

        for node_name, node_obj in pipelines.items():
            names.add(node_name)
            for parent in node_obj.parents:
                parent_name = get_semantic_node_id(parent.ast_node)
                names.add(parent_name)
                relations.add((parent_name, node_name))

        names_mapping = {name: (name.replace('"', ""), f"S{i}") for i, name in enumerate(names)}
        for (name, id) in names_mapping.values():
            lines.append(f'state "{name}" as {id}')

        for root, target in relations:
            lines.append(f'{names_mapping[root][1]} --> {names_mapping[target][1]}')

        lines.append(_SUFFIX)
        output = "\n".join(lines)
        return output
