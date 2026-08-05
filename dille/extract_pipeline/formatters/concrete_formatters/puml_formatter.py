import json
from typing import Mapping

from dille.extract_pipeline.formatters.base_formatter import BaseFormatter
from dille.extract_pipeline.formatters.concrete_formatters.json_formatter import JSONFormatter, _REFERENCES_KEY
from dille.extract_pipeline.pipeline_extracter import PipelineNode


class PlantUMLFormatter(BaseFormatter):
    KEY = "puml"

    """
        Formatter that utilizes JSONFormatter to extract pipeline data
        and exports it to a PlantUML class diagram visualization.
    """

    # Hex color mapping based on node AST type
    TYPE_COLORS = {
        "Call": "#ADD8E6",  # Light Blue
        "Subscript": "#90EE90",  # Light Green
        "Name": "#FFFFE0",  # Light Yellow
        "Attribute": "#FFB6C1",  # Light Pink
        "AssignName": "#FFD700",  # Soft Gold / Light Orange
    }
    DEFAULT_COLOR = "#D3D3D3"  # Light Gray

    # Highlight color for fields that act as/reference inputs
    INPUT_REF_HIGHLIGHT = "#FFE4E1"  # Misty Rose / Soft Accent

    def __init__(self, **json_kwargs) -> None:
        super().__init__()
        self._json_formatter = JSONFormatter(**json_kwargs)

    def _generate_legend_lines(self) -> list[str]:
        """Generates a PlantUML legend detailing the color codes."""
        legend_lines = ["legend right", "  <b>Node Types & Colors</b>", "  ----"]
        for node_type, color in self.TYPE_COLORS.items():
            legend_lines.append(f"  <back:{color}>   </back> {node_type}")
        legend_lines.append(f"  <back:{self.DEFAULT_COLOR}>   </back> Default / Other")
        legend_lines.append(f"  <back:{self.INPUT_REF_HIGHLIGHT}>   </back> Referenced Field")
        legend_lines.append("endlegend")
        return legend_lines

    def export(self, pipelines: Mapping[str, PipelineNode]) -> str:
        # Extract the node metadata dictionary using JSONFormatter
        json_output = self._json_formatter.export(pipelines)
        nodes_data: dict = json.loads(json_output)

        lines = [
            "@startuml",
            "left to right direction",
            "hide spot",
            "hide circle",
            "",
        ]  # Removes the 'C' icon from class boxes

        # 1. Define nodes (classes) and their internal fields
        for node_id, data in nodes_data.items():
            semantic_name = data.get("semantic_name") or data.get("type", "Node")
            node_type = data.get("type", "")
            color = self.TYPE_COLORS.get(node_type, self.DEFAULT_COLOR)

            # Check if this node has active references to highlight relevant fields
            has_references = bool(data.get(_REFERENCES_KEY, []))

            lines.append(f'class "{semantic_name}: {node_type}" as {node_id} {color} {{')

            # Render parameters as class fields (highlighting referenced fields if present)
            if "parameters" in data and isinstance(data["parameters"], dict):
                for param_name, param_val in data["parameters"].items():
                    param_val = _shorten_string(str(param_val), width=30, placeholder="...")
                    field_str = f"{param_name} = {param_val}"
                    if has_references:
                        field_str = f"<back:{self.INPUT_REF_HIGHLIGHT}>{field_str}</back>"
                    lines.append(f"  {field_str}")

            # Render value and slice as class fields for Subscript nodes
            if "value" in data:
                data_value = _shorten_string(str(data["value"]), width=30, placeholder="...")
                val_str = f"value : {data_value}"
                if has_references:
                    val_str = f"<back:{self.INPUT_REF_HIGHLIGHT}>{val_str}</back>"
                lines.append(f"  {val_str}")

            if "slice" in data:
                data_slice = _shorten_string(str(data["slice"]), width=30, placeholder="...")
                slice_str = f"slice : {data_slice}"
                # TODO: This currently also colours it in when there's only a reference in `self`.
                if has_references:
                    slice_str = f"<back:{self.INPUT_REF_HIGHLIGHT}>{slice_str}</back>"
                lines.append(f"  {slice_str}")

            lines.append("}")
            lines.append("")

        lines.append("'' Edges (References)")

        # 2. Define edges based on references, labeled by the source ID
        for node_id, data in nodes_data.items():
            references = data.get(_REFERENCES_KEY, [])
            for ref_id in references:
                if ref_id in nodes_data:
                    lines.append(f"{ref_id} --> {node_id} : {ref_id}")

        lines.append("")
        # 3. Append diagram legend
        lines.extend(self._generate_legend_lines())
        lines.append("")
        lines.append("@enduml")

        return "\n".join(lines)


def _shorten_string(s: str, width: int, placeholder: str) -> str:
    if len(s) > width:
        result = s[: width - len(placeholder)] + placeholder
    else:
        result = s
    return result
