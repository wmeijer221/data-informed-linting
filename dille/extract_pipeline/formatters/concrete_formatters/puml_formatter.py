import json
from typing import Any, Mapping

from dille.extract_pipeline.formatters.base_formatter import BaseFormatter
from dille.extract_pipeline.formatters.concrete_formatters.json_formatter import _REFERENCES_KEY, JSONFormatter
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
        "Const": "#E6E6FA",  # Lavender
        "List": "#E6E6FA",  # Lavender
    }
    DEFAULT_COLOR = "#D3D3D3"  # Light Gray
    BROKEN_NODE_COLOR = "#FF6B6B"  # Coral Red / Soft Alert

    # Highlight color for fields that act as/reference inputs
    INPUT_REF_HIGHLIGHT = "#FFE4E1"  # Misty Rose / Soft Accent

    def __init__(self) -> None:
        self._json_formatter = JSONFormatter()

    def _generate_legend_lines(self) -> list[str]:
        """Generates a PlantUML legend detailing the color codes."""
        legend_lines = [
            "legend right",
            "  <b>Node Types & Colors</b>",
            "  ----",
        ]
        for node_type, color in self.TYPE_COLORS.items():
            legend_lines.append(f"  <back:{color}>   </back> {node_type}")
        legend_lines.append(f"  <back:{self.DEFAULT_COLOR}>   </back> Default / Other")
        legend_lines.append(f"  <back:{self.BROKEN_NODE_COLOR}>   </back> Broken Node")
        legend_lines.append(f"  <back:{self.INPUT_REF_HIGHLIGHT}>   </back> Referenced Field")
        legend_lines.append("endlegend")
        return legend_lines

    def export(self, pipelines: Mapping[str, PipelineNode]) -> str:
        # Extract the node metadata dictionary using JSONFormatter
        json_output = self._json_formatter.export(pipelines)
        nodes_data: dict[str, dict[str, Any]] = json.loads(json_output)
        return self.export_from(nodes_data)

    def export_from(self, nodes_data: dict[str, dict[str, Any]]):
        lines = [
            "@startuml",
            "left to right direction",
            "hide spot",
            "hide circle",
            "",
        ]  # Removes the 'C' icon from class boxes

        # 1. Define nodes (classes) and their internal fields
        for node_id, data in nodes_data.items():
            is_broken = data.get("is_broken_node", False)

            if is_broken:
                title = "⚠️ Broken Node"
                color = self.BROKEN_NODE_COLOR
            else:
                semantic_name = data.get("semantic_name") or data.get("type", "Node")
                node_type = data.get("type", "")
                title = f"{semantic_name}: {node_type}"
                color = self.TYPE_COLORS.get(node_type, self.DEFAULT_COLOR)

            references = data.get(_REFERENCES_KEY, [])
            ref_set = {str(r) for r in references}

            lines.append(f'class "{title}" as {node_id} {color} {{')

            # Render reason as an attribute if the node is broken
            if is_broken and "reason" in data:
                reason_val = _shorten_string(str(data["reason"]), width=30, placeholder="...")
                lines.append(f"  reason : {reason_val}")

            # Helper to check if a field value references another node ID
            def is_ref_target(val: Any) -> bool:
                if isinstance(val, list):
                    return any(str(item) in ref_set for item in val)
                return str(val) in ref_set

            # Render parameters as class fields
            parameters = data.get("parameters")
            if isinstance(parameters, dict):
                for param_name, param_val in parameters.items():
                    val_str_short = _shorten_string(str(param_val), width=30, placeholder="...")
                    field_str = f"{param_name} = {val_str_short}"

                    if is_ref_target(param_val):
                        field_str = f"<back:{self.INPUT_REF_HIGHLIGHT}>{field_str}</back>"
                    lines.append(f"  {field_str}")

            # Render value field for Subscript/Attribute nodes
            if "value" in data:
                raw_val = data["value"]
                data_value = _shorten_string(str(raw_val), width=30, placeholder="...")
                val_str = f"value : {data_value}"

                if is_ref_target(raw_val):
                    val_str = f"<back:{self.INPUT_REF_HIGHLIGHT}>{val_str}</back>"
                lines.append(f"  {val_str}")

            # Render slice field for Subscript nodes
            if "slice" in data:
                raw_slice = data["slice"]
                data_slice = _shorten_string(str(raw_slice), width=30, placeholder="...")
                slice_str = f"slice : {data_slice}"

                if is_ref_target(raw_slice):
                    slice_str = f"<back:{self.INPUT_REF_HIGHLIGHT}>{slice_str}</back>"
                lines.append(f"  {slice_str}")

            # Render elements field for List nodes
            if "elements" in data:
                raw_elements = data["elements"]
                # Turn list of constants (or other elements) into a string representation
                elements_str_val = str(raw_elements) if isinstance(raw_elements, list) else str(raw_elements)
                data_elements = _shorten_string(elements_str_val, width=30, placeholder="...")
                elements_str = f"elements : {data_elements}"

                if is_ref_target(raw_elements):
                    elements_str = f"<back:{self.INPUT_REF_HIGHLIGHT}>{elements_str}</back>"
                lines.append(f"  {elements_str}")

            lines.append("}")
            lines.append("")

        lines.append("'' Edges (References)")

        # 2. Define edges between unique node IDs
        drawn_edges = set()
        for node_id, data in nodes_data.items():
            references = data.get(_REFERENCES_KEY, [])
            for ref_id in set(references):
                if ref_id in nodes_data and ref_id != node_id:
                    edge_key = (ref_id, node_id)
                    if edge_key not in drawn_edges:
                        drawn_edges.add(edge_key)
                        lines.append(f"{ref_id} --> {node_id} : {ref_id}")

        lines.append("")
        # 3. Append diagram legend
        lines.extend(self._generate_legend_lines())
        lines.append("")
        lines.append("@enduml")

        return "\n".join(lines)


def _shorten_string(s: str, width: int, placeholder: str) -> str:
    if len(s) > width:
        return s[: width - len(placeholder)] + placeholder
    return s
