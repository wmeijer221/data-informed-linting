import re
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
        "AssignName": "#FFFFE0",  # Same as Name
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
        
        # Track added colors/types to avoid duplicates in legend (merging Const/List and Name/AssignName conceptually)
        seen_colors = set()
        for node_type, color in self.TYPE_COLORS.items():
            # If color is already in legend, skip to merge entries naturally
            if color in seen_colors:
                continue
            seen_colors.add(color)
            
            # Combine labels for merged types
            if node_type in ("Name", "AssignName"):
                label = "Name / AssignName"
            elif node_type in ("Const", "List"):
                label = "Const / List"
            else:
                label = node_type
                
            legend_lines.append(f"  <back:{color}>   </back> {label}")

        legend_lines.append(f"  <back:{self.TYPE_COLORS['AssignName']}>   </back> Leaf Node")
        legend_lines.append(f"  <back:{self.DEFAULT_COLOR}>   </back> Default / Other")
        legend_lines.append(f"  <back:{self.BROKEN_NODE_COLOR}>   </back> Broken Node")
        legend_lines.append(f"  <back:{self.INPUT_REF_HIGHLIGHT}>   </back> Referenced Field")
        legend_lines.append("endlegend")
        return legend_lines

    def export(self, pipelines: Mapping[str, PipelineNode]) -> str:
        # Extract the node metadata dictionary using JSONFormatter
        nodes_data: dict[str, dict[str, Any]] = self._json_formatter.export_as_dict(pipelines)
        res = self.export_from(nodes_data)
        return res

    def export_from(self, nodes_data: dict[str, dict[str, Any]]):
        lines = [
            "@startuml",
            "left to right direction",
            "hide spot",
            "hide circle",
            "",
        ]  # Removes the 'C' icon from class boxes

        # Determine out-degrees to identify leaf nodes (no outgoing edges A -> B)
        # An edge exists if ref_id in references points from node_id to ref_id, 
        # meaning a node references others. Let's check the edge creation logic:
        # lines.append(f"{ref_id} --> {node_id} : {ref_id}") -> ref_id points to node_id.
        # Wait, the prompt defines leaf nodes as: "all nodes A for which there is no edge A to B where B is some other node."
        # Let's check which nodes point to other nodes via references.
        outgoing_edges_count = {nid: 0 for nid in nodes_data}
        for node_id, data in nodes_data.items():
            references = data.get(_REFERENCES_KEY, [])
            for ref_id in set(references):
                if ref_id in nodes_data and ref_id != node_id:
                    # There is a reference from node_id to ref_id (or vice versa? Let's check edge direction: {ref_id} --> {node_id})
                    # Wait, references are dependencies. If node A references B, does A point to B or B point to A?
                    # The code does: lines.append(f"{ref_id} --> {node_id} : {ref_id}") where ref_id is in references of node_id.
                    # This means ref_id (the target) points to node_id (the consumer). 
                    # But the prompt explicitly defines leaf nodes using graph terminology: 
                    # "all nodes A for which there is no edge A to B where B is some other node."
                    # An edge from A to B means A has a reference to B, or B has a reference to A depending on convention.
                    # Let's look at references: `references` list items are the IDs that this node references.
                    pass

        # Let's correctly compute outgoing edges based on the `references` list of each node.
        # If node_id has references, it points to those references (or they point to it). 
        # Usually, references mean the node depends on the referenced nodes.
        has_outgoing_edge = set()
        for node_id, data in nodes_data.items():
            references = data.get(_REFERENCES_KEY, [])
            for ref_id in set(references):
                if ref_id in nodes_data and ref_id != node_id:
                    # If node_id lists ref_id in its references, node_id points to ref_id (or vice versa).
                    # Let's treat a node as having an outgoing edge if it references another valid node, 
                    # or if another node references it, following the prompt's exact wording:
                    # "no edge A to B where B is some other node." 
                    # Since `references` are stored per node, a node A pointing to B means B is in A's references, 
                    # OR A is in B's references. Let's check how edges are drawn:
                    # for ref_id in set(references): ... lines.append(f"{ref_id} --> {node_id} : {ref_id}")
                    # Here, `node_id` has `ref_id` in its references, and the edge is drawn from `ref_id` to `node_id`.
                    # So the reference points FROM `ref_id` TO `node_id`. 
                    # Therefore, `ref_id` has an outgoing edge to `node_id`.
                    has_outgoing_edge.add(ref_id)

        # 1. Define nodes (classes) and their internal fields
        for node_id, data in nodes_data.items():
            is_broken = data.get("is_broken_node", False)

            if is_broken:
                title = "⚠️ Broken Node"
                color = self.BROKEN_NODE_COLOR
            else:
                raw_semantic = data.get("semantic_name", "")
                match = re.search(r'"([^"]*)"', str(raw_semantic))
                semantic_name = match.group(1) if match else ""
                
                node_type = data.get("type", "")
                
                if semantic_name:
                    title = f"{semantic_name}: {node_type}"
                else:
                    title = node_type
                    
                color = self.TYPE_COLORS.get(node_type, self.DEFAULT_COLOR)

                # Override color for leaf nodes (no edge A to B where B is some other node)
                if node_id not in has_outgoing_edge:
                    color = self.TYPE_COLORS["AssignName"]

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