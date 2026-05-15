import re

# NOTE: You can get this structure if you generate a pipeline with
# the `pipeline_extracter`, parsing it to a string, and printing the output.
data = """
Name(16,16:7,13) "Xtrain"
	Call(14,14:9,33) "fit_transform"
		Name(14,14:26,32) "Xtrain"
			Call(11,11:31,93) "train_test_split"
				Name(11,11:72,73) "X"
					Subscript(7,7:4,27)
						Name(7,7:4,6) "df"
							Call(6,6:5,107) "read_csv"
				Name(11,11:75,76) "y"
					Subscript(9,9:4,18)
						Name(9,9:4,13) "df_labels"
							Call(8,8:12,104) "read_csv"
		Name(14,14:9,11) "ss"
			Call(13,13:5,43) "StandardScaler"

Name(19,19:25,30) "Xtest"
	Call(18,18:8,27) "transform"
		Name(18,18:21,26) "Xtest"
			Call(11,11:31,93) "train_test_split"
				Name(11,11:72,73) "X"
					Subscript(7,7:4,27)
						Name(7,7:4,6) "df"
							Call(6,6:5,107) "read_csv"
				Name(11,11:75,76) "y"
					Subscript(9,9:4,18)
						Name(9,9:4,13) "df_labels"
							Call(8,8:12,104) "read_csv"
		Name(18,18:8,10) "ss"
			Call(13,13:5,43) "StandardScaler"
"""


def generate_reverse_puml(text):
    lines = [l for l in text.split("\n") if l.strip()]
    nodes = {}  # ID -> Label
    edges = set()
    stack = []

    for line in lines:
        content = line.strip()
        # Create a safe ID
        node_id = "node_" + re.sub(r"[^a-zA-Z0-9]", "_", content)
        indent = len(line) - len(line.lstrip("\t "))

        nodes[node_id] = content

        stack = stack[:indent]
        if stack:
            parent_id = stack[-1]
            # "Other direction" logic: child points to parent
            edges.add((node_id, parent_id))

        stack.append(node_id)

    puml = [
        "@startuml",
        "' Layout settings",
        "top to bottom direction",
        "skinparam shadowing false",
        "skinparam node {",
        "  BackgroundColor White",
        "  BorderColor Black",
        "}",
    ]

    # Define Nodes
    for n_id, label in nodes.items():
        puml.append(f'rectangle "{label}" as {n_id}')

    # Define Edges (Child -up-> Parent)
    for child, parent in edges:
        puml.append(f"{child} --> {parent}")

    puml.append("@enduml")
    return "\n".join(puml)


print(generate_reverse_puml(data))
