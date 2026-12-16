"""
Tests how `PipelineExtracter` extracts the pipeline of a name: from another name that it was last assigned from (an
alias), and from its last assignment before the statement that uses it.
"""

# TODO: These are the only direct tests of `PipelineExtracter`, and they cover aliases and the statement that a name is
# extracted at only. Its other behavior is only
# tested indirectly, through S5, S2 and the metric rules: names with sub-object (e.g., column) assignments, calls and the
# parents of their arguments, subscripts, tuples and lists (`node_idx`), dicts, constants, the cache, and the
# `BrokenPipelineNode` that it returns for unsupported nodes and errors.

from textwrap import dedent

import astroid
import astroid.nodes as nodes

from dille.astroid_tools.node_to_string import node_to_string
from dille.extract_pipeline.pipeline_extracter import PipelineExtracter, PipelineNode
from tests.resources.resource_management import get_dataset_path
from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.no_rules import NO_RULES


class TestPipelineExtracterAliases(DilleCheckerTestCase):
    """
    A name that was last assigned from another name (an alias), such as `Xeval = Xtest` or `Xtest = Xtest`, holds the
    same data as the aliased name, so its pipeline is the aliased name's pipeline at the position of the alias.
    """

    RUN_SAFE = False
    TARGET_RULES = NO_RULES

    def test_extracts_pipeline_of_aliased_name_for_alias(self) -> None:
        cases = [
            # (name, steps, used name, statement that assigns the expected leaf, name of the expected leaf)
            ("aliased-name", "Xtest = scaler.transform(Xtest)\nXeval = Xtest", "Xeval", "scaler.transform", "Xtest"),
            ("self-assigned-name", "Xtest = scaler.transform(Xtest)\nXtest = Xtest", "Xtest", "scaler.transform", "Xtest"),
            (
                "alias-chain",
                "Xtest = scaler.transform(Xtest)\nXeval = Xtest\nXfinal = Xeval",
                "Xfinal",
                "scaler.transform",
                "Xtest",
            ),
            (
                "aliased-name-before-reassignment",
                "Xeval = Xtest\nXtest = scaler.transform(Xtest)",
                "Xeval",
                "train_test_split",
                "Xtest",
            ),
            ("tuple-alias", "Xfit, Xeval = Xtrain, Xtest", "Xeval", "train_test_split", "Xtest"),
            ("aliased-tuple-alias", "Xfit, Xeval = Xtrain, Xtest\nXfinal = Xeval", "Xfinal", "train_test_split", "Xtest"),
        ]
        for name, steps, used_name, leaf_statement, leaf_name in cases:
            ast = _walk_pipeline_source(self, steps=steps, used_name=used_name, name=name)
            used = _find_used_name(ast)
            expected_leaf = _find_assigned_name(ast, statement=leaf_statement, name=leaf_name)

            pipeline = PipelineExtracter(self.checker.state).extract_for(used)

            assert (
                pipeline.ast_node is expected_leaf
            ), f"{name}: expected leaf {node_to_string(expected_leaf)}, received {pipeline}"

    def test_extracts_column_assignments_of_aliased_name_once_for_alias(self) -> None:
        cases = [
            # (name, alias, used name)
            ("aliased-column-assigned-name", "Xeval = Xtest", "Xeval"),
            ("self-assigned-column-assigned-name", "Xtest = Xtest", "Xtest"),
            ("tuple-self-assigned-column-assigned-name", "Xtest, ytest = Xtest, ytest", "Xtest"),
        ]
        for name, alias, used_name in cases:
            steps = dedent(f"""
                tmp_Xtest_x1 = Xtest[['x1']]
                Xtest[['x1']] = scaler.transform(tmp_Xtest_x1)
                {alias}
                """)
            ast = _walk_pipeline_source(self, steps=steps, used_name=used_name, name=name)
            used = _find_used_name(ast)
            column_assignment = find_node(ast.body, string_match(search_string="Xtest[['x1']] = "))
            assert isinstance(
                column_assignment, nodes.Assign
            ), f"test code error: expected Assign, not {type(column_assignment)}"
            column_target = column_assignment.targets[0]

            pipeline = PipelineExtracter(self.checker.state).extract_for(used)

            column_nodes = _find_pipeline_nodes_of(pipeline, ast_node=column_target)
            assert len(column_nodes) == 1, f"{name}: expected the column assignment once, found {len(column_nodes)} times"


class TestPipelineExtracterAtStatements(DilleCheckerTestCase):
    """
    A name is extracted from its last assignment before the statement that uses it. That is the innermost statement,
    such as an assignment in the body of a loop that preprocessing doesn't unroll (e.g., a loop over the folds of a
    cross-validation splitter), and not the loop itself.
    """

    RUN_SAFE = False
    TARGET_RULES = NO_RULES

    def test_extracts_a_name_from_its_assignment_inside_a_loop(self) -> None:
        source = dedent("""
            import pandas

            data_path = "data.csv"
            X = pandas.read_csv(data_path)
            Xfold = X
            for indices in index_sets:
                Xfold = X.iloc[indices]
                used = Xfold
            """)
        ast = astroid.parse(source)
        self.walk(ast)
        used = _find_used_name(ast)
        fold_target = _find_assigned_name(ast, statement="X.iloc[indices]", name="Xfold")

        # Loop variables aren't traced, so the index of the subscript can't be extracted.
        pipeline = PipelineExtracter(self.checker.state, raise_on_exception=False).extract_for(used)

        assert pipeline.ast_node is fold_target, f"expected leaf {node_to_string(fold_target)}, received {pipeline}"

    def test_extracts_column_assignments_of_aliased_name_once_for_alias_inside_a_loop(self) -> None:
        # The column assignment precedes the alias in the same loop body, so it is part of the aliased name's pipeline.
        cases = [
            # (name, alias, used name)
            ("aliased-column-assigned-fold", "Xeval = Xfold", "Xeval"),
            ("self-assigned-column-assigned-fold", "Xfold = Xfold", "Xfold"),
            ("tuple-self-assigned-column-assigned-fold", "Xfold, yfold = Xfold, yfold", "Xfold"),
        ]
        for name, alias, used_name in cases:
            source = dedent("""
                # Test case: __NAME__

                import pandas
                import sklearn.preprocessing

                data_path = "data.csv"
                X = pandas.read_csv(data_path)
                labels_path = "labels.csv"
                y = pandas.read_csv(labels_path)
                scaler = sklearn.preprocessing.StandardScaler()
                for indices in index_sets:
                    Xfold = X.iloc[indices]
                    yfold = y.iloc[indices]
                    tmp_Xfold_x1 = Xfold[['x1']]
                    Xfold[['x1']] = scaler.fit_transform(tmp_Xfold_x1)
                    __ALIAS__
                    used = __USED_NAME__
                """)
            # NOTE: Don't replace these placeholders with f-strings. This will mess up the dedent operation.
            source = source.replace("__NAME__", name)
            source = source.replace("__ALIAS__", alias)
            source = source.replace("__USED_NAME__", used_name)
            ast = astroid.parse(source)
            self.walk(ast)
            used = _find_used_name(ast)
            column_assignment = find_node(ast.body, string_match(search_string="Xfold[['x1']] = "))
            assert isinstance(
                column_assignment, nodes.Assign
            ), f"test code error: expected Assign, not {type(column_assignment)}"
            column_target = column_assignment.targets[0]

            pipeline = PipelineExtracter(self.checker.state, raise_on_exception=False).extract_for(used)

            column_nodes = _find_pipeline_nodes_of(pipeline, ast_node=column_target)
            assert len(column_nodes) == 1, f"{name}: expected the column assignment once, found {len(column_nodes)} times"

    def test_extracts_a_name_in_a_multiline_statement_from_an_earlier_assignment(self) -> None:
        # The name on the second line follows the assignment on the first line, but the assignment uses its earlier value.
        source = dedent("""
            import pandas

            data_path = "data.csv"
            X = pandas.read_csv(data_path)
            columns = ["a"]
            X = X.drop(
                columns=columns,
                labels=X,
            )
            """)
        ast = astroid.parse(source)
        self.walk(ast)
        drop_assignment = find_node(ast.body, string_match(search_string="X.drop("))
        assert isinstance(drop_assignment, nodes.Assign), f"test code error: expected Assign, not {type(drop_assignment)}"
        assert isinstance(drop_assignment.value, nodes.Call)
        later_line_name = drop_assignment.value.keywords[1].value
        load_target = _find_assigned_name(ast, statement="pandas.read_csv", name="X")

        pipeline = PipelineExtracter(self.checker.state).extract_for(later_line_name)

        assert pipeline.ast_node is load_target, f"expected leaf {node_to_string(load_target)}, received {pipeline}"


class TestPipelineExtracterAfterPropertyRequests(DilleCheckerTestCase):
    """
    Requesting a property doesn't change the data traces, so the pipeline of a name doesn't depend on which properties the
    rules requested before. Resolving a property of a column used to add a trace for that column, which held the frame's
    assignment at that point; the pipeline of the frame then included that assignment, even after it was overwritten.
    """

    RUN_SAFE = False
    TARGET_RULES = NO_RULES

    def test_extracts_the_same_pipeline_after_a_property_of_a_column_is_requested(self) -> None:
        source = dedent(f"""
            import pandas

            data_path = r"{get_dataset_path("mixed_dataset_with_missing_values")}"
            data = pandas.read_csv(data_path)
            first = ["x1", "x2"]
            X = data[first]
            selected = X["x1"]
            second = ["x1", "x3"]
            X = data[second]
            used = X
            """)
        ast = astroid.parse(source)
        self.walk(ast)
        selection = find_node(ast.body, string_match(search_string="selected = X[")).value
        overwritten_target = _find_assigned_name(ast, statement="data[first]", name="X")
        loaded_target = _find_assigned_name(ast, statement="pandas.read_csv", name="data")

        self.checker.state.property_resolver.get_property(node=selection, property="hasna", column_name="x1")
        pipeline = PipelineExtracter(self.checker.state).extract_for(_find_used_name(ast))

        assert _find_pipeline_nodes_of(pipeline, ast_node=overwritten_target) == list()
        assert len(_find_pipeline_nodes_of(pipeline, ast_node=loaded_target)) == 1


class TestPipelineExtracterWithColumnAttributes(DilleCheckerTestCase):
    """A column that is assigned as an attribute (e.g., `data.x1 = ...`) is part of the frame's pipeline, like a subscript."""

    RUN_SAFE = False
    TARGET_RULES = NO_RULES

    def test_extracts_a_column_assigned_as_an_attribute(self) -> None:
        # Whether an attribute is a column depends on the frame's columns, so the script loads a dataset.
        source = dedent(f"""
            import pandas

            data_path = r"{get_dataset_path("mixed_dataset_with_missing_values")}"
            data = pandas.read_csv(data_path)
            fill_value = 0
            selected = data["x1"]
            data.x1 = selected.fillna(fill_value)
            used = data
            """)
        ast = astroid.parse(source)
        self.walk(ast)
        column_target = find_node(ast.body, string_match(search_string="data.x1 = ")).targets[0]

        pipeline = PipelineExtracter(self.checker.state).extract_for(_find_used_name(ast))

        assert len(_find_pipeline_nodes_of(pipeline, ast_node=column_target)) == 1


def _walk_pipeline_source(test_case: DilleCheckerTestCase, *, steps: str, used_name: str, name: str) -> nodes.Module:
    """
    Walks the script through the checker and returns the walked AST, so the
    returned nodes are the ones that the data tracer refers to. The script is
    written in the canonical form that preprocessing produces.
    """
    source = dedent("""
        # Test case: __NAME__

        import pandas
        import sklearn.model_selection
        import sklearn.preprocessing

        data_path = "data.csv"
        data = pandas.read_csv(data_path)
        labels_path = "labels.csv"
        labels = pandas.read_csv(labels_path)
        X = data[["x1", "x2"]]
        y = labels["y"]
        train_size = 0.8
        random_state = 42
        Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(
            X, y, train_size=train_size, random_state=random_state
        )
        scaler = sklearn.preprocessing.StandardScaler()
        Xtrain = scaler.fit_transform(Xtrain)
        __STEPS__
        used = __USED_NAME__
        """)
    # NOTE: Don't replace these placeholders with f-strings. This will mess up the dedent operation.
    source = source.replace("__NAME__", name)
    source = source.replace("__STEPS__", steps)
    source = source.replace("__USED_NAME__", used_name)
    ast = astroid.parse(source, apply_transforms=True)
    test_case.walk(ast)
    return ast


def _find_used_name(ast: nodes.Module) -> nodes.Name:
    """Returns the name on the right-hand side of the script's last statement, or of the last statement in a final loop."""
    last_statement = ast.body[-1]
    if isinstance(last_statement, nodes.For):
        last_statement = last_statement.body[-1]
    assert isinstance(last_statement, nodes.Assign), f"test code error: expected Assign, not {type(last_statement)}"
    used = last_statement.value
    assert isinstance(used, nodes.Name), f"test code error: expected Name, not {type(used)}"
    return used


def _find_pipeline_nodes_of(pipeline: PipelineNode, *, ast_node: nodes.NodeNG) -> list[PipelineNode]:
    """Returns the distinct nodes of `pipeline` that represent `ast_node`."""
    found_nodes = list()
    visited = set()
    to_visit = [pipeline]
    while len(to_visit) > 0:
        current = to_visit.pop()
        if id(current) in visited:
            continue
        visited.add(id(current))
        if current.ast_node is ast_node:
            found_nodes.append(current)
        to_visit.extend(current.parents)
    return found_nodes


def _find_assigned_name(ast: nodes.Module, *, statement: str, name: str) -> nodes.AssignName:
    """Returns the target with the given name of the first assignment that contains `statement`."""
    assignment = find_node(ast.body, string_match(statement))
    assert isinstance(assignment, nodes.Assign), f"test code error: expected Assign, not {type(assignment)}"
    target = assignment.targets[0]
    candidates = target.elts if isinstance(target, nodes.Tuple) else [target]
    assigned_names = [
        candidate for candidate in candidates if isinstance(candidate, nodes.AssignName) and candidate.name == name
    ]
    assert len(assigned_names) == 1, f"test code error: expected one target named {name}, found {len(assigned_names)}"
    assigned_name = assigned_names[0]
    return assigned_name
