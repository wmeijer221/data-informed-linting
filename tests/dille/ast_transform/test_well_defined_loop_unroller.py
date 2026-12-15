"""
Specifies how the `WellDefinedLoopUnroller` transformation assigns the loop variable back to the names of the elements
that the unrolled body changes through it (#180).
"""

import ast
from pathlib import Path
from textwrap import dedent, indent

import astor

from dille.ast_transformation.steps.well_defined_loop_unroller import WellDefinedLoopUnroller
from dille.ast_transformation.transform import preprocess_pycode


def _transform(source: str) -> str:
    tree = ast.parse(source)
    transformed_tree = WellDefinedLoopUnroller().visit(tree)
    transformed_code = astor.to_source(transformed_tree)
    return transformed_code


def _loop_over_df(body: str) -> str:
    """Builds a loop that runs `body` once, with `d` bound to `df`."""
    source = "for d in [df]:\n" + indent(dedent(body), "    ")
    return source


class TestWellDefinedLoopUnrollerWriteBack:
    """
    The unrolled body changes each element through a generated loop variable, which is assigned back to the element's
    name after the iteration, so that the name sees the changes.
    """

    def test_writes_back_each_element_after_its_iteration(self) -> None:
        source = dedent("""\
            for d in [df_train, df_test]:
                d['a'] = d['a'].fillna(0)
            """)

        transformed_code = _transform(source)

        assert transformed_code == dedent("""\
            _dil_wdl_d_0 = df_train
            _dil_wdl_d_0['a'] = _dil_wdl_d_0['a'].fillna(0)
            df_train = _dil_wdl_d_0
            _dil_wdl_d_0 = df_test
            _dil_wdl_d_0['a'] = _dil_wdl_d_0['a'].fillna(0)
            df_test = _dil_wdl_d_0
            """)

    def test_writes_back_every_change_through_the_loop_variable(self) -> None:
        # Each case is a body and the body as unrolled.
        cases = [
            # Assignments and deletions of the element's items and attributes.
            ("d['a'] = 0\n", "_dil_wdl_d_0['a'] = 0\n"),
            ("d['a'] += 1\n", "_dil_wdl_d_0['a'] += 1\n"),
            ("del d['a']\n", "del _dil_wdl_d_0['a']\n"),
            ("d.columns = columns\n", "_dil_wdl_d_0.columns = columns\n"),
            ("d.loc[0, 'a'] = 0\n", "_dil_wdl_d_0.loc[0, 'a'] = 0\n"),
            # Method calls, which may change the element.
            ("d.fillna(0, inplace=True)\n", "_dil_wdl_d_0.fillna(0, inplace=True)\n"),
            ("d['a'].fillna(0, inplace=True)\n", "_dil_wdl_d_0['a'].fillna(0, inplace=True)\n"),
            ("d.fit(X, y)\n", "_dil_wdl_d_0.fit(X, y)\n"),
            # Changes in nested statements.
            ("if c:\n    d['a'] = 0\n", "if c:\n    _dil_wdl_d_0['a'] = 0\n"),
            (
                "for column in ['a', 'b']:\n    d[column] = 0\n",
                "_dil_wdl_column_1 = 'a'\n_dil_wdl_d_0[_dil_wdl_column_1] = 0\n"
                "_dil_wdl_column_1 = 'b'\n_dil_wdl_d_0[_dil_wdl_column_1] = 0\n",
            ),
        ]
        for body, unrolled_body in cases:
            transformed_code = _transform(_loop_over_df(body))

            assert transformed_code == "_dil_wdl_d_0 = df\n" + unrolled_body + "df = _dil_wdl_d_0\n", body

    def test_leaves_elements_that_are_not_changed_through_the_loop_variable(self) -> None:
        # Writing back a name that doesn't need it can break the canonical form (e.g., for an imported class, whose name
        # the import expansion leaves as it is once it's rebound).
        bodies = [
            "print(d)\n",
            "x = d['a']\n",
            "x = d.shape\n",
            "model = d()\n",
            "frames.append(d)\n",
        ]
        for body in bodies:
            transformed_code = _transform(_loop_over_df(body))

            assert "df = _dil_wdl_d_0" not in transformed_code, body

    def test_leaves_elements_that_are_not_names(self) -> None:
        # No name refers to the same object as these elements.
        sources = [
            "for d in [df.copy()]:\n    d['a'] = 0\n",
            "for d in [df['a']]:\n    d.fillna(0, inplace=True)\n",
            "for d in [frames.train]:\n    d['a'] = 0\n",
            "for d in [[a, b]]:\n    d.append(c)\n",
            # The element is the tuple that `zip` yields.
            "xs = [df]\nys = [labels]\nfor pair in zip(xs, ys):\n    pair[0]['a'] = 0\n",
        ]
        for source in sources:
            transformed_code = _transform(source)

            assert "= _dil_wdl_" not in transformed_code, source


class TestWellDefinedLoopUnrollerWriteBackBeforeRebinding:
    """
    The loop variable refers to the element until the body rebinds it (e.g., `d = d.dropna()`, which doesn't change the
    element), or rebinds the element's name. The changes made before then are written back before the rebinding.
    """

    def test_writes_back_before_the_statement_that_rebinds_the_loop_variable(self) -> None:
        # Each case is a body and the body as unrolled.
        cases = [
            (
                "d['a'] = 0\nd = d.dropna()\nd['b'] = 0\n",
                "_dil_wdl_d_0['a'] = 0\ndf = _dil_wdl_d_0\n_dil_wdl_d_0 = _dil_wdl_d_0.dropna()\n_dil_wdl_d_0['b'] = 0\n",
            ),
            (
                "d['a'] = 0\nd += 1\n",
                "_dil_wdl_d_0['a'] = 0\ndf = _dil_wdl_d_0\n_dil_wdl_d_0 += 1\n",
            ),
            # The rebinding may not happen, but it's only known that the loop variable refers to the element before it.
            (
                "d['a'] = 0\nif c:\n    d = d.dropna()\n",
                "_dil_wdl_d_0['a'] = 0\ndf = _dil_wdl_d_0\nif c:\n    _dil_wdl_d_0 = _dil_wdl_d_0.dropna()\n",
            ),
            (
                "d['a'] = 0\ndf = load()\n",
                "_dil_wdl_d_0['a'] = 0\ndf = _dil_wdl_d_0\ndf = load()\n",
            ),
        ]
        for body, unrolled_body in cases:
            transformed_code = _transform(_loop_over_df(body))

            assert transformed_code == "_dil_wdl_d_0 = df\n" + unrolled_body, body

    def test_leaves_elements_that_are_changed_after_the_rebinding_only(self) -> None:
        bodies = [
            "d = d.dropna()\n",
            "d = d.copy()\nd['a'] = 0\n",
            "d += 1\n",
            "df = load()\nd['a'] = 0\n",
        ]
        for body in bodies:
            transformed_code = _transform(_loop_over_df(body))

            assert "df = _dil_wdl_d_0" not in transformed_code, body

    def test_writes_back_each_element_before_the_rebinding_of_its_own_name(self) -> None:
        source = dedent("""\
            for d in [df_train, df_test]:
                d['a'] = 0
                df_train = load()
            """)

        transformed_code = _transform(source)

        assert transformed_code == dedent("""\
            _dil_wdl_d_0 = df_train
            _dil_wdl_d_0['a'] = 0
            df_train = _dil_wdl_d_0
            df_train = load()
            _dil_wdl_d_0 = df_test
            _dil_wdl_d_0['a'] = 0
            df_train = load()
            df_test = _dil_wdl_d_0
            """)

    def test_writes_back_inplace_calls_that_are_made_explicit(self, tmp_path: Path) -> None:
        # The in-place call changes the element, while what it becomes, an assignment of the loop variable, rebinds it.
        # Loops are unrolled before in-place calls are made explicit, so the in-place call is still seen as a change.
        source = dedent("""\
            for d in [df_train, df_test]:
                d.dropna(inplace=True)
            """)

        transformed_code, _ = preprocess_pycode(source, tmp_path)

        assert transformed_code == dedent("""\
            _dil_wdl_d_0 = df_train
            _dil_wdl_d_0 = _dil_wdl_d_0.dropna()
            df_train = _dil_wdl_d_0
            _dil_wdl_d_0 = df_test
            _dil_wdl_d_0 = _dil_wdl_d_0.dropna()
            df_test = _dil_wdl_d_0
            """)


class TestWellDefinedLoopUnrollerWriteBackInLoopShapes:
    """The elements are written back in every loop shape that is unrolled, for each part of the loop's target."""

    def test_writes_back_the_elements_of_every_loop_shape(self) -> None:
        # Each case is a loop over the elements `df_train` and `df_test` and the name that `d` is unrolled to, which
        # comes after the name of the target's first part.
        loops = dict(
            name_bound_to_a_sequence=("frames = [df_train, df_test]\nfor d in frames:\n", "_dil_wdl_d_0"),
            dict_values=("frames = {'train': df_train, 'test': df_test}\nfor d in frames.values():\n", "_dil_wdl_d_0"),
            dict_items=("frames = {'train': df_train, 'test': df_test}\nfor name, d in frames.items():\n", "_dil_wdl_d_1"),
            enumerate=("frames = [df_train, df_test]\nfor i, d in enumerate(frames):\n", "_dil_wdl_d_1"),
            zip=(
                "names = ['train', 'test']\nframes = [df_train, df_test]\nfor name, d in zip(names, frames):\n",
                "_dil_wdl_d_1",
            ),
        )
        for shape, (loop, loop_variable) in loops.items():
            source = loop + "    d['a'] = 0\n"

            transformed_code = _transform(source)

            write_backs = [line for line in transformed_code.splitlines() if line.startswith("df_")]
            assert write_backs == [f"df_train = {loop_variable}", f"df_test = {loop_variable}"], shape

    def test_writes_back_only_the_elements_that_are_changed(self) -> None:
        source = dedent("""\
            features = [X_train, X_test]
            labels = [y_train, y_test]
            for X, y in zip(features, labels):
                X['a'] = X['a'].fillna(0)
                print(y)
            """)

        transformed_code = _transform(source)

        assert transformed_code == dedent("""\
            features = [X_train, X_test]
            labels = [y_train, y_test]
            _dil_wdl_X_0 = X_train
            _dil_wdl_y_1 = y_train
            _dil_wdl_X_0['a'] = _dil_wdl_X_0['a'].fillna(0)
            print(_dil_wdl_y_1)
            X_train = _dil_wdl_X_0
            _dil_wdl_X_0 = X_test
            _dil_wdl_y_1 = y_test
            _dil_wdl_X_0['a'] = _dil_wdl_X_0['a'].fillna(0)
            print(_dil_wdl_y_1)
            X_test = _dil_wdl_X_0
            """)
