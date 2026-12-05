"""
Specifications for the first expanded guarantee groups.

Most tests walk a script whose final call is `LogisticRegression.fit`. A test-only
rule records the arguments of that call, after which the test resolves properties
of those arguments and compares them with values calculated by the real libraries.
The scripts are written in the normalized form consumed by ``walk_script``.
"""

from collections.abc import Callable
from pathlib import Path
from textwrap import dedent
from typing import Any, Optional

import astroid.nodes as nodes
import imblearn.combine
import imblearn.over_sampling
import numpy
import pandas
import pytest
import sklearn.decomposition
import sklearn.impute
import sklearn.preprocessing

from dille.ast_transformation.transform import preprocess_pycode
from dille.guarantees.calculator import GuaranteeCalculatorError
from dille.guarantees.decorators import GuaranteeCalculationError, GuaranteePreconditionError
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.non_derivable_guarantee import GuaranteeNotDerivableError
from dille.rules.decorators import rule
from dille.rules.evaluator import RuleEvaluationContext
from tests.resources.resource_management import get_dataset_path
from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import RegexMessageTest, assert_adds_messages, assert_not_adds_any_messages

_FIT_ENDPOINT = "sklearn.linear_model.LogisticRegression.fit"
_MISSING_FEATURES_RULE_PREFIX = "LR-0106"
_IMPUTED_CORRELATION_GUARANTEE_PREFIX = "SI-0005"
_IMPUTATION_ENDPOINT = "sklearn.impute.SimpleImputer.fit_transform"
_COLUMNS = ["x1", "x2", "x97"]

_FIT_ARGUMENTS: dict[str, nodes.NodeNG] = dict()


@rule(rule_id="TEST-GUARANTEE-OBSERVE", api_endpoint=_FIT_ENDPOINT, tags=["test"])
def observe_fit_arguments(context: RuleEvaluationContext) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    _FIT_ARGUMENTS["X"] = kwargs.get(keyword="X")
    _FIT_ARGUMENTS["y"] = kwargs.get(keyword="y")
    # This rule only records the arguments; the tests make the assertions.
    return True


def _script(body: str, **datasets: str) -> str:
    """Prefixes the body with the imports and with `pandas.read_csv` calls for each `name=dataset_key`."""
    header = dedent("""
        import imblearn.combine
        import imblearn.over_sampling
        import numpy
        import pandas
        import sklearn.decomposition
        import sklearn.impute
        import sklearn.linear_model
        import sklearn.preprocessing
        """)
    loads = "".join(f'{name} = pandas.read_csv(r"{get_dataset_path(key)}")\n' for name, key in datasets.items())
    footer = dedent("""
        model = sklearn.linear_model.LogisticRegression()
        _ = model.fit(X, y)
        """)
    source = header + loads + dedent(body) + footer
    return source


def _load(dataset_key: str) -> pandas.DataFrame:
    data = pandas.read_csv(get_dataset_path(dataset_key))
    return data


def _assert_caused_by[TError: BaseException](resolve: Callable[[], Any], error_type: type[TError]) -> TError:
    """
    Asserts that resolving a property raises a `GuaranteeCalculatorError` caused by `error_type`, which may be wrapped
    by further errors (e.g., by `GuaranteeCalculationError` when a regular calculator raises it).
    """
    with pytest.raises(GuaranteeCalculatorError) as raised:
        resolve()
    causes = list()
    cause = raised.value.__cause__
    while cause is not None:
        causes.append(cause)
        cause = cause.__cause__
    matches = [cause for cause in causes if isinstance(cause, error_type)]
    assert len(matches) > 0, f"Expected a {error_type.__name__} among the causes, received {causes!r}"
    return matches[0]


class _FitArgumentTestCase(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = ["TEST-GUARANTEE-OBSERVE"]
    TEST_RULES = [observe_fit_arguments]

    def fit_property(self, parameter: str, property_name: str, column_name: Optional[str] = None) -> Any:
        prop = self.checker.state.property_resolver.get_property(
            node=_FIT_ARGUMENTS[parameter], property=property_name, column_name=column_name
        )
        return prop

    def input_property(self, property_name: str, column_name: Optional[str] = None) -> Any:
        """Resolves a property of the `self` argument of the call that assigned the fitted `X`."""
        call = self.checker.state.data_tracer.resolve_to_assigned_value_node(_FIT_ARGUMENTS["X"])
        input_node = self.checker.state.node_kwarg_resolver.get(call).get(keyword="self")
        prop = self.checker.state.property_resolver.get_property(
            node=input_node, property=property_name, column_name=column_name
        )
        return prop


class TestSimpleImputerGuarantee(_FitArgumentTestCase):
    def test_removes_missing_values_and_preserves_structure(self):
        source = _script(
            """
            X = data[["x0", "x1", "x2"]]
            y = labels["y"]
            imputer = sklearn.impute.SimpleImputer(strategy="mean")
            X = imputer.fit_transform(X)
            """,
            data="numeric_dataset_with_missing_values",
            labels="binary_labels",
        )
        self.walk_script(source)
        assert self.fit_property("X", "hasna", "x1") is False
        assert self.fit_property("X", "row_count") == 10000
        assert self.fit_property("X", "column_count") == 3
        assert self.fit_property("X", "dtype", "x1") == "float64"

    def test_rejects_structure_with_missing_indicator(self):
        source = _script(
            """
            X = data[["x0", "x1", "x2"]]
            y = labels["y"]
            imputer = sklearn.impute.SimpleImputer(add_indicator=True)
            X = imputer.fit_transform(X)
            """,
            data="numeric_dataset_with_missing_values",
            labels="binary_labels",
        )
        self.walk_script(source)
        assert self.fit_property("X", "hasna", "x1") is False
        with pytest.raises(GuaranteeCalculatorError):
            self.fit_property("X", "column_count")

    def _walk_imputation_with_empty_feature(self, arguments: str) -> None:
        source = _script(
            f"""
            X = data[["x1", "x3"]]
            X = X.reindex(columns=["x1", "empty", "x3"])
            y = labels["y"]
            imputer = sklearn.impute.SimpleImputer({arguments})
            X = imputer.fit_transform(X)
            """,
            data="mixed_dataset_with_missing_values",
            labels="binary_labels",
        )
        self.walk_script(source)

    def test_does_not_implement_dropping_empty_features(self):
        self._walk_imputation_with_empty_feature('strategy="mean"')
        for property_name in ["columns", "column_count", "shape"]:
            error = _assert_caused_by(lambda: self.fit_property("X", property_name), GuaranteeNotImplementedError)
            assert "empty during fitting" in str(error), property_name

    def test_keeps_empty_features_that_are_not_dropped(self):
        data = _load("mixed_dataset_with_missing_values")[["x1", "x3"]]
        data = data.reindex(columns=["x1", "empty", "x3"])
        for arguments, keywords in [
            ("keep_empty_features=True", dict(keep_empty_features=True)),
            ('strategy="constant"', dict(strategy="constant")),
        ]:
            self._walk_imputation_with_empty_feature(arguments)
            expected_shape = sklearn.impute.SimpleImputer(**keywords).fit_transform(data).shape
            assert self.fit_property("X", "columns") == ["x1", "empty", "x3"], arguments
            assert self.fit_property("X", "shape") == expected_shape, arguments

    def _walk_imputation(self, columns: list[str], arguments: str = 'strategy="mean"') -> None:
        source = _script(
            f"""
            X = data[{columns!r}]
            y = labels["y"]
            imputer = sklearn.impute.SimpleImputer({arguments})
            X = imputer.fit_transform(X)
            """,
            data="numeric_dataset_with_missing_values",
            labels="binary_labels",
        )
        self.walk_script(source)

    def test_correlation_is_not_derivable_when_missing_values_are_imputed(self):
        self._walk_imputation(["x1", "x2"])
        for column in ["x1", "x2"]:
            with pytest.raises(GuaranteeCalculatorError) as raised:
                self.fit_property("X", "spearman", column)
            cause = raised.value.__cause__
            assert isinstance(cause, GuaranteeNotDerivableError), column
            assert cause.guarantee_id.startswith(f"{_IMPUTED_CORRELATION_GUARANTEE_PREFIX}-"), column
            assert cause.api_endpoint == _IMPUTATION_ENDPOINT, column

    def test_correlation_is_not_derivable_with_constant_fill_value(self):
        self._walk_imputation(["x1", "x2"], 'strategy="constant", fill_value=0')
        with pytest.raises(GuaranteeCalculatorError) as raised:
            self.fit_property("X", "spearman", "x2")
        assert isinstance(raised.value.__cause__, GuaranteeNotDerivableError)

    @pytest.mark.parametrize(
        ("columns", "arguments"),
        [
            # The input contains no missing values.
            (["x2", "x3"], 'strategy="mean"'),
            # The placeholder marks entries that the `hasna` property does not detect.
            (["x1", "x2"], "missing_values=0"),
        ],
    )
    def test_correlation_is_not_claimed_non_derivable_without_imputing_missing_values(self, columns: list[str], arguments: str):
        self._walk_imputation(columns, arguments)
        with pytest.raises(GuaranteeCalculatorError) as raised:
            self.fit_property("X", "spearman", "x2")
        # No guarantee applies yet, which differs from one that can never exist.
        cause = raised.value.__cause__
        assert isinstance(cause, ValueError)
        assert "found 0 (candidates: none)" in str(cause)

    @pytest.mark.parametrize(
        "arguments",
        ["missing_values=numpy.nan", "missing_values=-1", 'strategy="constant", fill_value=numpy.nan'],
    )
    def test_correlation_is_not_claimed_non_derivable_with_unresolved_arguments(self, arguments: str):
        self._walk_imputation(["x1", "x2"], arguments)
        with pytest.raises(GuaranteeCalculatorError) as raised:
            self.fit_property("X", "spearman", "x2")
        # Only constant literals are resolved, so the precondition fails rather than claiming non-derivability.
        assert isinstance(raised.value.__cause__, GuaranteePreconditionError)


class TestMissingDataRuleThroughTransformers(DilleCheckerTestCase):
    """End-to-end checks of how transformer guarantees affect an existing missing-data rule."""

    RUN_SAFE = False
    TARGET_RULES = [_MISSING_FEATURES_RULE_PREFIX]

    def test_allows_imputed_features(self):
        source = _script(
            """
            X = data[["x0", "x1", "x2"]]
            y = labels["y"]
            imputer = sklearn.impute.SimpleImputer()
            X = imputer.fit_transform(X)
            """,
            data="numeric_dataset_with_missing_values",
            labels="binary_labels",
        )
        self.walk_script(source)
        assert_not_adds_any_messages(self)

    def test_reports_missing_values_after_scaling(self):
        for scaler in ["StandardScaler", "RobustScaler", "MaxAbsScaler"]:
            source = _script(
                f"""
                X = data[["x0", "x1", "x2"]]
                y = labels["y"]
                scaler = sklearn.preprocessing.{scaler}()
                _ = scaler.fit(X)
                X = scaler.transform(X)
                """,
                data="numeric_dataset_with_missing_values",
                labels="binary_labels",
            )
            ast = self.walk_script(source)
            fit = find_node(ast.body, is_included_filter=string_match("model.fit"))
            assert_adds_messages(self, RegexMessageTest.from_node(f"{_MISSING_FEATURES_RULE_PREFIX}.*", fit.value))


class TestScalerGuarantees(_FitArgumentTestCase):
    """Scalers are fitted and applied to datasets with different distributions."""

    def _walk_scaler(self, scaler: str) -> None:
        source = _script(
            f"""
            X_fit = fit_data[["x1", "x2", "x97"]]
            X_eval = eval_data[["x1", "x2", "x97"]]
            y = labels["y"]
            scaler = sklearn.preprocessing.{scaler}()
            _ = scaler.fit(X_fit)
            X = scaler.transform(X_eval)
            """,
            fit_data="numeric_uniform_dataset",
            eval_data="numeric_unequally_scaled_dataset",
            labels="binary_labels",
        )
        self.walk_script(source)

    def _expected(self, scaler: Any) -> pandas.DataFrame:
        fitted = scaler.fit(_load("numeric_uniform_dataset")[_COLUMNS])
        scaled = fitted.transform(_load("numeric_unequally_scaled_dataset")[_COLUMNS])
        expected = pandas.DataFrame(scaled, columns=_COLUMNS)
        return expected

    def test_calculates_robust_scaler_statistics(self):
        self._walk_scaler("RobustScaler")
        expected = self._expected(sklearn.preprocessing.RobustScaler())
        for column in _COLUMNS:
            for property_name, value in self._statistics(expected[column]).items():
                assert self.fit_property("X", property_name, column) == pytest.approx(value), (column, property_name)
            assert self.fit_property("X", "dtype", column) == "float64"
        with pytest.raises(GuaranteeCalculatorError):
            self.fit_property("X", "l2_norm", "x1")

    def test_calculates_max_abs_scaler_statistics(self):
        self._walk_scaler("MaxAbsScaler")
        expected = self._expected(sklearn.preprocessing.MaxAbsScaler())
        for column in _COLUMNS:
            statistics = self._statistics(expected[column])
            statistics["l2_norm"] = numpy.linalg.norm(expected[column])
            for property_name, value in statistics.items():
                assert self.fit_property("X", property_name, column) == pytest.approx(value), (column, property_name)

    def test_preserves_correlations(self):
        for scaler in ["RobustScaler", "MaxAbsScaler"]:
            self._walk_scaler(scaler)
            scaled = self.fit_property("X", "spearman", "x1")
            unscaled = self.checker.state.property_resolver.get_property(
                node=self._eval_input(), property="spearman", column_name="x1"
            )
            assert scaled == unscaled

    def _eval_input(self) -> nodes.NodeNG:
        call = self.checker.state.data_tracer.resolve_to_assigned_value_node(_FIT_ARGUMENTS["X"])
        kwargs = self.checker.state.node_kwarg_resolver.get(call)
        eval_input = kwargs.get(keyword="X")
        return eval_input

    @staticmethod
    def _statistics(series: pandas.Series) -> dict[str, float]:
        statistics = dict(
            mean=series.mean(),
            median=series.median(),
            q25=series.quantile(0.25),
            q75=series.quantile(0.75),
            std=series.std(),
            variance=series.var(),
            min=series.min(),
            max=series.max(),
        )
        return statistics


class TestRandomOverSamplerGuarantee(_FitArgumentTestCase):
    def _walk_sampler(self, strategy: str, labels: str = "imbalanced_binary_labels") -> None:
        source = _script(
            f"""
            X = data[["x1", "x2", "x97"]]
            y = labels["y"]
            sampler = imblearn.over_sampling.RandomOverSampler(sampling_strategy={strategy})
            X, y = sampler.fit_resample(X, y)
            """,
            data="numeric_uniform_dataset",
            labels=labels,
        )
        self.walk_script(source)

    def test_calculates_resampled_counts_of_string_labels(self):
        labels = _load("imbalanced_string_labels")["y"]
        features = _load("numeric_uniform_dataset")[["x1", "x2", "x97"]]
        strategy = {"no": 9000, "yes": 4000}
        self._walk_sampler('{"no": 9000, "yes": 4000}', labels="imbalanced_string_labels")
        sampler = imblearn.over_sampling.RandomOverSampler(sampling_strategy=strategy, random_state=0)
        _, resampled_labels = sampler.fit_resample(features, labels)
        value_counts = self.fit_property("y", "value_counts", "y")
        assert value_counts == resampled_labels.value_counts().to_dict()
        assert self.fit_property("y", "row_count") == len(resampled_labels)

    def test_calculates_resampled_counts(self):
        labels = _load("imbalanced_binary_labels")["y"]
        features = _load("numeric_uniform_dataset")[["x1", "x2", "x97"]]
        strategies = [
            ('"auto"', "auto"),
            ('"minority"', "minority"),
            ("0.55", 0.55),
            ("{0: 9000, 1: 4000}", {0: 9000, 1: 4000}),
        ]
        for strategy_source, strategy in strategies:
            self._walk_sampler(strategy_source)
            sampler = imblearn.over_sampling.RandomOverSampler(sampling_strategy=strategy, random_state=0)
            _, resampled_labels = sampler.fit_resample(features, labels)
            expected_counts = resampled_labels.value_counts()
            assert self.fit_property("X", "row_count") == len(resampled_labels), strategy
            assert self.fit_property("X", "shape") == (len(resampled_labels), 3), strategy
            assert self.fit_property("y", "row_count") == len(resampled_labels), strategy
            value_counts = self.fit_property("y", "value_counts", "y")
            assert value_counts == expected_counts.to_dict(), strategy
            assert self.fit_property("y", "nunique", "y") == 2, strategy

    def test_rejects_unknown_feature_statistics(self):
        self._walk_sampler('"auto"')
        with pytest.raises(GuaranteeCalculatorError):
            self.fit_property("X", "mean", "x1")

    def test_propagates_feature_statistics(self):
        # Design decision (sampling): the statistics of `X` are inherited as if nothing was sampled.
        self._walk_sampler('"auto"')
        features = _load("numeric_uniform_dataset")[["x1", "x2", "x97"]]
        assert self.fit_property("X", "value_counts", "x1") == features["x1"].value_counts().to_dict()
        spearman = self.fit_property("X", "spearman", "x1")
        assert spearman["x2"] == pytest.approx(features["x1"].corr(features["x2"], method="spearman"))


class TestConcatenationGuarantees(_FitArgumentTestCase):
    def _walk_concatenation(self, concatenation: str) -> None:
        body = dedent("""
            X1 = data[["x1", "x2"]]
            X2 = data[["x2", "x3"]]
            X3 = data[["x4", "x5"]]
            X4 = data[["x6"]]
            y = labels["y"]
            """)
        source = _script(
            body + concatenation + "\n",
            data="numeric_uniform_dataset",
            labels="binary_labels",
        )
        self.walk_script(source)

    def test_calculates_pandas_concat_structure(self):
        frames = [pandas.DataFrame(columns=["x1", "x2"]), pandas.DataFrame(columns=["x2", "x3"])]
        cases = [
            ("axis=0", dict(axis=0)),
            ('axis="index", join="inner"', dict(axis="index", join="inner")),
            ("sort=True", dict(sort=True)),
        ]
        for arguments, keyword_arguments in cases:
            self._walk_concatenation(f"X = pandas.concat([X1, X2], {arguments})")
            expected = pandas.concat(frames, **keyword_arguments)
            assert self.fit_property("X", "columns") == list(expected.columns), arguments
            assert self.fit_property("X", "row_count") == 20000, arguments
            assert self.fit_property("X", "shape") == (20000, len(expected.columns)), arguments

    def test_calculates_structure_of_columnwise_pandas_concat_of_aligned_frames(self):
        # The inputs have the same index (`index_lineage`), so the rows are aligned one to one.
        self._walk_concatenation('X = pandas.concat([X1, X3], axis="columns")')
        assert self.fit_property("X", "columns") == ["x1", "x2", "x4", "x5"]
        assert self.fit_property("X", "column_count") == 4
        assert self.fit_property("X", "row_count") == 10000
        assert self.fit_property("X", "shape") == (10000, 4)

    def test_rejects_row_count_of_columnwise_pandas_concat_of_unrelated_frames(self):
        self._walk_concatenation('X1 = X1.sample(n=100, replace=True)\nX = pandas.concat([X1, X3], axis="columns")')
        for property_name in ["row_count", "shape"]:
            cause = _assert_caused_by(lambda: self.fit_property("X", property_name), GuaranteeNotDerivableError)
            assert cause.guarantee_id == "PD-0021", property_name

    def test_calculates_value_counts_of_rowwise_pandas_concat(self):
        data = _load("numeric_uniform_dataset")
        frames = [data[["x1", "x2"]], data[["x2", "x3"]]]
        for arguments, keyword_arguments in [("", dict()), (', join="inner"', dict(join="inner"))]:
            self._walk_concatenation(f"X = pandas.concat([X1, X2]{arguments})")
            expected = pandas.concat(frames, **keyword_arguments)
            assert self.fit_property("X", "is_nd_array") is False
            for column in expected.columns:
                assert self.fit_property("X", "value_counts", column) == expected[column].value_counts().to_dict(), column
                assert self.fit_property("X", "nunique", column) == expected[column].nunique(), column

    def test_calculates_value_counts_of_columnwise_outer_pandas_concat(self):
        data = _load("numeric_uniform_dataset")
        self._walk_concatenation("X = pandas.concat([X1, X3], axis=1)")
        for column in ["x1", "x5"]:
            assert self.fit_property("X", "value_counts", column) == data[column].value_counts().to_dict(), column
            assert self.fit_property("X", "nunique", column) == data[column].nunique(), column

        # With `ignore_index`, pandas labels the columns by position.
        self._walk_concatenation("X = pandas.concat([X1, X3], axis=1, ignore_index=True)")
        expected = pandas.concat([data[["x1", "x2"]], data[["x4", "x5"]]], axis=1, ignore_index=True)
        assert self.fit_property("X", "columns") == list(expected.columns)
        assert self.fit_property("X", "value_counts", 2) == expected[2].value_counts().to_dict()

    def test_calculates_statistics_of_columnwise_inner_pandas_concat_of_aligned_frames(self):
        data = _load("numeric_uniform_dataset")
        self._walk_concatenation('X = pandas.concat([X1, X3], axis=1, join="inner")')
        assert self.fit_property("X", "value_counts", "x1") == data["x1"].value_counts().to_dict()
        assert self.fit_property("X", "nunique", "x1") == data["x1"].nunique()
        assert self.fit_property("X", "mean", "x1") == pytest.approx(data["x1"].mean())

    def test_statistics_of_columnwise_inner_pandas_concat_of_unrelated_frames_are_not_derivable(self):
        self._walk_concatenation('X3 = X3.sample(n=100)\nX = pandas.concat([X1, X3], axis=1, join="inner")')
        for property_name in ["value_counts", "nunique", "mean"]:
            cause = _assert_caused_by(lambda: self.fit_property("X", property_name, "x1"), GuaranteeNotDerivableError)
            assert cause.guarantee_id == "PD-0020", property_name

    def test_calculates_columns_and_column_properties_of_numpy_hstack(self):
        data = _load("numeric_uniform_dataset")
        self._walk_concatenation("X = numpy.hstack([X1, X3])")
        assert self.fit_property("X", "columns") == ["x1", "x2", "x4", "x5"]
        assert self.fit_property("X", "is_nd_array") is True
        for column in ["x1", "x5"]:
            assert self.fit_property("X", "mean", column) == pytest.approx(data[column].mean()), column
            assert self.fit_property("X", "value_counts", column) == data[column].value_counts().to_dict(), column
        cause = _assert_caused_by(lambda: self.fit_property("X", "spearman", "x1"), GuaranteeNotDerivableError)
        assert cause.guarantee_id == "NA-0006"

    def test_rejects_ambiguous_columns_of_numpy_hstack(self):
        self._walk_concatenation("X = numpy.hstack([X1, X2])")
        assert self.fit_property("X", "columns") == ["x1", "x2", "x2", "x3"]
        _assert_caused_by(lambda: self.fit_property("X", "mean", "x2"), GuaranteeNotImplementedError)
        # One-dimensional inputs are joined into one long array.
        self._walk_concatenation('S = data["x7"]\nX = numpy.hstack([S, S])')
        _assert_caused_by(lambda: self.fit_property("X", "columns"), GuaranteeNotImplementedError)

    def test_rejects_columns_of_columnwise_pandas_concat_with_duplicate_labels(self):
        self._walk_concatenation('X = pandas.concat([X1, X2], axis="columns")')
        with pytest.raises(GuaranteeCalculatorError):
            self.fit_property("X", "columns")

    def test_rejects_pandas_concat_of_series(self):
        self._walk_concatenation('S = data["x7"]\nX = pandas.concat([X1, S])')
        with pytest.raises(GuaranteeCalculatorError):
            self.fit_property("X", "columns")

    def test_calculates_numpy_concatenation_shapes(self):
        cases = {
            "numpy.concatenate([A1, A2])": (20000, 2),
            "numpy.concatenate([A1, A2], axis=1)": (10000, 4),
            "numpy.concatenate([A1, A2], axis=None)": (40000,),
            "numpy.vstack([A1, A2])": (20000, 2),
            "numpy.hstack([A1, A2])": (10000, 4),
        }
        for concatenation, expected_shape in cases.items():
            self._walk_concatenation(f"A1 = numpy.array(X1)\nA2 = numpy.array(X2)\nX = {concatenation}")
            assert self.fit_property("X", "shape") == expected_shape, concatenation
            assert self.fit_property("X", "row_count") == expected_shape[0], concatenation

    def test_rejects_numpy_concatenation_with_mismatched_shapes(self):
        self._walk_concatenation("A1 = numpy.array(X1)\nA4 = numpy.array(X4)\nX = numpy.concatenate([A1, A4])")
        with pytest.raises(GuaranteeCalculatorError):
            self.fit_property("X", "shape")


class TestFillnaGuarantees(_FitArgumentTestCase):
    def _walk_fillna(self, columns: list[str], arguments: str, dataset: str = "numeric_dataset_with_missing_values") -> None:
        source = _script(
            f"""
            X = data[{columns!r}]
            y = labels["y"]
            X = X.fillna({arguments})
            """,
            data=dataset,
            labels="binary_labels",
        )
        self.walk_script(source)

    def test_keeps_the_row_count(self):
        self._walk_fillna(["x1", "x2"], "100.0")
        assert self.fit_property("X", "row_count") == len(_load("numeric_dataset_with_missing_values"))

    def test_calculates_filled_statistics_without_changing_the_input(self):
        self._walk_fillna(["x1", "x2"], "100.0")
        original = _load("numeric_dataset_with_missing_values")["x1"]
        filled = original.fillna(100.0)
        assert self.fit_property("X", "value_counts", "x1") == filled.value_counts().to_dict()
        assert self.fit_property("X", "nunique", "x1") == filled.nunique()
        assert self.fit_property("X", "l2_norm", "x1") == pytest.approx(numpy.linalg.norm(filled))
        assert self.fit_property("X", "min", "x1") == filled.min()
        assert self.fit_property("X", "max", "x1") == filled.max()
        assert self.fit_property("X", "hasna", "x1") is False
        assert self.input_property("value_counts", "x1") == original.value_counts().to_dict()

    def test_calculates_filled_categorical_counts(self):
        self._walk_fillna(["color", "size"], '"unknown"', dataset="mixed_dataset_with_missing_values")
        filled = _load("mixed_dataset_with_missing_values")["color"].fillna("unknown")
        assert self.fit_property("X", "nunique", "color") == filled.nunique()
        assert self.fit_property("X", "value_counts", "color") == filled.value_counts().to_dict()
        assert self.fit_property("X", "hasna", "color") is False
        with pytest.raises(GuaranteeCalculatorError):
            self.fit_property("X", "min", "color")

    def test_rejects_missingness_with_fill_limit(self):
        self._walk_fillna(["x1", "x2"], "100.0, limit=1")
        with pytest.raises(GuaranteeCalculatorError):
            self.fit_property("X", "hasna", "x1")
        assert self.fit_property("X", "hasna", "x2") is False

    def test_calculates_filled_moments(self):
        self._walk_fillna(["x1", "x2"], "100.0")
        filled = _load("numeric_dataset_with_missing_values")["x1"].fillna(100.0)
        assert self.fit_property("X", "mean", "x1") == pytest.approx(filled.mean())
        assert self.fit_property("X", "variance", "x1") == pytest.approx(filled.var())
        assert self.fit_property("X", "std", "x1") == pytest.approx(filled.std())

    def test_rejects_moments_with_fill_limit(self):
        self._walk_fillna(["x1", "x2"], "100.0, limit=1")
        with pytest.raises(GuaranteeCalculatorError):
            self.fit_property("X", "mean", "x1")

    def test_correlation_is_not_derivable_when_another_column_is_filled(self):
        self._walk_fillna(["x1", "x2"], "100.0")
        with pytest.raises(GuaranteeCalculatorError) as raised:
            self.fit_property("X", "spearman", "x2")
        cause = raised.value.__cause__
        assert isinstance(cause, GuaranteeNotDerivableError)
        assert cause.guarantee_id.startswith("DF-0013-")

    def test_preserves_correlation_without_missing_values(self):
        self._walk_fillna(["x2", "x3"], "100.0")
        expected = _load("numeric_dataset_with_missing_values")
        correlation = self.fit_property("X", "spearman", "x2")
        assert correlation["x3"] == pytest.approx(expected["x2"].corr(expected["x3"], method="spearman"))


class TestGetDummiesGuarantees(_FitArgumentTestCase):
    def _walk_get_dummies(self, body: str) -> None:
        source = _script(
            'y = labels["y"]\n' + body + "\n",
            data="mixed_dataset_with_missing_values",
            labels="binary_labels",
        )
        self.walk_script(source)

    def test_calculates_result_structure(self):
        cases = [
            ("X = pandas.get_dummies(data)", dict()),
            ('encoded = ["size", "color"]\nX = pandas.get_dummies(data, columns=encoded)', dict(columns=["size", "color"])),
            ("X = pandas.get_dummies(data, dummy_na=True, drop_first=True)", dict(dummy_na=True, drop_first=True)),
            ('X = pandas.get_dummies(data, prefix="p")', dict(prefix="p")),
            (
                'prefixes = ["c", "s"]\nX = pandas.get_dummies(data, prefix=prefixes, prefix_sep=":")',
                dict(prefix=["c", "s"], prefix_sep=":"),
            ),
        ]
        data = _load("mixed_dataset_with_missing_values")
        for body, keyword_arguments in cases:
            self._walk_get_dummies(body)
            expected = pandas.get_dummies(data, **keyword_arguments)
            assert self.fit_property("X", "columns") == list(expected.columns), body
            assert self.fit_property("X", "column_count") == expected.shape[1], body
            assert self.fit_property("X", "row_count") == expected.shape[0], body
            assert self.fit_property("X", "shape") == expected.shape, body

    def test_calculates_indicator_and_passthrough_statistics(self):
        cases = [
            ("X = pandas.get_dummies(data, dummy_na=True)", dict(dummy_na=True)),
            ('X = pandas.get_dummies(data, dtype="float64")', dict(dtype="float64")),
        ]
        data = _load("mixed_dataset_with_missing_values")
        for body, keyword_arguments in cases:
            self._walk_get_dummies(body)
            expected = pandas.get_dummies(data, **keyword_arguments)
            for column in expected.columns:
                if column in data.columns:
                    continue
                indicator = expected[column]
                numeric_indicator = indicator.astype(float)
                statistics = dict(
                    mean=numeric_indicator.mean(),
                    variance=numeric_indicator.var(),
                    std=numeric_indicator.std(),
                    l2_norm=numpy.linalg.norm(numeric_indicator),
                    min=indicator.min(),
                    max=indicator.max(),
                    nunique=indicator.nunique(),
                    hasna=False,
                    dtype=str(indicator.dtype),
                )
                for property_name, value in statistics.items():
                    assert self.fit_property("X", property_name, column) == pytest.approx(value), (body, column, property_name)
            assert self.fit_property("X", "hasna", "x1") is True, body
            assert self.fit_property("X", "dtype", "x1") == "float64", body
            assert self.fit_property("X", "mean", "x1") == pytest.approx(data["x1"].mean()), body

    def test_calculates_correlations_of_a_single_encoded_column(self):
        cases = [
            ("X = pandas.get_dummies(X_color, dummy_na=True)", dict(dummy_na=True)),
            ("X = pandas.get_dummies(X_color, drop_first=True)", dict(drop_first=True)),
        ]
        color = _load("mixed_dataset_with_missing_values")[["color"]]
        for body, keyword_arguments in cases:
            self._walk_get_dummies('X_color = data[["color"]]\n' + body)
            expected = pandas.get_dummies(color, **keyword_arguments)
            for method in ["pearson", "spearman", "kendall"]:
                expected_correlations = expected.corr(method=method)
                for column in expected.columns:
                    correlation = self.fit_property("X", method, column)
                    assert correlation == pytest.approx(expected_correlations[column].to_dict()), (body, method, column)

    def test_correlations_with_columns_of_other_sources_are_not_derivable(self):
        self._walk_get_dummies("X = pandas.get_dummies(data)")
        for column in ["color_red", "x1"]:
            with pytest.raises(GuaranteeCalculatorError) as raised:
                self.fit_property("X", "spearman", column)
            # The error is raised by a regular calculator, which wraps it as a calculation error.
            calculation_error = raised.value.__cause__
            assert isinstance(calculation_error, GuaranteeCalculationError), column
            assert isinstance(calculation_error.__cause__, GuaranteeNotDerivableError), column

    def test_calculates_value_counts_of_indicator_and_passthrough_columns(self):
        cases = [
            ("X = pandas.get_dummies(data, dummy_na=True)", dict(dummy_na=True)),
            ('X = pandas.get_dummies(data, dtype="int64")', dict(dtype="int64")),
            ('X = pandas.get_dummies(data, dtype="float64")', dict(dtype="float64")),
        ]
        data = _load("mixed_dataset_with_missing_values")
        for body, keyword_arguments in cases:
            self._walk_get_dummies(body)
            expected = pandas.get_dummies(data, **keyword_arguments)
            for column in expected.columns:
                expected_value_counts = expected[column].value_counts().to_dict()
                value_counts = self.fit_property("X", "value_counts", column)
                assert value_counts == expected_value_counts, (body, column)
                assert [type(value) for value in value_counts] == [type(value) for value in expected_value_counts], column

    @pytest.mark.parametrize(
        ("body", "keyword_arguments"),
        [
            ("X = pandas.get_dummies(color)", dict()),
            ('X = pandas.get_dummies(color, prefix="c", prefix_sep=":")', dict(prefix="c", prefix_sep=":")),
            ('X = pandas.get_dummies(color, columns=["ignored"], drop_first=True)', dict(columns=["ignored"], drop_first=True)),
        ],
    )
    def test_calculates_result_of_series(self, body: str, keyword_arguments: dict[str, Any]):
        # Unlike the columns of a DataFrame, a Series is labelled by its values alone unless a prefix is given.
        self._walk_get_dummies('color = data["color"]\n' + body)
        color = _load("mixed_dataset_with_missing_values")["color"]
        expected = pandas.get_dummies(color, **keyword_arguments)
        assert self.fit_property("X", "columns") == list(expected.columns)
        assert self.fit_property("X", "shape") == expected.shape
        for column in expected.columns:
            assert self.fit_property("X", "value_counts", column) == expected[column].value_counts().to_dict(), column
            assert self.fit_property("X", "mean", column) == pytest.approx(expected[column].mean()), column

    def test_encodes_numeric_series(self):
        # A numeric column of a DataFrame is passed through, but a numeric Series is encoded.
        self._walk_get_dummies('size = data["x3"]\nX = pandas.get_dummies(size)')
        size = _load("mixed_dataset_with_missing_values")["x3"]
        assert self.fit_property("X", "columns") == list(pandas.get_dummies(size).columns)

    def test_rejects_missing_value_indicator_of_series_without_prefix(self):
        # pandas labels this indicator NaN, which cannot be requested.
        self._walk_get_dummies('color = data["color"]\nX = pandas.get_dummies(color, dummy_na=True)')
        _assert_caused_by(lambda: self.fit_property("X", "columns"), GuaranteeNotImplementedError)


class TestDropnaGuarantees(_FitArgumentTestCase):
    def _walk_dropna(self, columns: list[str], body: str) -> None:
        source = _script(
            f'X = data[{columns!r}]\ny = labels["y"]\n' + body + "\n",
            data="mixed_dataset_with_missing_values",
            labels="binary_labels",
        )
        self.walk_script(source)

    def test_calculates_rows_and_statistics_with_one_missing_column(self):
        self._walk_dropna(["x1", "x3", "size"], "X = X.dropna()")
        expected = _load("mixed_dataset_with_missing_values")[["x1", "x3", "size"]].dropna()
        assert self.fit_property("X", "row_count") == len(expected)
        assert self.fit_property("X", "shape") == expected.shape
        assert self.fit_property("X", "columns") == list(expected.columns)
        assert self.fit_property("X", "hasna", "x1") is False
        assert self.fit_property("X", "hasna", "x3") is False
        assert self.fit_property("X", "value_counts", "x1") == expected["x1"].value_counts().to_dict()
        assert self.fit_property("X", "nunique", "x1") == expected["x1"].nunique()
        assert self.fit_property("X", "variance", "x1") == pytest.approx(expected["x1"].var())
        correlation = self.fit_property("X", "spearman", "x1")
        assert correlation["x3"] == pytest.approx(expected["x1"].corr(expected["x3"], method="spearman"))
        for column, property_name in [("x3", "variance"), ("size", "value_counts")]:
            with pytest.raises(GuaranteeCalculatorError):
                self.fit_property("X", property_name, column)

    def test_rejects_rows_with_several_missing_columns(self):
        self._walk_dropna(["x1", "x2", "x3"], "X = X.dropna()")
        assert self.fit_property("X", "columns") == ["x1", "x2", "x3"]
        assert self.fit_property("X", "hasna", "x2") is False
        for property_name, column in [("row_count", None), ("shape", None), ("variance", "x1"), ("nunique", "x3")]:
            with pytest.raises(GuaranteeCalculatorError):
                self.fit_property("X", property_name, column)

    def test_considers_only_the_subset(self):
        self._walk_dropna(["x1", "x3"], 'subset = ["x3"]\nX = X.dropna(subset=subset)')
        original = _load("mixed_dataset_with_missing_values")
        assert self.fit_property("X", "row_count") == len(original)
        assert self.fit_property("X", "hasna", "x1") is True
        assert self.fit_property("X", "variance", "x1") == pytest.approx(original["x1"].var())

        self._walk_dropna(["x1", "x2"], 'subset = ["x1"]\nX = X.dropna(subset=subset)')
        assert self.fit_property("X", "row_count") == original["x1"].notna().sum()
        assert self.fit_property("X", "hasna", "x1") is False
        with pytest.raises(GuaranteeCalculatorError):
            self.fit_property("X", "hasna", "x2")

    def test_rejects_unsupported_configurations(self):
        for arguments in ['how="all"', "thresh=1", "axis=1"]:
            self._walk_dropna(["x1", "x3"], f"X = X.dropna({arguments})")
            with pytest.raises(GuaranteeCalculatorError):
                self.fit_property("X", "row_count")


class TestDropGuarantees(_FitArgumentTestCase):
    _COLUMNS = ["x1", "x2", "x3", "color"]

    def _walk_drop(self, body: str) -> None:
        source = _script(
            f'y = labels["y"]\nX = data[{self._COLUMNS!r}]\n' + body + "\n",
            data="mixed_dataset_with_missing_values",
            labels="binary_labels",
        )
        self.walk_script(source)

    def _expected(self) -> pandas.DataFrame:
        expected = _load("mixed_dataset_with_missing_values")[self._COLUMNS]
        return expected

    @pytest.mark.parametrize(
        "body",
        [
            'X = X.drop(columns="x2")',
            'X = X.drop(columns=["x2"])',
            'dropped = ["x2"]\nX = X.drop(columns=dropped)',
            'X = X.drop("x2", axis=1)',
            'X = X.drop(["x2"], axis="columns")',
            'X = X.drop(labels=["x2"], axis=1)',
        ],
    )
    def test_calculates_columns_of_every_call_form(self, body: str):
        # Regression test: each of these call forms used to report `x2` as still present, or to raise.
        self._walk_drop(body)
        assert self.fit_property("X", "columns") == ["x1", "x3", "color"]
        assert self.fit_property("X", "column_count") == 3

    @pytest.mark.parametrize(
        "body",
        ['X.drop(columns="x2", inplace=True)', 'X = X.drop(columns=["x2"])', 'X = X.drop(["x2"], axis=1)'],
    )
    def test_calculates_columns_after_the_analysis_preprocessing(self, body: str, tmp_path: Path):
        # The analysis first rewrites in-place calls into assignments and moves every argument into a variable.
        source = _script(
            f'y = labels["y"]\nX = data[{self._COLUMNS!r}]\n' + body + "\n",
            data="mixed_dataset_with_missing_values",
            labels="binary_labels",
        )
        preprocessed_source, _ = preprocess_pycode(source, tmp_path)
        self.walk_script(preprocessed_source)
        assert self.fit_property("X", "columns") == ["x1", "x3", "color"]

    def test_inherits_the_properties_of_the_remaining_columns(self):
        self._walk_drop('X = X.drop("x2", axis=1)')
        expected = self._expected().drop("x2", axis=1)
        assert self.fit_property("X", "row_count") == len(expected)
        assert self.fit_property("X", "shape") == expected.shape
        assert self.fit_property("X", "is_nd_array") is False
        assert self.fit_property("X", "dtype", "x1") == "float64"
        assert self.fit_property("X", "hasna", "x1") is True
        assert self.fit_property("X", "hasna", "x3") is False
        assert self.fit_property("X", "nunique", "x3") == expected["x3"].nunique()
        assert self.fit_property("X", "value_counts", "color") == expected["color"].value_counts().to_dict()
        assert self.fit_property("X", "mean", "x3") == pytest.approx(expected["x3"].mean())
        correlation = self.fit_property("X", "spearman", "x3")
        # The dropped column no longer appears among the correlations.
        assert set(correlation) == {"x1", "x3", "color"}
        assert correlation["x1"] == pytest.approx(expected["x3"].corr(expected["x1"], method="spearman"))

    def test_rejects_dropped_and_absent_columns(self):
        self._walk_drop('X = X.drop(columns="x2")')
        for property_name in ["dtype", "hasna", "mean", "spearman"]:
            _assert_caused_by(lambda: self.fit_property("X", property_name, "x2"), KeyError)
        self._walk_drop('X = X.drop(columns="absent")')
        _assert_caused_by(lambda: self.fit_property("X", "columns"), KeyError)
        self._walk_drop('X = X.drop(columns="absent", errors="ignore")')
        assert self.fit_property("X", "columns") == self._COLUMNS

    @pytest.mark.parametrize(
        "body",
        [
            "X = X.drop(index=[0, 1])",
            "X = X.drop([0, 1])",
            'rows = X[X["x3"] > 0].index\nX = X.drop(rows)',
            'X = X.drop(index=[0], columns=["x2"])',
        ],
    )
    def test_properties_that_depend_on_the_removed_rows_are_not_derivable(self, body: str):
        self._walk_drop(body)
        expected_columns = [column for column in self._COLUMNS if column != "x2" or "columns=" not in body]
        assert self.fit_property("X", "columns") == expected_columns
        assert self.fit_property("X", "dtype", "x3") == "float64"
        # Removing rows cannot introduce missing values.
        assert self.fit_property("X", "hasna", "x3") is False
        for property_name, column in [("mean", "x3"), ("spearman", "x3")]:
            cause = _assert_caused_by(lambda: self.fit_property("X", property_name, column), GuaranteeNotDerivableError)
            assert cause.guarantee_id.startswith("DF-0015-"), property_name
        # The number of rows that literal index entries remove is known, as the frame has a unique index (`index_lineage`);
        # how many rows a mask selects is not.
        if "rows" in body:
            cause = _assert_caused_by(lambda: self.fit_property("X", "row_count"), GuaranteeNotDerivableError)
            assert cause.guarantee_id.startswith("SUB-0006"), cause.guarantee_id
            return
        expected = self._expected().drop(index=[0, 1] if "[0, 1]" in body else [0])
        assert self.fit_property("X", "row_count") == len(expected)
        assert self.fit_property("X", "shape") == (len(expected), len(expected_columns))
        cause = _assert_caused_by(lambda: self.fit_property("X", "hasna", "x1"), GuaranteeNotDerivableError)
        assert cause.guarantee_id.startswith("DF-0016-")

    def test_vif_is_not_derivable(self):
        self._walk_drop('X = X.drop(columns="x2")')
        cause = _assert_caused_by(lambda: self.fit_property("X", "vif", "x3"), GuaranteeNotDerivableError)
        assert cause.guarantee_id.startswith("DF-0017-")

    @pytest.mark.parametrize(
        ("body", "error_type"),
        [
            # Resolving labels that are computed at runtime would amount to executing the analyzed program.
            ('X = X.drop(columns=[column for column in X.columns if column != "x1"])', TypeError),
            ('X = X.drop(columns="x2", level=0)', GuaranteeNotImplementedError),
        ],
    )
    def test_rejects_unresolved_configurations(self, body: str, error_type: type[BaseException]):
        self._walk_drop(body)
        _assert_caused_by(lambda: self.fit_property("X", "columns"), error_type)


class TestDataFrameConstructorGuarantees(_FitArgumentTestCase):
    def _walk_constructor(self, body: str) -> None:
        source = _script(
            'y = labels["y"]\nX = data[["x1", "x2", "x3"]]\n' + body + "\n",
            data="mixed_dataset_with_missing_values",
            labels="binary_labels",
        )
        self.walk_script(source)

    def test_inherits_the_properties_of_a_dataframe(self):
        self._walk_constructor("X = pandas.DataFrame(X)")
        expected = _load("mixed_dataset_with_missing_values")[["x1", "x2", "x3"]]
        assert self.fit_property("X", "columns") == list(expected.columns)
        assert self.fit_property("X", "column_count") == 3
        assert self.fit_property("X", "shape") == expected.shape
        assert self.fit_property("X", "is_nd_array") is False
        assert self.fit_property("X", "hasna", "x1") is True
        assert self.fit_property("X", "mean", "x3") == pytest.approx(expected["x3"].mean())

    def test_selects_the_columns_of_a_dataframe_by_label(self):
        self._walk_constructor('X = pandas.DataFrame(X, columns=["x3", "x1"])')
        data = _load("mixed_dataset_with_missing_values")
        expected = pandas.DataFrame(data[["x1", "x2", "x3"]], columns=["x3", "x1"])
        assert self.fit_property("X", "columns") == ["x3", "x1"]
        assert self.fit_property("X", "shape") == expected.shape
        assert self.fit_property("X", "mean", "x3") == pytest.approx(expected["x3"].mean())
        assert self.fit_property("X", "hasna", "x1") is True
        correlation = self.fit_property("X", "spearman", "x3")
        assert list(correlation) == ["x3", "x1"]
        assert correlation["x1"] == pytest.approx(expected["x3"].corr(expected["x1"], method="spearman"))

    def test_relabels_the_columns_of_an_array_by_position(self):
        self._walk_constructor('Z = numpy.array(X)\nX = pandas.DataFrame(Z, columns=["a", "b", "c"])')
        data = _load("mixed_dataset_with_missing_values")
        expected = pandas.DataFrame(numpy.array(data[["x1", "x2", "x3"]]), columns=["a", "b", "c"])
        assert self.fit_property("X", "columns") == ["a", "b", "c"]
        assert self.fit_property("X", "mean", "c") == pytest.approx(expected["c"].mean())
        assert self.fit_property("X", "hasna", "a") is True
        assert self.fit_property("X", "hasna", "c") is False
        assert list(self.fit_property("X", "spearman", "c")) == ["a", "b", "c"]

    def test_keeps_the_columns_of_a_transformed_array_with_its_index(self):
        # A common idiom; the array inherits the labels of `X`, so `columns=X.columns` keeps them.
        self._walk_constructor(
            "scaler = sklearn.preprocessing.StandardScaler()\n"
            "Z = scaler.fit_transform(X)\n"
            "X = pandas.DataFrame(Z, columns=X.columns, index=X.index)"
        )
        assert self.fit_property("X", "columns") == ["x1", "x2", "x3"]
        assert self.fit_property("X", "row_count") == 10000
        assert self.fit_property("X", "hasna", "x1") is True
        assert self.fit_property("X", "hasna", "x3") is False

    def test_calculates_the_columns_of_a_dict_literal(self):
        self._walk_constructor('X = pandas.DataFrame({"a": [1, 2], "b": [3, 4]})')
        assert self.fit_property("X", "columns") == ["a", "b"]
        assert self.fit_property("X", "column_count") == 2
        _assert_caused_by(lambda: self.fit_property("X", "row_count"), GuaranteeNotImplementedError)

    def test_rows_reindexed_by_label_are_not_derivable(self):
        self._walk_constructor("X = pandas.DataFrame(X, index=X.index)")
        assert self.fit_property("X", "columns") == ["x1", "x2", "x3"]
        cause = _assert_caused_by(lambda: self.fit_property("X", "row_count"), GuaranteeNotDerivableError)
        assert cause.guarantee_id.startswith("DF-0019-")

    @pytest.mark.parametrize(
        ("body", "column"),
        [
            ('X = pandas.DataFrame(X, columns=["x3", "new"])', "new"),
            ('X = pandas.DataFrame(X, dtype="float32")', "x3"),
        ],
    )
    def test_rejects_unsupported_configurations(self, body: str, column: str):
        self._walk_constructor(body)
        _assert_caused_by(lambda: self.fit_property("X", "mean", column), GuaranteeNotImplementedError)


class TestRenameGuarantees(_FitArgumentTestCase):
    def _walk_rename(self, body: str) -> None:
        source = _script(
            'y = labels["y"]\nX = data[["x1", "x2", "x3"]]\n' + body + "\n",
            data="mixed_dataset_with_missing_values",
            labels="binary_labels",
        )
        self.walk_script(source)

    def test_inherits_the_properties_of_renamed_columns(self):
        data = _load("mixed_dataset_with_missing_values")[["x1", "x2", "x3"]]
        for body in ['X = X.rename(columns={"x1": "a"})', 'mapping = {"x1": "a"}\nX = X.rename(mapping, axis=1)']:
            self._walk_rename(body)
            expected = data.rename(columns={"x1": "a"})
            assert self.fit_property("X", "columns") == ["a", "x2", "x3"], body
            assert self.fit_property("X", "shape") == expected.shape, body
            assert self.fit_property("X", "hasna", "a") is True, body
            assert self.fit_property("X", "nunique", "a") == expected["a"].nunique(), body
            assert self.fit_property("X", "value_counts", "a") == expected["a"].value_counts().to_dict(), body
            correlation = self.fit_property("X", "spearman", "x3")
            assert list(correlation) == ["a", "x2", "x3"], body
            assert correlation["a"] == pytest.approx(expected["x3"].corr(expected["a"], method="spearman")), body
            _assert_caused_by(lambda: self.fit_property("X", "mean", "x1"), KeyError)

    def test_swaps_columns(self):
        self._walk_rename('X = X.rename(columns={"x1": "x3", "x3": "x1"})')
        data = _load("mixed_dataset_with_missing_values")
        assert self.fit_property("X", "columns") == ["x3", "x2", "x1"]
        assert self.fit_property("X", "mean", "x1") == pytest.approx(data["x3"].mean())
        assert self.fit_property("X", "hasna", "x3") is True

    def test_renaming_the_index_keeps_the_columns(self):
        self._walk_rename('X = X.rename({0: "first"})')
        assert self.fit_property("X", "columns") == ["x1", "x2", "x3"]
        assert self.fit_property("X", "mean", "x3") == pytest.approx(_load("mixed_dataset_with_missing_values")["x3"].mean())

    @pytest.mark.parametrize(
        ("body", "property_name", "column", "error_type"),
        [
            ("X = X.rename(columns=str.upper)", "columns", None, TypeError),
            ('X = X.rename(columns={"x1": "x2"})', "mean", "x2", ValueError),
            ('X = X.rename(columns={"absent": "a"}, errors="raise")', "columns", None, KeyError),
        ],
    )
    def test_rejects_unsupported_configurations(
        self, body: str, property_name: str, column: Optional[str], error_type: type[BaseException]
    ):
        self._walk_rename(body)
        _assert_caused_by(lambda: self.fit_property("X", property_name, column), error_type)


class TestDropDuplicatesGuarantees(_FitArgumentTestCase):
    def _walk_drop_duplicates(self, arguments: str) -> None:
        source = _script(
            f'y = labels["y"]\nX = data[["x3", "color"]]\nX = X.drop_duplicates({arguments})\n',
            data="mixed_dataset_with_missing_values",
            labels="binary_labels",
        )
        self.walk_script(source)

    def test_keeps_the_schema(self):
        self._walk_drop_duplicates("")
        assert self.fit_property("X", "columns") == ["x3", "color"]
        assert self.fit_property("X", "column_count") == 2
        assert self.fit_property("X", "dtype", "color") == "object"

    @pytest.mark.parametrize("arguments", ["", 'subset=["x3", "color"]', 'subset=["x3", "color"], keep=False'])
    def test_rows_compared_on_several_columns_are_not_derivable(self, arguments: str):
        self._walk_drop_duplicates(arguments)
        for property_name in ["row_count", "shape"]:
            cause = _assert_caused_by(lambda: self.fit_property("X", property_name), GuaranteeNotDerivableError)
            assert cause.guarantee_id.startswith("DF-0022-"), property_name

    def test_rows_compared_on_one_column_are_not_implemented_yet(self):
        self._walk_drop_duplicates('subset="color"')
        _assert_caused_by(lambda: self.fit_property("X", "row_count"), GuaranteeNotImplementedError)
        _assert_caused_by(lambda: self.fit_property("X", "nunique", "color"), GuaranteeNotImplementedError)


class TestSmoteennGuarantees(_FitArgumentTestCase):
    def _walk_sampler(self) -> None:
        source = _script(
            """
            X = data[["x1", "x2", "x97"]]
            y = labels["y"]
            sampler = imblearn.combine.SMOTEENN()
            X, y = sampler.fit_resample(X, y)
            """,
            data="numeric_uniform_dataset",
            labels="imbalanced_binary_labels",
        )
        self.walk_script(source)

    def test_keeps_the_structure_of_its_inputs(self):
        self._walk_sampler()
        data = _load("numeric_uniform_dataset")[["x1", "x2", "x97"]]
        labels = _load("imbalanced_binary_labels")["y"]
        resampled, resampled_labels = imblearn.combine.SMOTEENN(random_state=0).fit_resample(data, labels)
        assert self.fit_property("X", "columns") == list(resampled.columns)
        assert self.fit_property("X", "column_count") == resampled.shape[1]
        assert self.fit_property("X", "dtype", "x1") == str(resampled["x1"].dtype)
        assert self.fit_property("X", "is_nd_array") is False
        assert self.fit_property("X", "hasna", "x1") is False
        assert self.fit_property("y", "hasna", "y") is bool(resampled_labels.isna().any())

    def test_counts_and_statistics_are_not_derivable(self):
        self._walk_sampler()
        for parameter, property_name, column in [("X", "row_count", None), ("X", "mean", "x1"), ("y", "value_counts", "y")]:
            cause = _assert_caused_by(lambda: self.fit_property(parameter, property_name, column), GuaranteeNotDerivableError)
            assert cause.guarantee_id == "SMEN-0003", property_name


class TestReadExcelGuarantee(_FitArgumentTestCase):
    def test_is_not_implemented(self):
        source = _script('X = pandas.read_excel("data.xlsx")\ny = labels["y"]\n', labels="binary_labels")
        self.walk_script(source)
        _assert_caused_by(lambda: self.fit_property("X", "columns"), GuaranteeNotImplementedError)


class TestPcaGuarantees(_FitArgumentTestCase):
    def _walk_pca(self, arguments: str, transformation: str = "X = pca.fit_transform(X)") -> None:
        body = (
            'X = data[["x1", "x2", "x3", "x4"]]\n'
            'X_other = data[["x5", "x6", "x7", "x8"]]\n'
            'y = labels["y"]\n'
            f"pca = sklearn.decomposition.PCA({arguments})\n"
            f"{transformation}\n"
        )
        source = _script(body, data="numeric_uniform_dataset", labels="binary_labels")
        self.walk_script(source)

    @pytest.mark.parametrize(
        ("arguments", "keyword_arguments"),
        [("n_components=2", dict(n_components=2)), ("", dict()), ('svd_solver="arpack"', dict(svd_solver="arpack"))],
    )
    def test_calculates_the_components(self, arguments: str, keyword_arguments: dict[str, Any]):
        self._walk_pca(arguments)
        data = _load("numeric_uniform_dataset")[["x1", "x2", "x3", "x4"]]
        pca = sklearn.decomposition.PCA(**keyword_arguments)
        components = pca.fit_transform(data)
        assert self.fit_property("X", "columns") == list(pca.get_feature_names_out())
        assert self.fit_property("X", "column_count") == components.shape[1]
        assert self.fit_property("X", "shape") == components.shape
        assert self.fit_property("X", "row_count") == components.shape[0]
        assert self.fit_property("X", "hasna", "pca0") is False
        assert self.fit_property("X", "dtype", "pca0") == str(components.dtype)
        assert self.fit_property("X", "is_nd_array") is True
        assert self.fit_property("X", "mean", "pca0") == pytest.approx(components[:, 0].mean(), abs=1e-9)
        assert self.fit_property("X", "sum", "pca1") == pytest.approx(components[:, 1].sum(), abs=1e-6)

    def test_centers_only_the_fitted_data(self):
        self._walk_pca("n_components=2", "pca.fit(X)\nX = pca.transform(X)")
        assert self.fit_property("X", "mean", "pca0") == 0.0
        self._walk_pca("n_components=2", "pca.fit(X)\nX = pca.transform(X_other)")
        cause = _assert_caused_by(lambda: self.fit_property("X", "mean", "pca0"), GuaranteeNotDerivableError)
        assert cause.guarantee_id.startswith("PCA-0006-")

    def test_component_statistics_are_not_derivable(self):
        self._walk_pca("n_components=2")
        for property_name in ["variance", "min", "nunique", "spearman"]:
            cause = _assert_caused_by(lambda: self.fit_property("X", property_name, "pca0"), GuaranteeNotDerivableError)
            assert cause.guarantee_id.startswith("PCA-0007-"), property_name

    @pytest.mark.parametrize("arguments", ["n_components=0.9", 'n_components="mle"'])
    def test_dynamic_component_counts_are_not_derivable(self, arguments: str):
        self._walk_pca(arguments)
        cause = _assert_caused_by(lambda: self.fit_property("X", "columns"), GuaranteeNotDerivableError)
        assert cause.guarantee_id.startswith("PCA-0002-")


class TestColumnTraceability(_FitArgumentTestCase):
    """
    Columns keep the labels of their source when arrays are stacked or relabelled, so the properties of a column that is
    imputed on its own are never confused with those of the other columns. Only `x1` is imputed; `x2` keeps its missing
    values, and `x3` has none.
    """

    def _walk_imputation(self, body: str) -> None:
        source = _script(
            'y = labels["y"]\nX = data[["x1", "x2", "x3"]]\nimputer = sklearn.impute.SimpleImputer(strategy="mean")\n'
            + body
            + "\n",
            data="mixed_dataset_with_missing_values",
            labels="binary_labels",
        )
        self.walk_script(source)

    def _imputed_x1(self) -> pandas.DataFrame:
        """Calculates the result of the walked script with the real libraries, with `x1` imputed."""
        data = _load("mixed_dataset_with_missing_values")[["x1", "x2", "x3"]]
        stacked = numpy.hstack([sklearn.impute.SimpleImputer(strategy="mean").fit_transform(data[["x1"]]), data[["x2", "x3"]]])
        return pandas.DataFrame(stacked, columns=["x1", "x2", "x3"])

    def _assert_traces(self, expected: pandas.DataFrame, *, imputed_column: str) -> None:
        assert self.fit_property("X", "columns") == list(expected.columns)
        for column in expected.columns:
            assert self.fit_property("X", "hasna", column) is bool(expected[column].isna().any()), column
            if column != imputed_column:
                # SimpleImputer has no guarantee for the mean, so it is only checked for the other columns.
                assert self.fit_property("X", "mean", column) == pytest.approx(expected[column].mean()), column

    @pytest.mark.xfail(
        strict=True,
        reason=(
            "Existing tracing gap (also on the original branch): a property request on a frame with a column name resolves "
            "through the last assignment of the whole frame, and ignores the column traces of `X[...] = ...`"
        ),
    )
    def test_traces_an_imputed_column_assigned_back_into_the_frame(self):
        self._walk_imputation('X[["x1"]] = imputer.fit_transform(X[["x1"]])')
        self._assert_traces(self._imputed_x1(), imputed_column="x1")

    def test_traces_stacked_columns(self):
        self._walk_imputation(
            'imputed = imputer.fit_transform(X[["x1"]])\nrest = X[["x2", "x3"]]\nX = numpy.hstack([imputed, rest])'
        )
        self._assert_traces(self._imputed_x1(), imputed_column="x1")

    def test_traces_stacked_columns_through_a_dataframe_without_labels(self):
        # pandas labels these columns 0, 1, 2; Dille keeps the labels of their source to keep them traceable.
        self._walk_imputation(
            'imputed = imputer.fit_transform(X[["x1"]])\nrest = X[["x2", "x3"]]\n'
            "Z = numpy.hstack([imputed, rest])\nX = pandas.DataFrame(Z)"
        )
        self._assert_traces(self._imputed_x1(), imputed_column="x1")

    def test_traces_stacked_columns_relabelled_by_position(self):
        # The new labels overlap the old ones in another order, so only `is_nd_array` tells how pandas applies them.
        self._walk_imputation(
            'imputed = imputer.fit_transform(X[["x1"]])\nrest = X[["x2", "x3"]]\n'
            'Z = numpy.hstack([imputed, rest])\nX = pandas.DataFrame(Z, columns=["x3", "x2", "x1"])'
        )
        expected = pandas.DataFrame(self._imputed_x1().to_numpy(), columns=["x3", "x2", "x1"])
        self._assert_traces(expected, imputed_column="x3")

    def test_traces_the_columns_of_an_imputed_frame(self):
        self._walk_imputation(
            "imputed = imputer.fit_transform(X)\nX = pandas.DataFrame(imputed, columns=X.columns, index=X.index)"
        )
        data = _load("mixed_dataset_with_missing_values")[["x1", "x2", "x3"]]
        expected = pandas.DataFrame(sklearn.impute.SimpleImputer(strategy="mean").fit_transform(data), columns=data.columns)
        assert self.fit_property("X", "columns") == list(expected.columns)
        for column in expected.columns:
            assert self.fit_property("X", "hasna", column) is bool(expected[column].isna().any()), column
