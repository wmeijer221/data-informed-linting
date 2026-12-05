"""
Specifications of the guarantees of the scikit-learn scalers and monotone transformers, compared with the values that
scikit-learn calculates.
"""

import math
from textwrap import dedent
from typing import Any

import numpy
import pandas
import pytest
import sklearn.preprocessing

from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from tests.dille.guarantees.guarantee_test_util import (
    FitArgumentTestCase,
    assert_caused_by,
    assert_not_derivable,
    load,
    spearman_dict,
)

_FEATURES = ["x1", "x2", "x97"]
_NUMERIC = "numeric_uniform_dataset"
_UNEQUAL = "numeric_unequally_scaled_dataset"
_MISSING = "numeric_dataset_with_missing_values"
_MIXED = "mixed_dataset_with_missing_values"
_LABELS = "binary_labels"


def _as_frame(values: Any, columns: list[str]) -> pandas.DataFrame:
    frame = pandas.DataFrame(numpy.asarray(values), columns=columns)
    return frame


class _ScalerTestCase(FitArgumentTestCase):
    def _walk_transform(self, transform: str, *, data: str = _NUMERIC, columns: list[str] = _FEATURES) -> None:
        body = f'X = data[{columns!r}]\ny = labels["y"]\n{dedent(transform).strip()}\n'
        self.walk_body(body, data=data, labels=_LABELS)

    def _walk_fit_and_transform(self, constructor: str, method: str, *, fit_data: str, eval_data: str) -> None:
        self.walk_body(
            f"""
            X_fit = fit_data[{_FEATURES!r}]
            X_eval = eval_data[{_FEATURES!r}]
            y = labels["y"]
            scaler = {constructor}
            _ = scaler.fit(X_fit)
            X = scaler.{method}(X_eval)
            """,
            fit_data=fit_data,
            eval_data=eval_data,
            labels=_LABELS,
        )

    def _assert_keeps_order_statistics(self, expected: pandas.DataFrame, columns: list[str] = _FEATURES) -> None:
        """The derived `nunique` and `spearman` equal those of the transformed data that scikit-learn calculates."""
        for column in columns:
            assert self.fit_property("X", "nunique", column) == expected[column].nunique(), column
            spearman = self.fit_property("X", "spearman", column)
            expected_spearman = spearman_dict(expected, column)
            actual_spearman = {other: spearman[other] for other in expected.columns}
            assert actual_spearman == pytest.approx(expected_spearman, nan_ok=True), column


class TestMinMaxScalerGuarantees(_ScalerTestCase):
    def test_fit_transform_keeps_order_statistics(self) -> None:
        self._walk_transform("estimator = sklearn.preprocessing.MinMaxScaler()\nX = estimator.fit_transform(X)")
        expected = _as_frame(sklearn.preprocessing.MinMaxScaler().fit_transform(load(_NUMERIC)[_FEATURES]), _FEATURES)
        self._assert_keeps_order_statistics(expected)
        assert self.fit_property("X", "row_count") == len(expected)

    @pytest.mark.parametrize("constructor", ["MinMaxScaler()", "MinMaxScaler(clip=True)"])
    def test_transform_without_clipped_values_keeps_order_statistics(self, constructor: str) -> None:
        self._walk_fit_and_transform(f"sklearn.preprocessing.{constructor}", "transform", fit_data=_UNEQUAL, eval_data=_NUMERIC)
        scaler = getattr(sklearn.preprocessing, constructor.split("(")[0])(clip="clip" in constructor)
        expected = _as_frame(scaler.fit(load(_UNEQUAL)[_FEATURES]).transform(load(_NUMERIC)[_FEATURES]), _FEATURES)
        self._assert_keeps_order_statistics(expected)

    def test_clipping_makes_order_statistics_non_derivable(self) -> None:
        # The evaluation data exceeds the fitted range of `x97`, but not that of `x1`.
        self._walk_fit_and_transform(
            "sklearn.preprocessing.MinMaxScaler(clip=True)", "transform", fit_data=_NUMERIC, eval_data=_UNEQUAL
        )
        scaler = sklearn.preprocessing.MinMaxScaler(clip=True).fit(load(_NUMERIC)[_FEATURES])
        expected = _as_frame(scaler.transform(load(_UNEQUAL)[_FEATURES]), _FEATURES)
        assert expected["x97"].nunique() < load(_UNEQUAL)["x97"].nunique()
        assert self.fit_property("X", "nunique", "x1") == expected["x1"].nunique()
        assert_not_derivable(lambda: self.fit_property("X", "nunique", "x97"), guarantee_prefix="MMS-0010")
        assert_not_derivable(lambda: self.fit_property("X", "spearman", "x1"), guarantee_prefix="MMS-0010")

    def test_inverse_transform_never_clips(self) -> None:
        self._walk_fit_and_transform(
            "sklearn.preprocessing.MinMaxScaler(clip=True)", "inverse_transform", fit_data=_NUMERIC, eval_data=_UNEQUAL
        )
        scaler = sklearn.preprocessing.MinMaxScaler(clip=True).fit(load(_NUMERIC)[_FEATURES])
        expected = _as_frame(scaler.inverse_transform(load(_UNEQUAL)[_FEATURES]), _FEATURES)
        self._assert_keeps_order_statistics(expected)
        assert self.fit_property("X", "columns") == _FEATURES
        assert self.fit_property("X", "row_count") == len(expected)
        assert self.fit_property("X", "hasna", "x1") is False


class TestStandardScalerGuarantees(_ScalerTestCase):
    @pytest.mark.parametrize("method", ["transform", "inverse_transform"])
    def test_keeps_order_statistics(self, method: str) -> None:
        self._walk_fit_and_transform("sklearn.preprocessing.StandardScaler()", method, fit_data=_NUMERIC, eval_data=_UNEQUAL)
        scaler = sklearn.preprocessing.StandardScaler().fit(load(_NUMERIC)[_FEATURES])
        expected = _as_frame(getattr(scaler, method)(load(_UNEQUAL)[_FEATURES]), _FEATURES)
        self._assert_keeps_order_statistics(expected)
        assert self.fit_property("X", "columns") == _FEATURES
        assert self.fit_property("X", "hasna", "x1") is False


class TestLabelEncoderGuarantees(_ScalerTestCase):
    def _walk_encoder(self, body: str, *, labels: str) -> None:
        column = "color" if labels == _MIXED else "y"
        source = (
            'X = data[["x1"]]\n'
            f"raw = labels[{column!r}]\n"
            "encoder = sklearn.preprocessing.LabelEncoder()\n"
            "_ = encoder.fit(raw)\n"
            f"{body}\n"
        )
        self.walk_body(source, data=_NUMERIC, labels=labels)

    def test_transform_encodes_every_label(self) -> None:
        self._walk_encoder("y = encoder.transform(raw)", labels="imbalanced_string_labels")
        raw = load("imbalanced_string_labels")["y"]
        codes = pandas.Series(sklearn.preprocessing.LabelEncoder().fit_transform(raw), name="y")
        assert self.fit_property("y", "columns") == ["y"]
        assert self.fit_property("y", "nunique", "y") == codes.nunique()
        assert self.fit_property("y", "hasna", "y") is False
        # `spearman` is not supported for LabelEncoder (see the module docstring of its guarantees).
        assert_caused_by(lambda: self.fit_property("y", "spearman", "y"), ValueError)

    def test_transform_encodes_missing_labels(self) -> None:
        self._walk_encoder("y = encoder.transform(raw)", labels=_MIXED)
        codes = pandas.Series(sklearn.preprocessing.LabelEncoder().fit_transform(load(_MIXED)["color"]))
        assert self.fit_property("y", "nunique", "color") == codes.nunique()
        assert self.fit_property("y", "hasna", "color") is False
        assert self.fit_property("y", "value_counts", "color") == codes.value_counts().to_dict()

    def test_inverse_transform_decodes_missing_labels(self) -> None:
        self._walk_encoder("codes = encoder.transform(raw)\ny = encoder.inverse_transform(codes)", labels=_MIXED)
        raw = load(_MIXED)["color"]
        encoder = sklearn.preprocessing.LabelEncoder().fit(raw)
        decoded = pandas.Series(encoder.inverse_transform(encoder.transform(raw)))
        assert self.fit_property("y", "nunique", "color") == decoded.nunique()
        assert self.fit_property("y", "hasna", "color") is True
        assert_caused_by(lambda: self.fit_property("y", "spearman", "color"), ValueError)

    def test_inverse_transform_of_labels_without_missing_values(self) -> None:
        self._walk_encoder("codes = encoder.transform(raw)\ny = encoder.inverse_transform(codes)", labels=_LABELS)
        assert self.fit_property("y", "nunique", "y") == 2
        assert self.fit_property("y", "hasna", "y") is False


class TestPowerTransformerGuarantees(_ScalerTestCase):
    @pytest.mark.parametrize("method", ["fit_transform", "transform"])
    def test_keeps_order_statistics_and_missing_values(self, method: str) -> None:
        columns = ["x1", "x2", "x3"]
        calls = {
            "fit_transform": "X = transformer.fit_transform(X)",
            "transform": "_ = transformer.fit(X)\nX = transformer.transform(X)",
        }
        transform = f"transformer = sklearn.preprocessing.PowerTransformer()\n{calls[method]}"
        self._walk_transform(transform, data=_MISSING, columns=columns)
        expected = _as_frame(sklearn.preprocessing.PowerTransformer().fit_transform(load(_MISSING)[columns]), columns)
        self._assert_keeps_order_statistics(expected, columns)
        assert self.fit_property("X", "hasna", "x1") is True
        assert self.fit_property("X", "columns") == columns


class TestQuantileTransformerGuarantees(_ScalerTestCase):
    def test_uniform_output_keeps_order_statistics(self) -> None:
        self._walk_transform(
            "estimator = sklearn.preprocessing.QuantileTransformer()\nX = estimator.fit_transform(X)",
            data="numeric_normal_dataset",
        )
        transformer = sklearn.preprocessing.QuantileTransformer()
        expected = _as_frame(transformer.fit_transform(load("numeric_normal_dataset")[_FEATURES]), _FEATURES)
        self._assert_keeps_order_statistics(expected)
        assert self.fit_property("X", "hasna", "x1") is False

    @pytest.mark.parametrize("arguments", ['output_distribution="normal"', "subsample=100"])
    def test_clipping_makes_order_statistics_non_derivable(self, arguments: str) -> None:
        self._walk_transform(
            f"estimator = sklearn.preprocessing.QuantileTransformer({arguments})\nX = estimator.fit_transform(X)"
        )
        assert self.fit_property("X", "columns") == _FEATURES
        for property_name in ["nunique", "spearman"]:
            assert_not_derivable(lambda: self.fit_property("X", property_name, "x1"), guarantee_prefix="QT-0003")


class TestFunctionalScalerGuarantees(_ScalerTestCase):
    @pytest.mark.parametrize("function", ["scale", "minmax_scale"])
    def test_scaling_features_keeps_order_statistics(self, function: str) -> None:
        self._walk_transform(f"X = sklearn.preprocessing.{function}(X)", data=_UNEQUAL)
        expected = _as_frame(getattr(sklearn.preprocessing, function)(load(_UNEQUAL)[_FEATURES]), _FEATURES)
        self._assert_keeps_order_statistics(expected)
        assert self.fit_property("X", "columns") == _FEATURES

    @pytest.mark.parametrize("function", ["scale", "minmax_scale"])
    def test_scaling_rows_is_not_derivable(self, function: str) -> None:
        self._walk_transform(f"X = sklearn.preprocessing.{function}(X, axis=1)", data=_MISSING, columns=["x1", "x2"])
        assert self.fit_property("X", "hasna", "x1") is True
        for property_name in ["nunique", "spearman"]:
            assert_not_derivable(lambda: self.fit_property("X", property_name, "x1"), guarantee_prefix="SCL-0003")

    def test_normalizing_features_keeps_order_statistics(self) -> None:
        self._walk_transform("X = sklearn.preprocessing.normalize(X, axis=0)", data=_UNEQUAL)
        expected = _as_frame(sklearn.preprocessing.normalize(load(_UNEQUAL)[_FEATURES], axis=0), _FEATURES)
        self._assert_keeps_order_statistics(expected)
        assert self.fit_property("X", "hasna", "x1") is False

    def test_normalizing_rows_is_not_derivable(self) -> None:
        self._walk_transform("X = sklearn.preprocessing.normalize(X)")
        assert self.fit_property("X", "columns") == _FEATURES
        assert self.fit_property("X", "hasna", "x1") is False
        for property_name in ["nunique", "spearman"]:
            assert_not_derivable(lambda: self.fit_property("X", property_name, "x1"), guarantee_prefix="SCL-0007")


class TestNormalizerGuarantees(_ScalerTestCase):
    @pytest.mark.parametrize("call", ["normalizer.fit_transform(X)", "normalizer.transform(X)"])
    def test_rows_are_scaled_by_their_own_norm(self, call: str) -> None:
        self._walk_transform(f"normalizer = sklearn.preprocessing.Normalizer()\nX = {call}")
        assert self.fit_property("X", "columns") == _FEATURES
        assert self.fit_property("X", "shape") == (10000, 3)
        assert self.fit_property("X", "hasna", "x1") is False
        for property_name in ["nunique", "spearman"]:
            assert_not_derivable(lambda: self.fit_property("X", property_name, "x1"), guarantee_prefix="NRM-0003")


class TestOrdinalEncoderGuarantees(_ScalerTestCase):
    _COLUMNS = ["color", "size"]

    def _walk_encoder(self, constructor: str = "OrdinalEncoder()", *, columns: list[str] = _COLUMNS) -> None:
        self._walk_transform(
            f"estimator = sklearn.preprocessing.{constructor}\nX = estimator.fit_transform(X)", data=_MIXED, columns=columns
        )

    def test_keeps_categories_and_missing_values(self) -> None:
        self._walk_encoder()
        encoded = _as_frame(sklearn.preprocessing.OrdinalEncoder().fit_transform(load(_MIXED)[self._COLUMNS]), self._COLUMNS)
        assert self.fit_property("X", "columns") == self._COLUMNS
        for column in self._COLUMNS:
            assert self.fit_property("X", "nunique", column) == encoded[column].nunique(), column
            assert self.fit_property("X", "hasna", column) == encoded[column].hasnans, column

    def test_encodes_missing_values_as_a_number(self) -> None:
        self._walk_encoder("OrdinalEncoder(encoded_missing_value=-1)")
        encoder = sklearn.preprocessing.OrdinalEncoder(encoded_missing_value=-1)
        encoded = _as_frame(encoder.fit_transform(load(_MIXED)[self._COLUMNS]), self._COLUMNS)
        assert self.fit_property("X", "nunique", "color") == encoded["color"].nunique()
        assert self.fit_property("X", "hasna", "color") is False

    def test_correlations_of_numeric_features_are_inherited(self) -> None:
        columns = ["x1", "x2", "x3"]
        self._walk_encoder(columns=columns)
        encoded = _as_frame(sklearn.preprocessing.OrdinalEncoder().fit_transform(load(_MIXED)[columns]), columns)
        self._assert_keeps_order_statistics(encoded, columns)

    def test_correlations_with_numbered_missing_values_are_not_derivable(self) -> None:
        self._walk_encoder("OrdinalEncoder(encoded_missing_value=-1)", columns=["x1", "x3"])
        assert_not_derivable(lambda: self.fit_property("X", "spearman", "x3"), guarantee_prefix="OE-0003")

    def test_correlations_of_categorical_features_are_not_implemented(self) -> None:
        self._walk_encoder()
        assert_caused_by(lambda: self.fit_property("X", "spearman", "size"), GuaranteeNotImplementedError)

    def test_rejects_unsupported_options(self) -> None:
        self._walk_encoder("OrdinalEncoder(min_frequency=5)")
        assert_caused_by(lambda: self.fit_property("X", "nunique", "color"), GuaranteeNotImplementedError)
        self._walk_encoder('OrdinalEncoder(categories=[["red", "green", "blue"], ["small", "large"]])')
        assert_caused_by(lambda: self.fit_property("X", "nunique", "color"), GuaranteeNotImplementedError)

    def test_transform_with_unknown_categories(self) -> None:
        body = """
            encoder = sklearn.preprocessing.OrdinalEncoder({arguments})
            X_fit = data[["size"]]
            X_fit = X_fit.replace("small", "large")
            _ = encoder.fit(X_fit)
            X = encoder.transform(X)
            """
        self._walk_transform(body.format(arguments=""), data=_MIXED, columns=["size"])
        assert_caused_by(lambda: self.fit_property("X", "nunique", "size"), ValueError)
        self._walk_transform(
            body.format(arguments='handle_unknown="use_encoded_value", unknown_value=-1'), data=_MIXED, columns=["size"]
        )
        assert_caused_by(lambda: self.fit_property("X", "nunique", "size"), GuaranteeNotImplementedError)


class TestRobustScalerValueCounts(_ScalerTestCase):
    @pytest.mark.parametrize("method", ["fit_transform", "transform"])
    def test_maps_value_counts(self, method: str) -> None:
        call = "X = scaler.fit_transform(X)" if method == "fit_transform" else "_ = scaler.fit(X)\nX = scaler.transform(X)"
        self._walk_transform(f"scaler = sklearn.preprocessing.RobustScaler()\n{call}", data=_MISSING)
        scaled = _as_frame(sklearn.preprocessing.RobustScaler().fit_transform(load(_MISSING)[_FEATURES]), _FEATURES)
        for column in _FEATURES:
            actual = sorted(self.fit_property("X", "value_counts", column).items())
            expected = sorted(scaled[column].value_counts().to_dict().items())
            assert [count for _, count in actual] == [count for _, count in expected], column
            assert [value for value, _ in actual] == pytest.approx([value for value, _ in expected]), column

    def test_non_default_scale_has_no_value_counts_guarantee(self) -> None:
        self._walk_transform(
            "estimator = sklearn.preprocessing.RobustScaler(unit_variance=True)\nX = estimator.fit_transform(X)"
        )
        error = assert_caused_by(lambda: self.fit_property("X", "value_counts", "x1"), ValueError)
        assert "found 0" in str(error)


class TestRobustScalerArguments(_ScalerTestCase):
    def test_rejects_non_boolean_centering_and_scaling(self) -> None:
        for arguments in ["with_centering=1", "with_scaling=None"]:
            self._walk_transform(f"scaler = sklearn.preprocessing.RobustScaler({arguments})\nX = scaler.fit_transform(X)")
            for property_name in ["mean", "value_counts"]:
                error = assert_caused_by(lambda: self.fit_property("X", property_name, "x1"), ValueError)
                assert "requires boolean with_centering and with_scaling" in str(error), (arguments, property_name)


@pytest.mark.parametrize("keywords", [dict(with_centering=1), dict(with_scaling=None)])
def test_scikit_learn_rejects_non_boolean_robust_scaler_arguments(keywords: dict[str, Any]) -> None:
    # Guards the assumption that the RobustScaler guarantees reject these arguments as invalid, rather than unsupported.
    with pytest.raises(ValueError):
        sklearn.preprocessing.RobustScaler(**keywords).fit(load(_NUMERIC)[_FEATURES])


def test_nan_is_a_float() -> None:
    # Guards the assumption that the default `encoded_missing_value` is a float NaN.
    assert math.isnan(sklearn.preprocessing.OrdinalEncoder().encoded_missing_value)
