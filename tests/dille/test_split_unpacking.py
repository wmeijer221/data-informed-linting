"""End-to-end provenance checks after Dille inlines helpers and hoists expressions."""

from pathlib import Path
from unittest.mock import patch

import pytest

from dille.api import analyze

_RULE_ID = "RFC-0203"


@pytest.mark.parametrize(
    "split_code",
    [
        "X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)",
        "a, b, c, d = train_test_split(X, y, random_state=0)\nparts = a, b, c, d\nX_train, X_test, y_train, y_test = parts",
        "parts = train_test_split(X, y, random_state=0)\nalias = parts\nX_train, X_test, y_train, y_test = alias",
        (
            "parts = train_test_split(X, y, random_state=0)\nalias = parts\n"
            "parts = X, X, y, y\nX_train, X_test, y_train, y_test = alias"
        ),
        (
            "def split(X, y):\n    a, b, c, d = train_test_split(X, y, random_state=0)\n"
            "    return a, b, c, d\nX_train, X_test, y_train, y_test = split(X, y)"
        ),
        (
            "def split(X, y):\n    a, b, c, d = train_test_split(X, y, random_state=0)\n"
            "    return [a, b, c, d]\nX_train, X_test, y_train, y_test = split(X, y)"
        ),
        (
            "def split(X, y):\n    return train_test_split(X, y, random_state=0)\n"
            "X_train, X_test, y_train, y_test = split(X, y)"
        ),
    ],
    ids=["direct", "named-tuple", "aliased-call", "rebound-alias-source", "helper-tuple", "helper-list", "helper-call"],
)
def test_allows_disjoint_split_outputs_after_unpacking(tmp_path: Path, split_code: str) -> None:
    assert _overlap_findings(tmp_path, split_code) == list()


def test_reports_overlap_after_unpacking_a_helper_result(tmp_path: Path) -> None:
    split_code = (
        "def split(X, y):\n    a, b, c, d = train_test_split(X, y, random_state=0)\n"
        "    return X, b, y, d\nX_train, X_test, y_train, y_test = split(X, y)"
    )
    assert _overlap_findings(tmp_path, split_code) == ["RFC-0203-3"]


def _overlap_findings(tmp_path: Path, split_code: str) -> list[str]:
    data_path = tmp_path.joinpath("data.csv")
    data_path.write_text("x1,x2,y\n" + "".join(f"{i},{i % 11},{i % 2}\n" for i in range(100)), encoding="utf-8")
    script = tmp_path.joinpath("split.py")
    script.write_text(
        f"""import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
df = pd.read_csv({str(data_path)!r})
X = df[["x1", "x2"]]
y = df["y"]
{split_code}
model = RandomForestClassifier(random_state=0)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
""",
        encoding="utf-8",
    )
    # The public entry point configures the root logger; keep the rest of the test suite's logging intact.
    with patch("dille.api._configure_logger"):
        messages = analyze([str(script)], config=dict(rule_include_prefixes=[_RULE_ID]))
    findings = [message.symbol for message in messages if message.symbol.startswith(_RULE_ID)]
    return findings
