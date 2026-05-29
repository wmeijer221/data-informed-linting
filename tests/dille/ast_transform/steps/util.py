import re


def assert_line_count_equals(source: str, expected_line_count: int):
    """
    Helper method to test the expected line count.
    Note  to self: the expected line count is equal to the number of lines
    in the SDF plus the number of passed method arguments (excluding names),
    plus any other statement in the script.
    """
    line_count = sum(
        [1 for line in source.splitlines()
            if len(line.strip()) > 0]
    )
    assert line_count == expected_line_count


def assert_statement_order_exactly_once(source: str, var_pattern: str, *statements: str):
    """
    Utility script that tests the order of two statements,
    which are separated by arbitrarytext (including new lines),
    such that this order appears exactly once.
    """

    # Check the uniqueness of the individual statements.
    for statement in statements:
        # This is replaced, because group 1 doesn't exist.
        unique_statement = statement.replace(r'\1', rf"{var_pattern}")
        find = re.findall(unique_statement, source)
        assert len(find) == 1, unique_statement

    # Test order
    ord_regex = rf".*".join(statements)
    find = re.findall(ord_regex, source, re.DOTALL)
    assert len(find) == 1, ord_regex


def assert_statement_order_exactly_n_times(source: str, n: int, var_pattern: str, *statements: str):
    """
    Utility script that tests the order of two statements,
    which are separated by arbitrarytext (including new lines),
    such that this order appears exactly once.
    """

    # Check the uniqueness of the individual statements.
    for statement in statements:
        # This is replaced, because group 1 doesn't exist.
        unique_statement = statement.replace(r'\1', rf"{var_pattern}")
        find = re.findall(unique_statement, source)
        assert len(find) == n, unique_statement

    # Test order
    ord_regex = rf".*".join(statements)
    find = re.findall(ord_regex, source, re.DOTALL)
    assert len(find) == n, ord_regex
