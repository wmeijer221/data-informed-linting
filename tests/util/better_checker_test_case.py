from collections.abc import Generator
from pylint.testutils import CheckerTestCase
from pylint.testutils.output_line import MessageTest


def assert_not_adds_messages_with_id(
        self: CheckerTestCase,
        *unexpected_msg_ids: str
) -> Generator[bool, None, None]:
    got = self.linter.release_messages()
    for msg in got:
        assert msg.msg_id not in unexpected_msg_ids, \
            f"Received unexpected message with id {msg.msg_id}"


def assert_not_adds_messages(self: CheckerTestCase):
    got = self.linter.release_messages()
    assert len(got) == 0, f"Messages should be emtpy, but received: {got}."


def assert_adds_messages_strict(
    self: CheckerTestCase,
    *expected_messages: MessageTest,
    ignore_position: bool = False
):
    """
    This is copied from `pylint.testutils.CheckerTestCase`,
    but drops the `yield` bit.
    """
    got_messages = self.linter.release_messages()
    no_msg = "No message."
    expected = "\n".join(repr(m) for m in expected_messages) or no_msg
    got_str = "\n".join(repr(m) for m in got_messages) or no_msg
    msg = (
        "Expected messages did not match actual.\n"
        f"\nExpected:\n{expected}\n\nGot:\n{got_str}\n"
    )

    assert len(expected_messages) == len(got_messages), msg

    for expected_msg, gotten_msg in zip(expected_messages, got_messages):
        assert expected_msg.msg_id == gotten_msg.msg_id, msg
        assert expected_msg.node == gotten_msg.node, msg
        assert expected_msg.args == gotten_msg.args, msg
        assert expected_msg.confidence == gotten_msg.confidence, msg

        if ignore_position:
            # Do not check for line, col_offset etc...
            continue

        assert expected_msg.line == gotten_msg.line, msg
        assert expected_msg.col_offset == gotten_msg.col_offset, msg
        assert expected_msg.end_line == gotten_msg.end_line, msg
        assert expected_msg.end_col_offset == gotten_msg.end_col_offset, msg


def assert_adds_messages(
        self: CheckerTestCase,
        *expected_messages: MessageTest,
        ignore_position: bool = False
):
    got_messages = self.linter.release_messages()
    no_msg = "No message."
    expected = "\n".join(repr(m) for m in expected_messages) or no_msg
    got_str = "\n".join(repr(m) for m in got_messages) or no_msg
    msg = (
        "Expected messages did not match actual.\n"
        f"\nExpected:\n{expected}\n\nGot:\n{got_str}\n"
    )

    for expected_msg in expected_messages:
        gotten_msg = [msg for msg in got_messages
                      if msg.msg_id == expected_msg.msg_id]
        assert len(gotten_msg) == 1, msg
        gotten_msg = gotten_msg[0]

        assert expected_msg.msg_id == gotten_msg.msg_id, msg
        assert expected_msg.node == gotten_msg.node, msg
        assert expected_msg.args == gotten_msg.args, msg
        assert expected_msg.confidence == gotten_msg.confidence, msg

        if ignore_position:
            # Do not check for line, col_offset etc...
            continue

        assert expected_msg.line == gotten_msg.line, msg
        assert expected_msg.col_offset == gotten_msg.col_offset, msg
        assert expected_msg.end_line == gotten_msg.end_line, msg
        assert expected_msg.end_col_offset == gotten_msg.end_col_offset, msg
