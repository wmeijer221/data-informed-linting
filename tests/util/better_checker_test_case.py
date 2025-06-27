from collections.abc import Sequence
import re
from dataclasses import dataclass
from typing import Optional
from pylint.testutils import CheckerTestCase
from pylint.testutils.output_line import MessageTest


@dataclass
class RegexMessageTest:
    msg_id_pattern: str | re.Pattern
    node: object
    args: Optional[tuple] = None
    confidence: Optional[str] = None
    line: int = None
    col_offset: int = None
    end_line: int = None
    end_col_offset: int = None

    def matches(self, actual_msg: MessageTest) -> bool:
        if not re.fullmatch(self.msg_id_pattern, actual_msg.msg_id):
            return False
        if self.node != actual_msg.node:
            return False
        if self.args is not None and self.args != actual_msg.args:
            return False
        if self.confidence is not None and self.confidence != actual_msg.confidence:
            return False
        return True


def assert_not_adds_messages_with_pattern(
        self: CheckerTestCase,
        *unexpected_msg_id_patterns: Sequence[re.Pattern]
):
    got = self.linter.release_messages()
    for msg in got:
        for pattern in unexpected_msg_id_patterns:
            if re.fullmatch(pattern, msg.msg_id):
                assert False, f"Received unexpected message with id {msg.msg_id} matching pattern {pattern}"


def assert_not_adds_messages(
        self: CheckerTestCase
):
    got = self.linter.release_messages()
    assert len(got) == 0, f"Messages should be empty, but received: {got}."


def assert_adds_messages_strict(
        self: CheckerTestCase,
        *expected_messages: RegexMessageTest,
        ignore_position: bool = False
):
    got_messages = self.linter.release_messages()
    no_msg = "No message."
    expected = "\n".join(repr(m) for m in expected_messages) or no_msg
    got_str = "\n".join(repr(m) for m in got_messages) or no_msg
    msg = "Expected messages did not match actual.\n" f"\nExpected:\n{expected}\n\nGot:\n{got_str}\n"

    assert len(expected_messages) == len(got_messages), msg

    for expected_msg, gotten_msg in zip(expected_messages, got_messages):
        assert expected_msg.matches(gotten_msg), msg

        if ignore_position:
            continue

        assert expected_msg.line == gotten_msg.line, msg
        assert expected_msg.col_offset == gotten_msg.col_offset, msg
        assert expected_msg.end_line == gotten_msg.end_line, msg
        assert expected_msg.end_col_offset == gotten_msg.end_col_offset, msg


def assert_adds_messages(
        self: CheckerTestCase,
        *expected_messages: RegexMessageTest,
        ignore_position: bool = False
):
    got_messages = self.linter.release_messages()
    no_msg = "No message."
    expected = "\n".join(repr(m) for m in expected_messages) or no_msg
    got_str = "\n".join(repr(m) for m in got_messages) or no_msg
    msg = "Expected messages did not match actual.\n" f"\nExpected:\n{expected}\n\nGot:\n{got_str}\n"

    for expected_msg in expected_messages:
        matching_msgs = [m for m in got_messages if expected_msg.matches(m)]
        assert len(matching_msgs) == 1, msg
        gotten_msg = matching_msgs[0]

        if ignore_position:
            continue

        assert expected_msg.line == gotten_msg.line, msg
        assert expected_msg.col_offset == gotten_msg.col_offset, msg
        assert expected_msg.end_line == gotten_msg.end_line, msg
        assert expected_msg.end_col_offset == gotten_msg.end_col_offset, msg
