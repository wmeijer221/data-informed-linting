from collections.abc import Sequence
from typing import Union
from dataclasses import dataclass
from typing import Optional

import astroid.nodes as nodes
import re
from pylint.testutils import CheckerTestCase
from pylint.testutils.output_line import MessageTest


@dataclass
class RegexMessageTest:
    msg_id_pattern: Union[str, re.Pattern]
    node: Optional[nodes.NodeNG] = None
    args: Optional[tuple] = None
    confidence: Optional[str] = None
    line: Optional[int] = None
    col_offset: Optional[int] = None
    end_line: Optional[int] = None
    end_col_offset: Optional[int] = None

    def matches(self, actual_msg: MessageTest) -> bool:
        if not re.fullmatch(self.msg_id_pattern, actual_msg.msg_id):
            return False
        if self.confidence is not None and self.confidence != actual_msg.confidence:
            return False
        if self.args is not None and self.args != actual_msg.args:
            return False
        if self.node is not None and self.node != actual_msg.node:
            return False
        return True

    @classmethod
    def from_node(
        cls,
        msg_id_pattern: Union[str, re.Pattern],
        node: nodes.NodeNG,
        args: Optional[tuple] = None,
        confidence: Optional[str] = None,
    ):
        """
        Factory method to omit all the AST arguments like line and col_offset,
        inheriting them directly from the specified node.
        """
        instance = cls(
            msg_id_pattern=msg_id_pattern,
            node=node,
            args=args,
            confidence=confidence,
            line=node.lineno,
            col_offset=node.col_offset,
            end_line=node.end_lineno,
            end_col_offset=node.end_col_offset,
        )
        return instance


def assert_not_adds_messages(
    self: CheckerTestCase, *expected_messages: RegexMessageTest, ignore_position: bool = False
):
    got_msg = self.linter.release_messages()
    assert_not_adds_messages_from(got_msg, *expected_messages, ignore_position=ignore_position)


def assert_not_adds_messages_from(
    got_messages: list[MessageTest], *expected_messages: RegexMessageTest, ignore_position: bool = False
):
    no_msg = "No message."
    expected = "\n".join(repr(m) for m in expected_messages) or no_msg
    msg = "Expected messages did not match actual.\n" f"\nExpected:\n{expected}\n\nGot:" "\n{got_str}\n"

    for expected_msg in expected_messages:
        matching_msgs = [m for m in got_messages if expected_msg.matches(m)]

        if len(matching_msgs) == 0:
            continue

        if ignore_position:
            continue

        assert not any(
            expected_msg.line == gotten_msg.line
            and expected_msg.col_offset == gotten_msg.col_offset
            and expected_msg.end_line == gotten_msg.end_line
            and expected_msg.end_col_offset == gotten_msg.end_col_offset
            for gotten_msg in matching_msgs
        ), msg.format(got_str="\n".join(repr(m) for m in matching_msgs) or no_msg)


def assert_not_adds_messages_with_pattern(self: CheckerTestCase, *unexpected_msg_id_patterns: Sequence[re.Pattern]):
    got = self.linter.release_messages()
    for msg in got:
        for pattern in unexpected_msg_id_patterns:
            if re.fullmatch(pattern, msg.msg_id):
                assert False, f"Received unexpected message with id {msg.msg_id} matching pattern {pattern}"


def assert_not_adds_any_messages(self: CheckerTestCase):
    got = self.linter.release_messages()
    assert len(got) == 0, f"Messages should be empty, but received: {got}."


def assert_adds_messages_strict(
    self: CheckerTestCase, *expected_messages: RegexMessageTest, ignore_position: bool = False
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
        
        if expected_msg.line is None or expected_msg.col_offset is None:
            raise ValueError("Line and column number are not set for expected message.")
        
        assert expected_msg.line == gotten_msg.line, msg
        assert expected_msg.col_offset == gotten_msg.col_offset, msg
        assert expected_msg.end_line == gotten_msg.end_line, msg
        assert expected_msg.end_col_offset == gotten_msg.end_col_offset, msg


def assert_adds_messages(self: CheckerTestCase, *expected_messages: RegexMessageTest, ignore_position: bool = False):
    got_messages = self.linter.release_messages()
    assert_adds_messages_from(got_messages, *expected_messages, ignore_position=ignore_position)


def assert_adds_messages_from(
    got_messages: list[MessageTest], *expected_messages: RegexMessageTest, ignore_position: bool = False
):
    no_msg = "No message."
    expected = "\n".join(repr(m) for m in expected_messages) or no_msg
    got_str = "\n".join(repr(m) for m in got_messages) or no_msg
    msg = "Expected messages did not match actual.\n" + "\nExpected:\n{expected}\n\nGot:" + "\n{got_str}\n"

    for expected_msg in expected_messages:
        matching_msgs = [m for m in got_messages if expected_msg.matches(m)]
        q = msg.format(expected=expected, got_str=got_str)
        assert len(matching_msgs) > 0, q

        if ignore_position:
            continue

        assert any(
            expected_msg.line == gotten_msg.line
            and expected_msg.col_offset == gotten_msg.col_offset
            and expected_msg.end_line == gotten_msg.end_line
            and expected_msg.end_col_offset == gotten_msg.end_col_offset
            for gotten_msg in matching_msgs
        ), msg.format(expected=expected, got_str="\n".join(repr(m) for m in matching_msgs) or no_msg)
