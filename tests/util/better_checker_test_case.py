from collections.abc import Generator
from pylint.testutils import CheckerTestCase


class BetterCheckerTestCase:
    def assertNotAddsMessagesWithID(self, *unexpected_msg_ids: str) -> Generator[bool, None, None]:
        got = self.linter.release_messages()
        for msg in got:
            assert msg.msg_id not in unexpected_msg_ids, \
                f"Received unexpected message with id {msg.msg_id}"
