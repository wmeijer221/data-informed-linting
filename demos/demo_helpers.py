"""
Helpers that keep the demo notebooks focused on dille's findings.

`lint` runs dille on a script through its Python API (`dille.api.analyze`) and shows every finding next to the line
of code it is about, together with the rationale of the rule that was violated. By default, it only enables the
rules of the TOSEM study (see README.md), which is equivalent to running

    dille analyze <script>

with the following configuration in your `pyproject.toml`:

    [tool.dille]
    rule_include_tags = ["tosem"]
"""

import difflib
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Optional

# dille logs its version at INFO level when it is imported; configuring logging first keeps the notebooks tidy.
logging.basicConfig(level=logging.WARNING)

from IPython.display import Markdown, display  # noqa: E402
from pylint.message import Message  # noqa: E402

from dille.api import analyze  # noqa: E402
from dille.rules.rule import Rule  # noqa: E402
from dille.rules.rule_registry import RuleRegistry  # noqa: E402
from make_datasets import ensure_datasets  # noqa: E402

TOSEM_RULES: dict[str, Any] = {"rule_include_tags": ["tosem"]}
ALL_RULES: dict[str, Any] = {}

SCRIPT_DIR = Path(__file__).parent / "scripts"

_FAULT_CATEGORIES = {"D": "data fault", "S": "structural fault", "H": "hyperparameter fault"}

_rules_by_id: Optional[dict[str, Rule]] = None


def setup() -> None:
    """Generates the datasets (if they don't exist yet) and creates the folder for the analyzed scripts."""
    ensure_datasets()
    SCRIPT_DIR.mkdir(exist_ok=True)
    # Makes `!dille` use this kernel's installation of dille, also when the kernel's environment isn't activated.
    bin_dir = str(Path(sys.executable).parent)
    if bin_dir not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")


def lint(script: str, config: dict[str, Any] = TOSEM_RULES) -> None:
    """Runs dille on the script and shows its findings."""
    messages = analyze([script], config=config)
    display(Markdown(_render_findings(script, messages)))


def derive(script: str, new_script: str, replacements: dict[str, str]) -> None:
    """Writes a copy of the script in which each key is replaced by its value, and shows what changed."""
    code = Path(script).read_text()
    new_code = code
    for old, new in replacements.items():
        occurrences = new_code.count(old)
        if occurrences != 1:
            raise ValueError(f"Expected to find {old!r} exactly once in {script}, but found it {occurrences} times.")
        new_code = new_code.replace(old, new)
    Path(new_script).write_text(new_code)
    diff = difflib.unified_diff(code.splitlines(), new_code.splitlines(), fromfile=script, tofile=new_script, lineterm="", n=0)
    display(Markdown("```diff\n" + "\n".join(diff) + "\n```"))


def _render_findings(script: str, messages: list[Message]) -> str:
    if len(messages) == 0:
        return f"✅ **dille found no issues in `{script}`.**"
    source_lines = Path(script).read_text().splitlines()
    noun = "issue" if len(messages) == 1 else "issues"
    blocks = [f"⚠️ **dille found {len(messages)} {noun} in `{script}`:**"]
    # Rules that are violated more than once are shown once, with all the lines that violate them.
    messages_by_rule: dict[str, list[Message]] = dict()
    for message in sorted(messages, key=lambda message: (message.line, message.column, message.symbol)):
        messages_by_rule.setdefault(_base_rule_id(message.symbol), list()).append(message)
    for rule_messages in messages_by_rule.values():
        blocks.append(_render_finding(rule_messages, source_lines))
    return "\n\n".join(blocks)


def _render_finding(messages: list[Message], source_lines: list[str]) -> str:
    first_message = messages[0]
    rule = _get_rules_by_id().get(first_message.symbol)
    header = f"**`{_base_rule_id(first_message.symbol)}` {first_message.msg}**"
    tosem_code = _get_tosem_code(rule)
    if tosem_code is not None:
        header += f" · TOSEM {tosem_code} ({_FAULT_CATEGORIES[tosem_code[0]]})"
    locations = list()
    for message in messages:
        code = source_lines[message.line - 1].strip() if 0 < message.line <= len(source_lines) else ""
        locations.append(f"- Line {message.line}: `{code}`")
    blocks = ["---", header, "\n".join(locations)]
    rationale = _get_rationale(rule)
    if rationale:
        blocks.append(f"> {rationale}")
    return "\n\n".join(blocks)


def _get_rules_by_id() -> dict[str, Rule]:
    global _rules_by_id
    if _rules_by_id is None:
        registry = RuleRegistry()
        registry.discover_package()
        _rules_by_id = {rule.id: rule for rule in registry.all()}
    return _rules_by_id


def _base_rule_id(rule_id: str) -> str:
    """Rules that apply to many API endpoints get a suffix per endpoint (e.g., `RFC-0206-48`); this removes it."""
    match = re.match(r"^[A-Z]+-\d{4}", rule_id)
    return match.group(0) if match else rule_id


def _get_tosem_code(rule: Optional[Rule]) -> Optional[str]:
    if rule is None:
        return None
    for tag in sorted(rule.tags):
        if re.fullmatch(r"tosem-[dhs]\d+", tag):
            return tag.removeprefix("tosem-").upper()
    return None


def _get_rationale(rule: Optional[Rule]) -> str:
    """The rationale of a rule is its docstring."""
    if rule is None or not rule.description:
        return ""
    rationale = " ".join(rule.description.split())
    return rationale.strip("'\" ")
