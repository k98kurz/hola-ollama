from __future__ import annotations
from hashlib import sha256
from typing import TYPE_CHECKING
import json
import secrets

if TYPE_CHECKING:
    from hola.tools.types import ToolCall


BUNDLED_BODY_PARAMS = {
    "write": ("content",),
    "append": ("content",),
    "python": ("code",),
    "edit": ("old_string", "new_string"),
    "memorize": ("value",),
    "grep": ("data",),
    "add_task": ("description", "notes"),
    "complete_task": ("result",),
    "reject_task": ("reason",),
    "reject": ("reason",),
}
EDIT_BODY_PREFIXES = {"old_string": "< ", "new_string": "> "}
BODY_LABELS = {"description": "description", "notes": "notes"}


def extract_words(description: str) -> list[str]:
    """Extract alphanumeric words from description for key generation."""
    cleaned = ''.join(c if c.isalnum() or c.isspace() else ' ' for c in description)
    words = [w.lower() for w in cleaned.split() if w]
    return words


def hash_hex(text: str, n_bytes: int = 2) -> str:
    """Returns `n_bytes * 2` hexadecimal chars of the sha256 of the text."""
    return sha256(text.encode('utf-8')).digest()[:n_bytes].hex()


def get_memory_key(description: str) -> str:
    words = extract_words(description)
    slug = '_'.join(words[:4])
    checksum = hash_hex(description)
    return f"task_{slug}_{checksum}_notes"


def random_b62(length: int) -> str:
    """Generate random chars in base 62 charset."""
    alphabet = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return "".join([secrets.choice(alphabet) for _ in range(length)])


def make_call_id(length: int = 16) -> str:
    """Generate a base 62 call ID."""
    return "call_" + random_b62(length)


def escape_attr_text(text: str) -> str:
    """Escape the XML attribute metacharacters in `text` as entities."""
    for char, entity in (("&", "&amp;"), ("<", "&lt;"), (">", "&gt;"),
            ('"', "&quot;")):
        text = text.replace(char, entity)
    return text


def attr_text(value: object) -> str:
    """Render `value` as text, JSON-serializing non-strings."""
    if isinstance(value, str):
        return value
    return json.dumps(value, default=str, ensure_ascii=False)


def attr_value(value: object) -> str:
    """Render `value` as a single-line, entity-escaped XML attribute."""
    return escape_attr_text(attr_text(value).replace("\n", "\\n"))


def render_tool_call(tool_call: ToolCall) -> str:
    """Render a tool call as an XML block for console display. The
        parameters listed in `BUNDLED_BODY_PARAMS` are printed in the
        block body, with `edit` prefixing each old line with `< ` and
        each new line with `> `; all other parameters become quoted
        attributes between the name and the call `id`.
    """
    name = tool_call.function.name
    arguments = tool_call.function.arguments or {}
    body_params = BUNDLED_BODY_PARAMS.get(name, ())
    attrs = [f'name="{attr_value(name)}"']
    attrs += [
        f'{key}="{attr_value(value)}"'
        for key, value in arguments.items() if key not in body_params
    ]
    attrs.append(f'id="{attr_value(tool_call.call_id)}"')
    tag = f"<call {' '.join(attrs)}>"
    body = []
    for param in body_params:
        value = arguments.get(param)
        if value is None:
            continue
        lines = attr_text(value).splitlines()
        if not lines:
            continue
        label = BODY_LABELS.get(param)
        if label:
            body.append(f"{label}:")
        prefix = EDIT_BODY_PREFIXES.get(param, "")
        body += [f"{prefix}{line}" for line in lines]
    if not body:
        return f"{tag}</call>"
    return f"{tag}\n" + "\n".join(body) + "\n</call>"


def render_tool_result(result: object) -> str:
    """Render a tool result as text for an LLM prompt. A string passes
        through unchanged; a list of strings becomes newline-separated
        lines; `None` becomes an empty string; a `BaseException` renders
        as its message; any other value is serialized as JSON, falling
        back to `repr` when serialization fails.
    """
    if isinstance(result, str):
        return result
    if isinstance(result, list) and all(isinstance(x, str) for x in result):
        return "\n".join(result)
    if result is None:
        return ""
    if isinstance(result, BaseException):
        return str(result)
    try:
        return json.dumps(result, default=str, ensure_ascii=False)
    except Exception:
        return repr(result)
