from hashlib import sha256
import json
import secrets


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
