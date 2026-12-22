"""
Tool system for function registration and execution.
"""

from __future__ import annotations
from enum import Enum
from types import UnionType
from typing import Any, Callable, get_type_hints
from hola.errors import (
    PermissionDeniedError, ToolExecutionError, type_assert
)
from hola.tools.types import (
    ToolCall,
    ToolCallFunction,
    ToolDefinition,
)
from hola.types import SessionProtocol
import asyncio
import inspect
import logging
import re

TEMPLATE_PATTERN = re.compile(r'(?<!\\)\$\{([^}]+)\}')
SIMPLE_PLACEHOLDER_PATTERN = re.compile(r'\$\{([^}]+)\}')


logger = logging.getLogger(__name__)


def _tokenize_path(key_path: str) -> list[str]:
    """Tokenize a key path into components. Handles dots and brackets."""
    tokens = []
    current_token = ""
    i = 0

    while i < len(key_path):
        char = key_path[i]
        if char == '.':
            if current_token:
                tokens.append(current_token)
                current_token = ""
            tokens.append('.')
            i += 1
        elif char == '[':
            if current_token:
                tokens.append(current_token)
                current_token = ""
            tokens.append('[')
            i += 1
        elif char == ']':
            if current_token:
                tokens.append(current_token)
                current_token = ""
            tokens.append(']')
            i += 1
        else:
            current_token += char
            i += 1

    if current_token:
        tokens.append(current_token)

    return tokens


def _interpolate_template(
        template: str,
        session: SessionProtocol,
    ) -> str:
    """Interpolate template variables using session memories. Supports
        ${key}, ${key.path}, and ${key[0]} syntax with backslash
        escaping for literal ${}.
    """
    def replace_match(match: re.Match) -> str:
        key_path = match.group(1)

        tokens = _tokenize_path(key_path)
        base_key = tokens[0] if tokens else key_path

        current = session.recall(base_key)

        if current is None:
            raise ToolExecutionError(
                f"Memory key not found: {base_key}"
            )

        i = 1
        while i < len(tokens):
            token = tokens[i]

            if token == '.':
                i += 1
                if i >= len(tokens):
                    raise ToolExecutionError(
                        "Invalid path: ends with dot"
                    )
                next_token = tokens[i]
                if not isinstance(current, dict):
                    raise ToolExecutionError(
                        f"Cannot access key {next_token} on non-dict value"
                    )
                if next_token not in current:
                    raise ToolExecutionError(
                        f"Key {next_token} not found in nested structure"
                    )
                current = current[next_token]
                i += 1

            elif token == '[':
                i += 1
                if i >= len(tokens):
                    raise ToolExecutionError(
                        "Invalid path: unclosed bracket"
                    )
                index_token = tokens[i]
                i += 1

                if i >= len(tokens) or tokens[i] != ']':
                    raise ToolExecutionError(
                        "Invalid path: missing closing bracket"
                    )
                i += 1

                if not isinstance(current, list):
                    raise ToolExecutionError(
                        f"Cannot index non-list value at {index_token}"
                    )
                try:
                    idx = int(index_token)
                except ValueError:
                    raise ToolExecutionError(
                        f"Invalid list index: {index_token}"
                    )
                if idx < 0 or idx >= len(current):
                    raise ToolExecutionError(
                        f"Index {idx} out of range for list of length "
                        f"{len(current)}"
                    )
                current = current[idx]

            else:
                raise ToolExecutionError(
                    f"Invalid path token: {token}"
                )

        return str(current)

    result = TEMPLATE_PATTERN.sub(replace_match, template)
    result = result.replace(r'\${', '${')

    return result


def _interpolate_arguments(
        args: dict[str, Any], session: SessionProtocol | None
    ) -> dict[str, Any]:
    """Recursively interpolate template variables in arguments."""
    if session is None:
        return args

    def process_value(value: Any) -> Any:
        if isinstance(value, str):
            interpolated = _interpolate_template(value, session)

            match = SIMPLE_PLACEHOLDER_PATTERN.fullmatch(value)
            if match:
                key_path = match.group(1)
                tokens = _tokenize_path(key_path)
                if tokens:
                    base_key = tokens[0]
                    result = session.recall(base_key)
                    if result is None:
                        raise ToolExecutionError(
                            f"Memory key not found: {base_key}"
                        )

                    i = 1
                    while i < len(tokens):
                        token = tokens[i]

                        if token == '.':
                            i += 1
                            if i >= len(tokens):
                                raise ToolExecutionError(
                                    "Invalid path: ends with dot"
                                )
                            next_token = tokens[i]
                            if not isinstance(result, dict):
                                raise ToolExecutionError(
                                    f"Cannot access key {next_token} on non-dict "
                                    "value"
                                )
                            result = result.get(next_token)
                            if result is None:
                                raise ToolExecutionError(
                                    f"Key not found: {next_token}"
                                )
                            i += 1
                        elif token == '[':
                            i += 1
                            if i >= len(tokens):
                                raise ToolExecutionError(
                                    "Invalid path: unclosed bracket"
                                )
                            index_token = tokens[i]
                            i += 1

                            if i >= len(tokens) or tokens[i] != ']':
                                raise ToolExecutionError(
                                    "Invalid path: missing closing bracket"
                                )
                            i += 1

                            if not isinstance(result, list):
                                raise ToolExecutionError(
                                    f"Cannot index non-list value at {index_token}"
                                )
                            try:
                                idx = int(index_token)
                            except ValueError:
                                raise ToolExecutionError(
                                    f"Invalid list index: {index_token}"
                                )
                            if idx < 0 or idx >= len(result):
                                raise ToolExecutionError(
                                    f"Index {idx} out of range for list of length "
                                    f"{len(result)}"
                                )
                            result = result[idx]
                        else:
                            raise ToolExecutionError(
                                f"Invalid path token: {token}"
                            )

                    return result
            return interpolated
        elif isinstance(value, list):
            return [process_value(item) for item in value]
        elif isinstance(value, dict):
            return {k: process_value(v) for k, v in value.items()}
        else:
            return value

    return {key: process_value(val) for key, val in args.items()}


def _generate_schema(func: Callable[..., Any]) -> dict[str, Any]:
    """Generate JSON schema from function type hints."""
    sig = inspect.signature(func)
    hints = get_type_hints(func)
    parameters = {}

    for param_name, param in sig.parameters.items():
        if param_name == "self" or param_name == "session":
            continue

        param_type = hints.get(param_name)
        if param_type is None:
            param_type = Any

        param_schema = _type_to_schema(param_type)

        if param.default is not inspect.Parameter.empty:
            default = param.default
            param_schema["default"] = (
                default.value if isinstance(default, Enum) else default
            )

        parameters[param_name] = param_schema

    required = [
        name
        for name, param in sig.parameters.items()
        if name != "self" and name != "session"
        and param.default is inspect.Parameter.empty
    ]

    return {
        "type": "object",
        "properties": parameters,
        "required": required,
    }


def _validate_args(args: dict[str, Any], schema: dict[str, Any]) -> None:
    """Basic type checking for tool arguments against schema."""
    properties = schema.get("properties", {})

    for key, value in args.items():
        if key not in properties:
            logger.warning(
                "Unknown argument %s provided for tool execution",
                key,
            )
            continue

        param_schema = properties[key]
        expected_type = param_schema.get("type")

        if value is None and param_schema.get("nullable"):
            continue

        if isinstance(value, Enum):
            allowed = param_schema.get("enum")
            if allowed is None:
                raise ToolExecutionError(
                    f"Invalid type for argument `{key}`: expected "
                    f"{expected_type}, got {type(value).__name__}"
                )
            if value.value not in allowed:
                raise ToolExecutionError(
                    f"Invalid value for argument `{key}`: "
                    f"{value.value!r}; expected one of {allowed}"
                )
            continue

        if expected_type is None:
            continue

        if  (   expected_type in ("integer", "number")
                and isinstance(value, bool)
            ):
            raise ToolExecutionError(
                f"Invalid type for argument `{key}`: expected "
                f"{expected_type}, got bool"
            )

        if expected_type == "string" and not isinstance(value, str):
            raise ToolExecutionError(
                f"Invalid type for argument `{key}`: expected "
                f"string, got {type(value).__name__}"
            )

        if expected_type == "integer" and not isinstance(value, int):
            raise ToolExecutionError(
                f"Invalid type for argument `{key}`: expected "
                f"integer, got {type(value).__name__}"
            )

        if expected_type == "number" and not isinstance(value, (int, float)):
            raise ToolExecutionError(
                f"Invalid type for argument `{key}`: expected "
                f"number, got {type(value).__name__}"
            )

        if expected_type == "boolean" and not isinstance(value, bool):
            raise ToolExecutionError(
                f"Invalid type for argument `{key}`: expected "
                f"boolean, got {type(value).__name__}"
            )


def _enum_to_schema(enum_class: type[Enum]) -> dict[str, Any]:
    """Build a JSON schema for an Enum whose member values are all
        `str` or `int`. The JSON type follows the value type; anything
        else raises `TypeError` at registration time.
    """
    values = [member.value for member in enum_class]
    type_assert(
        bool(values), f"enum {enum_class.__name__} has no members"
    )
    type_assert(
        all(
            isinstance(v, (str, int)) and not isinstance(v, bool)
            for v in values
        ),
        f"enum {enum_class.__name__} all values must be str or int, "
        f"got {[type(v).__name__ for v in values if type(v) not in (str, int)]}"
    )
    type_assert(
        all(type(v) is type(values[0]) for v in values),
        'all values must have same type'
    )
    schema_type = "string" if isinstance(values[0], str) else "integer"
    return {"type": schema_type, "enum": values}


def _type_to_schema(type_hint: Any) -> dict[str, Any]:
    """Convert Python type hint to JSON Schema."""
    if isinstance(type_hint, UnionType):
        types = getattr(type_hint, "__args__", ())
        if type(None) in types:
            non_none_types = [t for t in types if t is not type(None)]
            if len(non_none_types) == 1:
                base_schema = _type_to_schema(non_none_types[0])
                base_schema["nullable"] = True
                return base_schema
            schemas = [_type_to_schema(t) for t in non_none_types]
            return {"anyOf": schemas, "nullable": True}

        schemas = [_type_to_schema(t) for t in types]
        return {"anyOf": schemas}

    origin = getattr(type_hint, "__origin__", None)

    if origin is None:
        if isinstance(type_hint, type) and issubclass(type_hint, Enum):
            return _enum_to_schema(type_hint)
        if type_hint is str:
            return {"type": "string"}
        if type_hint is int:
            return {"type": "integer"}
        if type_hint is float:
            return {"type": "number"}
        if type_hint is bool:
            return {"type": "boolean"}

        return {"type": "object"}

    if origin is list:
        item_type = getattr(type_hint, "__args__", (Any,))[0]
        return {
            "type": "array",
            "items": _type_to_schema(item_type),
        }

    if origin is dict:
        value_type = getattr(type_hint, "__args__", (Any, Any))[1]
        return {
            "type": "object",
            "additionalProperties": _type_to_schema(value_type),
        }

    return {"type": "object"}


def _convert_type(value: Any, target_type: type) -> Any:
    """Convert value to target type if possible."""
    if target_type is str:
        return str(value)

    if target_type is int:
        if isinstance(value, (int, float)):
            return int(value)
        if isinstance(value, str):
            try:
                return int(value.split('.')[0])
            except ValueError:
                raise ToolExecutionError(
                    f"Cannot convert {value!r} to int"
                )
        raise ToolExecutionError(
            f"Cannot convert {type(value).__name__} to int"
        )

    if target_type is float:
        if isinstance(value, (int, float, str)):
            try:
                return float(value)
            except (ValueError, TypeError):
                raise ToolExecutionError(
                    f"Cannot convert {value!r} to float"
                )
        raise ToolExecutionError(
            f"Cannot convert {type(value).__name__} to float"
        )

    if target_type is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        if isinstance(value, str):
            return value.lower() in ("true", "1", "yes", "on")
        raise ToolExecutionError(
            f"Cannot convert {type(value).__name__} to bool"
        )

    if target_type is list:
        if isinstance(value, list):
            return value
        return [value]

    if target_type is dict:
        if isinstance(value, dict):
            return value
        raise ToolExecutionError(
            f"Cannot convert {type(value).__name__} to dict"
        )

    return value


async def _evaluate_value(
        value: Any,
        registry: ToolRegistry,
        session: SessionProtocol | None = None,
        tool_whitelist: set[str] | None = None,
    ) -> Any:
    """Recursively evaluate ToolCall objects in values."""
    if isinstance(value, ToolCall):
        if  (   tool_whitelist is not None
                and value.function.name not in tool_whitelist
            ):
            raise ToolExecutionError(
                f"Tool not allowed by whitelist: {value.function.name}"
            )
        if value.evaluated:
            return value.value

        result = await registry.execute_tool_call(
            value, session, tool_whitelist
        )
        value.value = result
        value.evaluated = True
        return result
    elif isinstance(value, list):
        return [
            await _evaluate_value(item, registry, session, tool_whitelist)
            for item in value
        ]
    elif isinstance(value, dict):
        return {
            k: await _evaluate_value(v, registry, session, tool_whitelist)
            for k, v in value.items()
        }
    return value


async def _convert_arguments_for_tool(
        args: dict[str, Any],
        tool_def: ToolDefinition,
        registry: ToolRegistry | None = None,
        session: SessionProtocol | None = None,
        tool_whitelist: set[str] | None = None,
    ) -> dict[str, Any]:
    """Convert argument types to match tool schema, evaluating nested
        ToolCall objects first.
    """
    converted = {}
    params = tool_def.parameters.get("properties", {})

    for key, value in args.items():
        if key in params:
            param_schema = params[key]
            param_type = param_schema.get("type")

            if value is None:
                converted[key] = None
                continue

            if param_type == "string":
                converted[key] = _convert_type(value, str)
            elif param_type == "integer":
                converted[key] = _convert_type(value, int)
            elif param_type == "number":
                converted[key] = _convert_type(value, float)
            elif param_type == "boolean":
                converted[key] = _convert_type(value, bool)
            elif param_type == "array":
                if not isinstance(value, list):
                    value = [value]
                if registry is not None:
                    value = await _evaluate_value(
                        value, registry, session, tool_whitelist
                    )
                item_schema = param_schema.get("items", {})
                item_type = item_schema.get("type")
                if item_type:
                    converted[key] = [
                        _convert_type(item, _python_type_from_schema(item_type))
                        for item in value
                    ]
                else:
                    converted[key] = value
            elif param_type == "object":
                converted[key] = _convert_type(value, dict)
            else:
                converted[key] = value
        else:
            converted[key] = value

    return converted


def _python_type_from_schema(schema_type: str) -> type:
    """Convert JSON schema type to Python type."""
    type_map = {
        "string": str,
        "integer": int,
        "number": float,
        "boolean": bool,
        "array": list,
        "object": dict,
    }
    return type_map.get(schema_type, object)


def _enum_from_hint(hint: Any) -> type[Enum] | None:
    """Return the Enum class stated by `hint`, either directly or as
        the single Enum member of a `X | None` union. Returns `None`
        when `hint` holds no Enum.
    """
    if isinstance(hint, UnionType):
        enums = [
            t for t in getattr(hint, "__args__", ())
            if isinstance(t, type) and issubclass(t, Enum)
        ]
        return enums[0] if len(enums) == 1 else None
    if isinstance(hint, type) and issubclass(hint, Enum):
        return hint
    return None


def _coerce_enum_args(
        args: dict[str, Any], tool_def: ToolDefinition,
        func: Callable[..., Any]
    ) -> dict[str, Any]:
    """Convert `str` or `int` arguments destined for Enum-typed
        parameters into Enum members, including parameters annotated
        as a nullable union. Enum members of the wrong class and
        invalid values raise `ToolExecutionError`.
    """
    properties = tool_def.parameters.get("properties", {})
    enum_keys = [
        key for key, value in args.items()
        if isinstance(value, (str, int, Enum))
        and "enum" in properties.get(key, {})
    ]
    if not enum_keys:
        return args

    converted = dict(args)
    hints = get_type_hints(func)
    for key in enum_keys:
        hint = _enum_from_hint(hints.get(key))
        if hint is None:
            continue
        value = converted[key]
        if isinstance(value, Enum):
            if type(value) is not hint:
                raise ToolExecutionError(
                    f"Invalid type for argument `{key}`: expected "
                    f"{hint.__name__}, got {type(value).__name__}"
                )
            continue
        try:
            converted[key] = hint(converted[key])
        except ValueError as e:
            valid = [member.value for member in hint]
            raise ToolExecutionError(
                f"Invalid value for argument `{key}`: "
                f"{args[key]!r}; expected one of {valid}"
            ) from e
    return converted


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        self._functions: dict[str, Callable[..., Any]] = {}

    def register_tool(self, tool: ToolDefinition, func: Callable[..., Any]) -> None:
        func.tool_def = tool
        self._tools[tool.name] = tool
        self._functions[tool.name] = func

    def unregister_tool(self, name: str) -> bool:
        """Remove a registered tool. Returns `True` if it was present."""
        if name not in self._tools:
            return False
        del self._tools[name]
        self._functions.pop(name, None)
        return True

    def get_tool(self, name: str,) -> ToolDefinition | None:
        return self._tools.get(name)

    def list_tools(self) -> list[ToolDefinition]:
        return list(self._tools.values())

    async def execute_tool_call(
            self, tool_call: ToolCall, session: SessionProtocol | None = None,
            tool_whitelist: set[str] | None = None
        ) -> Any:
        name = tool_call.function.name
        func = self._functions.get(name)

        if func is None:
            raise ToolExecutionError(f"Tool not found: {name}")

        if tool_whitelist is not None and name not in tool_whitelist:
            raise ToolExecutionError(f"Tool not allowed by whitelist: {name}")

        args = tool_call.function.arguments.copy()
        original_args = args.copy()

        tool_def = self._tools.get(name)

        if session is not None:
            args = _interpolate_arguments(args, session)

        had_nested_calls = any(isinstance(v, ToolCall) for v in args.values())

        for key, value in args.items():
            args[key] = await _evaluate_value(
                value, self, session, tool_whitelist
            )

        if tool_def is not None:
            if session is not None and args != original_args:
                args = await _convert_arguments_for_tool(
                    args, tool_def, self, session, tool_whitelist
                )
            elif had_nested_calls:
                args = await _convert_arguments_for_tool(
                    args, tool_def, self, session, tool_whitelist
                )

            args = _coerce_enum_args(args, tool_def, func)

            try:
                _validate_args(args, tool_def.parameters)
            except ToolExecutionError as e:
                logger.error(
                    "Argument validation failed for tool %s: %s",
                    name,
                    e,
                )
                raise

        logger.debug(
            "Executing tool %s with arguments: %s",
            name,
            args,
        )

        sig = inspect.signature(func)
        if "session" in sig.parameters and session is not None:
            args = args.copy()
            args["session"] = session

        try:
            if asyncio.iscoroutinefunction(func):
                result = await func(**args)
            else:
                result = await asyncio.to_thread(func, **args)
        except PermissionDeniedError as e:
            logger.warning(
                "Permission denied for tool %s: %s",
                name,
                e,
            )
            raise ToolExecutionError(
                f"Permission denied for {name}: {e}"
            ) from e
        except Exception as e:
            logger.error(
                "Error executing tool %s: %s",
                name,
                e,
            )
            raise ToolExecutionError(
                f"Tool execution failed for {name}: {e}"
            ) from e

        logger.debug("Tool %s executed successfully", name)
        return result


_registry = ToolRegistry()


def tool(
        name: str, description: str,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator to auto-register functions as tools."""
    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        schema = _generate_schema(func)

        tool_def = ToolDefinition(
            name=name,
            description=description,
            parameters=schema,
        )

        _registry.register_tool(tool_def, func)

        logger.debug("Registered tool: %s", name)
        return func

    return decorator


def register_tool(
        tool: ToolDefinition,
        func: Callable[..., Any],
    ) -> None:
    """Register tool in global registry."""
    return _registry.register_tool(tool, func)


def unregister_tool(name: str) -> bool:
    """Remove a tool from the global registry."""
    return _registry.unregister_tool(name)


def get_tool(name: str) -> ToolDefinition | None:
    """Get tool from global registry."""
    return _registry.get_tool(name)


def list_tools() -> list[ToolDefinition]:
    """List all tools from global registry."""
    return _registry.list_tools()


async def execute_tool_call(
        tool_call: ToolCall, session: SessionProtocol | None = None,
        tool_whitelist: set[str] | None = None,
    ) -> Any:
    """Execute tool call using global registry. Supports monadic
        tool calling where nested ToolCall objects can appear as
        parameter values. Nested calls are executed recursively before
        the parent call. Synchronous tools are dispatched to worker
        threads via `asyncio.to_thread` so they never block the event
        loop.
    """
    return await _registry.execute_tool_call(tool_call, session, tool_whitelist)
