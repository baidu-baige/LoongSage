"""JSON tool calls and arithmetic for the Countdown agent."""

import json
import re
from typing import Any

_TOOL_JSON_BLOCK = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_ARITHMETIC = re.compile(r"[0-9+*/() -]+")


def parse_tool_calls_from_text(text: str) -> list[dict[str, Any]]:
    """Read tool calls from fenced JSON blocks or a single bare JSON object."""
    calls = []
    for block in _TOOL_JSON_BLOCK.findall(text) or [text]:
        try:
            data = json.loads(block)
        except (ValueError, RecursionError):
            continue
        if isinstance(data, dict) and "tool" in data:
            calls.append({
                "name": str(data["tool"]),
                "arguments": {key: value for key, value in data.items() if key != "tool"},
            })
    return calls


def calculator_tool(expression: object) -> str:
    """Evaluate an expression using the four Countdown operators."""
    if not isinstance(expression, str) or not expression.strip(" "):
        return "Error: Provide a non-empty expression as text."
    if not _ARITHMETIC.fullmatch(expression) or "**" in expression or "//" in expression:
        return "Error: Use only integers, +, -, *, /, and parentheses."

    try:
        # The allowlist rules out names, strings, and operators outside the game.
        result = eval(expression.strip(" "), {"__builtins__": {}}, {})  # noqa: S307
        if not isinstance(result, (int, float)):
            return "Error: The expression must evaluate to a number."
        if isinstance(result, float) and result.is_integer():
            result = int(result)
        return str(result)
    except (ArithmeticError, SyntaxError, ValueError, TypeError, RecursionError) as exc:
        return f"Error: {exc}"
