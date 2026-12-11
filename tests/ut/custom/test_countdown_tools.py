import pytest

from coda.custom.countdown.reward import evaluate_equation
from coda.custom.countdown.tools import calculator_tool, parse_tool_calls_from_text


@pytest.mark.parametrize(
    "response",
    [
        '{"tool": "calculator", "expression": "7 / 2"}',
        'Try this:\n```json\n{"tool": "calculator", "expression": "7 / 2"}\n```',
        '```\n{"tool": "calculator", "expression": "7 / 2"}\n```',
    ],
)
def test_parse_tool_call(response):
    assert parse_tool_calls_from_text(response) == [
        {"name": "calculator", "arguments": {"expression": "7 / 2"}},
    ]


def test_parse_multiple_tool_calls():
    response = (
        '```json\n{"tool": "calculator", "expression": "1 + 2"}\n```\n'
        '```json\n{"answer": 3}\n```\n'
        '```json\n{"tool": "calculator", "expression": "3 * 4"}\n```'
    )
    assert parse_tool_calls_from_text(response) == [
        {"name": "calculator", "arguments": {"expression": "1 + 2"}},
        {"name": "calculator", "arguments": {"expression": "3 * 4"}},
    ]


@pytest.mark.parametrize("response", ["plain text", '{"answer": 3}', '```json\n{"tool":}\n```'])
def test_ignore_non_tool_output(response):
    assert parse_tool_calls_from_text(response) == []


@pytest.mark.parametrize(
    ("expression", "formatted"),
    [
        ("(7 - 2) * 3", "15"),
        ("7 / 2", "3.5"),
        ("6 / 2", "3"),
        ("-3 + 2", "-1"),
    ],
)
def test_calculator_and_reward_accept_same_arithmetic(expression, formatted):
    assert calculator_tool(expression) == formatted
    assert evaluate_equation(expression) == float(formatted)


@pytest.mark.parametrize(
    "expression", ["2 ** 3", "7 // 2", "1.5 * 4", "7 % 2", "x + 2", "7 / 0", "()", "(", ""]
)
def test_calculator_and_reward_reject_invalid_arithmetic(expression):
    assert calculator_tool(expression).startswith("Error:")
    assert evaluate_equation(expression) is None


def test_calculator_handles_non_text_argument():
    assert calculator_tool(7).startswith("Error:")
