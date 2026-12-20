"""Unit tests for SFT tokenization in coda.agentflow.tokenizer_manager.

Run: python -m pytest tests/ut/agentflow/test_sft_tokenizer.py -v
"""

import os

import pytest

from coda.agentflow.tokenizer_manager import DEFAULT_THINK_TAGS, ThreadedTokenizerManager
from coda.controller.sft_sampler import decode_trainable_tokens
from tests.ut.agentflow.fake_tokenizers import (
    FakeDeepSeekV4Tokenizer,
    FakeQwen3Tokenizer,
    FakeQwenNoPrefillTokenizer,
    FakeQwenThinkingOffTokenizer,
    FakeQwenTokenizer,
)

IM_END = "<|im_end|>"
# A ChatML assistant message's own render ends with "\n" after ``<|im_end|>``; as in verl it is trained.
TURN_END = IM_END + "\n"
# A Qwen3.5 turn without reasoning renders an empty think block; after the pre-filled
# "<think>\n" the model emits this.
EMPTY_REASONING = "\n</think>\n\n"
EOS = "<｜end▁of▁sentence｜>"

pytestmark = pytest.mark.usefixtures("stub_sglang_serving_chat")


def _manager(tokenizer, generation_prompt_kwargs=None):
    """Tokenizer manager whose ``tokenize`` runs in the calling thread."""
    return ThreadedTokenizerManager(tokenizer, num_workers=1, generation_prompt_kwargs=generation_prompt_kwargs)


def _spans(tokenizer, messages, tools=None, **template_kwargs):
    manager = _manager(tokenizer, template_kwargs)
    ids, mask = manager.tokenize(messages, tools=tools)
    assert len(ids) == len(mask)
    return decode_trainable_tokens(tokenizer, ids, mask)


# ---------------------------------------------------------------------------
# Probing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "tokenizer, generation_prompt",
    [
        pytest.param(FakeQwenTokenizer(), "<|im_start|>assistant\n<think>\n", id="prefills-think"),
        pytest.param(FakeQwenNoPrefillTokenizer(), "<|im_start|>assistant\n", id="no-prefill"),
        pytest.param(FakeQwenThinkingOffTokenizer(), "<|im_start|>assistant\n<think>\n\n</think>\n\n", id="off"),
    ],
)
def test_qwen_probes(tokenizer, generation_prompt):
    """The template rejects a system-only conversation, so the empty user message is the prefix."""
    manager = _manager(tokenizer)
    assert manager.non_assistant_prefix_message == {"role": "user", "content": ""}
    assert tokenizer.decode(manager.non_assistant_prefix) == "<|im_start|>user\n<|im_end|>\n"
    assert tokenizer.decode(manager.assistant_prefix) == "<|im_start|>user\n<|im_end|>\n" + generation_prompt


# ---------------------------------------------------------------------------
# Qwen3.5-style template
# ---------------------------------------------------------------------------

def test_single_turn_trains_only_assistant_content_and_closing_token():
    messages = [
        {"role": "system", "content": "be nice"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]
    assert _spans(FakeQwenTokenizer(), messages) == [EMPTY_REASONING + "hello" + TURN_END]


def test_multi_turn_trains_every_assistant_turn():
    messages = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2"},
    ]
    assert _spans(FakeQwenTokenizer(), messages) == [
        EMPTY_REASONING + "a1" + TURN_END,
        EMPTY_REASONING + "a2" + TURN_END,
    ]


def test_rejects_assistant_first_conversation():
    messages = [{"role": "assistant", "content": "hello"}]
    with pytest.raises(ValueError, match="must not start with an assistant message"):
        _manager(FakeQwenTokenizer()).tokenize(messages)


class _MappingArgumentsQwenTokenizer(FakeQwenTokenizer):
    """Renders tool_call arguments with ``.items()``, as Qwen3.5's ``arguments|items`` does."""

    def render(self, messages, tools, add_generation_prompt, **kwargs) -> str:
        text = super().render(messages, tools, add_generation_prompt, **kwargs)
        for msg in messages:
            for call in msg.get("tool_calls") or []:
                text += "".join(f"<{k}={v}>" for k, v in call["function"]["arguments"].items())
        return text


def test_json_string_tool_call_arguments_render_as_mappings():
    """OpenAI-style string arguments are parsed for the template; the input stays as given."""
    def conversation(arguments):
        call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": arguments}}
        return [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c1", "content": "r"},
            {"role": "assistant", "content": "done"},
        ]

    manager = _manager(_MappingArgumentsQwenTokenizer())
    messages = conversation('{"x": 1}')
    assert manager.tokenize(messages) == manager.tokenize(conversation({"x": 1}))
    assert messages == conversation('{"x": 1}')


def test_concatenated_messages_equal_the_whole_render():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_weather"}}]},
        {"role": "tool", "content": "sunny"},
        {"role": "assistant", "content": "It is sunny."},
    ]
    tools = [{"type": "function", "function": {"name": "get_weather"}}]
    tokenizer = FakeQwenTokenizer()
    ids, _ = _manager(tokenizer).tokenize(messages, tools=tools)
    assert ids == tokenizer.apply_chat_template(messages, tools=tools)


def test_tool_turns_are_context_only():
    messages = [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_weather"}}]},
        {"role": "tool", "content": "sunny"},
        {"role": "assistant", "content": "It is sunny."},
    ]
    tools = [{"type": "function", "function": {"name": "get_weather"}}]
    assert _spans(FakeQwenTokenizer(), messages, tools=tools) == [
        EMPTY_REASONING + "\n<tool_call>get_weather</tool_call>" + TURN_END,
        EMPTY_REASONING + "It is sunny." + TURN_END,
    ]


def test_parallel_tool_results_render_as_one_turn():
    """Consecutive tool messages render together, as an RL continuation turn does, so the
    template merges them into one user turn instead of opening one per message."""
    calls = [{"function": {"name": "ls", "arguments": {}}}, {"function": {"name": "pwd", "arguments": {}}}]
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": calls},
        {"role": "tool", "content": "OUT_A"},
        {"role": "tool", "content": "OUT_B"},
        {"role": "assistant", "content": "done"},
    ]
    tokenizer = FakeQwenTokenizer()
    ids, _ = _manager(tokenizer).tokenize(messages)
    assert ids == tokenizer.apply_chat_template(messages)
    assert "OUT_A\n</tool_response>\n<tool_response>\nOUT_B" in tokenizer.decode(ids)


class _MappingArgumentsQwenTokenizer(FakeQwenTokenizer):
    """Like Qwen3.5's template (``arguments|items``), rejects tool-call arguments that are not a mapping."""

    def render(self, messages, tools, add_generation_prompt, **kwargs) -> str:
        for msg in messages:
            for call in msg.get("tool_calls") or []:
                if not isinstance(call["function"].get("arguments", {}), dict):
                    raise TypeError("Can only get item pairs from a mapping.")
        return super().render(messages, tools, add_generation_prompt, **kwargs)


def test_json_string_tool_call_arguments_are_parsed():
    """OpenAI-format rows keep arguments as JSON strings; they are parsed for the template,
    as ``TrajectoryParser`` does, without changing the caller's messages."""
    call = {"function": {"name": "bash", "arguments": '{"command": "ls"}'}}
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "content": "OUT"},
        {"role": "assistant", "content": "done"},
    ]
    assert _spans(_MappingArgumentsQwenTokenizer(), messages) == [
        EMPTY_REASONING + "\n<tool_call>bash</tool_call>" + TURN_END,
        EMPTY_REASONING + "done" + TURN_END,
    ]
    assert call["function"]["arguments"] == '{"command": "ls"}'


def test_prefilled_think_tag_is_not_trained_but_reasoning_is():
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a", "reasoning_content": "r"},
    ]
    assert _spans(FakeQwenTokenizer(), messages) == ["r\n</think>\n\na" + TURN_END]


def test_no_prefill_trains_models_own_think_tag():
    """Without a pre-filled prefix the model emits ``<think>`` itself, so it is trained."""
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a", "reasoning_content": "r"},
    ]
    assert _spans(FakeQwenNoPrefillTokenizer(), messages) == ["<think>\nr\n</think>\n\na" + TURN_END]


def test_history_reasoning_is_trained():
    """A message rendered on its own keeps its reasoning, which the whole render drops on
    history turns; the per-message tokens are trained."""
    messages = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1", "reasoning_content": "r1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2", "reasoning_content": "r2"},
    ]
    tokenizer = FakeQwenTokenizer()
    ids, mask = _manager(tokenizer).tokenize(messages)
    assert decode_trainable_tokens(tokenizer, ids, mask) == [
        "r1\n</think>\n\na1" + TURN_END,
        "r2\n</think>\n\na2" + TURN_END,
    ]
    assert ids != tokenizer.apply_chat_template(messages)


def test_closing_token_quoted_in_content_is_trained():
    """Each message is masked as a whole, so content quoting ``<|im_end|>`` does not cut it short."""
    messages = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "say " + IM_END}]
    assert _spans(FakeQwenTokenizer(), messages) == [EMPTY_REASONING + "say " + IM_END + TURN_END]


def test_newline_after_closing_token_is_trained():
    """As in verl, an assistant message's whole render after the generation prompt is
    trained, including ChatML's "\\n" after ``<|im_end|>``."""
    tokenizer = FakeQwenTokenizer()
    messages = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    ids, mask = _manager(tokenizer).tokenize(messages)
    assert tokenizer.decode(ids).endswith(IM_END + "\n")
    assert mask[-1] == 1


# ---------------------------------------------------------------------------
# Qwen3.6: the empty think block's two newlines merge into one token
# ---------------------------------------------------------------------------

EMPTY_USER = [{"role": "user", "content": ""}]
THINKING_ON = {"enable_thinking": True}
THINKING_OFF = {"enable_thinking": False}
# The default think-close tag, referenced rather than spelled out: writing the tag
# literally here is brittle under tooling that escapes angle-bracketed tags.
THINK_END = DEFAULT_THINK_TAGS[1]


def _merged_newline_qwen(
    separator: str, *, distinct_thinking_off_prompt: bool = True, preamble: str = ""
) -> FakeQwenTokenizer:
    """Qwen3.6-like: every ``"\\n"`` is ``separator``, and adjacent ones merge into one token.

    The generation prompt pre-fills ``" thinking" + separator``; a reply without reasoning
    renders ``" thinking" + separator * 2 + "</think>" + separator * 2``, whose two adjacent
    separators are one token.  The default prompt is a string prefix of that render but not a
    token prefix, which is the bug Qwen3.6 hit.  With ``distinct_thinking_off_prompt=False``
    both modes render the same generation prompt, as a template that ignores the flag does.
    """

    class _MergedNewlineQwen(FakeQwenTokenizer):
        special_tokens = ("<|im_start|>", IM_END, " thinking", "</think>", separator * 2)

        def render(self, messages, tools, add_generation_prompt, **kwargs) -> str:
            text = super().render(messages, tools, add_generation_prompt, **kwargs)
            if kwargs.get("enable_thinking"):
                text = preamble + text
            if add_generation_prompt and kwargs.get("enable_thinking") is False and distinct_thinking_off_prompt:
                text = text.removesuffix(self.gen_prompt_suffix) + FakeQwenThinkingOffTokenizer.gen_prompt_suffix
            return text.replace("\n\n", separator * 2).replace("\n", separator)

    return _MergedNewlineQwen()


def _prompt(tokenizer, **template_kwargs) -> list[int]:
    """Token ids a user turn adds before its reply."""
    return tokenizer.apply_chat_template(
        EMPTY_USER, tokenize=True, add_generation_prompt=True, **template_kwargs
    )


def _reply(tokenizer, message, **template_kwargs) -> list[int]:
    """Token ids a reply adds after its prompt."""
    return tokenizer.apply_chat_template(
        [*EMPTY_USER, message], tokenize=True, **template_kwargs
    )[len(_prompt(tokenizer, **template_kwargs)):]


@pytest.mark.parametrize("separator", ["\n", "|"])
def test_direct_reply_uses_the_thinking_off_prompt(separator):
    """A direct reply continues the thinking-off prompt, whose empty think block is one token,
    instead of raising on the pre-filled " thinking" prompt that its render cannot continue."""
    tokenizer = _merged_newline_qwen(separator)
    messages = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    ids, mask = _manager(tokenizer, THINKING_ON).tokenize(messages)

    reply = _reply(tokenizer, {"role": "assistant", "content": "a"}, **THINKING_OFF)
    assert ids == tokenizer.apply_chat_template(messages, tokenize=True, **THINKING_OFF)
    assert decode_trainable_tokens(tokenizer, ids, mask) == ["a" + IM_END + separator]
    # The empty think block is prompt, not supervision: only the answer is trained.
    assert mask == [0] * (len(ids) - len(reply)) + [1] * len(reply)


@pytest.mark.parametrize("separator", ["\n", "|"])
@pytest.mark.parametrize("direct_first", [True, False], ids=["direct-then-reasoning", "reasoning-then-direct"])
def test_mixed_direct_and_reasoning_replies_share_one_context(separator, direct_first):
    """Each reply is tokenized against its own generation prompt, and both prompts stay untrained."""
    tokenizer = _merged_newline_qwen(separator)
    direct = {"role": "assistant", "content": "a1"}
    reasoning = {"role": "assistant", "content": "a2", "reasoning_content": "r2"}
    first, second = (direct, reasoning) if direct_first else (reasoning, direct)
    messages = [
        {"role": "system", "content": "be nice"},
        {"role": "user", "content": "q1"},
        first,
        {"role": "user", "content": "q2"},
        second,
    ]
    ids, mask = _manager(tokenizer, THINKING_ON).tokenize(messages)

    # Expected pieces as the template renders them: the opening context, the continuation
    # user turn, and each reply after its own generation prompt.
    user_turn = tokenizer.apply_chat_template(EMPTY_USER, tokenize=True, **THINKING_ON)
    on_prompt = tokenizer.apply_chat_template(
        EMPTY_USER, tokenize=True, add_generation_prompt=True, **THINKING_ON
    )[len(user_turn):]
    off_prompt = tokenizer.apply_chat_template(
        EMPTY_USER, tokenize=True, add_generation_prompt=True, **THINKING_OFF
    )[len(user_turn):]
    context = tokenizer.apply_chat_template(messages[:2], tokenize=True, **THINKING_ON)
    continuation = tokenizer.apply_chat_template(
        [*EMPTY_USER, messages[3]], tokenize=True, **THINKING_ON
    )[len(user_turn):]
    first_ids = _reply(tokenizer, first, **(THINKING_OFF if direct_first else THINKING_ON))
    second_ids = _reply(tokenizer, second, **(THINKING_ON if direct_first else THINKING_OFF))
    first_prompt = off_prompt if direct_first else on_prompt
    second_prompt = on_prompt if direct_first else off_prompt

    assert ids == context + first_prompt + first_ids + continuation + second_prompt + second_ids
    assert mask == (
        [0] * (len(context) + len(first_prompt))
        + [1] * len(first_ids)
        + [0] * (len(continuation) + len(second_prompt))
        + [1] * len(second_ids)
    )
    turn_end = IM_END + separator
    direct_span = "a1" + turn_end
    reasoning_span = "r2" + separator + THINK_END + separator * 2 + "a2" + turn_end
    expected = [direct_span, reasoning_span] if direct_first else [reasoning_span, direct_span]
    assert decode_trainable_tokens(tokenizer, ids, mask) == expected


@pytest.mark.parametrize("kwargs", [{}, THINKING_OFF])
def test_no_thinking_override_reuses_configured_prefix(kwargs):
    manager = _manager(_merged_newline_qwen("\n"), kwargs)
    assert manager.empty_user_prefix_no_thinking is manager.empty_user_prefix
    assert manager.assistant_prefix_no_thinking is manager.assistant_prefix


def test_whitespace_reasoning_uses_no_thinking_prefix():
    tokenizer = FakeQwen3Tokenizer()
    messages = [*EMPTY_USER, {"role": "assistant", "content": "a", "reasoning_content": " "}]
    ids, mask = _manager(tokenizer, THINKING_ON).tokenize(messages)
    assert ids == tokenizer.apply_chat_template(messages, tokenize=True, **THINKING_ON)
    assert decode_trainable_tokens(tokenizer, ids, mask) == ["a" + TURN_END]


def test_direct_replies_keep_configured_system_and_tool_context(monkeypatch):
    tokenizer = _merged_newline_qwen("\n", preamble="effort: high\n")
    manager = _manager(tokenizer, THINKING_ON)
    assert manager.empty_user_prefix != manager.empty_user_prefix_no_thinking
    modes = []
    render = tokenizer.render

    def record_mode(*args, **kwargs):
        modes.append(kwargs["enable_thinking"])
        return render(*args, **kwargs)

    monkeypatch.setattr(tokenizer, "render", record_mode)
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "call"},
        {"role": "tool", "content": "result"},
        {"role": "assistant", "content": "answer"},
    ]
    ids, mask = manager.tokenize(messages)
    assert modes == [True, False, True, False]
    assert ids == tokenizer.apply_chat_template(messages, tokenize=True, **THINKING_ON)
    assert decode_trainable_tokens(tokenizer, ids, mask) == ["call" + TURN_END, "answer" + TURN_END]


def test_incompatible_prompt_still_raises():
    tokenizer = _merged_newline_qwen("\n", distinct_thinking_off_prompt=False)
    messages = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    with pytest.raises(ValueError, match="does not continue the generation prompt"):
        _manager(tokenizer, THINKING_ON).tokenize(messages)


class _UnprefilledReplyQwen(FakeQwenTokenizer):
    """Renders a reply without the think block its generation prompt announces."""

    def render(self, messages, tools, add_generation_prompt, **kwargs) -> str:
        text = super().render(messages, tools, add_generation_prompt, **kwargs)
        if add_generation_prompt and kwargs.get("enable_thinking") is False:
            text = text.removesuffix(self.gen_prompt_suffix) + FakeQwenThinkingOffTokenizer.gen_prompt_suffix
        if messages[-1]["role"] == "assistant" and not messages[-1].get("reasoning_content"):
            text = text.replace(FakeQwenThinkingOffTokenizer.gen_prompt_suffix, "", 1)
        return text


def test_incompatible_direct_reply_still_raises():
    manager = _manager(_UnprefilledReplyQwen(), THINKING_ON)
    with pytest.raises(ValueError, match="does not continue the generation prompt"):
        manager.tokenize([*EMPTY_USER, {"role": "assistant", "content": "a"}])


# ---------------------------------------------------------------------------
# DeepSeek-V4 official encoder layout
# ---------------------------------------------------------------------------

def test_deepseek_probes_bos_and_no_generation_prompt():
    """The encoder ends every trailing user message with the assistant header itself."""
    tokenizer = FakeDeepSeekV4Tokenizer()
    manager = _manager(tokenizer)
    assert tokenizer.decode(manager.non_assistant_prefix) == "<｜begin▁of▁sentence｜>"
    # No generation prompt follows the empty user message: its render already ends with the header.
    assert tokenizer.decode(manager.assistant_prefix) == "<｜begin▁of▁sentence｜><｜User｜><｜Assistant｜></think>"


def test_deepseek_chat_mode_trains_content_and_eos():
    messages = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2"},
    ]
    assert _spans(FakeDeepSeekV4Tokenizer(), messages) == ["a1" + EOS, "a2" + EOS]


def test_deepseek_thinking_mode_trains_reasoning():
    """The user message's render ends with the pre-filled "<think>"; the reasoning after it is trained."""
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a", "reasoning_content": "r"},
    ]
    assert _spans(FakeDeepSeekV4Tokenizer(), messages, thinking=True) == ["r</think>a" + EOS]


MULTI_TURN_REASONING = [
    {"role": "user", "content": "q1"},
    {"role": "assistant", "content": "a1", "reasoning_content": "r1"},
    {"role": "user", "content": "q2"},
    {"role": "assistant", "content": "a2", "reasoning_content": "r2"},
]


def test_deepseek_thinking_keeps_every_turns_reasoning():
    """Rendered on its own, a history turn keeps the reasoning the whole render drops."""
    spans = _spans(FakeDeepSeekV4Tokenizer(), MULTI_TURN_REASONING, thinking=True)
    assert spans == ["r1</think>a1" + EOS, "r2</think>a2" + EOS]


def test_deepseek_tools_keep_reasoning_on_every_turn():
    tools = [{"type": "function", "function": {"name": "f"}}]
    spans = _spans(FakeDeepSeekV4Tokenizer(), MULTI_TURN_REASONING, tools=tools, thinking=True)
    assert spans == ["r1</think>a1" + EOS, "r2</think>a2" + EOS]


def test_deepseek_tool_result_turns_are_context_only():
    messages = [
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "call"},
        {"role": "tool", "content": "OUT"},
        {"role": "assistant", "content": "final"},
    ]
    assert _spans(FakeDeepSeekV4Tokenizer(), messages) == ["call" + EOS, "final" + EOS]


def test_deepseek_consecutive_tool_results_render_as_one_turn():
    """Parallel tool results are rendered together, as the router's delta tokenization
    does, so the encoder merges them into one user turn as in the whole render."""
    messages = [
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "call"},
        {"role": "tool", "content": "OUT1"},
        {"role": "tool", "content": "OUT2"},
        {"role": "assistant", "content": "final"},
    ]
    tokenizer = FakeDeepSeekV4Tokenizer()
    ids, mask = _manager(tokenizer).tokenize(messages)
    assert ids == tokenizer.apply_chat_template(messages)
    assert decode_trainable_tokens(tokenizer, ids, mask) == ["call" + EOS, "final" + EOS]


# ---------------------------------------------------------------------------
# Optional: real HF tokenizer (fake tokenizers cannot catch BPE quirks)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    not os.environ.get("CODA_SFT_REAL_TOKENIZER"),
    reason="set CODA_SFT_REAL_TOKENIZER=<hf tokenizer dir> to run",
)
def test_real_tokenizer_trains_answers_but_not_generation_prompt():
    transformers = pytest.importorskip("transformers")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        os.environ["CODA_SFT_REAL_TOKENIZER"], trust_remote_code=True
    )
    manager = _manager(tokenizer, THINKING_ON)
    messages = [
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "4"},
        {"role": "user", "content": "And 3+3?"},
        {"role": "assistant", "content": "6"},
    ]
    ids, mask = manager.tokenize(messages)
    spans = decode_trainable_tokens(tokenizer, ids, mask)
    empty_user = [{"role": "user", "content": ""}]
    rendered = tokenizer.apply_chat_template(empty_user, tokenize=True)
    generation_prompt = tokenizer.decode(
        tokenizer.apply_chat_template(empty_user, tokenize=True, add_generation_prompt=True)[len(rendered):]
    )

    # One span per assistant turn, without the generation prompt.
    assert len(spans) == 2
    for span, answer in zip(spans, ("4", "6")):
        assert answer in span
        assert not (generation_prompt and generation_prompt in span)
