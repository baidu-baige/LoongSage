"""Unit tests for ``coda.agentflow.router.parser``."""

import array
import asyncio
import base64
import copy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import torch
from starlette.requests import Request
from starlette.responses import Response

# coda.agentflow.router.parser imports six symbols from
# sglang.srt.parser.template_detection, which only exists in the sglang build the
# project's Dockerfile pins (lmsysorg/sglang:v0.5.16). Skip rather than fail
# collection on other sglang versions.
pytest.importorskip(
    "sglang.srt.parser.template_detection",
    reason="sglang.srt.parser.template_detection is unavailable in this sglang build",
)

from coda.agentflow.router.parser import (
    TrajectoryParser,
    TurnInputContext,
    decode_generate_body,
    deserialize_routed_experts,
    is_passthrough_response,
)
from coda.agentflow.router.parser_middleware import ParserMiddleware
from coda.agentflow import tokenizer_manager
from coda.agentflow.tokenizer_manager import (
    DEEPSEEK_V4_MODEL_FAMILY,
    DEEPSEEK_V41_MODEL_FAMILY,
    ThreadedTokenizerManager,
    _deepseek_official_family,
    _deepseek_v4_thinking_mode,
    _wrap_deepseek_v4_tokenizer,
)
from coda.agentflow.trajectory_store import Segment, Trajectory, TrajectoryStore, TrajectoryStatus, Triplet
from tests.ut.agentflow.fake_tokenizers import FakeQwenTokenizer


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, "chat"),
        ({"enable_thinking": False}, "chat"),
        ({"enable_thinking": True}, "thinking"),
        ({"thinking": True}, "thinking"),
    ],
)
def test_deepseek_v4_thinking_mode(kwargs: dict, expected: str) -> None:
    assert _deepseek_v4_thinking_mode(kwargs) == expected


class FakeDeepSeekV4Tokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        return list(text.encode())

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        return bytes(token_ids).decode()


def test_deepseek_v4_tokenizer_uses_official_encoder() -> None:
    tokenizer = _wrap_deepseek_v4_tokenizer(
        FakeDeepSeekV4Tokenizer(), DEEPSEEK_V4_MODEL_FAMILY
    )
    tools = [{
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a command",
            "parameters": {
                "type": "object",
                "properties": {"cmd": {"type": "string"}},
            },
        },
    }]

    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "inspect"}],
        tools=tools,
        tokenize=False,
        enable_thinking=False,
    )

    assert prompt.startswith("<｜begin▁of▁sentence｜>")
    assert "<｜DSML｜tool_calls>" in prompt
    assert '"name": "bash"' in prompt
    assert prompt.endswith("<｜Assistant｜></think>")


@pytest.mark.parametrize(
    ("model_type", "arch", "expected"),
    [
        ("deepseek_v41", "DeepseekV41ForCausalLM", DEEPSEEK_V41_MODEL_FAMILY),
        ("deepseek_v4", "DeepseekV4ForCausalLM", DEEPSEEK_V4_MODEL_FAMILY),
        ("qwen3", "Qwen3ForCausalLM", None),
    ],
)
def test_deepseek_official_family_detection(
    tmp_path, model_type: str, arch: str, expected: str | None
) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": model_type, "architectures": [arch]}), encoding="utf-8"
    )

    assert _deepseek_official_family(str(tmp_path)) == expected


def test_deepseek_v41_tokenizer_uses_official_encoder() -> None:
    tokenizer = _wrap_deepseek_v4_tokenizer(
        FakeDeepSeekV4Tokenizer(), DEEPSEEK_V41_MODEL_FAMILY
    )

    assert tokenizer.model_family == DEEPSEEK_V41_MODEL_FAMILY
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "inspect"}],
        tokenize=False,
        enable_thinking=True,
    )

    assert prompt.startswith("<｜begin▁of▁sentence｜>")
    assert "<｜User｜>inspect" in prompt
    assert prompt.endswith("<｜Assistant｜><think>")


_DS_BOS = "<｜begin▁of▁sentence｜>"
_DS_EOS = "<｜end▁of▁sentence｜>"
_V41_EFFORT = "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
# deepseek-recipe's default (`high`) V4 thinking-mode effort, which SGLang v0.5.23 renders too.
_V4_EFFORT = (
    "Reasoning Effort: Absolute maximum with no shortcuts permitted.\n"
    "You MUST be very thorough in your thinking and comprehensively decompose the problem to resolve "
    "the root cause, rigorously stress-testing your logic against all potential paths, edge cases, "
    "and adversarial scenarios.\n"
    "Explicitly write out your entire deliberation process, documenting every intermediate step, "
    "considered alternative, and rejected hypothesis to ensure absolutely no assumption is left unchecked.\n\n"
)


# Fragments the tokenizer manager renders: SGLang v0.5.21's encode_messages layout, with
# the reasoning effort of SGLang v0.5.23 (recipe's default).
@pytest.mark.parametrize(
    ("family", "messages", "thinking", "expected"),
    [
        # The empty-system probe has no generation header.
        (DEEPSEEK_V4_MODEL_FAMILY, [{"role": "system", "content": ""}], False, _DS_BOS),
        (DEEPSEEK_V4_MODEL_FAMILY, [{"role": "system", "content": ""}], True, _DS_BOS + _V4_EFFORT),
        (DEEPSEEK_V41_MODEL_FAMILY, [{"role": "system", "content": ""}], False, _DS_BOS + "<｜System｜>"),
        (DEEPSEEK_V41_MODEL_FAMILY, [{"role": "system", "content": ""}], True, _DS_BOS + "<｜System｜>" + _V41_EFFORT),
        # A trailing assistant message keeps its reasoning and ends with EOS, no header after it.
        (
            DEEPSEEK_V4_MODEL_FAMILY,
            [{"role": "user", "content": ""}, {"role": "assistant", "content": "hi", "reasoning_content": "r"}],
            True,
            _DS_BOS + _V4_EFFORT + "<｜User｜><｜Assistant｜><think>r</think>hi" + _DS_EOS,
        ),
        (
            DEEPSEEK_V41_MODEL_FAMILY,
            [{"role": "user", "content": ""}, {"role": "assistant", "content": "hi", "reasoning_content": "r"}],
            True,
            _DS_BOS + "<｜System｜>" + _V41_EFFORT + "<｜User｜><｜Assistant｜><think>r</think>hi" + _DS_EOS,
        ),
        # Chat mode renders no reasoning, even for the trailing assistant message.
        (
            DEEPSEEK_V4_MODEL_FAMILY,
            [{"role": "user", "content": ""}, {"role": "assistant", "content": "hi", "reasoning_content": "r"}],
            False,
            _DS_BOS + "<｜User｜><｜Assistant｜></think>hi" + _DS_EOS,
        ),
        # V4 thinking mode renders recipe's default effort, before the first system content.
        (
            DEEPSEEK_V4_MODEL_FAMILY,
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}],
            True,
            _DS_BOS + _V4_EFFORT + "sys<｜User｜>q<｜Assistant｜><think>",
        ),
        # Text parts are joined by a blank line.
        (
            DEEPSEEK_V41_MODEL_FAMILY,
            [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}],
            False,
            _DS_BOS + "<｜User｜>a\n\nb<｜Assistant｜></think>",
        ),
        # V4.1 renders each image as the image token, abutting its neighbours.
        (
            DEEPSEEK_V41_MODEL_FAMILY,
            [
                {
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": "x"}}, {"type": "text", "text": "Find x."}],
                }
            ],
            False,
            _DS_BOS + "<｜User｜><｜deepseek_image｜>Find x.<｜Assistant｜></think>",
        ),
        (
            DEEPSEEK_V41_MODEL_FAMILY,
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "a"},
                        {"type": "image_url", "image_url": {"url": "x"}},
                        {"type": "image_url", "image_url": {"url": "y"}},
                        {"type": "text", "text": "b"},
                    ],
                }
            ],
            False,
            _DS_BOS + "<｜User｜>a<｜deepseek_image｜><｜deepseek_image｜>b<｜Assistant｜></think>",
        ),
    ],
)
def test_deepseek_recipe_wrapper_matches_official_encoder(
    family: str, messages: list[dict], thinking: bool, expected: str
) -> None:
    tokenizer = _wrap_deepseek_v4_tokenizer(FakeDeepSeekV4Tokenizer(), family)

    prompt = tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=thinking)

    assert prompt == expected


def test_deepseek_v4_recipe_wrapper_rejects_image_content() -> None:
    tokenizer = _wrap_deepseek_v4_tokenizer(FakeDeepSeekV4Tokenizer(), DEEPSEEK_V4_MODEL_FAMILY)

    with pytest.raises(ValueError, match="text content only"):
        tokenizer.apply_chat_template(
            [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}], tokenize=False
        )


def test_deepseek_v41_recipe_wrapper_rejects_other_non_text_parts() -> None:
    tokenizer = _wrap_deepseek_v4_tokenizer(FakeDeepSeekV4Tokenizer(), DEEPSEEK_V41_MODEL_FAMILY)

    with pytest.raises(ValueError, match="text content only"):
        tokenizer.apply_chat_template([{"role": "user", "content": [{"type": "video_url"}]}], tokenize=False)


def test_deepseek_v4_empty_system_is_only_bos() -> None:
    tokenizer = _wrap_deepseek_v4_tokenizer(
        FakeDeepSeekV4Tokenizer(), DEEPSEEK_V4_MODEL_FAMILY
    )

    manager = ThreadedTokenizerManager(tokenizer, num_workers=1)

    assert manager.non_assistant_prefix_message == {"role": "system", "content": ""}
    assert manager.non_assistant_prefix == list("<｜begin▁of▁sentence｜>".encode())


def test_deepseek_v4_first_turn_encodes_tools_in_system_prompt() -> None:
    tokenizer = _wrap_deepseek_v4_tokenizer(
        FakeDeepSeekV4Tokenizer(), DEEPSEEK_V4_MODEL_FAMILY
    )

    async def apply_chat_template(messages, **kwargs):
        return tokenizer.apply_chat_template(messages, **kwargs)

    manager = SimpleNamespace(
        model_family="deepseek_v4",
        think_tags=("<think>", "</think>"),
        apply_chat_template=apply_chat_template,
    )
    parser = TrajectoryParser(
        trajectory_store=TrajectoryStore(),
        tokenizer_manager=manager,
    )
    trajectory = Trajectory(trajectory_id="traj-dsv4-tools", prompt_id="prompt-0")
    tools = [{
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a command",
            "parameters": {
                "type": "object",
                "properties": {"cmd": {"type": "string"}},
            },
        },
    }]

    turn = asyncio.run(parser.build_turn_input(
        trajectory,
        messages=[{"role": "user", "content": "inspect"}],
        tools=tools,
    ))
    prompt = bytes(turn.input_ids).decode()

    assert prompt.count("## Tools") == 1
    assert '"name": "bash"' in prompt
    assert prompt.endswith("<｜Assistant｜></think>")


def test_deepseek_v4_continuation_strips_only_bos() -> None:
    tokenizer = _wrap_deepseek_v4_tokenizer(
        FakeDeepSeekV4Tokenizer(), DEEPSEEK_V4_MODEL_FAMILY
    )
    async def apply_chat_template(messages, **kwargs):
        return tokenizer.apply_chat_template(messages, **kwargs)

    manager = SimpleNamespace(
        non_assistant_prefix_message={"role": "system", "content": ""},
        non_assistant_prefix=list("<｜begin▁of▁sentence｜>".encode()),
        model_family="deepseek_v4",
        think_tags=("<think>", "</think>"),
        apply_chat_template=apply_chat_template,
    )
    parser = TrajectoryParser(
        trajectory_store=TrajectoryStore(),
        tokenizer_manager=manager,
    )
    messages = [
        {"role": "system", "content": ""},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_0",
                "type": "function",
                "function": {"name": "bash", "arguments": '{"cmd":"pwd"}'},
            }],
        },
        {"role": "tool", "tool_call_id": "call_0", "content": "/repo"},
    ]

    full_ids = asyncio.run(manager.apply_chat_template(messages, add_generation_prompt=True))
    continuation_ids = asyncio.run(parser._tokenize_delta_messages(messages[1:]))

    assert continuation_ids == full_ids[len(manager.non_assistant_prefix):]
    # deepseek-recipe opens an assistant turn with its header even right after the system
    # message (SGLang v0.5.21's encoder rendered the calls block right after BOS).
    assert bytes(continuation_ids).decode().startswith("<｜Assistant｜></think>\n\n<｜DSML｜tool_calls>")
    assert "<tool_result>/repo</tool_result>" in bytes(continuation_ids).decode()


def test_tokenize_delta_falls_back_to_empty_user_for_qwen35_style_template() -> None:
    """Templates that reject system-only conversations (Qwen3.5) render the delta behind an empty user."""
    manager = ThreadedTokenizerManager(FakeQwenTokenizer(), num_workers=1)
    parser = TrajectoryParser(
        trajectory_store=TrajectoryStore(),
        tokenizer_manager=manager,
        reasoning_parser=False,
        tool_call_parser=False,
    )
    delta = [
        {"role": "assistant", "content": "a"},
        {"role": "tool", "content": "r"},
    ]

    try:
        delta_ids = asyncio.run(parser._tokenize_delta_messages(delta))
    finally:
        manager.shutdown()

    # the empty user message's render is stripped
    assert manager.non_assistant_prefix_message == {"role": "user", "content": ""}
    assert manager.tokenizer.decode(delta_ids) == (
        "<|im_start|>assistant\n<think>\n\n</think>\n\na<|im_end|>\n"
        "<|im_start|>user\n<tool_response>\nr\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n<think>\n"
    )


def test_deepseek_v4_process_initializer_wraps_worker_tokenizer(tmp_path) -> None:
    (tmp_path / "config.json").write_text(json.dumps({
        "architectures": ["DeepseekV4ForCausalLM"],
    }))
    fake_tokenizer = FakeDeepSeekV4Tokenizer()

    with patch("transformers.AutoTokenizer.from_pretrained", return_value=fake_tokenizer):
        tokenizer_manager._init_process_tokenizer(str(tmp_path), None)

    assert tokenizer_manager._PROCESS_TOKENIZER.model_family == "deepseek_v4"
    prompt = tokenizer_manager._PROCESS_TOKENIZER.apply_chat_template(
        [{"role": "user", "content": "hello"}],
        tokenize=False,
    )
    assert prompt.endswith("<｜Assistant｜></think>")


def make_parser(r3_enabled: bool = True) -> TrajectoryParser:
    """Create a parser with the minimum tokenizer stub needed for construction."""
    tokenizer = SimpleNamespace()
    return TrajectoryParser(
        trajectory_store=TrajectoryStore(),
        tokenizer_manager=tokenizer,
        r3_enabled=r3_enabled,
    )


@pytest.mark.parametrize(("model_family", "expected_skip_special_tokens"), [(None, True), ("deepseek_v4", False)])
def test_parser_sampling_params_keep_special_tokens_for_deepseek_v4(
    model_family, expected_skip_special_tokens
) -> None:
    tokenizer_manager = SimpleNamespace(
        model_family=model_family,
    )
    middleware = ParserMiddleware(
        MagicMock(),
        config=SimpleNamespace(
            trainer=SimpleNamespace(temperature=1.0),
            rollout=SimpleNamespace(eval=SimpleNamespace(temperature=None)),
        ),
        trajectory_store=TrajectoryStore(),
        tokenizer_manager=tokenizer_manager,
    )

    payload = json.loads(
        middleware._build_generate_body(
            [101],
            completion_params={"skip_special_tokens": True},
            request_id="req-0",
            max_new_tokens=16,
        )
    )

    sampling_params = payload.get("sampling_params", {})
    assert sampling_params.get("skip_special_tokens") is expected_skip_special_tokens
    # SGLang must keep trimming the matched EOS: the parsers work on EOS-free text.
    assert sampling_params.get("no_stop_trim") is None


def _tokenizer_with_special(*special: str, plain: tuple[str, ...] = ()) -> SimpleNamespace:
    """Tokenizer stub exposing only what the special-token check reads."""
    added = {i: SimpleNamespace(content=t, special=True) for i, t in enumerate(special)}
    added.update({len(special) + i: SimpleNamespace(content=t, special=False) for i, t in enumerate(plain)})
    return SimpleNamespace(all_special_tokens=[], added_tokens_decoder=added)


@pytest.mark.parametrize(
    ("tokenizer", "reasoning_parser", "tool_call_parser", "expected"),
    [
        # Inkling frames thinking and text in special content-block tokens.
        (_tokenizer_with_special("<|content_thinking|>", "<|end_message|>"), "inkling", "inkling2", True),
        # Qwen's <think> / <tool_call> are plain added tokens and survive skip_special_tokens.
        (_tokenizer_with_special("<|im_end|>", plain=("<think>", "</think>", "<tool_call>")), "qwen3", "qwen", False),
        (_tokenizer_with_special("<|content_thinking|>"), None, None, False),
        # ERNIE's tool detector names its markers tool_call_start_token / tool_call_end_token.
        (_tokenizer_with_special("<ernie:tool_call>"), None, "ernie55", True),
        (_tokenizer_with_special(plain=("<ernie:tool_call>", "</ernie:tool_call>")), None, "ernie55", False),
    ],
)
def test_parser_keeps_special_tokens_when_parser_markers_are_special(
    tokenizer, reasoning_parser, tool_call_parser, expected
) -> None:
    parser = TrajectoryParser(
        trajectory_store=TrajectoryStore(),
        tokenizer_manager=SimpleNamespace(tokenizer=tokenizer),
        reasoning_parser=reasoning_parser if reasoning_parser else False,
        tool_call_parser=tool_call_parser if tool_call_parser else False,
    )
    assert parser.keep_special_tokens is expected


@pytest.mark.parametrize(
    ("is_eval", "eval_temperature", "expected"),
    [
        (False, 0.2, 1.0),
        (True, None, 1.0),
        (True, 0.2, 0.2),
    ],
)
def test_parser_owns_temperature(
    is_eval: bool, eval_temperature: float | None, expected: float
) -> None:
    middleware = ParserMiddleware(
        MagicMock(),
        config=SimpleNamespace(
            trainer=SimpleNamespace(temperature=1.0),
            rollout=SimpleNamespace(
                eval=SimpleNamespace(temperature=eval_temperature)
            ),
        ),
        trajectory_store=TrajectoryStore(),
        tokenizer_manager=SimpleNamespace(),
    )
    payload = json.loads(
        middleware._build_generate_body(
            [101],
            completion_params={"temperature": 0.4, "max_new_tokens": 999, "top_p": 0.9, "sampling_seed": 7},
            request_id="req-0",
            max_new_tokens=16,
            is_eval=is_eval,
        )
    )
    assert payload["sampling_params"] == {
        "temperature": expected,
        "max_new_tokens": 16,
        "top_p": 0.9,
        "sampling_seed": 7,
    }


def test_responses_context_limited_length_triggers_compaction_retry() -> None:
    store = TrajectoryStore()
    trajectory = Trajectory(trajectory_id="traj-context-limited", prompt_id="prompt-0", attempt_id=0, ds_index=1)
    store.add(trajectory.trajectory_id, trajectory)
    ds_config = MagicMock()
    ds_config.max_response_len_per_trajectory = 1_000
    ds_config.completion_params = {"top_p": 0.7, "sampling_seed": 42}
    ds_config.get.side_effect = lambda key, default=None: {
        "agent": {"context_length": 100, "max_output_tokens": 32},
        "completion_params": {"top_p": 0.7, "sampling_seed": 42},
    }.get(key, default)
    middleware = ParserMiddleware(
        MagicMock(),
        config=SimpleNamespace(
            trainer=SimpleNamespace(temperature=1.0),
            rollout=SimpleNamespace(eval=SimpleNamespace(temperature=None)),
        ),
        trajectory_store=store,
        tokenizer_manager=SimpleNamespace(),
        ds_configs={
            0: SimpleNamespace(max_response_len_per_trajectory=1, completion_params={"top_p": 0.1}),
            1: ds_config,
        },
    )
    middleware.parser.build_turn_input = AsyncMock(return_value=TurnInputContext(
        delta_prompt_ids=list(range(90)),
        input_ids=list(range(90)),
        start_new_segment=True,
        raw_new_messages=[],
        target_segment_id=0,
    ))
    middleware.parser.build_assistant_message = MagicMock(return_value=(
        MagicMock(),
        {"role": "assistant", "content": "truncated"},
        None,
    ))
    middleware.parser.update_trajectory = MagicMock()

    body = json.dumps({
        "model": "default",
        "stream": True,
        "input": "hello",
        "top_p": 0.2,
        "sampling_params": {"top_p": 0.3, "sampling_seed": 99},
    }).encode()
    received = False

    async def receive():
        nonlocal received
        if received:
            return {"type": "http.disconnect"}
        received = True
        return {"type": "http.request", "body": body, "more_body": False}

    request = Request({
        "type": "http",
        "method": "POST",
        "scheme": "http",
        "path": "/traj-context-limited/0/v1/responses",
        "raw_path": b"/traj-context-limited/0/v1/responses",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 1),
        "server": ("testserver", 80),
    }, receive)

    async def call_next(upstream_request):
        upstream_body = json.loads(upstream_request.state.upstream_body)
        assert upstream_body["sampling_params"] == {
            "top_p": 0.7,
            "sampling_seed": 42,
            "temperature": 1.0,
            "max_new_tokens": 10,
        }
        return Response(content=json.dumps({
            "text": "truncated",
            "meta_info": {
                "finish_reason": {"type": "length"},
                "prompt_tokens": 90,
                "completion_tokens": 10,
            },
        }))

    async def dispatch():
        response = await middleware.dispatch(request, call_next)
        return "".join([chunk async for chunk in response.body_iterator])

    stream = asyncio.run(dispatch())

    assert "event: response.failed" in stream
    assert '"code": "context_length_exceeded"' in stream
    middleware.parser.update_trajectory.assert_called_once()


def test_append_routed_experts_materializes_terminal_row() -> None:
    """The last routed-experts row should reuse the previous token after append."""
    parser = make_parser()
    trajectory = Trajectory(
        trajectory_id="traj-r3",
        prompt_id="prompt-0",
        tokens=[10, 11, 12],
    )
    new_chunk = torch.tensor(
        [
            [1, 2, 3],
            [4, 5, 6],
            [7, 8, 9],
        ],
        dtype=torch.int32,
    )

    parser._append_routed_experts(trajectory, new_chunk)

    assert torch.equal(trajectory.rollout_routed_experts[-1], trajectory.rollout_routed_experts[-2])
    assert torch.equal(
        trajectory.rollout_routed_experts,
        torch.tensor(
            [
                [1, 2, 3],
                [4, 5, 6],
                [4, 5, 6],
            ],
            dtype=torch.int32,
        ),
    )


def test_append_routed_experts_keeps_single_row_unchanged() -> None:
    """A one-row routed-experts tensor should stay untouched."""
    parser = make_parser()
    trajectory = Trajectory(
        trajectory_id="traj-r3-short",
        prompt_id="prompt-0",
        tokens=[10],
    )
    new_chunk = torch.tensor([[1, 2, 3]], dtype=torch.int32)

    parser._append_routed_experts(trajectory, new_chunk)

    assert torch.equal(trajectory.rollout_routed_experts, new_chunk)


def _b64(t: torch.Tensor) -> str:
    return base64.b64encode(t.contiguous().numpy().tobytes()).decode()


@pytest.mark.parametrize("wire_dtype", ["int32", "int16", "uint8"])
def test_deserialize_routed_experts_compacts_to_uint8(wire_dtype: str) -> None:
    rows = torch.tensor([[1, 255], [7, 0]], dtype=getattr(torch, wire_dtype))
    out = deserialize_routed_experts(_b64(rows), 2, wire_dtype)
    assert out.dtype == torch.uint8
    assert torch.equal(out.long(), rows.long())


def test_deserialize_routed_experts_keeps_wide_ids_and_rejects_bad_sizes() -> None:
    rows = torch.tensor([[300, 1]], dtype=torch.int32)
    assert deserialize_routed_experts(_b64(rows), 1).dtype == torch.int16
    with pytest.raises(ValueError):
        deserialize_routed_experts(_b64(rows), 3)


def test_decode_generate_body_splits_logprobs_and_appends_terminal_row() -> None:
    rows = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.int32)
    body = json.dumps({
        "text": "hi",
        "meta_info": {
            "weight_version": "1",
            "prompt_tokens": 3,
            "completion_tokens": 2,
            "output_token_logprobs": [[-0.1, 101, None], [-0.2, 102, None]],
            "routed_experts": _b64(rows),
        },
    }).encode()

    response_json, experts = decode_generate_body(body, routed_experts_start_len=1, r3_enabled=True)

    meta = response_json["meta_info"]
    assert "routed_experts" not in meta and "output_token_logprobs" not in meta
    assert torch.equal(experts, torch.tensor([[1, 2], [3, 4], [5, 6], [5, 6]], dtype=torch.uint8))
    payload, _, _ = make_parser().build_assistant_message(response_json, routed_experts=experts)
    assert payload.response_ids == [101, 102] and payload.logprobs == [-0.1, -0.2]
    assert payload.routed_experts is experts


def test_build_assistant_message_rejects_missing_r3_when_enabled() -> None:
    """With R3 on, a response without decoded routed experts must fail during rollout."""
    with pytest.raises(ValueError, match="routed_experts"):
        make_parser().build_assistant_message({
            "text": "hi",
            "meta_info": {"weight_version": "1", "output_token_logprobs": [[-0.1, 101]]},
        })


def test_decode_generate_body_skips_r3_for_abort_with_malformed_payload() -> None:
    """An aborted response with an unparsable R3 payload must not raise; experts is None."""
    body = json.dumps({
        "text": "",
        "meta_info": {
            "prompt_tokens": 3,
            "completion_tokens": 2,
            "routed_experts": "not-valid-base64-rows",
            "finish_reason": {"type": "abort", "message": "cancelled"},
        },
    }).encode()

    response_json, experts = decode_generate_body(body, routed_experts_start_len=1, r3_enabled=True)

    assert experts is None
    assert is_passthrough_response(response_json)


def test_decode_generate_body_skips_r3_for_error_response() -> None:
    """An error body (no generated text) is passthrough: R3 decode is skipped."""
    body = json.dumps({"error": "bad request", "meta_info": {}}).encode()

    response_json, experts = decode_generate_body(body, routed_experts_start_len=1, r3_enabled=True)

    assert experts is None
    assert is_passthrough_response(response_json)


def test_append_routed_experts_grows_buffer_in_place() -> None:
    """Continuation writes into spare capacity instead of re-copying the whole map."""
    parser = make_parser()
    trajectory = Trajectory(trajectory_id="traj-buf", prompt_id="p", tokens=list(range(8)))
    parser._append_routed_experts(trajectory, torch.zeros(8, 2, dtype=torch.uint8))
    trajectory.tokens.extend([8, 9])
    parser._append_routed_experts(trajectory, torch.ones(3, 2, dtype=torch.uint8))
    first = trajectory.rollout_routed_experts
    trajectory.tokens.extend([10])
    parser._append_routed_experts(trajectory, torch.full((2, 2), 2, dtype=torch.uint8))

    merged = trajectory.rollout_routed_experts
    assert merged.untyped_storage().data_ptr() == first.untyped_storage().data_ptr()
    assert merged[:, 0].tolist() == [0] * 7 + [1, 1, 2, 2]


def test_build_assistant_message_decodes_weight_version() -> None:
    """Request-level SGLang weight_version should be decoded from meta_info."""
    parser = make_parser(r3_enabled=False)

    payload, _, _ = parser.build_assistant_message({
        "text": "hi",
        "meta_info": {
            "weight_version": "3",
            "output_token_logprobs": [[-0.1, 101], [-0.2, 102]],
        },
    })

    assert payload.weight_version == 3


# ── PD disaggregation: prefill contributes the prompt-range expert routing ──


ROW_WIDTH = 4  # expert ids per captured position


def _blob(rows: list[int], typecode: str = "i") -> str:
    """base64 of one value repeated ROW_WIDTH times per row (``i`` int32, ``h`` int16, ``B`` uint8)."""
    flat = array.array(typecode, [value for value in rows for _ in range(ROW_WIDTH)])
    return base64.b64encode(flat.tobytes()).decode("ascii")


def _pd_body(
    *,
    routed_experts: str,
    prompt_tokens: int,
    completion_tokens: int,
    routed_experts_dtype: str | None = None,
) -> bytes:
    meta_info = {
        "weight_version": "7",
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "routed_experts": routed_experts,
        "output_token_logprobs": [[-0.1, 101], [-0.2, 102]],
    }
    if routed_experts_dtype is not None:
        meta_info["routed_experts_dtype"] = routed_experts_dtype
    return json.dumps({"text": "hi", "meta_info": meta_info}).encode()


def _decode_pd(decode: bytes, prefill: bytes, start_len: int = 0) -> torch.Tensor:
    _, experts = decode_generate_body(decode, start_len, r3_enabled=True, prefill_body=prefill)
    return experts


def test_pd_concatenates_prefill_and_generated_routed_experts() -> None:
    """Under PD prefill owns the prompt rows and decode only the generated ones."""
    # prompt_tokens=5, completion_tokens=2 => 6 rows: prefill [0, 5), decode [5, 6).
    experts = _decode_pd(
        _pd_body(routed_experts=_blob([61]), prompt_tokens=5, completion_tokens=2),
        _pd_body(routed_experts=_blob([11, 12, 13, 14, 15]), prompt_tokens=5, completion_tokens=1),
    )
    # 6 captured rows + the synthetic terminal row the replay path expects.
    assert experts.shape == (7, ROW_WIDTH)
    assert experts[:, 0].tolist() == [11, 12, 13, 14, 15, 61, 61]


def test_pd_handles_a_single_token_completion() -> None:
    """completion==1 leaves nothing for decode to report; prefill carries it all."""
    experts = _decode_pd(
        _pd_body(routed_experts="", prompt_tokens=3, completion_tokens=1),
        _pd_body(routed_experts=_blob([21, 22, 23]), prompt_tokens=3, completion_tokens=1),
    )
    assert experts[:, 0].tolist() == [21, 22, 23, 23]


def test_pd_concatenates_from_a_continuation_offset() -> None:
    """Both halves are numbered from routed_experts_start_len, and stay adjacent."""
    # prompt_tokens=6, completion_tokens=2, start_len=3 => prefill [3, 6), decode [6, 7).
    experts = _decode_pd(
        _pd_body(routed_experts=_blob([71]), prompt_tokens=6, completion_tokens=2),
        _pd_body(routed_experts=_blob([31, 32, 33]), prompt_tokens=6, completion_tokens=1),
        start_len=3,
    )
    assert experts[:, 0].tolist() == [31, 32, 33, 71, 71]


def test_pd_rejects_prefill_without_routed_experts() -> None:
    """Missing prefill routing would leave the prompt rows unknown; never train on it."""
    with pytest.raises(RuntimeError, match="PD prefill response carries no"):
        _decode_pd(
            _pd_body(routed_experts=_blob([51]), prompt_tokens=3, completion_tokens=2),
            _pd_body(routed_experts="", prompt_tokens=3, completion_tokens=1),
        )


def test_pd_rejects_decode_without_routed_experts() -> None:
    """Decode owns the generated positions, so its blob cannot be skipped either."""
    with pytest.raises(RuntimeError, match="PD decode response carries no"):
        _decode_pd(
            _pd_body(routed_experts="", prompt_tokens=3, completion_tokens=2),
            _pd_body(routed_experts=_blob([1, 2, 3]), prompt_tokens=3, completion_tokens=1),
        )


def test_pd_decodes_each_half_with_its_own_wire_dtype() -> None:
    """Each half is decoded with the dtype it advertises; absent means int32."""
    experts = _decode_pd(
        _pd_body(routed_experts=_blob([61], "B"), prompt_tokens=3, completion_tokens=2,
                 routed_experts_dtype="uint8"),
        _pd_body(routed_experts=_blob([11, 12, 13]), prompt_tokens=3, completion_tokens=1),
    )
    assert experts.dtype == torch.uint8
    assert experts[:, 0].tolist() == [11, 12, 13, 61, 61]


@pytest.mark.parametrize(
    ("prefill_ids", "decode_ids"),
    [([300, 12, 13], [61]), ([11, 12, 13], [300])],
)
def test_pd_stitches_halves_that_compact_to_different_dtypes(
    prefill_ids: list[int], decode_ids: list[int]
) -> None:
    """A half holding an id above 255 stays int16; the stitched tensor follows it."""
    experts = _decode_pd(
        _pd_body(routed_experts=_blob(decode_ids, "B" if max(decode_ids) < 256 else "h"),
                 prompt_tokens=3, completion_tokens=2,
                 routed_experts_dtype="uint8" if max(decode_ids) < 256 else "int16"),
        _pd_body(routed_experts=_blob(prefill_ids, "B" if max(prefill_ids) < 256 else "h"),
                 prompt_tokens=3, completion_tokens=1,
                 routed_experts_dtype="uint8" if max(prefill_ids) < 256 else "int16"),
    )
    assert experts.dtype == torch.int16
    assert experts[:, 0].tolist() == [*prefill_ids, *decode_ids, decode_ids[-1]]


def test_pd_ignores_the_prefill_body_without_r3() -> None:
    """With R3 off the prefill reply is never parsed, so a malformed one is harmless."""
    decode = _pd_body(routed_experts="", prompt_tokens=3, completion_tokens=2)
    _, experts = decode_generate_body(decode, 0, r3_enabled=False, prefill_body=b"not json")
    assert experts is None


@pytest.mark.parametrize(("typecode", "dtype"), [("B", "uint8"), ("h", "int16")])
def test_deserialize_routed_experts_reads_narrow_wire_dtypes(typecode: str, dtype: str) -> None:
    tensor = deserialize_routed_experts(_blob([7, 250], typecode), 2, dtype)
    assert tensor[:, 0].tolist() == [7, 250]


def test_engine_wire_dtype_boundaries() -> None:
    """The engine-side helper picks the narrowest lossless integer."""
    dtype_utils = pytest.importorskip(
        "sglang.srt.state_capturer.routed_experts_dtype"
    )
    resolve = dtype_utils.resolve_routed_experts_dtype

    assert [resolve(n) for n in (128, 256, 257, 32768, 32769)] == [
        "uint8", "uint8", "int16", "int16", "int32",
    ]
    # Unknown expert count cannot be proven lossless: stay wide.
    assert resolve(None) == "int32"


@pytest.fixture
def deepseek_v4_model_dir(tmp_path) -> str:
    """Model dir carrying just enough config for SGLang's architecture detection."""
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "deepseek_v4",
        "architectures": ["DeepseekV4ForCausalLM"],
    }))
    return str(tmp_path)


def make_deepseek_v4_parser(model_dir: str | None) -> TrajectoryParser:
    """Parser for a DeepSeek-V4 tokenizer, which exposes no Jinja chat template."""
    return TrajectoryParser(
        trajectory_store=TrajectoryStore(),
        tokenizer_manager=SimpleNamespace(
            tokenizer=SimpleNamespace(chat_template=None, name_or_path=model_dir),
        ),
    )


def test_build_assistant_message_parses_deepseek_v4_tool_call(deepseek_v4_model_dir: str) -> None:
    parser = make_deepseek_v4_parser(deepseek_v4_model_dir)
    assert parser._tool_call_parser_name == "deepseekv4"
    generated_text = (
        "\n\n<｜DSML｜tool_calls>\n"
        '<｜DSML｜invoke name="bash">\n'
        '<｜DSML｜parameter name="cmd" string="true">pwd</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n"
        "</｜DSML｜tool_calls>"
    )

    _, message, finish_reason = parser.build_assistant_message({
        "text": generated_text,
        "meta_info": {"weight_version": "1", "output_token_logprobs": [[-0.1, 101]]},
    })

    assert message["tool_calls"][0]["id"].startswith("call_")
    assert message == {
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": message["tool_calls"][0]["id"],
            "type": "function",
            "function": {"name": "bash", "arguments": '{"cmd": "pwd"}'},
        }],
    }
    assert finish_reason == "tool_calls"


def test_build_assistant_message_parses_deepseek_v4_thinking(deepseek_v4_model_dir: str) -> None:
    """DeepSeek-V4 prefills <think>, so only the end tag reaches the reasoning parser."""
    parser = make_deepseek_v4_parser(deepseek_v4_model_dir)
    assert parser._reasoning_parser_name == "deepseek-v4"

    _, message, finish_reason = parser.build_assistant_message({
        "text": "reasoning</think>answer",
        "meta_info": {"weight_version": "1", "output_token_logprobs": [[-0.1, 101]]},
    })

    assert message == {
        "role": "assistant",
        "content": "answer",
        "reasoning_content": "reasoning",
    }
    assert finish_reason is None


def test_deepseek_v4_parsers_disabled_when_model_config_unavailable(tmp_path) -> None:
    """Architecture detection cannot read a config.json, so parsing degrades to off."""
    parser = make_deepseek_v4_parser(str(tmp_path / "missing"))
    assert parser._reasoning_parser_name is None
    assert parser._tool_call_parser_name is None


@pytest.fixture
def deepseek_v41_model_dir(tmp_path) -> str:
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "deepseek_v41",
        "architectures": ["DeepseekV41ForCausalLM"],
    }))
    return str(tmp_path)


def test_build_assistant_message_keeps_deepseek_v41_string_params_verbatim(
    deepseek_v41_model_dir: str,
) -> None:
    """SGLang v0.5.23 strips V4.1 string parameters; the tool must get them as generated."""
    parser = make_deepseek_v4_parser(deepseek_v41_model_dir)
    assert parser._tool_call_parser_name == "deepseekv41"
    generated_text = (
        "\n\n<｜DSML｜ calls>\n"
        '<｜DSML｜ invoke name="write">\n'
        '<｜DSML｜ parameter name="text" string="true">\n  indented\n</｜DSML｜ parameter>\n'
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>"
    )

    _, message, _ = parser.build_assistant_message({
        "text": generated_text,
        "meta_info": {"weight_version": "1", "output_token_logprobs": [[-0.1, 101]]},
    })

    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {"text": "\n  indented\n"}


def make_sglang_parser(**kwargs) -> TrajectoryParser:
    """Parser wired to the SGLang reasoning/tool-call detectors."""
    return TrajectoryParser(
        trajectory_store=TrajectoryStore(),
        tokenizer_manager=SimpleNamespace(),
        **kwargs,
    )


BASH_TOOLS = [{
    "type": "function",
    "function": {
        "name": "bash",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
        },
    },
}]


@pytest.mark.parametrize(
    ("config", "expected_reasoning", "expected_tool_call"),
    [
        # Config values are SGLang keys verbatim, and the two key spaces differ:
        # "qwen3" only exists as a reasoning key, "qwen" only as a tool-call key.
        ("qwen3", "qwen3", None),
        ("qwen", None, "qwen"),
        ("qwen3_coder", None, "qwen3_coder"),
        (True, None, None),          # no chat template to auto-detect from
        (False, None, None),
        ("none", None, None),
        ("unsupported-model", None, None),
    ],
)
def test_resolve_parser_name_validates_config_against_sglang_keys(
    config, expected_reasoning, expected_tool_call
) -> None:
    parser = make_sglang_parser(reasoning_parser=config, tool_call_parser=config)
    assert parser._reasoning_parser_name == expected_reasoning
    assert parser._tool_call_parser_name == expected_tool_call


# Minimal Qwen3-style template: the enable_thinking toggle defaulting to true is the
# signature SGLang's detection rules key off.
QWEN3_CHAT_TEMPLATE = (
    "{% if not enable_thinking is defined %}{% set enable_thinking = true %}{% endif %}"
    "{% for message in messages %}<|im_start|>{{ message.role }}\n"
    "{{ message.content }}<|im_end|>\n{% endfor %}"
)


def test_unset_parsers_auto_detect_from_chat_template() -> None:
    """Unset config falls back to SGLang's template/vocab-based auto-detection."""
    parser = TrajectoryParser(
        trajectory_store=TrajectoryStore(),
        tokenizer_manager=SimpleNamespace(
            tokenizer=SimpleNamespace(
                chat_template=QWEN3_CHAT_TEMPLATE,
                get_vocab=lambda: {},
            ),
        ),
    )
    assert parser._reasoning_parser_name == "qwen3"
    assert parser._tool_call_parser_name == "qwen"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("<think>reason</think>answer", ("reason", "answer")),
        # Chat templates that prefill <think> leave only the end tag in the generation.
        ("reason</think>answer", ("reason", "answer")),
        ("<think>reason", ("reason", "")),
        ("answer", (None, "answer")),
    ],
)
def test_parse_reasoning_covers_prefill_and_plain_generations(text, expected) -> None:
    parser = make_sglang_parser(reasoning_parser="qwen3")
    assert parser._parse_reasoning(text) == expected


def test_parse_reasoning_disabled_returns_text_unchanged() -> None:
    parser = make_sglang_parser(reasoning_parser=False)
    assert parser._parse_reasoning("<think>reason</think>answer") == (
        None, "<think>reason</think>answer"
    )


@pytest.mark.parametrize("tools", [BASH_TOOLS, None])
def test_parse_tool_calls_extracts_qwen_markup_with_or_without_schema(tools) -> None:
    """Calls are forwarded even when the request omitted the tools field."""
    parser = make_sglang_parser(tool_call_parser="qwen")
    text = 'ok\n<tool_call>\n{"name": "bash", "arguments": {"command": "ls"}}\n</tool_call>'

    content, tool_calls = parser._parse_tool_calls(text, tools)
    assert content == "ok"
    assert tool_calls is not None
    assert tool_calls[0]["id"].startswith("call_")
    assert tool_calls == [{
        "id": tool_calls[0]["id"],
        "type": "function",
        "function": {"name": "bash", "arguments": '{"command": "ls"}'},
    }]


def test_parse_tool_calls_extracts_qwen3_coder_markup() -> None:
    parser = make_sglang_parser(tool_call_parser="qwen3_coder")
    text = (
        "ok<tool_call>\n<function=bash>\n"
        "<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"
    )

    content, tool_calls = parser._parse_tool_calls(text, BASH_TOOLS)
    assert content == "ok"
    assert tool_calls is not None
    assert tool_calls[0]["id"].startswith("call_")
    assert tool_calls == [{
        "id": tool_calls[0]["id"],
        "type": "function",
        "function": {"name": "bash", "arguments": '{"command": "ls"}'},
    }]


def test_parse_tool_calls_extracts_qwen3_coder_apply_patch_string() -> None:
    parser = make_sglang_parser(tool_call_parser="qwen3_coder")
    patch = "*** Begin Patch\n*** Update File: a.py\n@@\n-old\n+new\n*** End Patch"
    text = (
        "<tool_call>\n<function=apply_patch>\n"
        f"<parameter=input>\n{patch}\n</parameter>\n</function>\n</tool_call>"
    )
    tools = [{
        "type": "function",
        "function": {
            "name": "apply_patch",
            "parameters": {
                "type": "object",
                "properties": {"input": {"type": "string"}},
                "required": ["input"],
            },
        },
    }]

    content, tool_calls = parser._parse_tool_calls(text, tools)

    assert content == ""
    assert tool_calls is not None
    assert tool_calls[0]["function"]["name"] == "apply_patch"
    assert json.loads(tool_calls[0]["function"]["arguments"]) == {"input": patch}


def test_parse_tool_calls_assigns_unique_ids_across_turns() -> None:
    parser = make_sglang_parser(tool_call_parser="qwen")
    text = '<tool_call>\n{"name": "bash", "arguments": {"command": "ls"}}\n</tool_call>'

    _, first = parser._parse_tool_calls(text, BASH_TOOLS)
    _, second = parser._parse_tool_calls(text, BASH_TOOLS)

    assert first is not None and second is not None
    assert first[0]["id"] != second[0]["id"]


def test_parse_tool_calls_without_markup_returns_original_text() -> None:
    parser = make_sglang_parser(tool_call_parser="qwen")
    assert parser._parse_tool_calls("plain answer", BASH_TOOLS) == ("plain answer", None)


def test_build_turn_input_caches_tools_for_follow_up_turns() -> None:
    """Tools sent on the first turn stay available when later turns omit them."""
    async def apply_chat_template(messages, **kwargs):
        return [1, 2, 3]

    parser = TrajectoryParser(
        trajectory_store=TrajectoryStore(),
        tokenizer_manager=SimpleNamespace(
            apply_chat_template=apply_chat_template,
        ),
    )
    trajectory = Trajectory(trajectory_id="traj-tools-cache", prompt_id="prompt-0")

    first = asyncio.run(parser.build_turn_input(
        trajectory, messages=[{"role": "user", "content": "hi"}], tools=BASH_TOOLS,
    ))
    assert first.tools == BASH_TOOLS

    trajectory.chat_completions[0] = [{"role": "user", "content": "hi"}]
    trajectory.metadata.pop("normalized_history", None)
    second = asyncio.run(parser.build_turn_input(
        trajectory, messages=[{"role": "user", "content": "hi"}], tools=None,
    ))
    assert second.tools == BASH_TOOLS


def test_build_assistant_message_splits_reasoning_and_tool_calls() -> None:
    parser = make_sglang_parser(reasoning_parser="qwen3", tool_call_parser="qwen")
    generated_text = (
        "<think>plan</think>"
        '<tool_call>\n{"name": "bash", "arguments": {"command": "ls"}}\n</tool_call>'
    )

    _, message, finish_reason = parser.build_assistant_message(
        {
            "text": generated_text,
            "meta_info": {"weight_version": "1", "output_token_logprobs": [[-0.1, 101]]},
        },
        0,
        BASH_TOOLS,
    )

    assert message["tool_calls"][0]["id"].startswith("call_")
    assert message == {
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": message["tool_calls"][0]["id"],
            "type": "function",
            "function": {"name": "bash", "arguments": '{"command": "ls"}'},
        }],
        "reasoning_content": "plan",
    }
    assert finish_reason == "tool_calls"


def test_update_trajectory_records_weight_versions() -> None:
    """Trajectory bookkeeping should keep token-level versions aligned with logprobs."""
    parser = make_parser(r3_enabled=False)
    trajectory = Trajectory(
        trajectory_id="traj-version",
        prompt_id="prompt-0",
        status=TrajectoryStatus.GENERATING,
    )
    parser.trajectory_store.add(trajectory.trajectory_id, trajectory)
    turn_ctx = TurnInputContext(
        delta_prompt_ids=[1, 2],
        input_ids=[1, 2],
        start_new_segment=True,
        raw_new_messages=[],
        target_segment_id=0,
        new_segment_origin="root",
    )
    payload, assistant_message, _ = parser.build_assistant_message({
        "text": "ok",
        "meta_info": {
            "weight_version": "7",
            "output_token_logprobs": [[-0.3, 3], [-0.4, 4]],
        },
    })

    parser.update_trajectory(trajectory, turn_ctx, payload, assistant_message)

    stored = parser.trajectory_store.get(["traj-version"])["traj-version"][-1]

    assert stored.start_rollout_weight_version == 7
    assert stored.end_rollout_weight_version == 7
    assert stored.rollout_log_probs == [-0.3, -0.4]
    assert stored.rollout_weight_versions == [7, 7]


def test_update_trajectory_sums_speculative_counters() -> None:
    """spec_* meta_info adds up across turns; a turn without verify steps adds nothing."""
    parser = make_parser(r3_enabled=False)
    trajectory = Trajectory(
        trajectory_id="traj-spec",
        prompt_id="prompt-0",
        status=TrajectoryStatus.GENERATING,
    )
    parser.trajectory_store.add(trajectory.trajectory_id, trajectory)

    def turn(meta: dict) -> None:
        turn_ctx = TurnInputContext(
            delta_prompt_ids=[1],
            input_ids=[1],
            start_new_segment=True,
            raw_new_messages=[],
            target_segment_id=0,
            new_segment_origin="root",
        )
        payload, assistant_message, _ = parser.build_assistant_message({
            "text": "ok",
            "meta_info": {
                "weight_version": "1",
                "output_token_logprobs": [[-0.1, 3]],
                **meta,
            },
        })
        parser.update_trajectory(trajectory, turn_ctx, payload, assistant_message)

    turn({
        "completion_tokens": 30,
        "spec_verify_ct": 10,
        "spec_num_correct_drafts": 18,
        "spec_num_proposed_drafts": 30,
    })
    turn({
        "completion_tokens": 8,
        "spec_verify_ct": 4,
        "spec_num_correct_drafts": 3,
        "spec_num_proposed_drafts": 12,
    })
    turn({"completion_tokens": 5})

    stored = parser.trajectory_store.get(["traj-spec"])["traj-spec"][-1]
    assert stored.spec_verify_count == 14
    assert stored.spec_accepted_tokens == 38
    assert stored.spec_correct_drafts == 21
    assert stored.spec_proposed_drafts == 42


def test_build_assistant_message_rejects_negative_weight_version() -> None:
    """-1 is the prompt-token / unset sentinel, so it must not come back as a real version."""
    parser = make_parser(r3_enabled=False)

    with pytest.raises(ValueError, match="weight_version must be >= 0"):
        parser.build_assistant_message({
            "text": "ok",
            "meta_info": {
                "weight_version": -1,
                "output_token_logprobs": [[-0.1, 201]],
            },
        })


def test_append_triplet_preserves_zero_weight_version() -> None:
    """Version 0 is a real rollout version and must not be treated as invalid."""
    parser = make_parser()
    trajectory = Trajectory(
        trajectory_id="traj-version-zero",
        prompt_id="prompt-0",
    )

    parser._append_triplet(
        trajectory,
        delta_prompt_ids=[101],
        response_ids=[201],
        logprobs=[-0.1],
        weight_version=0,
        turn_ctx=TurnInputContext(
            delta_prompt_ids=[101],
            input_ids=[101, 201],
            start_new_segment=True,
            raw_new_messages=[],
            target_segment_id=0,
            new_segment_origin="root",
        ),
    )

    assert trajectory.rollout_weight_versions == [0]


@pytest.mark.parametrize("bad_version", [None, "abc"])
def test_build_assistant_message_rejects_non_numeric_weight_version(bad_version: object) -> None:
    """Non-numeric weight_version values should fail fast."""
    parser = make_parser(r3_enabled=False)

    with pytest.raises(ValueError, match="weight_version must be int or str"):
        parser.build_assistant_message({
            "text": "ok",
            "meta_info": {
                "weight_version": bad_version,
                "output_token_logprobs": [[-0.1, 201]],
            },
        })


def test_strip_think_from_ids_returns_answer_slice() -> None:
    """The returned source slice is used for all response-space arrays."""
    parser = make_parser()
    parser.think_end_ids = [99]

    ids, logprobs, keep_start, keep_end = parser._strip_think_from_ids(
        [1, 2, 99, 3, 4],
        [-0.1, -0.2, -0.3, -0.4, -0.5],
    )

    assert ids == [3, 4]
    assert logprobs == [-0.4, -0.5]
    assert keep_start == 3
    assert keep_end == 5


def test_prune_last_response_think_preserves_existing_loss_mask_slice() -> None:
    """Think pruning should not turn pre-masked partial-rollout tokens back on."""
    parser = make_parser()
    parser.think_end_ids = [99]
    trajectory = Trajectory(
        trajectory_id="traj-prune-mask",
        prompt_id="prompt-0",
        tokens=[10, 11, 1, 2, 99, 3, 4],
        loss_masks=[0, 0, 0, 0, 1],
        rollout_log_probs=[-0.1, -0.2, -0.3, -0.4, -0.5],
        rollout_weight_versions=[1, 1, 1, 2, 2],
        segments=[
            Segment(
                token_start=0,
                token_end=7,
                logprob_start=0,
                logprob_end=5,
                triplets=[
                    Triplet(token_start=0, token_end=7, logprob_start=0, logprob_end=5),
                ],
            )
        ],
    )

    asyncio.run(parser._prune_last_response_think(trajectory))

    assert trajectory.tokens == [10, 11, 3, 4]
    assert trajectory.rollout_log_probs == [-0.4, -0.5]
    assert trajectory.loss_masks == [0, 1]
    assert trajectory.rollout_weight_versions == [2, 2]
    assert trajectory.segments[0].triplets[0].logprob_end == 2


def make_prefix_parser():
    """Parser whose tokenizer just returns len(messages)-scaled fake ids, for prefix tests."""
    counter = {"n": 0}

    async def apply_chat_template(messages, **kwargs):
        counter["n"] += 1
        # Distinct, deterministic fake ids per call so segments are easy to tell apart;
        # the first message always renders to id 0, the non-assistant prefix below.
        base = counter["n"] * 1000
        return [0] + [base + i for i in range(1, len(messages))]

    return TrajectoryParser(
        trajectory_store=TrajectoryStore(),
        tokenizer_manager=SimpleNamespace(
            # One fake id per message, so the empty system message renders to one id.
            non_assistant_prefix_message={"role": "system", "content": ""},
            non_assistant_prefix=[0],
            apply_chat_template=apply_chat_template,
        ),
    )


def test_build_turn_input_first_turn_sets_root_segment_fields() -> None:
    """The very first turn should describe a root segment targeting id 0."""
    parser = make_prefix_parser()
    trajectory = Trajectory(trajectory_id="traj-root", prompt_id="prompt-0")

    ctx = asyncio.run(parser.build_turn_input(
        trajectory, messages=[{"role": "user", "content": "hi"}],
    ))

    assert ctx.start_new_segment is True
    assert ctx.target_segment_id == 0
    assert ctx.new_segment_parent_id is None
    assert ctx.new_segment_origin == "root"
    assert ctx.new_segment_depth == 0
    assert ctx.is_subagent_placeholder is False


def test_build_turn_input_compaction_with_matching_prefix_continues_segment() -> None:
    parser = make_prefix_parser()
    history = [{"role": "user", "content": "old history"}]
    trajectory = Trajectory(
        trajectory_id="traj-local-compact",
        prompt_id="prompt-0",
        tokens=[1, 2, 3],
        active_segment_id=0,
        chat_completions={0: copy.deepcopy(history)},
        segments=[Segment(token_start=0, token_end=3, logprob_start=0, logprob_end=1,
                          triplets=[Triplet(token_start=0, token_end=3, logprob_start=0, logprob_end=1)],
                          segment_id=0, origin="root")],
        metadata={"normalized_history": parser._normalize_messages(history)},
    )

    ctx = asyncio.run(parser.build_turn_input(
        trajectory,
        messages=[*history, {"role": "user", "content": "summarize the conversation"}],
        request_kind="compaction",
    ))

    assert ctx.start_new_segment is False
    assert ctx.target_segment_id == 0


def test_build_turn_input_compaction_opens_new_mainline_segment() -> None:
    """Prefix miss without collab_spawn should open a compact segment (case 3)."""
    parser = make_prefix_parser()
    trajectory = Trajectory(
        trajectory_id="traj-compact",
        prompt_id="prompt-0",
        tokens=[1, 2, 3],
        active_segment_id=0,
        chat_completions={0: [{"role": "user", "content": "old history"}]},
        segments=[Segment(token_start=0, token_end=3, logprob_start=0, logprob_end=1,
                           triplets=[Triplet(token_start=0, token_end=3, logprob_start=0, logprob_end=1)],
                           segment_id=0, origin="root")],
    )

    ctx = asyncio.run(parser.build_turn_input(
        trajectory,
        messages=[{"role": "system", "content": "new summary"}, {"role": "user", "content": "continue"}],
        request_kind=None,
    ))

    assert ctx.start_new_segment is True
    assert ctx.target_segment_id == 1
    assert ctx.new_segment_parent_id == 0
    assert ctx.new_segment_origin == "compact"
    assert ctx.new_segment_depth == 0
    assert ctx.is_subagent_placeholder is False


def test_build_turn_input_matches_reserialized_tool_call_arguments() -> None:
    """A follow-up turn must continue the active segment even when the client
    re-serializes tool_call arguments (JSON.stringify drops the spaces the SGLang
    parser emits). Otherwise every tool-using turn is misread as compaction."""
    parser = make_prefix_parser()
    # Stored history keeps the SGLang-parsed arguments string (space after the colon).
    assistant = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": "call_0",
            "type": "function",
            "function": {"name": "read", "arguments": '{"filePath": "/a.go"}'},
        }],
    }
    stored_chat = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        assistant,
    ]
    trajectory = Trajectory(
        trajectory_id="traj-toolarg",
        prompt_id="prompt-0",
        tokens=[1, 2, 3],
        active_segment_id=0,
        chat_completions={0: copy.deepcopy(stored_chat)},
        segments=[Segment(token_start=0, token_end=3, logprob_start=0, logprob_end=1,
                           triplets=[Triplet(token_start=0, token_end=3, logprob_start=0, logprob_end=1)],
                           segment_id=0, origin="root")],
        metadata={"normalized_history": parser._normalize_messages(stored_chat)},
    )

    # Client echoes the assistant back with compact arguments, then appends the tool result.
    incoming = copy.deepcopy(stored_chat)
    incoming[2]["tool_calls"][0]["function"]["arguments"] = '{"filePath":"/a.go"}'
    incoming.append({"role": "tool", "tool_call_id": "call_0", "content": "package main"})

    ctx = asyncio.run(parser.build_turn_input(trajectory, messages=incoming, request_kind=None))

    assert ctx.start_new_segment is False
    assert ctx.target_segment_id == 0


def _make_tool_arg_rewrite_trajectory():
    """Trajectory whose stored tool_call arguments are semantically rewritten by
    the client's echo (not just re-serialized), to exercise the mask gating."""
    assistant = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": "call_0",
            "type": "function",
            "function": {"name": "bash", "arguments": '{"command": "cd /repo && ls"}'},
        }],
    }
    stored_chat = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        assistant,
    ]
    trajectory = Trajectory(
        trajectory_id="traj-argmask",
        prompt_id="prompt-0",
        tokens=[1, 2, 3],
        active_segment_id=0,
        chat_completions={0: copy.deepcopy(stored_chat)},
        segments=[Segment(token_start=0, token_end=3, logprob_start=0, logprob_end=1,
                          triplets=[Triplet(token_start=0, token_end=3, logprob_start=0, logprob_end=1)],
                          segment_id=0, origin="root")],
    )
    # Client drops the `cd /repo && ` prefix when echoing the old tool_use back.
    incoming = copy.deepcopy(stored_chat)
    incoming[2]["tool_calls"][0]["function"]["arguments"] = '{"command": "ls"}'
    incoming.append({"role": "tool", "tool_call_id": "call_0", "content": "a.go"})
    return trajectory, incoming


def test_build_turn_input_masks_tool_args_when_client_rewrites_history() -> None:
    """With mask_tool_call_args=True a semantic argument rewrite still continues
    the active segment (Claude Code rewrites old tool_use arguments)."""
    parser = make_prefix_parser()
    trajectory, incoming = _make_tool_arg_rewrite_trajectory()

    ctx = asyncio.run(parser.build_turn_input(
        trajectory, messages=incoming, request_kind=None, mask_tool_call_args=True,
    ))

    assert ctx.start_new_segment is False
    assert ctx.target_segment_id == 0


def test_build_turn_input_compares_tool_args_strictly_by_default() -> None:
    """Without the mask (non-Claude-Code protocols) a semantic argument rewrite is
    a genuine prefix mismatch, so it opens a new compaction segment."""
    parser = make_prefix_parser()
    trajectory, incoming = _make_tool_arg_rewrite_trajectory()

    ctx = asyncio.run(parser.build_turn_input(
        trajectory, messages=incoming, request_kind=None,
    ))

    assert ctx.start_new_segment is True
    assert ctx.target_segment_id == 1


    """A second consecutive mismatch should parent onto the first compact segment."""
    parser = make_prefix_parser()
    trajectory = Trajectory(
        trajectory_id="traj-compact-chain",
        prompt_id="prompt-0",
        tokens=[1, 2, 3],
        active_segment_id=0,
        chat_completions={0: [{"role": "user", "content": "old history"}]},
        segments=[Segment(token_start=0, token_end=3, logprob_start=0, logprob_end=1,
                           triplets=[Triplet(token_start=0, token_end=3, logprob_start=0, logprob_end=1)],
                           segment_id=0, origin="root")],
    )

    first_ctx = asyncio.run(parser.build_turn_input(
        trajectory,
        messages=[{"role": "system", "content": "summary 1"}],
        request_kind="compaction",
    ))
    # Simulate _append_triplet effects for the compact segment (id=1) becoming active.
    trajectory.segments.append(Segment(
        token_start=3, token_end=6, logprob_start=1, logprob_end=2,
        triplets=[Triplet(token_start=3, token_end=6, logprob_start=1, logprob_end=2)],
        segment_id=1, parent_segment_id=0, origin="compact",
    ))
    trajectory.active_segment_id = 1
    trajectory.chat_completions[1] = [{"role": "system", "content": "summary 1"}]
    trajectory.metadata["normalized_history"] = parser._normalize_messages(
        [{"role": "system", "content": "summary 1"}]
    )

    second_ctx = asyncio.run(parser.build_turn_input(
        trajectory,
        messages=[{"role": "system", "content": "summary 2"}],
        request_kind=None,
    ))

    assert first_ctx.new_segment_parent_id == 0
    assert second_ctx.target_segment_id == 2
    assert second_ctx.new_segment_parent_id == 1
    assert second_ctx.new_segment_origin == "compact"


def test_build_turn_input_subagent_fork_keeps_active_segment() -> None:
    """Prefix miss with collab_spawn should open a placeholder without moving active_segment_id."""
    parser = make_prefix_parser()
    trajectory = Trajectory(
        trajectory_id="traj-subagent",
        prompt_id="prompt-0",
        tokens=[1, 2, 3],
        active_segment_id=0,
        chat_completions={0: [{"role": "user", "content": "mainline history"}]},
        segments=[Segment(token_start=0, token_end=3, logprob_start=0, logprob_end=1,
                           triplets=[Triplet(token_start=0, token_end=3, logprob_start=0, logprob_end=1)],
                           segment_id=0, origin="root", depth=0)],
    )

    ctx = asyncio.run(parser.build_turn_input(
        trajectory,
        messages=[{"role": "system", "content": "subtask"}, {"role": "user", "content": "do X"}],
        request_kind="collab_spawn",
    ))

    assert ctx.is_subagent_placeholder is True
    assert ctx.start_new_segment is True
    assert ctx.target_segment_id == 1
    assert ctx.new_segment_parent_id == 0
    assert ctx.new_segment_origin == "subagent"
    assert ctx.new_segment_depth == 1
    # active_segment_id itself is only mutated by _append_triplet; verify it's untouched here.
    assert trajectory.active_segment_id == 0


def test_normalize_messages_strip_think_false_keeps_think_block() -> None:
    """strip_think=False must bypass accumulate_reasoning stripping regardless of setting."""
    parser = make_parser()
    parser.accumulate_reasoning = False
    messages = [{"role": "assistant", "content": "<think>reasoning</think>answer"}]

    normalized = parser._normalize_messages(messages, strip_think=False)

    assert normalized[0]["content"] == "<think>reasoning</think>answer"


def test_normalize_messages_strip_think_default_still_strips() -> None:
    """Default strip_think=True preserves prior accumulate_reasoning=False behavior."""
    parser = make_parser()
    parser.accumulate_reasoning = False
    messages = [{"role": "assistant", "content": "<think>reasoning</think>answer"}]

    normalized = parser._normalize_messages(messages)

    assert normalized[0]["content"] == "answer"


def test_build_turn_input_subagent_fork_does_not_strip_think() -> None:
    """Case 3 (collab_spawn) must leave assistant think content untouched even when
    accumulate_reasoning=False, since subagent turns never rejoin the mainline context."""
    parser = make_prefix_parser()
    parser.accumulate_reasoning = False
    trajectory = Trajectory(
        trajectory_id="traj-subagent-think",
        prompt_id="prompt-0",
        tokens=[1, 2, 3],
        active_segment_id=0,
        chat_completions={0: [{"role": "user", "content": "mainline history"}]},
        segments=[Segment(token_start=0, token_end=3, logprob_start=0, logprob_end=1,
                           triplets=[Triplet(token_start=0, token_end=3, logprob_start=0, logprob_end=1)],
                           segment_id=0, origin="root", depth=0)],
    )

    captured: dict[str, list] = {}

    async def apply_chat_template(messages, **kwargs):
        captured["messages"] = messages
        return [1]

    parser.tokenizer_manager.apply_chat_template = apply_chat_template

    ctx = asyncio.run(parser.build_turn_input(
        trajectory,
        messages=[
            {"role": "system", "content": "subtask"},
            {"role": "assistant", "content": "<think>reasoning</think>answer"},
        ],
        request_kind="collab_spawn",
    ))

    assert ctx.is_subagent_placeholder is True
    assistant_entry = next(m for m in captured["messages"] if m["role"] == "assistant")
    assert assistant_entry["content"] == "<think>reasoning</think>answer"


def test_append_triplet_subagent_placeholder_does_not_touch_flat_arrays() -> None:
    """_append_triplet must skip token/loss writes and active_segment_id for placeholders."""
    parser = make_parser()
    trajectory = Trajectory(
        trajectory_id="traj-subagent-append",
        prompt_id="prompt-0",
        tokens=[1, 2, 3],
        active_segment_id=0,
        segments=[Segment(token_start=0, token_end=3, logprob_start=0, logprob_end=1,
                           triplets=[Triplet(token_start=0, token_end=3, logprob_start=0, logprob_end=1)],
                           segment_id=0, origin="root", depth=0)],
    )
    turn_ctx = TurnInputContext(
        delta_prompt_ids=[],
        input_ids=list(trajectory.tokens),
        start_new_segment=True,
        raw_new_messages=[],
        target_segment_id=1,
        new_segment_parent_id=0,
        new_segment_origin="subagent",
        new_segment_depth=1,
        is_subagent_placeholder=True,
    )

    parser._append_triplet(
        trajectory,
        delta_prompt_ids=[],
        response_ids=[],
        logprobs=[],
        weight_version=5,
        turn_ctx=turn_ctx,
    )

    assert trajectory.tokens == [1, 2, 3]
    assert trajectory.active_segment_id == 0
    assert len(trajectory.segments) == 2
    placeholder = trajectory.segments[1]
    assert placeholder.origin == "subagent"
    assert placeholder.trainable is False
    assert placeholder.token_start == placeholder.token_end == 3
    assert placeholder.triplets == []


def test_update_trajectory_subagent_placeholder_skips_chat_and_weight_version() -> None:
    """Placeholder turns must not enter chat_completions or move weight-version scalars."""
    parser = make_parser(r3_enabled=False)
    trajectory = Trajectory(
        trajectory_id="traj-subagent-update",
        prompt_id="prompt-0",
        status=TrajectoryStatus.GENERATING,
        tokens=[1, 2, 3],
        active_segment_id=0,
        chat_completions={0: [{"role": "user", "content": "mainline"}]},
        segments=[Segment(token_start=0, token_end=3, logprob_start=0, logprob_end=1,
                           triplets=[Triplet(token_start=0, token_end=3, logprob_start=0, logprob_end=1)],
                           segment_id=0, origin="root", depth=0)],
    )
    parser.trajectory_store.add(trajectory.trajectory_id, trajectory)
    turn_ctx = TurnInputContext(
        delta_prompt_ids=[],
        input_ids=list(trajectory.tokens),
        start_new_segment=True,
        raw_new_messages=[{"role": "user", "content": "subtask"}],
        target_segment_id=1,
        new_segment_parent_id=0,
        new_segment_origin="subagent",
        new_segment_depth=1,
        is_subagent_placeholder=True,
    )
    payload, assistant_message, _ = parser.build_assistant_message({
        "text": "subtask result",
        "meta_info": {"weight_version": "9", "output_token_logprobs": [[-0.1, 501]]},
    })

    parser.update_trajectory(trajectory, turn_ctx, payload, assistant_message)

    stored = parser.trajectory_store.get(["traj-subagent-update"])["traj-subagent-update"][-1]
    assert stored.start_rollout_weight_version == -1
    assert stored.end_rollout_weight_version == -1
    assert stored.chat_completions == {0: [{"role": "user", "content": "mainline"}]}
    assert stored.active_segment_id == 0
    assert len(stored.segments) == 2
    assert stored.segments[1].origin == "subagent"


def test_build_turn_input_mainline_resumes_after_subagent_placeholder() -> None:
    """After a subagent branch closes, the next request should hit the active segment (case 1)."""
    parser = make_prefix_parser()
    mainline_chat = [{"role": "user", "content": "mainline history"}]
    trajectory = Trajectory(
        trajectory_id="traj-resume",
        prompt_id="prompt-0",
        tokens=[1, 2, 3],
        active_segment_id=0,
        chat_completions={0: mainline_chat},
        metadata={"normalized_history": parser._normalize_messages(mainline_chat)},
        segments=[
            Segment(token_start=0, token_end=3, logprob_start=0, logprob_end=1,
                    triplets=[Triplet(token_start=0, token_end=3, logprob_start=0, logprob_end=1)],
                    segment_id=0, origin="root", depth=0),
            Segment(token_start=3, token_end=3, logprob_start=1, logprob_end=1,
                    triplets=[], segment_id=1, parent_segment_id=0, origin="subagent",
                    depth=1, trainable=False),
        ],
    )

    ctx = asyncio.run(parser.build_turn_input(
        trajectory,
        messages=[*mainline_chat, {"role": "assistant", "content": "subtask done"}],
        request_kind=None,
    ))

    assert ctx.start_new_segment is False
    assert ctx.target_segment_id == 0
    assert ctx.is_subagent_placeholder is False


def test_build_turn_input_subagent_fork_does_not_overwrite_or_inherit_request_tools() -> None:
    """collab_spawn must neither overwrite mainline request_tools nor inherit them when omitted."""
    parser = make_prefix_parser()
    mainline_tools = [{"type": "function", "function": {"name": "main_tool"}}]
    subagent_tools = [{"type": "function", "function": {"name": "sub_tool"}}]
    trajectory = Trajectory(
        trajectory_id="traj-subagent-tools",
        prompt_id="prompt-0",
        tokens=[1, 2, 3],
        active_segment_id=0,
        chat_completions={0: [{"role": "user", "content": "mainline history"}]},
        metadata={"request_tools": copy.deepcopy(mainline_tools)},
        segments=[Segment(token_start=0, token_end=3, logprob_start=0, logprob_end=1,
                           triplets=[Triplet(token_start=0, token_end=3, logprob_start=0, logprob_end=1)],
                           segment_id=0, origin="root", depth=0)],
    )

    ctx_with_tools = asyncio.run(parser.build_turn_input(
        trajectory,
        messages=[{"role": "system", "content": "subtask"}, {"role": "user", "content": "do X"}],
        tools=subagent_tools,
        request_kind="collab_spawn",
    ))
    assert ctx_with_tools.tools == subagent_tools
    assert trajectory.metadata["request_tools"] == mainline_tools

    ctx_without_tools = asyncio.run(parser.build_turn_input(
        trajectory,
        messages=[{"role": "system", "content": "subtask"}, {"role": "user", "content": "do Y"}],
        tools=None,
        request_kind="collab_spawn",
    ))
    assert ctx_without_tools.tools is None
    assert trajectory.metadata["request_tools"] == mainline_tools
