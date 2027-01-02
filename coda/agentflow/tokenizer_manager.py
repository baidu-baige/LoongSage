"""Tokenizer execution manager for CPU-bound chat-template and encode calls.

The manager also probes the chat template's non-assistant / assistant prefixes, and
tokenizes SFT conversations with their assistant loss masks.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import os
import types
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

from coda.agentflow.utils import spawn_process_pool
from coda.utils.hf_config import (
    DEEPSEEK_V4_MODEL_TYPE,
    DEEPSEEK_V41_MODEL_TYPE,
    read_hf_config,
    read_image_pixel_bounds,
)
from coda.utils.path_utils import resolve_conf_path

logger = logging.getLogger(__name__)

_PROCESS_TOKENIZER: Any = None
DEFAULT_THINK_TAGS = ("<think>", "</think>")
_PARSER_ATTRS = ("reasoning_parser", "tool_call_parser")
DEEPSEEK_V4_MODEL_FAMILY = DEEPSEEK_V4_MODEL_TYPE
DEEPSEEK_V41_MODEL_FAMILY = DEEPSEEK_V41_MODEL_TYPE
# DeepSeek checkpoints ship no Jinja chat template; deepseek-recipe renders them instead.
DEEPSEEK_MODEL_FAMILIES = frozenset({DEEPSEEK_V4_MODEL_FAMILY, DEEPSEEK_V41_MODEL_FAMILY})
_DEEPSEEK_ASSISTANT = "<｜Assistant｜>"
_DEEPSEEK_EOS = "<｜end▁of▁sentence｜>"
# Text form of V4.1's image token (id 129264); the Router expands each into the image's token span.
DEEPSEEK_IMAGE_PLACEHOLDER = "<｜deepseek_image｜>"
# Probe messages: the prefixes are read off their renders.
_EMPTY_SYSTEM = {"role": "system", "content": ""}
_EMPTY_USER = {"role": "user", "content": ""}


def detect_parser_names(
    tokenizer: Any,
    model_path: str | None = None,
) -> tuple[str | None, str | None]:
    """Detect SGLang reasoning and tool-call parser names for a tokenizer."""
    from sglang.srt.parser.template_detection import (
        REASONING_PARSER_RULES,
        TOOL_CALL_PARSER_RULES,
        _architecture_auto_parsers,
        build_detection_context,
        detect_reasoning_pattern,
        match_rules,
    )

    template = getattr(tokenizer, "chat_template", None)
    force_reasoning, reasoning_config = detect_reasoning_pattern(template)
    context = build_detection_context(template, tokenizer, reasoning_config, force_reasoning)
    if context is not None:
        return (
            match_rules(context, REASONING_PARSER_RULES, "reasoning parser"),
            match_rules(context, TOOL_CALL_PARSER_RULES, "tool-call parser"),
        )

    model_path = model_path or getattr(tokenizer, "name_or_path", None)
    if not model_path:
        return None, None

    stub = SimpleNamespace(
        model_path=model_path,
        trust_remote_code=True,
        revision=None,
        model_config_parser="auto",
    )
    try:
        detected = _architecture_auto_parsers(stub, _PARSER_ATTRS)
    except Exception as exc:
        logger.warning("Architecture-based parser detection failed for %s: %s", model_path, exc)
        return None, None
    return detected.get("reasoning_parser"), detected.get("tool_call_parser")


def _deepseek_v4_thinking_mode(generation_prompt_kwargs: Mapping[str, Any]) -> str:
    """Resolve the DeepSeek-V4 prompt and completion parsing mode."""
    enabled = generation_prompt_kwargs.get("thinking", False) or generation_prompt_kwargs.get(
        "enable_thinking", False
    )
    return "thinking" if enabled else "chat"


def _deepseek_official_family(model_path: str) -> str | None:
    """DeepSeek family whose official encoder renders this checkpoint.

    V4.1 is matched before V4 because it reuses the ``DeepseekV4`` architecture
    substring (mirrors SGLang's ``is_deepseek_v41_config``).
    """
    config = read_hf_config(model_path)
    arch = (config.get("architectures") or [""])[0]
    model_type = config.get("model_type") or ""
    if model_type == DEEPSEEK_V41_MODEL_FAMILY or "DeepseekV41" in arch:
        return DEEPSEEK_V41_MODEL_FAMILY
    if model_type == DEEPSEEK_V4_MODEL_FAMILY or "DeepseekV4" in arch:
        return DEEPSEEK_V4_MODEL_FAMILY
    return None


def _deepseek_text(content: Any, *, allow_images: bool = False) -> str:
    """Message content as one string.

    OpenAI text parts are joined by a blank line. With ``allow_images`` (V4.1), an ``image_url`` part
    becomes the image placeholder, which abuts its neighbouring parts with no separator: the
    placeholder is what the model sees, so ``[image, text]`` renders as ``<｜deepseek_image｜>text``.
    """
    if not isinstance(content, list):
        return content or ""
    pieces: list[str] = []
    prev_is_text = False
    for part in content:
        part_type = part.get("type")
        if part_type == "image_url" and allow_images:
            pieces.append(DEEPSEEK_IMAGE_PLACEHOLDER)
            prev_is_text = False
        elif part_type == "text":
            if prev_is_text:
                pieces.append("\n\n")
            pieces.append(part.get("text", ""))
            prev_is_text = True
        else:
            raise ValueError(f"DeepSeek prompts support text content only, got a {part_type!r} part")
    return "".join(pieces)


def _deepseek_recipe_message(
    recipe: Any, message: Mapping[str, Any], *, thinking: bool, prefix: bool, allow_images: bool = False
) -> Any:
    """Convert an OpenAI-style message to a deepseek-recipe message."""
    role = message.get("role")
    content = _deepseek_text(message.get("content"), allow_images=allow_images)
    if role in ("system", "developer"):
        return recipe.SystemMessage(content)
    if role == "user":
        return recipe.UserMessage(content)
    if role == "tool":
        return recipe.ToolMessage(content, tool_call_id=message.get("tool_call_id"))
    if role != "assistant":
        raise ValueError(f"unsupported message role for DeepSeek prompts: {role!r}")
    tool_calls = []
    for index, call in enumerate(message.get("tool_calls") or []):
        arguments = call["function"].get("arguments") or {}
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments, ensure_ascii=False)
        tool_calls.append(recipe.ToolCall(call.get("id") or f"call_{index}", call["function"]["name"], arguments))
    return recipe.AssistantMessage(
        content,
        # Chat mode never renders reasoning; thinking mode renders a missing one as empty.
        reasoning_content=(message.get("reasoning_content") or "") if thinking else None,
        tool_calls=tool_calls or None,
        prefix=prefix,
    )


def _wrap_deepseek_v4_tokenizer(tokenizer: Any, family: str) -> Any:
    """Expose deepseek-recipe's DeepSeek prompt rendering through the HF tokenizer API.

    The tokenizer manager renders fragments, not just whole requests, so recipe's
    renderer is driven through its low-level ``Conversation`` with these adjustments:

    * a trailing assistant message is the one being tokenized: it is rendered as a
      continuation (``prefix``), which keeps its reasoning instead of dropping it as
      history, and closed with EOS, instead of being followed by a generation header;
    * a render of system messages only (the empty-system probe) has no generation header;
    * otherwise the generation header always follows, as with the official encoder:
      ``add_generation_prompt`` is ignored;
    * the reasoning effort is recipe's default, as SGLang v0.5.23 renders it when
      ``SGLANG_DSV4_REASONING_EFFORT`` / ``SGLANG_DSV41_REASONING_EFFORT`` are unset
      (V4 thinking mode: the ``high`` preamble; V4.1: 75).
    """
    import deepseek_recipe as recipe  # noqa: PLC0415

    v41 = family == DEEPSEEK_V41_MODEL_FAMILY
    encoding = recipe.DeepseekV41Encoding() if v41 else recipe.DeepseekV4Encoding()

    def apply_chat_template(
        self: Any,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> str | list[int]:
        thinking = _deepseek_v4_thinking_mode(kwargs) == "thinking"
        trailing_assistant = bool(messages) and messages[-1].get("role") == "assistant"
        conversation = recipe.Conversation(
            [
                _deepseek_recipe_message(
                    recipe,
                    message,
                    thinking=thinking,
                    prefix=trailing_assistant and index == len(messages) - 1,
                    allow_images=v41,
                )
                for index, message in enumerate(messages)
            ],
            thinking_mode=thinking,
            tools=[
                recipe.ToolDefinition(
                    tool["function"]["name"],
                    tool["function"].get("description"),
                    tool["function"].get("parameters"),
                )
                for tool in tools or []
            ] or None,
        )
        prompt = encoding.render_conversation(conversation).prompt
        if trailing_assistant:
            prompt += _DEEPSEEK_EOS
        elif all(message.get("role") == "system" for message in messages):
            header = _DEEPSEEK_ASSISTANT + ("<think>" if thinking else "</think>")
            prompt = prompt.removesuffix(header)
        if not kwargs.get("tokenize", True):
            return prompt
        return self.encode(prompt, add_special_tokens=False)

    tokenizer.apply_chat_template = types.MethodType(apply_chat_template, tokenizer)
    tokenizer.model_family = family
    return tokenizer


def _load_chat_template(template_path: str | None) -> str | None:
    """Read a Jinja2 chat template from a config-declared path.

    Args:
        template_path: Path to the template file, either absolute or relative to the project
                       `conf/` directory (e.g. `chat_template/bcp.jinja`).  Empty/`None` keeps
                       the tokenizer's built-in template.

    Returns:
        The template text, or `None` when no path is configured.

    Raises:
        FileNotFoundError: If the resolved path does not exist.
    """
    if not template_path:
        return None

    resolved = resolve_conf_path(template_path)
    logger.info("Loading custom chat template from %s", resolved)

    return Path(resolved).read_text(encoding="utf-8")


def load_tokenizer(model_path: str, custom_chat_template: str | None = None) -> Any:
    """Load a HuggingFace tokenizer and optionally override its chat template."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(Path(model_path)),
        trust_remote_code=True,
    )
    if custom_chat_template:
        tokenizer.chat_template = custom_chat_template
    else:
        family = _deepseek_official_family(model_path)
        if family is not None:
            tokenizer = _wrap_deepseek_v4_tokenizer(tokenizer, family)
    return tokenizer


def load_processor(model_path: str) -> Any:
    """Load the HuggingFace multimodal processor (image processor + tokenizer) of a model."""
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(str(Path(model_path)), trust_remote_code=True)


def build_multimodal_processor(multimodal_config: Any, model_path: str, tokenizer: Any, num_workers: int) -> Any:
    """Build the image processor from the `multimodal` config block, or None if disabled.

    V4.1 checkpoints get a `Dsv41ImageProcessor` (planned from `config.json`'s `vision_*` values). Other
    models get a Qwen-style `MultimodalProcessor`.
    """
    if multimodal_config is None or not getattr(multimodal_config, "enable", False):
        return None

    if _deepseek_official_family(model_path) == DEEPSEEK_V41_MODEL_FAMILY:
        from coda.agentflow.multimodal import Dsv41ImageProcessor, load_dsv41_vision_args

        vision_args = load_dsv41_vision_args(model_path)
        # SGLang and the Megatron bridge both take the pad id from config.json's `image_token_id`.
        pad_id = getattr(vision_args, "image_token_id", None)
        if pad_id is None:
            raise ValueError(f"{model_path}/config.json has no image_token_id")
        dsv41_processor = Dsv41ImageProcessor(vision_args, pad_id, num_workers=num_workers)
        logger.info(
            "Multimodal processor ready (deepseek_v41): pad_id=%d patch=%d downsample=%d min_pixels=%d max_n_token=%d",
            dsv41_processor.image_pad_id,
            vision_args.vision_patch_size,
            vision_args.vision_downsample_ratio,
            vision_args.vision_min_pixels,
            vision_args.vision_max_n_token,
        )
        return dsv41_processor

    from coda.agentflow.multimodal import MultimodalProcessor

    # Fail at startup rather than on the first image request.
    try:
        import qwen_vl_utils  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "multimodal.enable=true requires the `qwen-vl-utils` package (pip install qwen-vl-utils==0.0.14)"
        ) from exc

    min_pixels, max_pixels = read_image_pixel_bounds(model_path)
    processor = MultimodalProcessor(
        load_processor(model_path),
        tokenizer,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        num_workers=num_workers,
    )
    # Fail at startup if the HF processor's pad expansion differs from the num_tokens-based one used per request.
    processor.verify_expansion()
    logger.info(
        "Multimodal processor ready: pad_id=%d patch=%d merge=%d min_pixels=%d max_pixels=%d",
        processor.image_pad_id,
        processor.patch_size,
        processor.merge_size,
        processor.min_pixels,
        processor.max_pixels,
    )
    return processor


def _init_process_tokenizer(model_path: str, custom_chat_template: str | None) -> None:
    """Load one tokenizer per worker process."""
    global _PROCESS_TOKENIZER
    _PROCESS_TOKENIZER = load_tokenizer(model_path, custom_chat_template)


def _ensure_token_list(obj: Any) -> list[int]:
    """Normalize tokenizer outputs into a flat ``list[int]``.

    This handles Transformers 4/5 differences where ``apply_chat_template(tokenize=True)``
    may return either ``list[int]`` or a ``BatchEncoding``/mapping with ``input_ids``.
    """
    if hasattr(obj, "keys") and "input_ids" in obj:
        return _ensure_token_list(obj["input_ids"])
    if isinstance(obj, dict):
        raise TypeError(
            f"Tokenizer returned dict without 'input_ids': {list(obj.keys())}"
        )
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if isinstance(obj, list):
        return obj
    return list(obj)


def _normalize_think_tags(
    think_tags: Any | None,
) -> tuple[str, str]:
    """Normalize configurable reasoning delimiters to a `(start, end)` pair."""
    if think_tags is None:
        return DEFAULT_THINK_TAGS
    if not isinstance(think_tags, (list, tuple)) or len(think_tags) != 2:
        raise ValueError(
            "tokenizer.think_tags must be a list/tuple of two strings, "
            f"got {think_tags!r}"
        )
    start, end = think_tags
    if not isinstance(start, str) or not isinstance(end, str):
        raise ValueError(
            "tokenizer.think_tags entries must both be strings, "
            f"got {think_tags!r}"
        )
    if not start or not end:
        raise ValueError(
            "tokenizer.think_tags entries must both be non-empty strings, "
            f"got {think_tags!r}"
        )
    return start, end


# ---------------------------------------------------------------------------
# Process-mode worker entrypoints (module-level, run in child processes)
# ---------------------------------------------------------------------------

def _apply_chat_template_process(
    messages: list[dict[str, Any]],
    *,
    add_generation_prompt: bool,
    generation_prompt_kwargs: dict[str, Any],
    tools: list[dict[str, Any]] | None = None,
) -> list[int]:
    """Worker entrypoint for apply_chat_template in process mode."""
    if _PROCESS_TOKENIZER is None:
        raise RuntimeError("Process tokenizer not initialized")
    return _ensure_token_list(
        _PROCESS_TOKENIZER.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            tools=tools,
            **generation_prompt_kwargs,
        )
    )


def _encode_process(text: str) -> list[int]:
    """Worker entrypoint for encode in process mode."""
    if _PROCESS_TOKENIZER is None:
        raise RuntimeError("Process tokenizer not initialized")
    return _ensure_token_list(
        _PROCESS_TOKENIZER.encode(text, add_special_tokens=False)
    )


def _decode_process(token_ids: list[int], *, skip_special_tokens: bool) -> str:
    """Worker entrypoint for decode in process mode."""
    if _PROCESS_TOKENIZER is None:
        raise RuntimeError("Process tokenizer not initialized")
    return str(_PROCESS_TOKENIZER.decode(token_ids, skip_special_tokens=skip_special_tokens))


# ---------------------------------------------------------------------------
# Base class: abstract interface + common init
# ---------------------------------------------------------------------------

class BaseTokenizerManager(ABC):
    """Async tokenizer interface with common metadata.

    Attributes:
        non_assistant_prefix_message: Empty message a continuation message is rendered behind:
            an empty system message, or an empty user message when the chat template
            rejects a system-only conversation (Qwen3.5 needs a user message).
        non_assistant_prefix: Token ids ``non_assistant_prefix_message`` renders to, e.g. a lone BOS token
            (DeepSeek) or an empty system / user turn; cut off every render behind it.
        assistant_prefix: Token ids of an empty user message rendered with the
            generation prompt (the assistant header plus anything pre-filled after it);
            an assistant message is rendered behind the empty user message and this
            prefix is cut off, leaving what the model generates.
    """

    def __init__(
        self,
        tokenizer: Any,
        *,
        mode: str,
        num_workers: int,
        generation_prompt_kwargs: dict[str, Any] | None = None,
        thought_words: tuple[str, str] | list[str] | None = None,
    ):
        self.tokenizer = tokenizer
        self.model_family = getattr(tokenizer, "model_family", None)
        self.mode = mode
        self.num_workers = num_workers
        # Optional MultimodalProcessor (set by create_tokenizer_manager when multimodal.enable).
        self.multimodal_processor: Any = None
        self.generation_prompt_kwargs: dict[str, Any] = generation_prompt_kwargs or {}
        if self.model_family in DEEPSEEK_MODEL_FAMILIES:
            self.thinking_mode = _deepseek_v4_thinking_mode(
                self.generation_prompt_kwargs
            )
        self.think_tags = _normalize_think_tags(thought_words)
        self.think_start_ids = _ensure_token_list(
            tokenizer.encode(self.think_tags[0], add_special_tokens=False)
        )
        self.think_end_ids = _ensure_token_list(
            tokenizer.encode(self.think_tags[1], add_special_tokens=False)
        )
        self.non_assistant_prefix_message, self.non_assistant_prefix = self._get_non_assistant_prefix()
        self.assistant_prefix = self._render([_EMPTY_USER], add_generation_prompt=True)
        if self.generation_prompt_kwargs.get("enable_thinking"):
            self.non_assistant_prefix_no_thinking = self._render(
                [self.non_assistant_prefix_message], enable_thinking=False
            )
            self.assistant_prefix_no_thinking = self._render(
                [_EMPTY_USER], add_generation_prompt=True, enable_thinking=False
            )
        else:
            self.non_assistant_prefix_no_thinking = self.non_assistant_prefix
            self.assistant_prefix_no_thinking = self.assistant_prefix
        logger.info(
            "probed from chat template: non_assistant_prefix=%r (empty %s message) assistant_prefix=%r",
            tokenizer.decode(self.non_assistant_prefix),
            self.non_assistant_prefix_message["role"],
            tokenizer.decode(self.assistant_prefix),
        )

    def _render(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        add_generation_prompt: bool = False,
        enable_thinking: bool | None = None,
    ) -> list[int]:
        """Render ``messages`` to token ids in the calling thread, with ``generation_prompt_kwargs``."""
        generation_prompt_kwargs = dict(self.generation_prompt_kwargs)
        if enable_thinking is not None:
            generation_prompt_kwargs["enable_thinking"] = enable_thinking
        return _ensure_token_list(
            self.tokenizer.apply_chat_template(
                messages,
                tools=tools,
                add_generation_prompt=add_generation_prompt,
                tokenize=True,
                **generation_prompt_kwargs,
            )
        )

    def _get_non_assistant_prefix(self) -> tuple[dict[str, Any], list[int]]:
        """Probe ``non_assistant_prefix_message`` and the ``non_assistant_prefix`` it renders to.

        empty system message, unless the chat template rejects a system-only conversation
        (Qwen3.5 requires at least one user message); then an empty user message.

        Returns:
            ``(non_assistant_prefix_message, non_assistant_prefix)``.

        Raises:
            Exception: The chat template rejects the empty user message too.
        """
        try:
            return _EMPTY_SYSTEM, self._render([_EMPTY_SYSTEM])
        except Exception as exc:
            logger.warning(
                "chat template rejects a system-only conversation (%s); "
                "continuation messages are rendered behind an empty user message", exc
            )
            return _EMPTY_USER, self._render([_EMPTY_USER])

    def tokenize(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> tuple[list[int], list[int]]:
        """Return the SFT ``(input_ids, loss_mask)`` of a conversation, in the calling thread.

        The conversation is cut into the pieces an RL rollout produces: each turn of
        consecutive non-assistant messages is a prompt, each assistant message a
        response.  The first turn is rendered at once with ``tools`` (an RL first turn);
        each later turn behind ``non_assistant_prefix_message`` with ``non_assistant_prefix`` cut off (an
        RL continuation turn, as the router's delta tokenization does).  A turn followed
        by an assistant message ends with the generation prompt, so it is context.
        An assistant message is rendered behind an empty user message, which makes it
        the turn after the last user query, and ``assistant_prefix`` is cut off: the
        rest is what the model generates after the generation prompt, and is trained.

        Templates that render a message depending on the messages around it make the
        concatenation differ from the whole conversation rendered at once: Qwen and
        DeepSeek drop the reasoning of history turns, while here every assistant
        message keeps its own.  The concatenation is trained on as is.

        Args:
            messages: OpenAI-style conversation; only ``role == "assistant"`` messages are trained.
                Not modified; assistant tool_call arguments given as JSON strings are parsed
                into mappings before rendering, as the router does.
            tools: Tool schemas the chat template renders with the prompt, if any.

        Returns:
            ``input_ids`` and a same-length 0/1 ``loss_mask``; both empty for no messages.

        Raises:
            ValueError: The conversation starts with an assistant message; a continuation
                turn does not render behind ``non_assistant_prefix`` so cutting it off would corrupt
                the context; or an assistant message does not render as a continuation of the
                generation prompt, e.g. it carries ``reasoning_content`` while the generation
                prompt pre-fills an empty think block (Qwen with ``enable_thinking: false``).
            Exception: The chat template rejects the prompt (Qwen3.5 given no user message
                before the first assistant message) or a turn rendered behind
                ``non_assistant_prefix_message`` (Qwen3.5 given a system message after the first).
        """
        if not messages:
            return [], []
        # Imported here, not at module level: importing sglang registers its own
        # DeepseekV41Config with transformers' AutoConfig, replacing Megatron-Bridge's,
        # in every process that imports this module.
        from sglang.srt.entrypoints.openai.serving_chat import (  # noqa: PLC0415
            normalize_assistant_tool_call_arguments,
        )

        # As the router's _tokenize_messages: chat templates expect assistant tool_call
        # arguments as a mapping (Qwen3.5 iterates them with ``|items``) while the data
        # stores OpenAI-style JSON strings, so a copy is normalized for rendering.
        messages = copy.deepcopy(messages)
        per_turn_thinking = self.generation_prompt_kwargs.get("enable_thinking")
        for message in messages:
            normalize_assistant_tool_call_arguments(message)
            if per_turn_thinking and message.get("role") == "assistant":
                reasoning = message.get("reasoning_content")
                if isinstance(reasoning, str) and reasoning.isspace():
                    message["reasoning_content"] = ""
        # The prompt is the messages before the first assistant message; a conversation
        # must not start with an assistant message, so there is at least one.
        prompt_len = next(
            (index for index, message in enumerate(messages) if message.get("role") == "assistant"),
            len(messages),
        )
        if prompt_len == 0:
            raise ValueError("conversation must not start with an assistant message")
        turns: list[list[dict[str, Any]]] = [messages[:prompt_len]]
        for message in messages[prompt_len:]:
            if message.get("role") == "assistant" or turns[-1][-1].get("role") == "assistant":
                turns.append([message])
            else:
                turns[-1].append(message)

        input_ids: list[int] = []
        loss_mask: list[int] = []
        for index, turn in enumerate(turns):
            # The prompt and its reply must use the same thinking mode, even when the
            # template always appends the assistant header to the user message (DeepSeek).
            is_assistant = turn[0].get("role") == "assistant"
            reply_index = index if is_assistant else index + 1
            enable_thinking = None
            if per_turn_thinking and reply_index < len(turns):
                reply = turns[reply_index][0]
                enable_thinking = bool(reply.get("reasoning_content"))

            if is_assistant:
                turn_ids = self._tokenize_assistant_message(turn[0], enable_thinking=enable_thinking)
                trained = 1
            else:
                # A non-assistant turn followed by an assistant message ends with the generation prompt
                # that opens that reply, as an RL turn does; the last turn of a conversation that ends
                # without a reply (or has no assistant message at all) does not.
                opens_reply = index + 1 < len(turns)
                if index == 0:
                    turn_ids = self._render(
                        turn, tools, add_generation_prompt=opens_reply, enable_thinking=enable_thinking
                    )
                else:
                    turn_ids = self._tokenize_non_assistant_messages(
                        turn, add_generation_prompt=opens_reply, enable_thinking=enable_thinking
                    )
                trained = 0
            input_ids += turn_ids
            loss_mask += [trained] * len(turn_ids)
        return input_ids, loss_mask

    def _tokenize_non_assistant_messages(
        self, messages: list[dict[str, Any]], *, add_generation_prompt: bool, enable_thinking: bool | None
    ) -> list[int]:
        """Tokenize non-assistant messages behind ``non_assistant_prefix_message``, as an RL continuation turn.

        Same rendering as the router's ``_tokenize_delta_messages`` (render behind
        ``non_assistant_prefix_message``, then cut ``non_assistant_prefix`` off); kept separate
        because the router runs async, and its delta can carry an assistant message.

        Raises:
            ValueError: The messages rendered behind ``non_assistant_prefix_message`` do not start
                with ``non_assistant_prefix``, so cutting it off would corrupt the context.
        """
        prefix = self.non_assistant_prefix_no_thinking if enable_thinking is False else self.non_assistant_prefix
        input_ids = self._render(
            [self.non_assistant_prefix_message, *messages],
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
        )
        if input_ids[: len(prefix)] != prefix:
            raise ValueError(
                f"messages {[m.get('role') for m in messages]} render as {self.tokenizer.decode(input_ids)!r}, "
                f"which does not start with the non-assistant prefix {self.tokenizer.decode(prefix)!r}"
            )
        return input_ids[len(prefix) :]

    def _tokenize_assistant_message(
        self, message: dict[str, Any], *, enable_thinking: bool | None
    ) -> list[int]:
        """Tokenize one assistant message as the model generates it after the generation prompt.

        Raises:
            ValueError: The message rendered behind an empty user message does not start
                with ``assistant_prefix``.
        """
        prefix = self.assistant_prefix_no_thinking if enable_thinking is False else self.assistant_prefix
        input_ids = self._render([_EMPTY_USER, message], enable_thinking=enable_thinking)
        if input_ids[: len(prefix)] != prefix:
            raise ValueError(
                f"assistant message renders as {self.tokenizer.decode(input_ids)!r}, which does not "
                f"continue the generation prompt {self.tokenizer.decode(prefix)!r}; "
                "reasoning_content must match the thinking mode in generation_prompt_kwargs: "
                "drop it when thinking is disabled, provide it when thinking is enabled"
            )
        return input_ids[len(prefix) :]

    @abstractmethod
    async def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        add_generation_prompt: bool = True,
        tools: list[dict[str, Any]] | None = None,
    ) -> list[int]:
        """Apply chat template asynchronously."""

    @abstractmethod
    async def encode(self, text: str) -> list[int]:
        """Encode plain text asynchronously."""

    @abstractmethod
    async def decode(self, token_ids: list[int], *, skip_special_tokens: bool = False) -> str:
        """Decode token IDs to text asynchronously."""

    @abstractmethod
    def shutdown(self) -> None:
        """Release executor resources."""


# ---------------------------------------------------------------------------
# Thread-mode implementation
# ---------------------------------------------------------------------------

class ThreadedTokenizerManager(BaseTokenizerManager):
    """Tokenizer manager backed by a thread pool."""

    def __init__(
        self,
        tokenizer: Any,
        *,
        num_workers: int,
        generation_prompt_kwargs: dict[str, Any] | None = None,
        thought_words: tuple[str, str] | list[str] | None = None,
    ):
        super().__init__(
            tokenizer,
            mode="thread",
            num_workers=num_workers,
            generation_prompt_kwargs=generation_prompt_kwargs,
            thought_words=thought_words,
        )
        self._executor = ThreadPoolExecutor(
            max_workers=num_workers,
            thread_name_prefix="tokenizer",
        )

    async def _run(self, fn, *args, **kwargs):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            partial(fn, *args, **kwargs),
        )

    async def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        add_generation_prompt: bool = True,
        tools: list[dict[str, Any]] | None = None,
    ) -> list[int]:
        return await self._run(
            lambda msgs, agp, tls: _ensure_token_list(
                self.tokenizer.apply_chat_template(
                    msgs, tokenize=True, add_generation_prompt=agp,
                    tools=tls,
                    **self.generation_prompt_kwargs,
                )
            ),
            messages,
            add_generation_prompt,
            tools,
        )

    async def encode(self, text: str) -> list[int]:
        return await self._run(
            lambda t: _ensure_token_list(
                self.tokenizer.encode(t, add_special_tokens=False)
            ),
            text,
        )

    async def decode(self, token_ids: list[int], *, skip_special_tokens: bool = False) -> str:
        return await self._run(
            lambda ids, sst: str(self.tokenizer.decode(ids, skip_special_tokens=sst)),
            token_ids,
            skip_special_tokens,
        )

    def shutdown(self) -> None:
        self._executor.shutdown(wait=True)


# ---------------------------------------------------------------------------
# Process-mode implementation
# ---------------------------------------------------------------------------

class ProcessTokenizerManager(BaseTokenizerManager):
    """Tokenizer manager backed by worker processes.

    The main process keeps a tokenizer instance for init-time metadata;
    runtime calls run inside child processes with their own tokenizer.
    """

    def __init__(
        self,
        tokenizer: Any,
        *,
        model_path: str,
        custom_chat_template: str | None,
        num_workers: int,
        generation_prompt_kwargs: dict[str, Any] | None = None,
        thought_words: tuple[str, str] | list[str] | None = None,
    ):
        super().__init__(
            tokenizer,
            mode="process",
            num_workers=num_workers,
            generation_prompt_kwargs=generation_prompt_kwargs,
            thought_words=thought_words,
        )
        self.model_path = model_path
        self.custom_chat_template = custom_chat_template
        self._executor = spawn_process_pool(
            num_workers,
            initializer=_init_process_tokenizer,
            initargs=(model_path, custom_chat_template),
        )

    async def _run(self, fn, *args, **kwargs):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            partial(fn, *args, **kwargs),
        )

    async def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        add_generation_prompt: bool = True,
        tools: list[dict[str, Any]] | None = None,
    ) -> list[int]:
        return await self._run(
            _apply_chat_template_process,
            messages,
            add_generation_prompt=add_generation_prompt,
            generation_prompt_kwargs=self.generation_prompt_kwargs,
            tools=tools,
        )

    async def encode(self, text: str) -> list[int]:
        return await self._run(_encode_process, text)

    async def decode(self, token_ids: list[int], *, skip_special_tokens: bool = False) -> str:
        return await self._run(_decode_process, token_ids, skip_special_tokens=skip_special_tokens)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=True)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_tokenizer_manager(
    tokenizer_config: Any, model_path: str, multimodal_config: Any = None
) -> BaseTokenizerManager:
    """Build tokenizer manager from YAML config.

    When `multimodal_config.enable` is true the returned manager carries a
    `multimodal_processor`; otherwise `manager.multimodal_processor` is None.
    """
    if not model_path:
        raise ValueError("hf_model_path is required in config")

    custom_chat_template = _load_chat_template(tokenizer_config.custom_chat_template_path)
    generation_prompt_kwargs = dict(tokenizer_config.generation_prompt_kwargs or {})
    configured_think_tags = getattr(tokenizer_config, "think_tags", None)
    manager_config = tokenizer_config.manager
    mode = str(manager_config.mode).strip().lower() if manager_config else "thread"
    default_workers = min(4, os.cpu_count() or 1)
    num_workers = int(
        manager_config.num_workers
        if manager_config is not None and manager_config.num_workers is not None
        else default_workers
    )
    if num_workers < 1:
        raise ValueError(f"tokenizer.manager.num_workers must be >= 1, got {num_workers}")

    logger.info(
        "Loading tokenizer manager: mode=%s workers=%d model=%s",
        mode,
        num_workers,
        model_path,
    )
    tokenizer = load_tokenizer(model_path, custom_chat_template)
    if configured_think_tags is None:
        reasoning_parser_name, _ = detect_parser_names(tokenizer, model_path)
        if reasoning_parser_name:
            from sglang.srt.parser.reasoning_parser import ReasoningParser

            reasoning_parser = ReasoningParser(
                model_type=reasoning_parser_name,
                stream_reasoning=False,
            )
            detector = reasoning_parser.detector
            think_tags = (
                detector.think_start_token,
                detector.think_end_token,
            )
            logger.info("Auto-detected reasoning tags: %r", think_tags)
        else:
            think_tags = None
    else:
        think_tags = tuple(configured_think_tags)

    if mode == "thread":
        manager: BaseTokenizerManager = ThreadedTokenizerManager(
            tokenizer,
            num_workers=num_workers,
            generation_prompt_kwargs=generation_prompt_kwargs,
            thought_words=think_tags,
        )
    elif mode == "process":
        manager = ProcessTokenizerManager(
            tokenizer,
            model_path=str(Path(model_path)),
            custom_chat_template=custom_chat_template,
            num_workers=num_workers,
            generation_prompt_kwargs=generation_prompt_kwargs,
            thought_words=think_tags,
        )
    else:
        raise ValueError(
            f"Unsupported tokenizer.manager.mode: {mode!r} (expected 'thread' or 'process')"
        )

    try:
        manager.multimodal_processor = build_multimodal_processor(multimodal_config, model_path, tokenizer, num_workers)
    except BaseException:
        manager.shutdown()
        raise
    return manager
