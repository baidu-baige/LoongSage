"""Utilities for parsing RL trajectories."""

import contextlib
import copy
import gc
import logging
import uuid
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Literal

import orjson
import pybase64
import torch
from pydantic import ValidationError
from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.entrypoints.openai.serving_chat import (
    normalize_assistant_tool_call_arguments,
)
from sglang.srt.environ import envs
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.parser.reasoning_parser import ReasoningParser
from sglang.srt.parser.template_detection import (
    REASONING_PARSER_RULES,
    TOOL_CALL_PARSER_RULES,
    _architecture_auto_parsers,
    build_detection_context,
    detect_reasoning_pattern,
    match_rules,
)

from coda.agentflow.multimodal import (
    ImageHashCache,
    MultimodalRequestError,
    expand_pad_spans,
    extract_image_refs,
    find_pad_spans,
    fold_pad_spans,
    has_images,
    replace_images_with_hashes,
)
from coda.agentflow.tokenizer_manager import DEEPSEEK_MODEL_FAMILIES, DEFAULT_THINK_TAGS
from coda.agentflow.trajectory_store import (
    Segment,
    Trajectory,
    TrajectoryStatus,
    TrajectoryStore,
    Triplet,
)

logger = logging.getLogger(__name__)

_NORMALIZED_HISTORY_KEY = "normalized_history"

# True when the active protocol's client rewrites old tool-call arguments while
# echoing history (Claude Code). Set per trajectory from the protocol adapter and
# read by _history_compare_form to decide whether to mask tool-call arguments out
# of the prefix comparison.
_MASK_TOOL_ARGS_KEY = "mask_tool_call_args"

# Tool schemas from the first request of a trajectory. Cached because agents such as
# mini-swe-agent omit the "tools" field on follow-up turns while the LLM keeps emitting
# tool-call markup. Distinct from metadata["tools"], which the dataset layer owns.
_REQUEST_TOOLS_KEY = "request_tools"

# Standard OpenAI chat message fields retained during prefix-comparison normalisation.
_OPENAI_MESSAGE_FIELDS: frozenset[str] = frozenset({
    "role", "content", "name", "tool_call_id", "tool_calls",
})

# Roles that must always carry a "content" key (defaulting to "") after normalisation.
_OPENAI_MESSAGE_ROLES: frozenset[str] = frozenset({
    "system", "user", "assistant", "tool",
})

# Config values that disable a parser.
_PARSER_DISABLED_VALUES: frozenset[str] = frozenset({"", "none", "false", "null"})

# Placeholder passed to FunctionCallParser when the request carried no tool schemas:
# an empty list makes SGLang skip parsing entirely, so we keep one dummy entry and rely
# on SGLANG_FORWARD_UNKNOWN_TOOLS to forward calls whose name is not in the list.
_SENTINEL_TOOLS: list[Tool] = [Tool(type="function", function={"name": "_"})]

# Parser fields SGLang's architecture-based detection can fill in.
_PARSER_ATTRS = ("reasoning_parser", "tool_call_parser")

# Tool-call parsers whose string parameters reach the tool verbatim. SGLang v0.5.23 strips
# DeepSeek-V4.1 string parameters, dropping the leading/trailing newlines and indentation
# that edit and write-file arguments depend on.
_UNSTRIPPED_STRING_PARAM_TOOL_PARSERS = frozenset({"deepseekv41"})


def _detect_parser_names_from_arch(model_path: str | None) -> tuple[str | None, str | None]:
    """Ask SGLang which parsers match the architecture in the model's ``config.json``.

    Reuses the fallback SGLang applies to models that ship no Jinja template, so parser
    keys stay owned by SGLang instead of being hardcoded here. The helper only reads the
    model-location fields off ``server_args``, so a plain namespace is enough.
    """
    if not model_path:
        logger.warning("No model path available for architecture-based parser detection")
        return None, None
    stub = SimpleNamespace(
        model_path=model_path,
        trust_remote_code=True,
        revision=None,
        model_config_parser="auto",
    )
    try:
        detected = _architecture_auto_parsers(stub, _PARSER_ATTRS)
    except Exception as exc:  # unreadable config.json, unknown model_type, ...
        logger.warning(
            "Architecture-based parser detection failed for %s: %s", model_path, exc
        )
        return None, None
    return detected.get("reasoning_parser"), detected.get("tool_call_parser")


def _needs_detection(config: str | bool | None) -> bool:
    """``None`` (unset) and ``True`` mean "auto-detect"."""
    return config is None or config is True


def _detect_parser_names(tokenizer: Any) -> tuple[str | None, str | None]:
    """Auto-detect ``(reasoning, tool_call)`` parser keys, mirroring SGLang's ``auto``.

    Same two stages as SGLang's ``resolve_auto_parsers``: match the Jinja chat template
    plus the tokenizer vocabulary first, then fall back to the model architecture for
    models that ship no template at all (DeepSeek-V4, whose wrapper replaces
    ``apply_chat_template`` with the official encoder).
    """
    template = getattr(tokenizer, "chat_template", None)
    force_reasoning, reasoning_config = detect_reasoning_pattern(template)
    ctx = build_detection_context(template, tokenizer, reasoning_config, force_reasoning)
    if ctx is None:
        return _detect_parser_names_from_arch(getattr(tokenizer, "name_or_path", None))
    return (
        match_rules(ctx, REASONING_PARSER_RULES, "reasoning parser"),
        match_rules(ctx, TOOL_CALL_PARSER_RULES, "tool-call parser"),
    )


def _special_token_strings(tokenizer: Any) -> set[str]:
    """Tokens that ``skip_special_tokens=True`` drops from decoded text."""
    specials = set(getattr(tokenizer, "all_special_tokens", None) or ())
    for added in (getattr(tokenizer, "added_tokens_decoder", None) or {}).values():
        if getattr(added, "special", False):
            specials.add(added.content)
    return specials


def _parser_markers_are_special(
    tokenizer: Any,
    reasoning_parser: "ReasoningParser | None",
    tool_call_parser_name: str | None,
) -> bool:
    """Whether a parser's framing markers are special tokens, so SGLang must keep them in the text."""
    if tokenizer is None:
        return False
    markers: list[str] = []
    if reasoning_parser is not None:
        detector = reasoning_parser.detector
        markers += [detector.think_start_token, detector.think_end_token]
    if tool_call_parser_name is not None:
        detector = FunctionCallParser(tools=_SENTINEL_TOOLS, tool_call_parser=tool_call_parser_name).detector
        # Detectors name their markers bot_token / eot_token or tool_call_start_token / tool_call_end_token.
        markers += [
            getattr(detector, attr, "")
            for attr in ("bot_token", "eot_token", "tool_call_start_token", "tool_call_end_token")
        ]
    specials = _special_token_strings(tokenizer)
    return any(marker and marker in specials for marker in markers)


def _resolve_parser_name(
    config: str | bool | None,
    detected: str | None,
    *,
    kind: str,
) -> str | None:
    """Validate a coda parser config value as a SGLang parser key.

    Config values are SGLang keys verbatim (``ReasoningParser.DetectorMap`` /
    ``FunctionCallParser.ToolCallParserEnum``). ``None`` / ``True`` fall back to
    *detected* (from template auto-detection); ``False`` and the values in
    ``_PARSER_DISABLED_VALUES`` disable parsing. Names SGLang does not know are
    logged and disabled rather than raising, so a new model name cannot block startup.
    """
    supported = (
        ReasoningParser.DetectorMap if kind == "reasoning"
        else FunctionCallParser.ToolCallParserEnum
    )

    if _needs_detection(config):
        name = detected
    elif config is False:
        return None
    else:
        name = str(config).strip().lower()
        if name in _PARSER_DISABLED_VALUES:
            return None
    if not name:
        logger.info("No %s parser configured or detected; %s parsing disabled", kind, kind)
        return None

    if name not in supported:
        logger.warning(
            "Unsupported %s parser %r; %s parsing disabled. Supported: %s",
            kind, name, kind, ", ".join(sorted(supported)),
        )
        return None
    return name


def _to_sglang_tools(tools: list[dict[str, Any]] | None) -> list[Tool]:
    """Convert OpenAI tool dicts from the request body into SGLang ``Tool`` models."""
    converted: list[Tool] = []
    for tool in tools or []:
        try:
            converted.append(Tool(**tool))
        except (TypeError, ValidationError) as exc:
            logger.warning("Skipping malformed tool schema %r: %s", tool, exc)
    return converted


@dataclass
class TurnInputContext:
    """Tokenized input for one agent turn, ready to send to the LLM worker."""

    delta_prompt_ids: list[int]
    input_ids: list[int]
    start_new_segment: bool
    raw_new_messages: list[dict[str, Any]]
    routed_experts_start_len: int = 0
    tools: list[dict[str, Any]] | None = None

    # --- Segment-tree addressing (new) ---

    # segment_id this turn should be appended to (existing segment for continuation,
    # or the newly-created segment's id when start_new_segment is True).
    target_segment_id: int = 0

    # Fields for the new segment when start_new_segment is True; ignored otherwise.
    new_segment_parent_id: int | None = None
    new_segment_origin: Literal["root", "compact", "subagent"] = "root"
    new_segment_depth: int = 0

    # True for a subagent-fork placeholder turn (case 3): the caller still forwards the
    # request to the LLM worker for a real response, but update_trajectory()/_append_triplet
    # must skip writing any token/loss/triplet data and must not move active_segment_id.
    is_subagent_placeholder: bool = False

    # --- Multimodal (image) fields; all empty/None for text-only turns ---

    # Folded ids (one pad token per image) sent to SGLang. None means `input_ids` is sent as-is.
    send_input_ids: list[int] | None = None
    # PNG data URIs of every image in the sent prompt, in placeholder order.
    image_data: list[str] = field(default_factory=list)
    # Images first seen in this turn's delta: {local_start, local_end, image_hash, tensors}, with the
    # range relative to `delta_prompt_ids`. Empty for subagent placeholder turns.
    new_images: list[dict[str, Any]] = field(default_factory=list)
    # Image URI -> sha256 memo of this request, so update_trajectory rebuilds the history compare form
    # without decoding the images again.
    image_hashes: ImageHashCache = field(default_factory=ImageHashCache)

@dataclass
class LLMGenerateResponse:
    """Decoded output from one LLM worker response."""

    generated_text: str
    response_ids: list[int]
    logprobs: list[float]
    weight_version: int
    routed_experts: torch.Tensor | None = None
    # Top-k log-probs of the rollout distribution per response token, sorted by log-prob:
    # [n, k] int32 ids / float32 log-probs.
    topk_ids: torch.Tensor | None = None
    topk_log_probs: torch.Tensor | None = None


# Wire dtypes SGLang may report in meta_info["routed_experts_dtype"]; absent means int32.
_R3_WIRE_DTYPES = {"int32": torch.int32, "int16": torch.int16, "uint8": torch.uint8}

# Spare rows (fraction of the needed rows) added when a growable row buffer (R3, rollout top-k) grows.
_BUFFER_GROWTH = 0.125

# meta_info key for output_token_logprobs already split by parse_generate_json.
_SPLIT_LOGPROBS_KEY = "_split_output_token_logprobs"

# meta_info key for the flat output top log-probs already decoded by parse_generate_json.
_DECODED_TOP_LOGPROBS_KEY = "_decoded_output_top_logprobs"


def _compact_expert_ids(t: torch.Tensor) -> torch.Tensor:
    """Store expert ids in the narrowest dtype that holds them (uint8 for <=256 experts)."""
    if t.dtype == torch.uint8:
        return t
    if t.numel() == 0:
        return t.to(torch.uint8)
    lo, hi = int(t.min()), int(t.max())
    if lo < 0:
        raise ValueError(f"negative expert id {lo} in routed_experts")
    if hi <= 255:
        return t.to(torch.uint8)
    if hi <= 32767:
        return t.to(torch.int16)
    return t


def deserialize_routed_experts(b64_str: str, num_entries: int, dtype: str = "int32") -> torch.Tensor:
    """Decode SGLang base64 routing bytes to a compact [num_entries, layers * topk] tensor.

    Args:
        b64_str: base64-encoded routed-expert bytes from ``meta_info["routed_experts"]``.
        num_entries: number of rows (captured token positions) the payload must split into.
        dtype: wire dtype SGLang reported ("int32" / "int16" / "uint8"); decides the item size.

    Returns:
        A ``[num_entries, layers * topk]`` tensor, down-cast to the narrowest dtype that holds
        the expert ids (uint8 for <=256 experts, int16 otherwise).
    """
    torch_dtype = _R3_WIRE_DTYPES.get(dtype)
    if torch_dtype is None:
        raise ValueError(f"unsupported routed_experts_dtype {dtype!r}")
    raw = pybase64.b64decode(b64_str)
    itemsize = torch_dtype.itemsize
    if num_entries <= 0 or len(raw) % (num_entries * itemsize) != 0:
        raise ValueError(
            f"routed_experts payload of {len(raw)} bytes does not split into "
            f"{num_entries} rows of {dtype}"
        )
    flat = torch.frombuffer(bytearray(raw), dtype=torch_dtype)
    return _compact_expert_ids(flat.reshape(num_entries, -1))


def _append_rows_in_place(base: torch.Tensor, keep: int, *parts: torch.Tensor) -> torch.Tensor:
    """``torch.cat([base[:keep], *parts])`` that writes into spare capacity of base's buffer.

    The returned tensor is a prefix view of a larger buffer, so a turn costs O(new rows)
    instead of O(trajectory). This overwrites rows at and after ``keep`` in base's storage,
    so the caller must not keep using ``base`` or any view of it after the call.
    """
    if any(p.dtype != base.dtype or p.shape[1:] != base.shape[1:] for p in parts):
        return torch.cat([base[:keep], *parts], dim=0)
    need = keep + sum(p.size(0) for p in parts)
    row_bytes = max(base[0:1].numel(), 1) * base.element_size()
    storage = base.untyped_storage()
    capacity = storage.nbytes() // row_bytes
    if base.storage_offset() == 0 and base.is_contiguous() and capacity >= need:
        buf = base.new_empty(0).set_(storage, 0, (capacity, *base.shape[1:]))
    else:
        capacity = need + int(need * _BUFFER_GROWTH)
        buf = base.new_empty((capacity, *base.shape[1:]))
        buf[:keep].copy_(base[:keep])
    pos = keep
    for p in parts:
        buf[pos:pos + p.size(0)].copy_(p)
        pos += p.size(0)
    return buf[:need]


@contextlib.contextmanager
def _gc_paused():
    """Keep the cyclic GC from running inside the block."""
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()


def _decode_flat_top_logprobs(meta: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Pop SGLang's flat base64 output top log-probs into ``[n, k]`` int32 ids / float32 log-probs.

    Requested with ``return_flat_raw_output_top_logprobs`` + ``return_flat_raw_top_logprobs_b64``:
    shipping two contiguous binary buffers instead of ``n * k`` nested JSON ``[logprob, id, text]``
    lists halves the wire payload, preserves exact IEEE-754 float32 values (including ``-inf``),
    and keeps ``orjson.loads`` to two strings instead of a large num of Python float/int/list objects.
    Popping from ``meta`` releases the base64 strings once decoded so both copies do not coexist.
    """
    keys = ("val_flat_b64", "idx_flat_b64", "val_flat_b64_dtype", "idx_flat_b64_dtype", "shape", "null_prefix")
    fields = {key: meta.pop(f"output_top_logprobs_{key}", None) for key in keys}
    if fields["val_flat_b64"] is None:
        return None
    if (fields["val_flat_b64_dtype"], fields["idx_flat_b64_dtype"]) != ("float32", "int32"):
        raise ValueError(
            f"unsupported flat top logprob dtypes {fields['val_flat_b64_dtype']!r} / {fields['idx_flat_b64_dtype']!r}"
        )
    num_rows, k = fields["shape"]
    # Shared schema with prompt top-logprobs (where skipped leading positions are stripped into
    # null_prefix); every generated token is sampled from a distribution, so null_prefix is 0.
    if fields["null_prefix"]:
        raise ValueError(f"output top logprobs have {fields['null_prefix']} leading positions without a row")
    if not num_rows:
        return torch.empty((0, k), dtype=torch.int32), torch.empty((0, k), dtype=torch.float32)
    return (
        _flat_b64_tensor(fields["idx_flat_b64"], torch.int32, num_rows, k),
        _flat_b64_tensor(fields["val_flat_b64"], torch.float32, num_rows, k),
    )


def _flat_b64_tensor(b64: str, dtype: torch.dtype, num_rows: int, k: int) -> torch.Tensor:
    """Decode base64 into a ``[num_rows, k]`` tensor with a single write and no extra copy.

    ``pybase64`` SIMD-decodes directly into a writable ``bytearray`` that ``torch.frombuffer``
    reuses as tensor storage, avoiding per-element Python unboxing and the extra copy or
    read-only tensor warning that ``bytes`` from ``b64decode`` would incur.
    """
    return torch.frombuffer(pybase64.b64decode_as_bytearray(b64), dtype=dtype).view(num_rows, k)


def parse_generate_json(body: bytes) -> dict[str, Any]:
    """Parse an SGLang /generate body and split output_token_logprobs into two flat lists.

    The per-token ``[logprob, id, None]`` lists are freed with GC paused, before any young
    collection can promote them into the generations that full collections walk. Flat
    base64 output top log-probs, when present, are decoded into ``[n, k]`` tensors.
    """
    with _gc_paused():
        response_json = orjson.loads(body)
        meta = response_json.get("meta_info") if isinstance(response_json, dict) else None
        if isinstance(meta, dict):
            items = meta.pop("output_token_logprobs", None)
            if items:
                meta[_SPLIT_LOGPROBS_KEY] = (
                    [float(item[0]) for item in items],
                    [int(item[1]) for item in items],
                )
            del items
            top_logprobs = _decode_flat_top_logprobs(meta)
            if top_logprobs is not None:
                meta[_DECODED_TOP_LOGPROBS_KEY] = top_logprobs
    return response_json


def _decode_response_r3(meta: dict[str, Any], routed_experts_start_len: int) -> torch.Tensor | None:
    """Pop and decode meta_info["routed_experts"], appending the synthetic terminal row.

    SGLang captures positions [start_len, seqlen - 1); the extra row keeps the shape that
    _append_routed_experts expects (its value is overwritten there).
    """
    b64 = meta.pop("routed_experts", None)
    if not b64:
        return None
    entries = (
        meta.get("prompt_tokens", 0) + meta.get("completion_tokens", 0) - 1 - routed_experts_start_len
    )
    if entries <= 0:
        logger.warning("[r3] non-positive entry count (%d); skipping", entries)
        return None
    tensor = deserialize_routed_experts(b64, entries, meta.get("routed_experts_dtype") or "int32")
    return torch.cat([tensor, tensor[-1:]], dim=0)


def is_passthrough_response(response_json: dict[str, Any]) -> bool:
    """True when a /generate body must be returned verbatim instead of parsed.

    Covers error bodies (an "error" field with no generated text) and aborted requests
    (``meta_info.finish_reason.type == "abort"``). R3 decode must be skipped for these,
    since their payloads can be malformed and decoding would raise instead of passing through.
    """
    if "error" in response_json and not response_json.get("text"):
        return True
    finish_reason = (response_json.get("meta_info") or {}).get("finish_reason") or {}
    return isinstance(finish_reason, dict) and finish_reason.get("type") == "abort"


def decode_generate_body(
    body: bytes, routed_experts_start_len: int, r3_enabled: bool
) -> tuple[dict[str, Any], torch.Tensor | None]:
    """Parse a /generate body and decode its R3 rows. Picklable, so it can run in a process pool.

    Args:
        body: raw SGLang /generate response bytes.
        routed_experts_start_len: first captured token position, used to size the R3 rows.
        r3_enabled: decode routed experts only when true and the body is not a passthrough
            (error / abort) response.

    Returns:
        ``(response_json, routed_experts)``. ``routed_experts`` is None when R3 is disabled,
        absent, or the body is a passthrough response.
    """
    response_json = parse_generate_json(body)
    routed_experts = None
    if (
        r3_enabled
        and isinstance(response_json, dict)
        and not is_passthrough_response(response_json)
    ):
        routed_experts = _decode_response_r3(
            response_json.get("meta_info") or {}, routed_experts_start_len
        )
    return response_json, routed_experts


def _parse_weight_version(raw: Any) -> int:
    """Validate the worker-reported rollout weight version.

    -1 is reserved as the sentinel for prompt-token positions and for
    "not set yet" (Trajectory.start_rollout_weight_version), so a real rollout
    version must be a non-negative int.
    """
    try:
        version = int(raw)
    except (TypeError, ValueError):
        raise ValueError(f"weight_version must be int or str, got {raw!r}") from None
    if version < 0:
        raise ValueError(f"weight_version must be >= 0, got {version}")
    return version


class TrajectoryParser:
    """Build and update RL trajectories from chat-completions traffic.

    Per-request lifecycle (called by ParserMiddleware):
        1. get_trajectory()         – fetch Trajectory from store
        2. build_turn_input()       – tokenize messages, return input_ids
        3. [LLM call via Router]
        4. build_assistant_message() – decode response, parse reasoning/tool_calls
        5. update_trajectory()      – append turn, persist to store
    """

    def __init__(
        self,
        trajectory_store: TrajectoryStore,
        tokenizer_manager: Any,
        accumulate_reasoning: bool = True,
        r3_enabled: bool = False,
        reasoning_parser: str | bool | dict[str, Any] | None = None,
        tool_call_parser: str | bool | dict[str, Any] | None = None,
        rollout_top_logprobs_num: int = 0,
    ):
        self.trajectory_store = trajectory_store
        self.tokenizer_manager = tokenizer_manager
        self.accumulate_reasoning = accumulate_reasoning
        self.r3_enabled = r3_enabled
        self.rollout_top_logprobs_num = rollout_top_logprobs_num
        self.model_family = getattr(tokenizer_manager, "model_family", None)
        self.think_tags = getattr(tokenizer_manager, "think_tags", DEFAULT_THINK_TAGS)
        self.think_end_ids: list[int] = list(getattr(tokenizer_manager, "think_end_ids", []))
        self.think_start_ids: list[int] = list(getattr(tokenizer_manager, "think_start_ids", []))
        gen_kwargs: dict = getattr(tokenizer_manager, "generation_prompt_kwargs", {}) or {}
        self.enable_thinking: bool = bool(gen_kwargs.get("enable_thinking", True))
        # Auto-detection reads the chat template + tokenizer vocab (or the model config
        # when there is no template), so only pay for it when a parser is left unset.
        if _needs_detection(reasoning_parser) or _needs_detection(tool_call_parser):
            detected_reasoning, detected_tool_call = _detect_parser_names(
                getattr(tokenizer_manager, "tokenizer", None)
            )
        else:
            detected_reasoning = detected_tool_call = None
        self._reasoning_parser_name = _resolve_parser_name(
            reasoning_parser, detected_reasoning, kind="reasoning"
        )
        self._tool_call_parser_name = _resolve_parser_name(
            tool_call_parser, detected_tool_call, kind="tool_call"
        )
        self._reasoning_parser: ReasoningParser | None = (
            ReasoningParser(model_type=self._reasoning_parser_name, stream_reasoning=False)
            if self._reasoning_parser_name else None
        )
        # SGLang's detokenizer drops special tokens by default. Keep them when the parsers
        # frame on special tokens (Inkling's content blocks); Qwen-style <think> tags are
        # plain tokens and survive either way. DeepSeek-V4/V4.1 keep their model-family rule.
        self.keep_special_tokens: bool = (
            self.model_family in DEEPSEEK_MODEL_FAMILIES
            or _parser_markers_are_special(
                getattr(tokenizer_manager, "tokenizer", None),
                self._reasoning_parser,
                self._tool_call_parser_name,
            )
        )
        if self.keep_special_tokens:
            logger.info("Parser markers are special tokens; requesting skip_special_tokens=False")
        # Built on demand for generations that carry only the think end tag.
        self._forced_reasoning_parser: ReasoningParser | None = None

    async def _log_decode(self, ids: list[int], fmt: str, *args: Any) -> None:
        if logger.isEnabledFor(logging.DEBUG):
            text = await self.tokenizer_manager.decode(ids, skip_special_tokens=False)
            logger.debug(fmt, *args, text)

    # ── Public API (middleware call order) ──────────────────────────────
    def get_trajectory(self, trajectory_id: str, attempt_id: int) -> Trajectory | None:
        """Return the trajectory for the given id/attempt, or None if not found."""
        entries = self.trajectory_store.get([trajectory_id], attempt_id=attempt_id).get(trajectory_id)
        if not entries:
            logger.warning("[get_trajectory] not found: %s/%d", trajectory_id, attempt_id)
            return None
        return entries[-1]

    def _chat_segment(self, trajectory: Trajectory, segment_id: int) -> list[dict[str, Any]]:
        """Return the chat-completions slice for the given segment_id, or [] if absent."""
        return trajectory.chat_completions.get(segment_id, [])

    async def build_turn_input(
        self,
        trajectory: Trajectory,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        request_kind: str | None = None,
        mask_tool_call_args: bool = False,
    ) -> TurnInputContext:
        """Compute tokenized input for the next LLM call on this trajectory.

        request_kind: value of the `request_kind` request header, used to disambiguate
        a prefix mismatch between context compaction (`None`/`"compaction"`/anything
        other than "collab_spawn") and a subagent fork (`"collab_spawn"`).

        mask_tool_call_args: whether the active protocol's client rewrites old
        tool-call arguments (Claude Code). Recorded on the trajectory so every
        prefix comparison (here and in update_trajectory) masks consistently.
        """
        trajectory.metadata[_MASK_TOOL_ARGS_KEY] = mask_tool_call_args
        normalized_messages = self._normalize_messages(messages)
        # Every helper below that needs an image's sha256 goes through this memo, so the request
        # decodes and hashes each image once instead of once per helper.
        hashes = ImageHashCache()
        if tools:
            trajectory.metadata[_REQUEST_TOOLS_KEY] = copy.deepcopy(tools)
        turn_tools = trajectory.metadata.get(_REQUEST_TOOLS_KEY)

        # case 1: first turn — tokenize full messages as the trajectory's root segment.
        if not trajectory.tokens:
            # Tokenizing only needs to know that an image is there (it becomes one placeholder token),
            # not what the image looks like. So replace each image url (a huge base64 string) with its
            # short `sha256:<hex>` hash, to avoid copying/pickling the base64 into the tokenizer workers.
            # Hashed lazily here and in case 4: continuation turns tokenize only the delta messages.
            input_ids = await self._tokenize_messages(
                self._hash_images(normalized_messages, hashes), tools=tools)
            input_ids, send_ids, image_data, new_images = await self._expand_multimodal(
                prefix_ids=[], delta_ids=input_ids,
                all_messages=normalized_messages, new_messages=normalized_messages, hashes=hashes,
            )
            await self._log_decode(input_ids, "[build_input] %s first turn: %d tokens\n%s",
                                   trajectory.trajectory_id, len(input_ids))
            # History cache holds the compare form (tool_call arguments masked only for clients that rewrite history)
            # tokenization above always used the full-argument original.
            trajectory.metadata[_NORMALIZED_HISTORY_KEY] = self._history_compare_form(
                trajectory, normalized_messages, hashes)
            return TurnInputContext(
                delta_prompt_ids=input_ids,
                input_ids=list(input_ids),
                start_new_segment=True,
                raw_new_messages=copy.deepcopy(messages),
                tools=turn_tools,
                target_segment_id=0,
                new_segment_parent_id=None,
                new_segment_origin="root",
                new_segment_depth=0,
                send_input_ids=send_ids,
                image_data=image_data,
                new_images=new_images,
                image_hashes=hashes,
            )

        # Detect how many of the incoming messages match the active segment's chat prefix.
        active_id = trajectory.active_segment_id
        normalized_history = trajectory.metadata.get(_NORMALIZED_HISTORY_KEY)
        if not isinstance(normalized_history, list):
            normalized_history = self._history_compare_form(
                trajectory, self._normalize_messages(self._chat_segment(trajectory, active_id)), hashes)
            trajectory.metadata[_NORMALIZED_HISTORY_KEY] = normalized_history
        history_len = len(normalized_history)
        # For clients that rewrite old tool_use arguments in their echo (Claude Code),
        # _history_compare_form masks those arguments out so the rewrite does not turn
        # every tool-calling turn into a spurious compaction; other protocols compare
        # the exact normalized messages.
        incoming_compare_form = self._history_compare_form(trajectory, normalized_messages, hashes)
        prefix_len = history_len if (
            history_len > 0
            and len(incoming_compare_form) >= history_len
            and incoming_compare_form[:history_len] == normalized_history
        ) else 0
        logger.debug("[build_input] %s: active_segment=%d history=%d messages=%d prefix=%d",
                     trajectory.trajectory_id, active_id, history_len, len(normalized_messages), prefix_len)

        current_chat_len = len(self._chat_segment(trajectory, active_id))
        raw_new_messages = copy.deepcopy(messages[current_chat_len:] if prefix_len else messages)

        # Case 2: prefix hits the active segment — continuation on the same segment.
        if prefix_len > 0:
            return await self._build_continuation_input(
                trajectory, normalized_messages, prefix_len, raw_new_messages, turn_tools,
                target_segment_id=active_id, hashes=hashes,
            )

        # Case 3: prefix miss + subagent fork — new placeholder segment. Not written to
        # trajectory.tokens (subagent turns are excluded from the training data), but the
        # subagent's own messages must still be tokenized so the LLM worker receives the
        # correct prompt. active_segment_id stays put. Think content is left untouched
        # (strip_think=False): subagent turns never re-enter the mainline context, so there
        # is no accumulate_reasoning bookkeeping to apply here.
        if request_kind == "collab_spawn":
            parent = trajectory.segments[active_id]
            logger.info(
                "[build_input] %s: subagent fork from segment %d (depth=%d)",
                trajectory.trajectory_id, active_id, parent.depth + 1,
            )
            subagent_messages = self._normalize_messages(messages, strip_think=False)
            input_ids = await self._tokenize_messages(
                self._hash_images(subagent_messages, hashes), tools=tools)
            # Images still go to SGLang, but the placeholder turn records no training tensors.
            input_ids, send_ids, image_data, _ = await self._expand_multimodal(
                prefix_ids=[], delta_ids=input_ids,
                all_messages=subagent_messages, new_messages=subagent_messages, hashes=hashes,
            )
            return TurnInputContext(
                delta_prompt_ids=[],
                input_ids=input_ids,
                start_new_segment=True,
                raw_new_messages=raw_new_messages,
                tools=turn_tools,
                target_segment_id=len(trajectory.segments),
                new_segment_parent_id=active_id,
                new_segment_origin="subagent",
                new_segment_depth=parent.depth + 1,
                is_subagent_placeholder=True,
                send_input_ids=send_ids,
                image_data=image_data,
            )

        # Case 4: prefix miss + not a subagent fork — context compaction. New mainline
        # segment, independently re-tokenized from this request's messages.
        logger.info(
            "[build_input] %s: prefix mismatch (active_segment=%d, request_kind=%r); "
            "treating as context compaction, opening new compact segment",
            trajectory.trajectory_id, active_id, request_kind,
        )
        input_ids = await self._tokenize_messages(
            self._hash_images(normalized_messages, hashes), tools=tools)
        input_ids, send_ids, image_data, new_images = await self._expand_multimodal(
            prefix_ids=[], delta_ids=input_ids,
            all_messages=normalized_messages, new_messages=normalized_messages, hashes=hashes,
        )
        await self._log_decode(input_ids, "[build_input] %s compact segment: %d tokens\n%s",
                               trajectory.trajectory_id, len(input_ids))
        # Comparison form, same as the case-1 store.
        trajectory.metadata[_NORMALIZED_HISTORY_KEY] = self._history_compare_form(
            trajectory, normalized_messages, hashes)
        return TurnInputContext(
            delta_prompt_ids=input_ids,
            input_ids=input_ids,
            start_new_segment=True,
            raw_new_messages=copy.deepcopy(messages),
            tools=turn_tools,
            target_segment_id=len(trajectory.segments),
            new_segment_parent_id=active_id,
            new_segment_origin="compact",
            new_segment_depth=0,
            send_input_ids=send_ids,
            image_data=image_data,
            new_images=new_images,
            image_hashes=hashes,
        )

    async def _expand_multimodal(
        self,
        *,
        prefix_ids: list[int],
        delta_ids: list[int],
        all_messages: list[dict[str, Any]],
        new_messages: list[dict[str, Any]],
        hashes: ImageHashCache,
    ) -> tuple[list[int], list[int] | None, list[str], list[dict[str, Any]]]:
        """Expand the one-pad-per-image `delta_ids` for training and build the SGLang inputs.

        The tokenizer emits a single pad per image (folded form). Training needs each image expanded to N
        pads; SGLang takes the folded form and expands the pads itself.

        Args:
            prefix_ids: Tokens already in the continued segment, in expanded form (empty for a new segment).
            delta_ids: Newly tokenized tokens for this turn, in folded form.
            all_messages: The whole request; every image in it is sent to SGLang.
            new_messages: Only the not-yet-tokenized messages; only their images are recorded.
            hashes: Per-request hash memo, reused by `prepare` so workers skip re-decoding.

        Returns:
            `(expanded_delta_ids, send_input_ids, image_data, new_images)`:
              - expanded_delta_ids: `delta_ids` with each image pad expanded.
              - send_input_ids: folded `prefix_ids` + `delta_ids`, the prompt sent to SGLang.
              - image_data: PNG data URIs of all images in `all_messages`, in order.
              - new_images: one record per image in `new_messages` (span in `expanded_delta_ids`, hash, tensors).
            Without images, or with no multimodal processor, returns `(delta_ids, None, [], [])`.

        Raises:
            MultimodalRequestError: An image cannot be processed, or the placeholder count does not match
                the number of images.
        """
        mm_processor = getattr(self.tokenizer_manager, "multimodal_processor", None)
        if mm_processor is None or not has_images(all_messages):
            return delta_ids, None, [], []
        pad_id = mm_processor.image_pad_id

        processed_images = await mm_processor.prepare(extract_image_refs(all_messages, hashes), hashes)
        new_image_count = len(extract_image_refs(new_messages, hashes))
        new_processed_images = processed_images[len(processed_images) - new_image_count:]
        # Each pad becomes `num_tokens` pads (from image_grid_thw); `verify_expansion` checks at startup
        # that this matches the HF processor.
        expanded, spans = expand_pad_spans(delta_ids, pad_id, [p.num_tokens for p in new_processed_images])

        send_ids = [*fold_pad_spans(prefix_ids, pad_id), *delta_ids]
        placeholders = len(find_pad_spans(send_ids, pad_id))
        if placeholders != len(processed_images):
            raise MultimodalRequestError(
                f"image placeholder count mismatch: {placeholders} in prompt vs {len(processed_images)} images"
            )
        new_images = [
            {
                "local_start": start,
                "local_end": end,
                "image_hash": p.image_hash,
                "pad_id": pad_id,
                "tensors": p.tensors,
            }
            for (start, end), p in zip(spans, new_processed_images)
        ]
        return expanded, send_ids, [p.png_data_uri for p in processed_images], new_images

    async def _build_continuation_input(
        self,
        trajectory: Trajectory,
        normalized_messages: list[dict[str, Any]],
        prefix_len: int,
        raw_new_messages: list[dict[str, Any]],
        turn_tools: list[dict[str, Any]] | None,
        *,
        target_segment_id: int,
        hashes: ImageHashCache,
    ) -> TurnInputContext:
        """Delta-tokenize a continuation turn appended to target_segment_id (cases 1/2)."""
        if self.enable_thinking and not self.accumulate_reasoning:
            await self._prune_last_response_think(trajectory)

        new_messages = normalized_messages[prefix_len:]
        delta_prompt_ids = await self._tokenize_delta_messages(self._hash_images(new_messages, hashes))
        segment_ids = trajectory.tokens[trajectory.segments[target_segment_id].token_start:]
        delta_prompt_ids, send_ids, image_data, new_images = await self._expand_multimodal(
            prefix_ids=segment_ids, delta_ids=delta_prompt_ids,
            all_messages=normalized_messages, new_messages=new_messages, hashes=hashes,
        )
        await self._log_decode(delta_prompt_ids,
                               "[build_input] %s continuation: +%d tokens (total=%d)\n%s",
                               trajectory.trajectory_id, len(delta_prompt_ids),
                               len(trajectory.tokens) + len(delta_prompt_ids))
        routed_experts_start_len = 0
        if self.r3_enabled and trajectory.rollout_routed_experts is not None:
            segment_offset = trajectory.segments[target_segment_id].token_start
            # Subtract 1: _append_routed_experts strips the synthetic terminal entry from
            # the previous turn before extending, so SGLang must re-process that position.
            routed_experts_start_len = trajectory.rollout_routed_experts.shape[0] - 1 - segment_offset
        return TurnInputContext(
            delta_prompt_ids=delta_prompt_ids,
            input_ids=[*segment_ids, *delta_prompt_ids],
            start_new_segment=False,
            raw_new_messages=raw_new_messages,
            routed_experts_start_len=routed_experts_start_len,
            tools=turn_tools,
            target_segment_id=target_segment_id,
            send_input_ids=send_ids,
            image_data=image_data,
            new_images=new_images,
            image_hashes=hashes,
        )

    def build_assistant_message(
        self,
        response_json: dict[str, Any],
        tools: list[dict[str, Any]] | None = None,
        routed_experts: torch.Tensor | None = None,
    ) -> tuple[LLMGenerateResponse, dict[str, Any], str | None]:
        """Decode LLM worker response and build the assistant message.

        Extracts response_ids/logprobs, applies reasoning and tool_call parsing,
        and returns (payload, assistant_message, finish_reason_override).
        ``routed_experts`` is the R3 chunk already decoded by decode_generate_body; it is
        required when R3 is enabled.
        """
        meta = response_json.get("meta_info") or {}
        split = meta.pop(_SPLIT_LOGPROBS_KEY, None)
        if split is not None:
            logprobs, response_ids = split
        else:
            output_token_logprobs = meta.get("output_token_logprobs") or []
            logprobs = [float(item[0]) for item in output_token_logprobs]
            response_ids = [int(item[1]) for item in output_token_logprobs]
        if not response_ids:
            raise ValueError("output_token_logprobs missing from llm worker response")
        if self.r3_enabled and routed_experts is None:
            raise ValueError(
                "R3 is enabled but the llm worker response has no usable routed_experts "
                "(check SGLang return_routed_experts support)"
            )

        weight_version = _parse_weight_version(meta.get("weight_version"))
        generated_text: str = response_json.get("text") or ""
        topk_ids, topk_log_probs = meta.pop(_DECODED_TOP_LOGPROBS_KEY, (None, None))
        if topk_ids is not None and topk_ids.size(0) != len(response_ids):
            raise ValueError(
                f"output top logprobs have {topk_ids.size(0)} rows for {len(response_ids)} response tokens"
            )

        payload = LLMGenerateResponse(
            generated_text=generated_text,
            response_ids=response_ids,
            logprobs=logprobs,
            weight_version=weight_version,
            routed_experts=routed_experts,
            topk_ids=topk_ids,
            topk_log_probs=topk_log_probs,
        )

        reasoning_content, visible_text = self._parse_reasoning(generated_text)
        content, tool_calls = self._parse_tool_calls(visible_text, tools)
        if tool_calls and not content:
            content = None  # per OpenAI spec: content is null when tool_calls present
        assistant_message: dict[str, Any] = {"role": "assistant", "content": content}
        finish_reason_override = None
        if tool_calls:
            assistant_message["tool_calls"] = tool_calls
            finish_reason_override = "tool_calls"
        if reasoning_content:
            assistant_message["reasoning_content"] = reasoning_content

        return payload, assistant_message, finish_reason_override

    def _parse_reasoning(self, text: str) -> tuple[str | None, str]:
        """Split *text* into ``(reasoning_content, visible_text)`` via the SGLang detector."""
        parser = self._reasoning_parser
        if parser is None:
            return None, text

        detector = parser.detector
        # Some chat templates prefill the think start token, so the generation carries only
        # the end tag. Detectors that do not force reasoning would then treat the whole
        # string (end tag included) as content, so parse those with force_reasoning=True.
        if (
            not detector.force_reasoning
            and detector.think_end_token in text
            and detector.think_start_token not in text
        ):
            if self._forced_reasoning_parser is None:
                self._forced_reasoning_parser = ReasoningParser(
                    model_type=self._reasoning_parser_name,
                    stream_reasoning=False,
                    force_reasoning=True,
                )
            parser = self._forced_reasoning_parser

        reasoning, normal = parser.parse_non_stream(text)
        return (reasoning or None), (normal or "")

    def _parse_tool_calls(
        self,
        text: str,
        tools: list[dict[str, Any]] | None,
    ) -> tuple[str, list[dict[str, Any]] | None]:
        """Extract OpenAI-shaped tool calls from *text* via the SGLang detector."""
        if self._tool_call_parser_name is None:
            return text, None

        parser = FunctionCallParser(
            tools=_to_sglang_tools(tools) or _SENTINEL_TOOLS,
            tool_call_parser=self._tool_call_parser_name,
        )
        if self._tool_call_parser_name in _UNSTRIPPED_STRING_PARAM_TOOL_PARSERS:
            parser.detector.strip_string_param_value = False
        # Forward calls whose name is absent from the schema instead of dropping them:
        # agents may omit "tools" on follow-up turns while the LLM keeps emitting markup,
        # and a silently dropped call would leave raw markup in the assistant content.
        # parse_non_stream is synchronous, so the process-wide override cannot interleave.
        with envs.SGLANG_FORWARD_UNKNOWN_TOOLS.override(True):
            normal_text, calls = parser.parse_non_stream(text)
        if not calls:
            return text, None

        tool_calls = [
            {
                "id": f"call_{uuid.uuid4().hex}",
                "type": "function",
                "function": {"name": call.name, "arguments": call.parameters},
            }
            for call in calls
        ]
        return normal_text or "", tool_calls

    def update_trajectory(
        self,
        trajectory: Trajectory,
        turn_ctx: TurnInputContext,
        payload: LLMGenerateResponse,
        assistant_message: dict[str, Any],
    ) -> None:
        """Append one completed turn to the trajectory and persist it to the store."""
        # Stale-response guard: only write to the current attempt in GENERATING state.
        stored = self.trajectory_store.get([trajectory.trajectory_id]).get(trajectory.trajectory_id)
        active = stored[-1] if stored else None
        stale = (active is None or active.attempt_id != trajectory.attempt_id
                 or active.status is not TrajectoryStatus.GENERATING)
        if stale:
            logger.warning("[update_trajectory] stale response dropped %s/%d (active=%s status=%s)",
                           trajectory.trajectory_id, trajectory.attempt_id,
                           active.attempt_id if active else None, active.status if active else None)
            return
        trajectory = active

        # Checked before any write: a turn appended without its top-k rows would leave trainable
        # response rows that the next turn fills with id -1.
        if (self.rollout_top_logprobs_num and not trajectory.is_eval
                and not turn_ctx.is_subagent_placeholder and payload.topk_ids is None):
            raise ValueError(
                f"no output top logprobs for {trajectory.trajectory_id}#{trajectory.attempt_id} "
                f"(requested top_logprobs_num={self.rollout_top_logprobs_num})"
            )

        base = len(trajectory.tokens)
        self._append_triplet(
            trajectory,
            delta_prompt_ids=turn_ctx.delta_prompt_ids,
            response_ids=payload.response_ids,
            logprobs=payload.logprobs,
            weight_version=payload.weight_version,
            turn_ctx=turn_ctx,
        )
        if turn_ctx.new_images and not turn_ctx.is_subagent_placeholder:
            self._record_multimodal_inputs(trajectory, turn_ctx, base)

        if turn_ctx.is_subagent_placeholder:
            # Subagent requests/responses never enter the training data pipeline: no
            # chat_completions entry, no weight-version bookkeeping, no history-cache update.
            logger.info(
                "[update_trajectory] %s#%d: subagent placeholder segment %d appended, "
                "active_segment_id unchanged (%d)",
                trajectory.trajectory_id, trajectory.attempt_id,
                turn_ctx.target_segment_id, trajectory.active_segment_id,
            )
            self.trajectory_store.update(trajectory.trajectory_id, trajectory)
            return

        if trajectory.start_rollout_weight_version == -1:
            trajectory.start_rollout_weight_version = payload.weight_version
        trajectory.end_rollout_weight_version = payload.weight_version

        if self.r3_enabled and payload.routed_experts is not None:
            self._append_routed_experts(
                trajectory, payload.routed_experts, turn_ctx.start_new_segment
            )
        if self.rollout_top_logprobs_num and not trajectory.is_eval:
            self._append_rollout_topk(trajectory, payload)
        segment_messages = copy.deepcopy(turn_ctx.raw_new_messages + [assistant_message])
        active_id = trajectory.active_segment_id
        if turn_ctx.start_new_segment or active_id not in trajectory.chat_completions:
            trajectory.chat_completions[active_id] = segment_messages
        else:
            trajectory.chat_completions[active_id].extend(segment_messages)
        trajectory.metadata[_NORMALIZED_HISTORY_KEY] = self._history_compare_form(
            trajectory, self._normalize_messages(trajectory.chat_completions[active_id]), turn_ctx.image_hashes
        )

        logger.debug(
            "[update_trajectory] %s#%d: tokens=%d turns=%d history_cache_len=%d",
            trajectory.trajectory_id, trajectory.attempt_id,
            len(trajectory.tokens), trajectory.num_turns,
            len(trajectory.metadata[_NORMALIZED_HISTORY_KEY]),
        )
        self.trajectory_store.update(trajectory.trajectory_id, trajectory)

    @staticmethod
    def _record_multimodal_inputs(trajectory: Trajectory, turn_ctx: TurnInputContext, base: int) -> None:
        """Append one `multimodal_train_inputs` item per newly placed image.

        `base` is the length of `trajectory.tokens` before this turn's delta was appended, so the delta-relative
        ranges become absolute token positions. Tensors are shared by reference with the Router image cache.
        """
        items = trajectory.multimodal_train_inputs
        if items is None:
            items = trajectory.multimodal_train_inputs = []
        for image in turn_ctx.new_images:
            items.append(
                {
                    "token_start": base + image["local_start"],
                    "token_end": base + image["local_end"],
                    "image_hash": image["image_hash"],
                    "pad_id": image["pad_id"],
                    "tensors": image["tensors"],
                }
            )

    async def _tokenize_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> list[int]:
        """Tokenize *messages* as a full conversation."""
        # Chat templates (Qwen3-Coder's `arguments|items`, Hermes' `arguments|tojson`,
        # ...) expect assistant tool_call arguments as a mapping, but they are stored
        # as OpenAI-style JSON strings. Normalize a copy so the stored history keeps the
        # OpenAI string form while the template sees dicts. Mirrors SGLang's own
        # normalize_assistant_tool_call_arguments call before apply_chat_template.
        messages = copy.deepcopy(messages)
        for message in messages:
            normalize_assistant_tool_call_arguments(message)
        return await self.tokenizer_manager.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tools=tools,
        )

    async def _tokenize_delta_messages(self, new_messages: list[dict[str, Any]]) -> list[int]:
        """Tokenize continuation messages, stripping the shared template prelude.

        The delta is rendered behind the tokenizer manager's ``non_assistant_prefix_message``
        (an empty system message, or an empty user message when the chat template
        rejects a system-only conversation, e.g. Qwen3.5) and its ``non_assistant_prefix`` is
        cut off. Tools are omitted because they are already encoded in
        trajectory.tokens from the first turn.
        """
        manager = self.tokenizer_manager
        # Route through _tokenize_messages so assistant tool_call arguments
        # get normalized for the template, same as full-conversation renders.
        token_ids = await self._tokenize_messages(
            [manager.non_assistant_prefix_message, *new_messages],
            tools=None,
        )
        prefix = manager.non_assistant_prefix
        if token_ids[: len(prefix)] != prefix:
            # Cutting a prefix the render does not start with corrupts the delta; the
            # SFT tokenizer raises here, the router only reports it for now.
            logger.warning(
                "[tokenize_delta] messages %s render as %r, which does not start with the "
                "non-assistant prefix %r; the delta tokens are wrong",
                [m.get("role") for m in new_messages],
                manager.tokenizer.decode(token_ids),
                manager.tokenizer.decode(prefix),
            )
        return token_ids[len(prefix):]

    def _normalize_messages(
        self, messages: list[dict[str, Any]], *, strip_think: bool = True
    ) -> list[dict[str, Any]]:
        """Strip non-standard fields for prefix comparison.

        strip_think: whether to apply the accumulate_reasoning=False think-stripping to
        assistant content. Callers building input for a subagent fork (case 3) pass False,
        since subagent turns are excluded from training data and their think content
        should be left untouched.
        """
        normalized: list[dict[str, Any]] = []
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = message.get("role")
            entry = {
                key: value
                for key, value in message.items()
                if key in _OPENAI_MESSAGE_FIELDS and value is not None
            }
            if role in _OPENAI_MESSAGE_ROLES and "content" not in entry:
                entry["content"] = ""
            if strip_think and not self.accumulate_reasoning and role == "assistant":
                entry["content"] = self._strip_think_from_text(entry.get("content") or "")
            # Canonicalize tool_call arguments to a dict for prefix comparison. We store the
            # SGLang-parsed JSON string (spaces after colons), but clients round-trip it
            # through JSON.stringify (no spaces), so a textual compare spuriously fails and
            # every follow-up turn is misread as context compaction. Compare structurally.
            if isinstance(entry.get("tool_calls"), list):
                entry["tool_calls"] = copy.deepcopy(entry["tool_calls"])
                normalize_assistant_tool_call_arguments(entry)
            normalized.append(entry)
        return normalized

    def _hash_images(self, messages: list[dict[str, Any]], hashes: ImageHashCache) -> list[dict[str, Any]]:
        """Swap image urls for their hashes, only when multimodal is enabled.

        With the switch off the messages pass through untouched, so tokenization and prefix comparison match a
        text-only deployment even if a request carries `image_url` parts.
        """
        if getattr(self.tokenizer_manager, "multimodal_processor", None) is None:
            return messages
        return replace_images_with_hashes(messages, hashes)

    def _history_compare_form(
        self, trajectory: Trajectory, messages: list[dict[str, Any]], hashes: ImageHashCache | None = None
    ) -> list[dict[str, Any]]:
        """Return the prefix-comparison form of already-normalized messages.

        For protocols whose client rewrites old tool-call arguments (Claude Code, flagged via _MASK_TOOL_ARGS_KEY)
        the arguments are masked out so the echo rewrite does not break the comparison; all other protocols compare
        the exact normalized messages. Applied identically to stored history and incoming messages so the two sides
        always match.

        Image data URIs are replaced by their content hash first, so the stored history never holds base64
        payloads and identical images compare equal.
        """
        messages = self._hash_images(messages, hashes)
        if trajectory.metadata.get(_MASK_TOOL_ARGS_KEY):
            return self._mask_tool_call_args_for_compare(messages)
        return messages

    @staticmethod
    def _mask_tool_call_args_for_compare(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Return a copy of normalized messages with tool_call arguments blanked (id/name kept).

        Claude Code rewrites old tool_use arguments when echoing history (e.g. dropping a
        `cd <dir> && ` prefix), which would break a strict prefix comparison against the
        stored original and misclassify every tool-calling turn as compaction. Only the
        comparison ignores arguments; tokenization and chat_completions keep them in full.
        """
        out: list[dict[str, Any]] = []
        for message in messages:
            tool_calls = message.get("tool_calls")
            if not isinstance(tool_calls, list) or not tool_calls:
                out.append(message)
                continue
            message = dict(message)
            copied: list[Any] = []
            for tool_call in tool_calls:
                if not isinstance(tool_call, dict):
                    copied.append(tool_call)
                    continue
                tool_call = dict(tool_call)
                function = tool_call.get("function")
                if isinstance(function, dict):
                    function = dict(function)
                    function["arguments"] = "{}"
                    tool_call["function"] = function
                copied.append(tool_call)
            message["tool_calls"] = copied
            out.append(message)
        return out

    def _strip_think_from_ids(
        self,
        response_ids: list[int],
        logprobs: list[float],
    ) -> tuple[list[int], list[float], int, int]:
        """Strip think block and return answer tokens/logprobs plus their source slice.

        Cases: 1) <think>…</think>ans → ans  2) </think>ans → ans
               3) <think>… → ([], [], len(response_ids), len(response_ids))
               4) no tags → unchanged
        """
        if not response_ids or not self.think_end_ids:
            return response_ids, logprobs, 0, len(response_ids)

        def find_pattern(pattern: list[int]) -> int:
            """Return the index after the first occurrence of pattern, or -1."""
            pattern_len, first_token = len(pattern), pattern[0]
            search_from = 0
            while True:
                try:
                    i = response_ids.index(first_token, search_from)
                except ValueError:
                    return -1
                if response_ids[i : i + pattern_len] == pattern:
                    return i + pattern_len
                search_from = i + 1

        def rfind_pattern(pattern: list[int]) -> int:
            """Return the index after the LAST occurrence of pattern, or -1."""
            pattern_len, first_token = len(pattern), pattern[0]
            last_found = -1
            search_from = 0
            while True:
                try:
                    i = response_ids.index(first_token, search_from)
                except ValueError:
                    break
                if response_ids[i : i + pattern_len] == pattern:
                    last_found = i + pattern_len
                search_from = i + 1
            return last_found

        # Cases 1 & 2: found </think> — take content after the LAST occurrence
        answer_start = rfind_pattern(self.think_end_ids)
        if answer_start != -1:
            answer_end = len(response_ids)
            content_ids = response_ids[answer_start:]
            content_logprobs = logprobs[answer_start:] if logprobs else []
            return (
                (content_ids, content_logprobs, answer_start, answer_end)
                if content_ids else ([], [], answer_start, answer_start)
            )

        # Case 3: unclosed <think> block — strip everything
        if self.think_start_ids and find_pattern(self.think_start_ids) != -1:
            return [], [], len(response_ids), len(response_ids)

        # Case 4: no think markers
        return response_ids, logprobs, 0, len(response_ids)

    def _strip_think_from_text(self, text: str) -> str:
        """Remove think-block from text, returning only visible content (mirrors _strip_think_from_ids).

        Examples:
            # Full think-block (both open and close tags present)
            "<think>reasoning</think>Hello" -> "Hello"

            # Open tag only, no close tag (streaming: think-block not yet closed)
            "<think>reasoning..." -> ""

            # Close tag only (streaming: open tag was consumed in a previous chunk)
            "reasoning</think>Hello" -> "Hello"

            # Multiple close tags (LLM occasionally emits duplicates)
            "</think>\n\n</think>\n\nHello" -> "Hello"

            # No tags at all, return text as-is
            "Hello world" -> "Hello world"
        """
        think_start, think_end = self.think_tags
        has_start = think_start in text
        has_end = think_end in text
        if not has_start and not has_end:
            return text
        if has_start:
            _, _, after = text.partition(think_start)
            last_end = after.rfind(think_end)
            if last_end >= 0:
                return after[last_end + len(think_end):].strip("\n")
            return ""
        # No open tag, only close tag(s): take content after the LAST close tag
        last_end = text.rfind(think_end)
        return text[last_end + len(think_end):].strip("\n")

    async def _prune_last_response_think(self, trajectory: Trajectory) -> None:
        """Strip think tokens from the most recent response in-place (called on continuation turns)."""
        if not trajectory.segments:
            return
        last_segment = trajectory.segments[trajectory.active_segment_id]
        if not last_segment.triplets:
            return

        last_triplet = last_segment.triplets[-1]

        logprob_s = last_triplet.logprob_start
        logprob_e = last_triplet.logprob_end
        response_len = logprob_e - logprob_s
        if response_len == 0:
            return

        token_s = last_triplet.token_end - response_len
        token_e = last_triplet.token_end
        response_ids = trajectory.tokens[token_s:token_e]
        response_logprobs = trajectory.rollout_log_probs[logprob_s : logprob_e]
        response_loss_masks = trajectory.loss_masks[logprob_s : logprob_e]
        response_weight_versions = trajectory.rollout_weight_versions[logprob_s : logprob_e]

        await self._log_decode(response_ids, "[prune_think] %s: before pruning, response=%d tokens: %r",
                               trajectory.trajectory_id, len(response_ids))
        pruned_ids, pruned_logprobs, keep_start, keep_end = self._strip_think_from_ids(
            list(response_ids), list(response_logprobs)
        )

        if len(pruned_ids) == response_len:
            logger.debug("[prune_think] %s: no think block found (response=%d tokens)",
                         trajectory.trajectory_id, response_len)
            return

        pruned_len = len(pruned_ids)
        delta = response_len - pruned_len
        logger.info("[prune_think] %s: removed %d think tokens (%d -> %d)",
                    trajectory.trajectory_id, delta, response_len, pruned_len)

        # Replace the response slice in each array, keeping array lengths consistent.
        # Use del + insert to ensure each array is actually shortened by `delta` elements
        # rather than relying on Python's variable-length slice assignment.
        del trajectory.tokens[token_s:token_e]
        trajectory.tokens[token_s:token_s] = pruned_ids

        del trajectory.rollout_log_probs[logprob_s : logprob_e]
        trajectory.rollout_log_probs[logprob_s : logprob_s] = pruned_logprobs

        pruned_loss_masks = response_loss_masks[keep_start:keep_end] if pruned_len else []
        del trajectory.loss_masks[logprob_s : logprob_e]
        trajectory.loss_masks[logprob_s : logprob_s] = pruned_loss_masks

        pruned_weight_versions = response_weight_versions[keep_start:keep_end] if pruned_len else []
        del trajectory.rollout_weight_versions[logprob_s : logprob_e]
        trajectory.rollout_weight_versions[logprob_s : logprob_s] = pruned_weight_versions

        logger.info(
            "[prune_think] %s: mask/version slice %d -> %d, mask_sum %d -> %d, version_len %d -> %d",
            trajectory.trajectory_id,
            len(response_loss_masks),
            len(pruned_loss_masks),
            sum(response_loss_masks),
            sum(pruned_loss_masks),
            len(response_weight_versions),
            len(pruned_weight_versions),
        )
        assert len(trajectory.rollout_weight_versions) == len(trajectory.rollout_log_probs), (
            "rollout_weight_versions length "
            f"{len(trajectory.rollout_weight_versions)} != rollout_log_probs length "
            f"{len(trajectory.rollout_log_probs)}"
        )

        last_triplet.token_end -= delta
        last_triplet.logprob_end -= delta
        last_segment.token_end = last_triplet.token_end
        last_segment.logprob_end = last_triplet.logprob_end

        await self._log_decode(pruned_ids, "[prune_think] %s: after pruning, response=%d tokens: %r",
                               trajectory.trajectory_id, pruned_len)

        # Strip think content from the corresponding chat_completions entry
        active_id = trajectory.active_segment_id
        cc = trajectory.chat_completions.get(active_id, [])
        if cc and cc[-1].get("role") == "assistant":
            stripped = self._strip_think_from_text(cc[-1].get("content") or "")
            if stripped != cc[-1].get("content"):
                cc[-1] = {**cc[-1], "content": stripped}
                trajectory.metadata.pop(_NORMALIZED_HISTORY_KEY, None)
                logger.debug(
                    "[prune_think] %s: cache invalidated — cc[-1].content changed, stripped think block",
                    trajectory.trajectory_id,
                )

        # Sync R3 tensor: remove think-block routing entries from the response slice
        if self.r3_enabled and trajectory.rollout_routed_experts is not None:
            response_start = token_s
            experts_rows = trajectory.rollout_routed_experts.shape[0]
            if response_start < 0 or response_start + delta > experts_rows:
                logger.warning("[prune_think] %s: r3 shape mismatch (rows=%d start=%d delta=%d) — skip",
                               trajectory.trajectory_id, experts_rows, response_start, delta)
            else:
                trajectory.rollout_routed_experts = torch.cat([
                    trajectory.rollout_routed_experts[:response_start],
                    trajectory.rollout_routed_experts[response_start + delta:],
                ], dim=0)

        # Sync the rollout top-k rows (response space): keep only the answer slice of the response.
        if trajectory.rollout_topk_ids is not None:
            keep = slice(logprob_s + keep_start, logprob_s + keep_end)
            for name in ("rollout_topk_ids", "rollout_topk_log_probs"):
                rows = getattr(trajectory, name)
                setattr(trajectory, name, _append_rows_in_place(
                    rows, logprob_s, rows[keep].clone(), rows[logprob_e:].clone()
                ))

    def _append_triplet(
        self,
        trajectory: Trajectory,
        *,
        delta_prompt_ids: list[int],
        response_ids: list[int],
        logprobs: list[float],
        weight_version: int,
        turn_ctx: TurnInputContext,
    ) -> None:
        """Append a (prompt, response, logprobs) triplet and update segment bookkeeping.

        Case 3 (subagent placeholder): appends an empty placeholder Segment carrying only
        tree metadata, and returns without touching tokens/loss_masks/rollout_log_probs/
        rollout_weight_versions or trajectory.active_segment_id.
        """
        if turn_ctx.is_subagent_placeholder:
            trajectory.segments.append(
                Segment(
                    triplets=[],
                    token_start=len(trajectory.tokens),
                    token_end=len(trajectory.tokens),
                    logprob_start=len(trajectory.rollout_log_probs),
                    logprob_end=len(trajectory.rollout_log_probs),
                    segment_id=turn_ctx.target_segment_id,
                    parent_segment_id=turn_ctx.new_segment_parent_id,
                    origin="subagent",
                    depth=turn_ctx.new_segment_depth,
                    trainable=False,
                )
            )
            return

        start_new_segment = turn_ctx.start_new_segment
        is_initial_turn = not trajectory.tokens
        # token_start: new segment starts here; continuation includes all prior segment tokens.
        if start_new_segment or not trajectory.segments:
            token_start = len(trajectory.tokens)
        else:
            token_start = trajectory.segments[trajectory.active_segment_id].token_start

        trajectory.tokens.extend(delta_prompt_ids)

        if not is_initial_turn and delta_prompt_ids:
            trajectory.loss_masks.extend([0] * len(delta_prompt_ids))
            trajectory.rollout_log_probs.extend([0.0] * len(delta_prompt_ids))
            trajectory.rollout_weight_versions.extend([-1] * len(delta_prompt_ids))

        assert len(logprobs) == len(response_ids), (
            f"logprobs length {len(logprobs)} != response_ids length {len(response_ids)}"
        )

        trajectory.tokens.extend(response_ids)
        trajectory.loss_masks.extend([1] * len(response_ids))
        response_logprob_start = len(trajectory.rollout_log_probs)
        trajectory.rollout_log_probs.extend(logprobs)
        trajectory.rollout_weight_versions.extend(
            [weight_version] * len(response_ids)
        )

        assert len(trajectory.rollout_weight_versions) == len(trajectory.rollout_log_probs), (
            "rollout_weight_versions length "
            f"{len(trajectory.rollout_weight_versions)} != rollout_log_probs length "
            f"{len(trajectory.rollout_log_probs)}"
        )

        triplet = Triplet(
            token_start=token_start,
            token_end=len(trajectory.tokens),
            logprob_start=response_logprob_start,
            logprob_end=len(trajectory.rollout_log_probs),
        )

        if start_new_segment or not trajectory.segments:
            trajectory.segments.append(
                Segment(
                    triplets=[triplet],
                    token_start=triplet.token_start,
                    token_end=triplet.token_end,
                    logprob_start=triplet.logprob_start,
                    logprob_end=triplet.logprob_end,
                    segment_id=turn_ctx.target_segment_id,
                    parent_segment_id=turn_ctx.new_segment_parent_id,
                    origin=turn_ctx.new_segment_origin,
                    depth=turn_ctx.new_segment_depth,
                    trainable=True,
                )
            )
            trajectory.active_segment_id = turn_ctx.target_segment_id
        else:
            segment = trajectory.segments[trajectory.active_segment_id]
            segment.triplets.append(triplet)
            segment.token_end = triplet.token_end
            segment.logprob_end = triplet.logprob_end

        trajectory.num_turns += 1

    def _append_routed_experts(
        self,
        trajectory: Trajectory,
        routed_experts_chunk: torch.Tensor,
        start_new_segment: bool = False,
    ) -> None:
        """Extend the rollout routing map with a new turn's chunk.

        Continuation strips the previous synthetic terminal (SGLang re-captures that
        position as a prompt token this turn). A new segment must NOT strip it: its
        prompt is re-tokenized fresh, so that placeholder is never re-captured — keep it
        so shape[0] stays aligned with len(tokens) per segment.
        """
        base = trajectory.rollout_routed_experts
        if base is None:
            merged = routed_experts_chunk.clone()
        elif start_new_segment:
            merged = _append_rows_in_place(base, base.size(0), routed_experts_chunk)
        else:
            merged = _append_rows_in_place(base, base.size(0) - 1, routed_experts_chunk)
        if merged.size(0) > 1:
            merged[-1].copy_(merged[-2])
        trajectory.rollout_routed_experts = merged
        assert merged.size(0) == len(trajectory.tokens), (
            f"r3 rows {merged.size(0)} != tokens {len(trajectory.tokens)} "
            f"({trajectory.trajectory_id}#{trajectory.attempt_id} turn {trajectory.num_turns}, "
            f"start_new_segment={start_new_segment})"
        )
        logger.debug("[append_r3] %s#%d: total=%s",
                     trajectory.trajectory_id, trajectory.attempt_id, list(merged.shape))

    def _append_rollout_topk(self, trajectory: Trajectory, payload: LLMGenerateResponse) -> None:
        """Extend the rollout top-k rows (response space) with a new turn's top-k log-probs.

        The rows this turn added before its response (tool outputs, rebuilt prompts) are
        filled with id -1 and log-prob 0.0, so the rows stay aligned with rollout_log_probs.
        update_trajectory has already checked that the payload carries the top-k rows.
        """
        ids, log_probs = trajectory.rollout_topk_ids, trajectory.rollout_topk_log_probs
        num_total_rows = len(trajectory.rollout_log_probs)
        num_existing_rows = 0 if ids is None else ids.size(0)
        num_response_rows = payload.topk_ids.size(0)
        num_fill_rows = num_total_rows - num_existing_rows - num_response_rows
        if num_fill_rows < 0:
            raise ValueError(
                f"rollout top-k rows {num_existing_rows} + {num_response_rows} exceed response length {num_total_rows}"
            )
        k = payload.topk_ids.size(1)
        fill_ids = payload.topk_ids.new_full((num_fill_rows, k), -1)
        fill_log_probs = payload.topk_log_probs.new_zeros((num_fill_rows, k))
        if ids is None:
            ids = torch.cat([fill_ids, payload.topk_ids], dim=0)
            log_probs = torch.cat([fill_log_probs, payload.topk_log_probs], dim=0)
        else:
            ids = _append_rows_in_place(ids, num_existing_rows, fill_ids, payload.topk_ids)
            log_probs = _append_rows_in_place(log_probs, num_existing_rows, fill_log_probs, payload.topk_log_probs)
        trajectory.rollout_topk_ids, trajectory.rollout_topk_log_probs = ids, log_probs
