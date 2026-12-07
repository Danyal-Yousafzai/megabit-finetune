"""The pinned rendering, decoding, and parsing protocol.

Every arm is rendered, decoded, and parsed through this one definition. The
protocol hash changes if anything it pins changes, and the evaluator refuses
to compare two arms whose protocol hashes differ.

The tag strings match the tokenizer's native Qwen chat template so that
rendering, training, and evaluation all use the model's own serialization.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, cast

ASSISTANT_START = "<|im_start|>assistant"
TURN_END = "<|im_end|>"
TAG_OPEN = "<tool_call>"
TAG_CLOSE = "</tool_call>"
RESULT_MARKERS = ("<|tool_result|>", "<tool_response>", "</tool_response>")

THINK_RE = re.compile(r"<think\b.*?</think>", re.S)
TURN_TOKENS = ("<|im_end|>", "<|endoftext|>")


def canon(obj: dict) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False)


def _normalize(obj: Any) -> dict | None:
    if not isinstance(obj, dict):
        return None
    wrapper = obj.get("function")
    if isinstance(wrapper, dict):
        obj = wrapper
    name = obj.get("name")
    args = obj.get("arguments", obj.get("parameters"))
    if not isinstance(name, str) or not name:
        return None
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            return None
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return None
    return {"name": name, "arguments": args}


def _first_result_index(text: str) -> int:
    positions = [text.find(m) for m in RESULT_MARKERS]
    positions = [p for p in positions if p >= 0]
    return min(positions) if positions else len(text)


def _json_objects(text: str):
    """Yield (start, object) for balanced JSON objects, string-aware.

    A non-greedy ``{.*?}`` regex stops at the first closing brace, so any
    nested argument object is silently dropped. This scanner tracks depth and
    string escapes instead.
    """
    index = 0
    length = len(text)
    while index < length:
        if text[index] != "{":
            index += 1
            continue
        depth = 0
        in_string = False
        escaped = False
        end = index
        while end < length:
            char = text[end]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
            elif char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    break
            end += 1
        if depth == 0 and end < length:
            raw = text[index : end + 1]
            try:
                yield index, json.loads(raw)
            except Exception:
                pass
            index = end + 1
        else:
            index += 1


def _tagged_calls(text: str) -> list[tuple[int, dict]]:
    found: list[tuple[int, dict]] = []
    position = 0
    while True:
        start = text.find(TAG_OPEN, position)
        if start < 0:
            break
        close = text.find(TAG_CLOSE, start + len(TAG_OPEN))
        block_start = start + len(TAG_OPEN)
        if close < 0:
            block = text[block_start:]
            position = len(text)
        else:
            block = text[block_start:close]
            position = close + len(TAG_CLOSE)
        for offset, obj in _json_objects(block):
            call = _normalize(obj)
            if call:
                found.append((block_start + offset, call))
    return found


def _bare_calls(text: str) -> list[tuple[int, dict]]:
    found: list[tuple[int, dict]] = []
    for start, obj in _json_objects(text):
        call = _normalize(obj)
        if call:
            found.append((start, call))
    return found


def _dedupe(found: list[tuple[int, dict]]) -> list[dict]:
    found = sorted(found, key=lambda item: item[0])
    out: list[dict] = []
    seen: set[str] = set()
    for _, call in found:
        key = canon(call)
        if key in seen:
            continue
        seen.add(key)
        out.append(call)
    return out


def parse_tool_calls_detailed(text: str, mode: str = "strict") -> dict:
    """Parse calls and say why parsing failed, instead of returning a bare [].

    strict: only literal tagged blocks.
    tolerant: tagged blocks plus bare JSON objects before the first tool
    result marker.
    """
    if mode not in ("strict", "tolerant"):
        raise ValueError(f"unknown parser mode {mode!r}")
    cleaned = THINK_RE.sub("", text or "")
    if mode == "strict":
        calls = _dedupe(_tagged_calls(cleaned))
    else:
        head = cleaned[: _first_result_index(cleaned)]
        calls = _dedupe(_tagged_calls(head) + _bare_calls(head))
    error: str | None = None
    if cleaned.count(TAG_OPEN) > cleaned.count(TAG_CLOSE):
        error = "unclosed_tag"
    elif not calls:
        if TAG_OPEN in cleaned:
            error = "invalid_json"
        elif mode == "strict":
            error = "no_tag"
        else:
            error = "no_call"
    return {
        "calls": calls,
        "error": error,
        "tagged_blocks": cleaned.count(TAG_OPEN),
        "text_chars": len(cleaned),
    }


def parse_tool_calls(text: str, mode: str = "strict") -> list[dict]:
    """Parse tool calls from generated text (see parse_tool_calls_detailed)."""
    return parse_tool_calls_detailed(text, mode)["calls"]


def crop_ids(
    ids: list[int], max_len: int, head: int | None = None, tail: int | None = None
) -> tuple[list[int], int]:
    """Head/tail crop with an exact dropped-token count.

    Refuses a plan whose head plus tail exceeds the budget: the old code
    could return more tokens than max_len and still report a negative drop.
    """
    if max_len <= 0:
        raise ValueError("max_len must be positive")
    if len(ids) <= max_len:
        return list(ids), 0
    if head is None:
        head = max_len // 2
    if tail is None:
        tail = max_len - head
    if head < 0 or tail < 0:
        raise ValueError("crop head and tail must be non-negative")
    if head + tail > max_len:
        raise ValueError(
            f"crop head ({head}) + tail ({tail}) exceeds max_len ({max_len})"
        )
    if head + tail == 0:
        raise ValueError("crop head and tail cannot both be zero")
    return list(ids[:head]) + list(ids[-tail:] if tail else []), len(ids) - (head + tail)


def plan_context(
    messages: list[dict],
    length_of,
    max_len: int,
    policy: str = "recent_turns",
    min_tail_messages: int = 4,
) -> dict:
    """Fit a conversation to a token budget without cutting its middle.

    recent_turns: keep system messages, the first user message and the most
    recent whole turns; drop the oldest turns first, never half a turn.
    head_tail: no message-level plan; the caller may crop tokens instead.
    """
    if policy not in ("recent_turns", "head_tail"):
        raise ValueError(f"unknown context policy {policy!r}")
    current = list(messages)
    original_tokens = int(length_of(current))
    result = {
        "messages": current,
        "policy": policy,
        "original_tokens": original_tokens,
        "final_tokens": original_tokens,
        "dropped_messages": 0,
        "dropped_tokens": 0,
        "truncated_content": 0,
        "overflow": False,
    }
    if original_tokens <= max_len:
        return result
    if policy == "head_tail":
        result["overflow"] = True
        return result

    original = current
    units: list[list[int]] = []
    index = 0
    while index < len(original):
        if original[index].get("role") == "assistant":
            end = index + 1
            while end < len(original) and original[end].get("role") == "tool":
                end += 1
            units.append(list(range(index, end)))
            index = end
        else:
            units.append([index])
            index += 1

    protected: set[int] = set()
    for unit_index, unit in enumerate(units):
        if any(original[i].get("role") == "system" for i in unit):
            protected.add(unit_index)
    if units:
        protected.add(0)
        protected.add(len(units) - 1)
    first_user = next(
        (i for i, message in enumerate(original) if message.get("role") == "user"),
        None,
    )
    if first_user is not None:
        for unit_index, unit in enumerate(units):
            if first_user in unit:
                protected.add(unit_index)
                break
    last_tool = max(
        (i for i, message in enumerate(original) if message.get("role") == "tool"),
        default=None,
    )
    if last_tool is not None:
        for unit_index, unit in enumerate(units):
            if last_tool in unit:
                protected.add(unit_index)
    protected |= {
        unit_index
        for unit_index in range(max(0, len(units) - min_tail_messages), len(units))
    }

    dropped: set[int] = set()
    dropped_messages = 0
    truncated_content = 0
    droppable = [
        unit_index for unit_index in range(len(units)) if unit_index not in protected
    ]

    def rebuild() -> list[dict]:
        return [message for i, message in enumerate(original) if i not in dropped]

    while int(length_of(rebuild())) > max_len and droppable:
        unit_index = droppable.pop(0)
        for message_index in units[unit_index]:
            dropped.add(message_index)
            dropped_messages += 1
    current = rebuild()

    while int(length_of(current)) > max_len:
        candidates = [
            i
            for i, message in enumerate(current)
            if message.get("role") != "system"
            and isinstance(message.get("content"), str)
            and len(message["content"]) > 64
        ]
        if not candidates:
            break
        target = max(candidates, key=lambda i: len(current[i]["content"]))
        excess = int(length_of(current)) - max_len
        cut = max(64, excess * 4 + 64)
        content = current[target]["content"]
        marker = f"\n[... truncated {cut} chars ...]\n"
        current[target] = {
            **current[target],
            "content": content[: max(1, len(content) - cut)] + marker,
        }
        truncated_content += 1

    final_tokens = int(length_of(current))
    result["messages"] = current
    result["final_tokens"] = final_tokens
    result["dropped_messages"] = dropped_messages
    result["truncated_content"] = truncated_content
    result["dropped_tokens"] = max(0, original_tokens - final_tokens)
    result["overflow"] = final_tokens > max_len
    return result


def decode_generation(
    tokenizer,
    ids: list[int],
    *,
    eos_id: int | None = None,
    max_new_tokens: int | None = None,
) -> dict:
    """Decode generated ids without discarding structural tokens.

    skip_special_tokens=True is a silent parser killer: any tokenizer that
    marks a structural token special (tool tags, turn markers) loses it. Only
    turn-end tokens are stripped here, by exact text.
    """
    text = tokenizer.decode(ids, skip_special_tokens=False)
    if not isinstance(text, str):
        raise ValueError("tokenizer returned a non-string decode result")
    strip = {token for token in TURN_TOKENS if token}
    eos_token = getattr(tokenizer, "eos_token", None)
    if isinstance(eos_token, str) and eos_token:
        strip.add(eos_token)
    for token in sorted(strip, key=len, reverse=True):
        text = text.replace(token, "")
    text = text.strip()
    finish = "length" if max_new_tokens is not None and len(ids) >= max_new_tokens else "eos"
    if eos_id is not None and ids and ids[-1] == eos_id:
        finish = "eos"
    return {"text": text, "generated_tokens": len(ids), "finish_reason": finish}


def assistant_spans(text: str, start: str, end: str) -> list[tuple[int, int]]:
    """Character spans of each assistant block, excluding the role header."""
    spans: list[tuple[int, int]] = []
    pos = 0
    while True:
        i = text.find(start, pos)
        if i < 0:
            break
        content_start = i + len(start)
        if text[content_start : content_start + 1] == "\n":
            content_start += 1
        j = text.find(end, content_start)
        block_end = (j + len(end)) if j >= 0 else len(text)
        spans.append((content_start, block_end))
        pos = block_end
    return spans


@dataclass(frozen=True)
class Protocol:
    model_id: str | None = None
    template: str = "native_chat"
    assistant_start: str = ASSISTANT_START
    turn_end: str = TURN_END
    max_len: int = 6144
    crop_head: int | None = None
    crop_tail: int | None = None
    parser_mode: str = "strict"
    parser_version: int = 2
    context_policy: dict = field(
        default_factory=lambda: {
            "toolcall": "head_tail",
            "recovery": "recent_turns",
            "notool": "head_tail",
            "instruct": "head_tail",
        }
    )
    do_sample: bool = False
    seed: int = 0
    max_new_tokens: dict = field(
        default_factory=lambda: {
            "toolcall": 512,
            "recovery": 512,
            "notool": 256,
            "instruct": 256,
        }
    )

    def __post_init__(self) -> None:
        if self.max_len <= 0:
            raise ValueError("protocol max_len must be positive")
        if (self.crop_head is not None and self.crop_head < 0) or (
            self.crop_tail is not None and self.crop_tail < 0
        ):
            raise ValueError("protocol crop head/tail must be non-negative")
        if (
            self.crop_head is not None
            and self.crop_tail is not None
            and self.crop_head + self.crop_tail > self.max_len
        ):
            raise ValueError("protocol crop head + tail exceeds max_len")
        if self.parser_version < 1:
            raise ValueError("protocol parser_version must be positive")

    def to_dict(self) -> dict:
        return asdict(self)

    def hash(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, data: dict) -> Protocol:
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})

    @classmethod
    def from_yaml(cls, path: str | Path) -> Protocol:
        import yaml

        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        protocol = data.get("protocol", data)
        return cls.from_dict(protocol)


def _normalize_tool_call(call: Any) -> dict[str, Any]:
    if not isinstance(call, dict):
        return {"id": "", "type": "function", "function": {"name": "", "arguments": "{}"}}
    function = call.get("function") if isinstance(call.get("function"), dict) else None
    name = function.get("name") if function else call.get("name")
    arguments = function.get("arguments") if function else call.get("arguments")
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments or {}, ensure_ascii=False)
    return {
        "id": str(call.get("id") or ""),
        "type": "function",
        "function": {
            "name": str(name or ""),
            "arguments": arguments,
        },
    }


def _normalize_messages(messages: list[dict]) -> list[dict]:
    normalized: list[dict] = []
    for message in messages:
        row = dict(message)
        content = row.get("content")
        if not isinstance(content, str):
            row["content"] = "" if content is None else str(content)
        calls = row.get("tool_calls")
        if isinstance(calls, list):
            row["tool_calls"] = [_normalize_tool_call(call) for call in calls]
        normalized.append(row)
    return normalized


class ChatTokenizer:
    """Thin wrapper around a Hugging Face tokenizer's native chat template."""

    def __init__(
        self,
        model_id: str | None,
        trust_remote_code: bool = False,
        *,
        local_files_only: bool = False,
        tokenizer: Any | None = None,
    ) -> None:
        self.model_id = model_id
        if tokenizer is not None:
            self._tok = tokenizer
        elif model_id:
            from transformers import AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(
                model_id,
                trust_remote_code=trust_remote_code,
                local_files_only=local_files_only,
            )
        else:
            raise ValueError("ChatTokenizer requires a model id or a tokenizer object")

    @property
    def eos_id(self) -> int | None:
        return self._tok.eos_token_id

    @property
    def pad_id(self) -> int | None:
        return self._tok.pad_token_id or self._tok.eos_token_id

    def render_text(
        self, messages: list[dict], tools: list[dict] | None = None
    ) -> str:
        return cast(
            str,
            self._tok.apply_chat_template(
                _normalize_messages(messages),
                tools=cast(Any, tools) if tools else None,
                tokenize=False,
                add_generation_prompt=False,
            ),
        )

    def render_ids(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        add_generation_prompt: bool = True,
    ) -> list[int]:
        result = cast(
            Any,
            self._tok.apply_chat_template(
                _normalize_messages(messages),
                tools=cast(Any, tools) if tools else None,
                tokenize=True,
                add_generation_prompt=add_generation_prompt,
            ),
        )
        if hasattr(result, "get"):
            result = result.get("input_ids") or result.get("ids")
        if hasattr(result, "tolist"):
            result = result.tolist()
        if isinstance(result, (list, tuple)) and result and isinstance(result[0], (list, tuple)):
            result = result[0]
        if not isinstance(result, (list, tuple)):
            raise ValueError("apply_chat_template did not return token ids")
        return [int(value) for value in result]

    def tokenize_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        encoded = self._tok(
            text, add_special_tokens=False, return_offsets_mapping=True
        )
        return list(encoded["input_ids"]), [
            tuple(p) for p in encoded["offset_mapping"]
        ]
