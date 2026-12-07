"""Tool-call parsing must not silently return [] on valid model output."""

from __future__ import annotations

from mbft.protocol import (
    Protocol,
    crop_ids,
    decode_generation,
    parse_tool_calls,
    parse_tool_calls_detailed,
    plan_context,
)


def test_nested_arguments_are_parsed() -> None:
    text = (
        '<tool_call>{"name": "todo_write", "arguments": '
        '{"todos": [{"content": "a", "status": "pending"}]}}</tool_call>'
    )
    calls = parse_tool_calls(text, "strict")
    assert calls == [
        {
            "name": "todo_write",
            "arguments": {"todos": [{"content": "a", "status": "pending"}]},
        }
    ]


def test_openai_shaped_call_and_string_arguments() -> None:
    text = (
        '<tool_call>{"type": "function", "function": {"name": "bash", '
        '"arguments": "{\\"command\\": \\"ls\\"}"}}</tool_call>'
    )
    assert parse_tool_calls(text, "strict") == [
        {"name": "bash", "arguments": {"command": "ls"}}
    ]


def test_multiple_calls_keep_order() -> None:
    text = (
        '<tool_call>{"name": "read", "arguments": {"file_path": "/a"}}</tool_call>'
        '<tool_call>{"name": "read", "arguments": {"file_path": "/b"}}</tool_call>'
    )
    calls = parse_tool_calls(text, "strict")
    assert [c["arguments"]["file_path"] for c in calls] == ["/a", "/b"]


def test_tolerant_mode_finds_bare_json_before_a_tool_result() -> None:
    text = (
        '{"name": "bash", "arguments": {"command": "ls"}}\n'
        "<|tool_result|>boom\n"
        '{"name": "bash", "arguments": {"command": "rm -rf /"}}'
    )
    assert parse_tool_calls(text, "tolerant")[0]["arguments"] == {"command": "ls"}
    assert len(parse_tool_calls(text, "tolerant")) == 1


def test_unclosed_tag_is_reported_and_complete_json_is_kept() -> None:
    detail = parse_tool_calls_detailed(
        '<tool_call>{"name": "read", "arguments": {"file_path": "/a"}}', "strict"
    )
    assert detail["calls"] == [{"name": "read", "arguments": {"file_path": "/a"}}]
    assert detail["error"] == "unclosed_tag"


def test_invalid_json_inside_tag_is_reported() -> None:
    detail = parse_tool_calls_detailed("<tool_call>{not json}</tool_call>", "strict")
    assert detail["calls"] == []
    assert detail["error"] == "invalid_json"


def test_decode_generation_keeps_structural_tokens() -> None:
    class FakeTokenizer:
        eos_token = "<|im_end|>"

        def decode(self, ids, skip_special_tokens=False):
            text = "<tool_call>{\"name\": \"read\"}</tool_call><|im_end|>"
            if skip_special_tokens:
                return text.replace("<tool_call>", "").replace("</tool_call>", "")
            return text

    result = decode_generation(FakeTokenizer(), [1, 2], eos_id=2, max_new_tokens=4)
    assert "<tool_call>" in result["text"]
    assert "<|im_end|>" not in result["text"]
    assert result["finish_reason"] == "eos"


def test_crop_refuses_a_plan_over_budget() -> None:
    try:
        crop_ids(list(range(20)), 10, head=8, tail=8)
    except ValueError as exc:
        assert "exceeds max_len" in str(exc)
    else:
        raise AssertionError("an over-budget crop must be refused")
    cropped, dropped = crop_ids(list(range(20)), 10, head=5, tail=5)
    assert len(cropped) == 10 and dropped == 10


def test_plan_context_keeps_system_ticket_and_failure() -> None:
    messages = [
        {"role": "system", "content": "s" * 50},
        {"role": "user", "content": "ticket " + "u" * 50},
    ]
    for index in range(10):
        messages.append({"role": "assistant", "content": f"step {index} " + "a" * 50})
        messages.append({"role": "tool", "content": f"result {index} " + "t" * 50})
    messages.append({"role": "assistant", "content": "recover now"})

    def length_of(rows):
        return sum(len(str(row.get("content", ""))) for row in rows) // 4

    plan = plan_context(messages, length_of, max_len=120, policy="recent_turns")
    kept = plan["messages"]
    assert plan["overflow"] is False
    assert kept[0]["role"] == "system"
    assert any(row["role"] == "user" and row["content"].startswith("ticket") for row in kept)
    assert any(row["role"] == "tool" for row in kept)
    assert kept[-1]["content"] == "recover now"
    assert plan["dropped_messages"] > 0


def test_protocol_has_no_cross_model_default() -> None:
    assert Protocol().model_id is None
    assert "parser_version" in Protocol().to_dict()
    assert Protocol().max_new_tokens["toolcall"] >= 512
