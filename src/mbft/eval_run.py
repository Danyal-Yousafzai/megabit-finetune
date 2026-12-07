"""One evaluation entry point for real base, adapter, and merged models."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any
from typing import Protocol as TypingProtocol

from . import eval_coding, eval_instruct, eval_notool, eval_recovery, eval_toolcall
from .errors import ComparisonError, IntegrityError
from .fixtures import fixture_metadata, tools_metadata
from .hashing import sha256_file, sha256_json, sha256_text, sha256_tree, tree_digest
from .protocol import (
    TAG_CLOSE,
    TAG_OPEN,
    Protocol,
    crop_ids,
    decode_generation,
    plan_context,
)
from .report import (
    COMPARABILITY_KEYS,
    LEGS,
    SCHEMA_VERSION,
    classify_evidence,
    validate_report,
)

BENCHMARK_LEGS = ("evalplus", "livecodebench")
DEFAULT_SYSTEM = (
    "You are a careful coding assistant. Use the available tools "
    "to inspect the workspace before answering."
)
#: The no-tool leg measures a direct answer with no tools offered. It must not
#: reuse DEFAULT_SYSTEM, which tells the model to use tools, and it must pass
#: an empty tool list: the old leg offered every tool and then failed the model
#: for calling one (B01).
NO_TOOL_SYSTEM = "Answer directly. Do not call any tool."


class Model(TypingProtocol):
    def generate(
        self,
        messages: list[dict],
        tools: list[dict] | None,
        max_new_tokens: int,
        case: dict | None = None,
    ) -> str: ...


def _stub_answer(expect: dict) -> str:
    if "bullet_count" in expect:
        return "\n".join("- item" for _ in range(int(expect["bullet_count"])))
    include = list(expect.get("include") or [])
    text = " ".join(include) if include else "ok"
    if expect.get("uppercase"):
        text = text.upper()
    if expect.get("lowercase"):
        text = text.lower()
    if expect.get("starts_with"):
        text = f"{expect['starts_with']} {text}".strip()
    if expect.get("ends_with"):
        text = f"{text} {expect['ends_with']}".strip()
    minimum = int(expect.get("min_words") or 0)
    if minimum and len(text.split()) < minimum:
        text = text + " " + " ".join("word" for _ in range(minimum - len(text.split())))
    return text


class StubModel:
    """Offline smoke model. Its reports are never scores."""

    def generate(
        self,
        messages: list[dict],
        tools: list[dict] | None,
        max_new_tokens: int,
        case: dict | None = None,
    ) -> str:
        case = case or {}
        expect = case.get("expect") or {}
        if expect.get("no_call") or case.get("kind") in ("notool", "instruct"):
            return _stub_answer(expect)
        if case.get("kind") == "recovery":
            fail = case.get("fail") or {}
            name = fail.get("name") or "read"
            args_by_name = {
                "read": {"file_path": "/workspace/fixed.py"},
                "write": {"file_path": "/workspace/fixed.py", "content": "fixed\n"},
                "edit": {
                    "file_path": "/workspace/fixed.py",
                    "old_string": "old",
                    "new_string": "new",
                },
                "bash": {"command": "echo fixed"},
                "grep": {"pattern": "fixed", "path": "/workspace/fixed.py"},
                "glob": {"pattern": "**/*.py"},
                "todo_write": {"todos": []},
                "todo_read": {},
                "todoread": {},
            }
            return (
                TAG_OPEN + "\n"
                + json.dumps({"name": name, "arguments": args_by_name.get(name, {})})
                + "\n" + TAG_CLOSE
            )
        name = expect.get("tool") or "read"
        args = expect.get("args") or {"file_path": "/workspace/README.md"}
        return TAG_OPEN + "\n" + json.dumps({"name": name, "arguments": args}) + "\n" + TAG_CLOSE


class TransformersModel:
    def __init__(
        self,
        model_id: str,
        protocol: Protocol,
        *,
        revision: str | None = None,
        adapter_path: str | None = None,
        dtype: str = "auto",
        device: str = "auto",
        trust_remote_code: bool = False,
        local_files_only: bool = False,
        base_model_id: str | None = None,
        base_revision: str | None = None,
    ) -> None:
        from .model_loader import ModelSpec, load_model
        from .protocol import ChatTokenizer

        self._loaded = load_model(
            ModelSpec(
                model_id=model_id,
                revision=revision,
                adapter_path=adapter_path,
                dtype=dtype,
                device=device,
                trust_remote_code=trust_remote_code,
                local_files_only=local_files_only,
                lineage_base_id=base_model_id,
                lineage_base_revision=base_revision,
            )
        )
        self.model_id = model_id
        self._model = self._loaded.model
        self._tokenizer = ChatTokenizer(
            model_id,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
            tokenizer=self._loaded.tokenizer,
        )
        self._protocol = protocol
        self.metadata = self._loaded.metadata
        self.last_generation: dict[str, Any] = {}

    def generate(
        self,
        messages: list[dict],
        tools: list[dict] | None,
        max_new_tokens: int,
        case: dict | None = None,
    ) -> str:
        import torch

        leg = str((case or {}).get("kind") or (case or {}).get("leg") or "toolcall")
        policy = (self._protocol.context_policy or {}).get(leg, "head_tail")

        def render_length(rows: list[dict]) -> int:
            return len(self._tokenizer.render_ids(rows, tools, add_generation_prompt=True))

        plan = plan_context(messages, render_length, self._protocol.max_len, policy)
        if plan["overflow"] and policy == "recent_turns":
            raise IntegrityError(
                f"context overflow for {leg}: {plan['final_tokens']} tokens "
                f"over budget {self._protocol.max_len}"
            )
        ids = self._tokenizer.render_ids(
            plan["messages"], tools, add_generation_prompt=True
        )
        ids, cropped = crop_ids(
            ids,
            self._protocol.max_len,
            self._protocol.crop_head,
            self._protocol.crop_tail,
        )
        tensor = torch.tensor([ids], device=self._model.device)
        with torch.no_grad():
            out = self._model.generate(
                tensor,
                max_new_tokens=max_new_tokens,
                do_sample=self._protocol.do_sample,
                pad_token_id=self._tokenizer.pad_id,
                eos_token_id=self._tokenizer.eos_id,
            )
        generated = out[0][len(ids) :].tolist()
        decoded = decode_generation(
            self._tokenizer._tok,
            generated,
            eos_id=self._tokenizer.eos_id,
            max_new_tokens=max_new_tokens,
        )
        self.last_generation = {
            **decoded,
            "context": {
                "policy": policy,
                "dropped_messages": plan["dropped_messages"],
                "dropped_tokens": plan["dropped_tokens"] + cropped,
                "truncated_content": plan["truncated_content"],
            },
        }
        return str(decoded["text"])


def load_fixtures(fixtures_dir: str | Path) -> dict[str, list[dict]]:
    root = Path(fixtures_dir)
    out: dict[str, list[dict]] = {}
    for name in ("toolcall", "recovery", "notool", "instruct"):
        path = root / f"{name}.jsonl"
        if not path.is_file():
            continue
        out[name] = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    return out


def _messages_for(case: dict, system: str) -> list[dict]:
    messages = case.get("messages") or []
    if isinstance(messages, list) and any(
        isinstance(message, dict) and message.get("role") == "system"
        for message in messages
    ):
        return list(messages)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": case["prompt"]},
    ]


def _selected_tools(case: dict, tools: list[dict]) -> list[dict]:
    selection = case.get("tools")
    if selection in (None, "all"):
        return tools
    if not isinstance(selection, list):
        return tools
    names = {item for item in selection if isinstance(item, str)}
    result = [item for item in selection if isinstance(item, dict)]
    for tool in tools:
        function = tool.get("function") if isinstance(tool, dict) else None
        name = function.get("name") if isinstance(function, dict) else None
        if name in names:
            result.append(tool)
    return result


def _prepared_case(case: dict, protocol: Protocol, **extra: Any) -> dict:
    return dict(case, parser_mode=protocol.parser_mode, **extra)


def _summarize(results: list[dict], leg: str | None = None) -> dict[str, Any]:
    total = len(results)
    passed = sum(1 for r in results if r.get("passed"))
    calls = sum(len(r.get("calls") or []) for r in results)
    cases_with_calls = sum(1 for r in results if r.get("calls"))
    malformed = sum(1 for r in results if r.get("parse_error"))
    truncated = sum(1 for r in results if r.get("truncated"))
    summary: dict[str, Any] = {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "cases_with_calls": cases_with_calls,
        "emitted_calls": calls,
        "malformed": malformed,
        "truncated": truncated,
        "failures": [r for r in results if not r.get("passed")][:50],
    }
    if leg in ("toolcall", "recovery"):
        if cases_with_calls:
            summary["instrument"] = "partial" if (malformed or truncated) else "live"
        else:
            summary["instrument"] = "dead"
    if total:
        summary["status"] = "ran"
    else:
        summary["status"] = "not_run"
        summary.setdefault("reason", "no_cases")
    return summary


def _with_generation_meta(model: Model, text: str, result: dict) -> dict:
    meta = getattr(model, "last_generation", None) or {}
    if isinstance(meta, dict):
        for key in ("generated_tokens", "finish_reason"):
            if key in meta:
                result[key] = meta[key]
        if meta.get("finish_reason") == "length":
            result["truncated"] = True
        if isinstance(meta.get("context"), dict):
            result["context"] = meta["context"]
    if not result.get("calls"):
        result["raw_excerpt"] = text[:240] + ("..." if len(text) > 240 else "")
    return result


def _limit(cases: list[dict], max_cases: int | None) -> list[dict]:
    return cases[:max_cases] if max_cases else cases


def _path_evidence(path: str | None) -> str | None:
    if not path:
        return None
    candidate = Path(path)
    if candidate.is_dir():
        return tree_digest(sha256_tree(candidate))
    if candidate.is_file():
        return sha256_file(candidate)
    return sha256_text(path)


def run_legs(
    model: Model,
    protocol: Protocol,
    fixtures: dict[str, list[dict]],
    tools: list[dict],
    *,
    system: str,
    max_cases: int | None = None,
) -> dict[str, Any]:
    legs: dict[str, Any] = {}

    toolcall_results = []
    for raw_case in _limit(fixtures.get("toolcall", []), max_cases):
        case = _prepared_case(raw_case, protocol, kind="toolcall")
        case_tools = _selected_tools(case, tools)
        messages = _messages_for(case, system)
        text = model.generate(messages, case_tools, protocol.max_new_tokens["toolcall"], case)
        toolcall_results.append(
            _with_generation_meta(model, text, eval_toolcall.grade(case, text, case_tools))
        )
    legs["toolcall"] = _summarize(toolcall_results, "toolcall")

    recovery_results = []
    for raw_case in _limit(fixtures.get("recovery", []), max_cases):
        case = _prepared_case(raw_case, protocol, kind="recovery")
        case_tools = _selected_tools(case, tools)
        messages = case.get("messages") or [{"role": "user", "content": case["prompt"]}]
        text = model.generate(messages, case_tools, protocol.max_new_tokens["recovery"], case)
        recovery_results.append(
            _with_generation_meta(model, text, eval_recovery.grade(case, text, case_tools))
        )
    legs["recovery"] = _summarize(recovery_results, "recovery")

    notool_results = []
    for raw_case in _limit(fixtures.get("notool", []), max_cases):
        case = _prepared_case(raw_case, protocol, kind="notool")
        # No tools are offered at all, and the system prompt asks for a direct
        # answer. Measuring "does it avoid a tool" while handing it every tool
        # was the inversion this leg exists to fix.
        empty_tools: list[dict] = []
        messages = _messages_for(case, NO_TOOL_SYSTEM)
        text = model.generate(
            messages, empty_tools, protocol.max_new_tokens["notool"], case
        )
        result = eval_notool.grade(case, text, empty_tools)
        if "no_call" not in result:
            raise IntegrityError("no-tool grade must report no_call")
        notool_results.append(_with_generation_meta(model, text, result))
    legs["notool"] = _summarize(notool_results, "notool")

    instruct_results = []
    for raw_case in _limit(fixtures.get("instruct", []), max_cases):
        case = _prepared_case(raw_case, protocol, kind="instruct")
        case_tools = _selected_tools(case, tools)
        messages = _messages_for(case, system)
        text = model.generate(messages, case_tools, protocol.max_new_tokens["instruct"], case)
        instruct_results.append(
            _with_generation_meta(model, text, eval_instruct.grade(case, text, case_tools))
        )
    legs["instruct"] = _summarize(instruct_results, "instruct")

    return legs


def _coding_leg(
    *,
    mode: str,
    coding_config: dict[str, Any] | None,
    benchmark_model_path: str | None,
    out_dir: str | Path | None,
    sandbox: str,
    allow_unsafe: bool,
    benchmark_runner: Any | None,
) -> dict[str, Any]:
    if mode == "smoke":
        return {
            "total": 0,
            "passed": 0,
            "failed": 0,
            "status": "not_run",
            "available": False,
            "skipped": True,
            "reason": "smoke_mode",
            "benchmarks": {},
            "enabled": [],
            "config_hash": "",
        }
    benchmarks = (coding_config or {}).get("benchmarks") or {}
    enabled = [name for name, settings in benchmarks.items() if settings.get("enabled")]
    if not enabled:
        return {
            "total": 0,
            "passed": 0,
            "failed": 0,
            "status": "not_run",
            "available": False,
            "skipped": True,
            "reason": "no_enabled_benchmarks",
            "benchmarks": {},
            "enabled": [],
            "config_hash": eval_coding.config_hash({"benchmarks": benchmarks}),
        }
    if not benchmark_model_path:
        raise IntegrityError("benchmark model path is required when benchmarks are enabled")
    if not out_dir:
        raise IntegrityError("benchmark output directory is required")
    try:
        if benchmark_runner is not None:
            result = benchmark_runner(
                coding_config,
                model_path=benchmark_model_path,
                out_dir=out_dir,
                sandbox=sandbox,
                allow_unsafe=allow_unsafe,
            )
        else:
            result = eval_coding.run_benchmarks(
                coding_config or {},
                model_path=benchmark_model_path,
                out_dir=out_dir,
                sandbox=sandbox,
                allow_unsafe=allow_unsafe,
            )
    except Exception as exc:  # noqa: BLE001 - a benchmark failure is a recorded leg, not a crash
        return {
            "total": 0,
            "passed": 0,
            "failed": 0,
            "status": "not_run",
            "available": False,
            "skipped": False,
            "reason": f"benchmark_error: {exc}",
            "benchmarks": {},
            "enabled": sorted(enabled),
            "config_hash": eval_coding.config_hash({"benchmarks": benchmarks}),
        }
    errors = list(result.get("errors") or [])
    status = "ran" if result.get("total") else "not_run"
    payload = {
        **result,
        "status": status,
        "available": bool(result.get("available", not errors)),
        "skipped": False,
    }
    if status == "ran" and not errors:
        payload["reason"] = None
    else:
        payload["reason"] = "; ".join(errors) or "benchmark run produced no cases"
    return payload


def run(
    model: Model,
    protocol: Protocol,
    fixtures: dict[str, list[dict]],
    tools: list[dict],
    *,
    arm: str,
    system: str,
    mode: str = "real",
    model_meta: dict[str, Any] | None = None,
    fixtures_meta: dict[str, Any] | None = None,
    tools_meta: dict[str, Any] | None = None,
    coding_config: dict[str, Any] | None = None,
    benchmark_model_path: str | None = None,
    out_dir: str | Path | None = None,
    sandbox: str = "docker",
    allow_unsafe: bool = False,
    max_cases: int | None = None,
    benchmark_runner: Any | None = None,
    environment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if mode not in ("real", "smoke"):
        raise IntegrityError("mode must be real or smoke")
    if model_meta is None:
        model_meta = {
            "kind": "smoke" if isinstance(model, StubModel) else "base",
            "id": getattr(model, "model_id", "unknown"),
            "revision": None,
            "adapter": None,
        }
    if fixtures_meta is None:
        fixtures_meta = {
            "root": None,
            "files": {},
            "tools": {},
            "manifest": {"path": None, "exists": False, "sha256": None, "payload": None},
            "verified": False,
            "errors": ["fixtures metadata not provided"],
        }
    if tools_meta is None:
        tools_meta = {"path": None, "exists": False, "sha256_raw": None, "sha256_canonical": None}
    legs = run_legs(
        model,
        protocol,
        fixtures,
        tools,
        system=system,
        max_cases=max_cases,
    )
    coding = _coding_leg(
        mode=mode,
        coding_config=coding_config,
        benchmark_model_path=benchmark_model_path,
        out_dir=out_dir,
        sandbox=sandbox,
        allow_unsafe=allow_unsafe,
        benchmark_runner=benchmark_runner,
    )
    legs["coding"] = coding
    benchmarks = {
        "config_hash": coding.get("config_hash") or eval_coding.config_hash({"benchmarks": {}}),
        "enabled": coding.get("enabled", []),
        "results": coding.get("benchmarks", {}),
    }
    comparability = {
        "system_hash": sha256_text(system),
        "max_cases": max_cases,
        "sandbox": sandbox,
        "allow_unsafe": allow_unsafe,
        "benchmark_model_hash": _path_evidence(benchmark_model_path),
    }
    environment = environment or {}
    evidence = classify_evidence(
        model=model_meta,
        comparability=comparability,
        legs=legs,
        benchmarks=benchmarks,
        environment=environment,
    )
    report = {
        "schema_version": SCHEMA_VERSION,
        "run_id": f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{arm}",
        "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": mode,
        "arm": arm,
        "model": model_meta,
        "protocol_hash": protocol.hash(),
        "protocol": protocol.to_dict(),
        "comparability": comparability,
        "fixtures": fixtures_meta,
        "tools": tools_meta,
        "benchmarks": benchmarks,
        "benchmarks_hash": benchmarks["config_hash"],
        "environment": environment,
        "evidence": evidence,
        "legs": legs,
        "logs": {},
    }
    if mode == "real":
        validate_report(report)
    return report


def evaluate_path(
    model_id: str,
    protocol: Protocol,
    fixtures_dir: str | Path,
    tools: list[dict],
    *,
    tools_path: str | Path | None = None,
    system: str = DEFAULT_SYSTEM,
    revision: str | None = None,
    adapter_path: str | None = None,
    dtype: str = "auto",
    device: str = "auto",
    trust_remote_code: bool = False,
    local_files_only: bool = False,
    base_model_id: str | None = None,
    base_revision: str | None = None,
    coding_config: dict[str, Any] | None = None,
    out_dir: str | Path | None = None,
    sandbox: str = "docker",
    allow_unsafe: bool = False,
    environment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a real saved model or adapter with the same harness."""

    fixture_root = Path(fixtures_dir)
    tools_file = Path(tools_path) if tools_path else fixture_root / "tools.json"
    meta = fixture_metadata(fixture_root, tools_file)
    fixtures = load_fixtures(fixture_root)
    model = TransformersModel(
        model_id,
        protocol,
        revision=revision,
        adapter_path=adapter_path,
        dtype=dtype,
        device=device,
        trust_remote_code=trust_remote_code,
        local_files_only=local_files_only,
        base_model_id=base_model_id,
        base_revision=base_revision,
    )
    return run(
        model,
        protocol,
        fixtures,
        tools,
        arm=adapter_path or model_id,
        system=system,
        mode="real",
        model_meta=model.metadata,
        fixtures_meta=meta,
        tools_meta=tools_metadata(tools_file),
        coding_config=coding_config,
        benchmark_model_path=model_id,
        out_dir=out_dir,
        sandbox=sandbox,
        allow_unsafe=allow_unsafe,
        environment=environment,
    )


def _gate(
    name: str,
    ok: bool | None,
    detail: Any,
    *,
    required: bool = True,
    status: str | None = None,
) -> dict[str, Any]:
    if status is None:
        status = "pass" if ok else "fail"
    if status not in ("pass", "fail", "not_run"):
        raise ValueError(f"unknown gate status {status!r}")
    return {
        "name": name,
        "required": required,
        "status": status,
        "ok": ok if status in ("pass", "fail") else None,
        "detail": detail,
    }


def _leg_measured(leg: dict[str, Any]) -> bool:
    if leg.get("status") != "ran":
        return False
    if int(leg.get("total") or 0) > 0:
        return True
    return bool(leg.get("benchmarks"))


def _leg_counts(leg: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": leg.get("status"),
        "total": leg.get("total"),
        "passed": leg.get("passed"),
        "emitted_calls": leg.get("emitted_calls"),
        "instrument": leg.get("instrument"),
        "reason": leg.get("reason"),
    }


def compare(
    base: dict[str, Any],
    trained: dict[str, Any],
    *,
    allow_unsafe: bool = False,
    allow_unmeasured: tuple[str, ...] | list[str] = (),
    allow_legacy: bool = False,
) -> dict[str, Any]:
    validate_report(base, allow_legacy=allow_legacy)
    validate_report(trained, allow_legacy=allow_legacy)
    allowed = set(allow_unmeasured)
    gates: list[dict[str, Any]] = []
    for label, report in (("base", base), ("trained", trained)):
        gates.append(_gate(f"{label}.mode", report.get("mode") == "real", report.get("mode")))
        grade = ((report.get("evidence") or {}).get("grade")) or "D"
        detail = {
            "grade": grade,
            "waivers": (report.get("evidence") or {}).get("waivers"),
        }
        blocking = set(detail["waivers"] or []) & {
            "unsafe_execution",
            "unpinned_revision",
            "dirty_tree",
        }
        if grade == "D" and allow_legacy:
            gates.append(
                _gate(f"{label}.evidence", None, detail, status="not_run")
            )
        else:
            gates.append(
                _gate(
                    f"{label}.evidence",
                    grade in ("A", "B")
                    or (
                        allow_unsafe
                        and grade == "C"
                        and blocking == {"unsafe_execution"}
                    ),
                    detail,
                )
            )
    gates.append(
        _gate(
            "protocol",
            base.get("protocol_hash") == trained.get("protocol_hash"),
            {"base": base.get("protocol_hash"), "trained": trained.get("protocol_hash")},
        )
    )
    base_fixtures = base.get("fixtures") or {}
    trained_fixtures = trained.get("fixtures") or {}
    gates.append(
        _gate(
            "fixture_manifest",
            (base_fixtures.get("manifest") or {}).get("sha256")
            == (trained_fixtures.get("manifest") or {}).get("sha256"),
            {
                "base": (base_fixtures.get("manifest") or {}).get("sha256"),
                "trained": (trained_fixtures.get("manifest") or {}).get("sha256"),
            },
        )
    )
    gates.append(
        _gate(
            "fixture_files",
            sha256_json(base_fixtures.get("files") or {})
            == sha256_json(trained_fixtures.get("files") or {}),
            {"base": sha256_json(base_fixtures.get("files") or {}), "trained": sha256_json(trained_fixtures.get("files") or {})},
        )
    )
    gates.append(
        _gate(
            "tools_schema",
            (base.get("tools") or {}).get("sha256_canonical")
            == (trained.get("tools") or {}).get("sha256_canonical"),
            {
                "base": (base.get("tools") or {}).get("sha256_canonical"),
                "trained": (trained.get("tools") or {}).get("sha256_canonical"),
            },
        )
    )
    base_bench = base.get("benchmarks") or {}
    trained_bench = trained.get("benchmarks") or {}
    gates.append(
        _gate(
            "benchmark_config",
            base_bench.get("config_hash") == trained_bench.get("config_hash"),
            {"base": base_bench.get("config_hash"), "trained": trained_bench.get("config_hash")},
        )
    )
    gates.append(
        _gate(
            "benchmark_set",
            sorted(base_bench.get("enabled") or []) == sorted(trained_bench.get("enabled") or []),
            {"base": base_bench.get("enabled"), "trained": trained_bench.get("enabled")},
        )
    )
    base_model = base.get("model") or {}
    trained_model = trained.get("model") or {}
    base_lineage = base_model.get("lineage") or {}
    trained_lineage = trained_model.get("lineage") or {}
    gates.append(
        _gate(
            "base_model",
            base_lineage.get("base_id") == trained_lineage.get("base_id")
            and base_lineage.get("base_revision") == trained_lineage.get("base_revision"),
            {"base": base_lineage, "trained": trained_lineage},
        )
    )
    base_cmp = base.get("comparability") or {}
    trained_cmp = trained.get("comparability") or {}
    for key in COMPARABILITY_KEYS:
        gates.append(
            _gate(
                f"comparability.{key}",
                base_cmp.get(key) == trained_cmp.get(key),
                {"base": base_cmp.get(key), "trained": trained_cmp.get(key)},
            )
        )
    benchmarks_enabled = sorted(
        set(base_bench.get("enabled") or []) | set(trained_bench.get("enabled") or [])
    )
    for name in BENCHMARK_LEGS:
        b = (base_bench.get("results") or {}).get(name)
        t = (trained_bench.get("results") or {}).get(name)
        if name not in benchmarks_enabled and b is None and t is None:
            continue
        if b is None or t is None:
            gates.append(
                _gate(
                    f"benchmark.{name}",
                    False,
                    {
                        "base": (b or {}).get("fingerprint"),
                        "trained": (t or {}).get("fingerprint"),
                        "reason": "enabled benchmark has no result for one arm",
                    },
                )
            )
            continue
        gates.append(
            _gate(
                f"benchmark.{name}",
                b.get("available") is True
                and t.get("available") is True
                and b.get("fingerprint") == t.get("fingerprint"),
                {
                    "base": {
                        "available": b.get("available"),
                        "fingerprint": b.get("fingerprint"),
                        "error": b.get("error"),
                    },
                    "trained": {
                        "available": t.get("available"),
                        "fingerprint": t.get("fingerprint"),
                        "error": t.get("error"),
                    },
                },
            )
        )
    unmeasured: list[str] = []
    for name in LEGS:
        b = (base.get("legs") or {}).get(name) or {}
        t = (trained.get("legs") or {}).get(name) or {}
        coding_not_required = name == "coding" and not benchmarks_enabled
        b_ok = _leg_measured(b)
        t_ok = _leg_measured(t)
        if coding_not_required and not b_ok and not t_ok:
            gates.append(
                _gate(
                    f"leg.{name}",
                    None,
                    {"base": _leg_counts(b), "trained": _leg_counts(t)},
                    required=False,
                    status="not_run",
                )
            )
            unmeasured.append(name)
            continue
        if not b_ok and not t_ok:
            gates.append(
                _gate(
                    f"leg.{name}",
                    None,
                    {"base": _leg_counts(b), "trained": _leg_counts(t)},
                    status="not_run",
                )
            )
            continue
        if not (b_ok and t_ok):
            gates.append(
                _gate(
                    f"leg.{name}",
                    False,
                    {
                        "base": _leg_counts(b),
                        "trained": _leg_counts(t),
                        "reason": "leg measured in one arm only",
                    },
                )
            )
            continue
        if name in ("toolcall", "recovery"):
            emitted = int(b.get("emitted_calls") or 0) + int(t.get("emitted_calls") or 0)
            if emitted == 0:
                gates.append(
                    _gate(
                        f"leg.{name}.instrument",
                        False,
                        {
                            "base": _leg_counts(b),
                            "trained": _leg_counts(t),
                            "reason": "instrument_dead",
                        },
                    )
                )
                continue
        gates.append(
            _gate(
                f"leg.{name}",
                True,
                {"base": _leg_counts(b), "trained": _leg_counts(t)},
            )
        )
    failures = [gate for gate in gates if gate["status"] == "fail"]
    if failures:
        details = "; ".join(f"{gate['name']}: {gate['detail']}" for gate in failures)
        raise ComparisonError(f"reports are not comparable: {details}")
    incomplete = [
        gate["name"]
        for gate in gates
        if gate["status"] == "not_run"
        and gate["required"]
        and gate["name"] not in allowed
        and gate["name"].removeprefix("leg.") not in allowed
    ]
    deltas: dict[str, Any] = {}
    for name in LEGS:
        b = (base.get("legs") or {}).get(name) or {}
        t = (trained.get("legs") or {}).get(name) or {}
        deltas[name] = {
            "base": b.get("passed"),
            "trained": t.get("passed"),
            "delta": int(t.get("passed", 0)) - int(b.get("passed", 0)),
        }
    metric_deltas: dict[str, Any] = {}
    for name in BENCHMARK_LEGS:
        b = (base_bench.get("results") or {}).get(name) or {}
        t = (trained_bench.get("results") or {}).get(name) or {}
        if not b and not t:
            continue
        metric_deltas[name] = {}
        for metric in sorted(set(b.get("metrics") or {}) | set(t.get("metrics") or {})):
            bv = (b.get("metrics") or {}).get(metric)
            tv = (t.get("metrics") or {}).get(metric)
            if isinstance(bv, (int, float)) and isinstance(tv, (int, float)):
                metric_deltas[name][metric] = {
                    "base": bv,
                    "trained": tv,
                    "delta": tv - bv,
                }
    verdict = "incomplete" if incomplete else "comparable"
    return {
        "comparable": verdict == "comparable",
        "verdict": verdict,
        "unmeasured": incomplete,
        "protocol_hash": base["protocol_hash"],
        "gates": gates,
        "deltas": deltas,
        "metric_deltas": metric_deltas,
    }
