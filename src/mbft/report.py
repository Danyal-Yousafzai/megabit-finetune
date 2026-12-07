"""Versioned evaluation reports, validation, atomic writes, and summaries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

from .errors import IntegrityError
from .hashing import sha256_json

SCHEMA_VERSION = 4
LEGACY_SCHEMA_VERSION = 3
LEGS = ("toolcall", "recovery", "notool", "instruct", "coding")
EVIDENCE_GRADES = ("A", "B", "C", "D")
COMPARABILITY_KEYS = (
    "system_hash",
    "max_cases",
    "sandbox",
    "allow_unsafe",
    "benchmark_model_hash",
)
BLOCKING_WAIVERS = frozenset({"unsafe_execution", "unpinned_revision", "dirty_tree"})


def classify_evidence(
    *,
    model: dict[str, Any],
    comparability: dict[str, Any],
    legs: dict[str, Any],
    benchmarks: dict[str, Any],
    environment: dict[str, Any],
) -> dict[str, Any]:
    """Grade a report A/B/C/D from what it actually recorded.

    A: pinned revision, clean tree, safe sandbox, live instruments, all legs
    measured. B: honest gaps (e.g. coding not run). C: non-evidence (unsafe,
    unpinned, dirty). D: invalid, assigned by validation.
    """
    waivers: list[str] = []
    if bool(comparability.get("allow_unsafe")) or comparability.get("sandbox") == "none":
        waivers.append("unsafe_execution")
    if model.get("revision_pinned") is not True:
        waivers.append("unpinned_revision")
    git = environment.get("git") or {}
    if git.get("dirty") is True or not git.get("commit"):
        waivers.append("dirty_tree")
    coding = legs.get("coding") or {}
    enabled = list(benchmarks.get("enabled") or [])
    if coding.get("status") != "ran" and not enabled:
        waivers.append("coding_not_run")
    for name in ("toolcall", "recovery"):
        if (legs.get(name) or {}).get("instrument") != "live":
            waivers.append(f"instrument_{name}")
    if any(waiver in BLOCKING_WAIVERS for waiver in waivers):
        grade = "C"
    elif waivers:
        grade = "B"
    else:
        grade = "A"
    return {
        "grade": grade,
        "waivers": waivers,
        "provenance": {
            "revision_requested": model.get("revision_requested", model.get("revision")),
            "revision_resolved": model.get("revision_resolved"),
            "revision_source": model.get("revision_source", "unknown"),
            "git_commit": git.get("commit"),
            "git_dirty": git.get("dirty"),
            "git_diff_sha256": git.get("diff_sha256"),
        },
        "safety": {
            "sandbox": comparability.get("sandbox"),
            "allow_unsafe": comparability.get("allow_unsafe"),
        },
    }


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_leg(name: str, leg: Any, *, strict: bool) -> None:
    if not isinstance(leg, dict):
        raise IntegrityError(f"report.legs.{name} must be a mapping")
    for key in ("total", "passed", "failed"):
        value = leg.get(key)
        if not _is_int(value) or cast(int, value) < 0:
            raise IntegrityError(f"report.legs.{name}.{key} must be a non-negative integer")
    total = int(leg["total"])
    passed = int(leg["passed"])
    failed = int(leg["failed"])
    if passed > total or failed != total - passed:
        raise IntegrityError(f"report.legs.{name} counts are inconsistent")
    status = leg.get("status")
    if status is None and not strict:
        if total:
            status = "ran"
        elif leg.get("skipped") is True or isinstance(leg.get("reason"), str):
            status = "not_run"
        elif isinstance(leg.get("benchmarks"), dict) and leg["benchmarks"]:
            status = "ran"
    if status not in ("ran", "not_run"):
        raise IntegrityError(f"report.legs.{name}.status must be ran or not_run")
    if status == "not_run":
        reason = leg.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise IntegrityError(f"report.legs.{name}.reason is required when not_run")
        if total != 0:
            raise IntegrityError(f"report.legs.{name}: not_run leg cannot carry counts")
    elif total == 0 and not (
        isinstance(leg.get("benchmarks"), dict) and leg["benchmarks"]
    ):
        raise IntegrityError(f"report.legs.{name}: zero cases must be status not_run")
    if strict and name in ("toolcall", "recovery") and status == "ran":
        instrument = leg.get("instrument")
        if instrument not in ("live", "partial", "dead"):
            raise IntegrityError(
                f"report.legs.{name}.instrument must be live, partial or dead"
            )
        for key in ("cases_with_calls", "emitted_calls"):
            if not _is_int(leg.get(key)) or int(leg[key]) < 0:
                raise IntegrityError(
                    f"report.legs.{name}.{key} must be a non-negative integer"
                )
        if instrument == "dead" and int(leg.get("emitted_calls") or 0) != 0:
            raise IntegrityError(
                f"report.legs.{name}: dead instrument cannot emit calls"
            )


def validate_report(report: dict[str, Any], *, allow_legacy: bool = False) -> None:
    if not isinstance(report, dict):
        raise IntegrityError("report must be a mapping")
    try:
        version = int(report.get("schema_version", 0))
    except (TypeError, ValueError) as exc:
        raise IntegrityError("report schema_version must be an integer") from exc
    if version == LEGACY_SCHEMA_VERSION:
        if not allow_legacy:
            raise IntegrityError(
                "legacy v3 report is not evidence: re-run under the current "
                "harness or pass allow_legacy for inspection only"
            )
    elif version != SCHEMA_VERSION:
        raise IntegrityError(f"report schema_version must be {SCHEMA_VERSION}")
    strict = version == SCHEMA_VERSION
    mode = report.get("mode")
    if mode not in ("real", "smoke"):
        raise IntegrityError("report mode must be real or smoke")
    model = report.get("model")
    if not isinstance(model, dict) or not model.get("kind"):
        raise IntegrityError("report.model.kind is required")
    if mode == "real" and model.get("kind") not in ("base", "adapter", "merged"):
        raise IntegrityError("real report requires a real model kind")
    if mode == "smoke" and model.get("kind") != "smoke":
        raise IntegrityError("smoke report requires model.kind smoke")
    if not isinstance(report.get("protocol_hash"), str) or not report["protocol_hash"]:
        raise IntegrityError("report.protocol_hash is required")
    legs = report.get("legs")
    if not isinstance(legs, dict):
        raise IntegrityError("report.legs is required")
    for name in LEGS:
        if name not in legs:
            raise IntegrityError(f"report.legs.{name} is required")
        _validate_leg(name, legs[name], strict=strict)
    comparability = report.get("comparability")
    if not isinstance(comparability, dict):
        raise IntegrityError("report.comparability is required")
    for key in COMPARABILITY_KEYS:
        if key not in comparability:
            raise IntegrityError(f"report.comparability.{key} is required")
    if not isinstance(comparability.get("system_hash"), str):
        raise IntegrityError("report.comparability.system_hash must be a string")
    if comparability.get("max_cases") is not None and not _is_int(
        comparability.get("max_cases")
    ):
        raise IntegrityError("report.comparability.max_cases must be an integer or null")
    if not isinstance(comparability.get("sandbox"), str):
        raise IntegrityError("report.comparability.sandbox must be a string")
    if not isinstance(comparability.get("allow_unsafe"), bool):
        raise IntegrityError("report.comparability.allow_unsafe must be a boolean")
    if mode == "real":
        for key in ("fixtures", "tools", "benchmarks", "environment", "run_id"):
            if key not in report:
                raise IntegrityError(f"real report requires {key}")
        fixtures = report["fixtures"]
        if not isinstance(fixtures, dict):
            raise IntegrityError("report.fixtures must be a mapping")
        manifest = fixtures.get("manifest") or {}
        if not isinstance(manifest, dict) or not isinstance(manifest.get("sha256"), str):
            raise IntegrityError("real report requires a fixture manifest hash")
        if fixtures.get("verified") is not True:
            raise IntegrityError("real report requires verified fixtures")
        tools = report["tools"]
        if not isinstance(tools, dict) or not isinstance(
            tools.get("sha256_canonical"), str
        ):
            raise IntegrityError("real report requires a canonical tools hash")
        benchmarks = report["benchmarks"]
        if not isinstance(benchmarks, dict) or not isinstance(
            benchmarks.get("config_hash"), str
        ):
            raise IntegrityError("real report requires a benchmark config hash")
        if not isinstance(report.get("environment"), dict):
            raise IntegrityError("real report requires environment metadata")
        if not isinstance(report.get("run_id"), str) or not report["run_id"]:
            raise IntegrityError("real report requires run_id")
        lineage = model.get("lineage")
        if not isinstance(lineage, dict) or not isinstance(lineage.get("base_id"), str):
            raise IntegrityError("real report requires model lineage")
    if not strict or mode != "real":
        return

    for key in (
        "revision_requested",
        "revision_resolved",
        "revision_source",
        "revision_pinned",
    ):
        if key not in model:
            raise IntegrityError(f"report.model.{key} is required")
    if model.get("revision_source") not in ("explicit", "resolved", "local", "unknown"):
        raise IntegrityError(
            "report.model.revision_source must be explicit, resolved, local or unknown"
        )
    if not isinstance(model.get("revision_pinned"), bool):
        raise IntegrityError("report.model.revision_pinned must be a boolean")
    if model["revision_pinned"] and not isinstance(model.get("revision_requested"), str):
        raise IntegrityError(
            "report.model.revision_pinned requires a requested revision"
        )
    protocol = report.get("protocol")
    if not isinstance(protocol, dict):
        raise IntegrityError("report.protocol is required")
    protocol_model = protocol.get("model_id")
    lineage = model.get("lineage") or {}
    allowed_ids = {model.get("id"), lineage.get("base_id")}
    allowed_ids.discard(None)
    if protocol_model is not None and protocol_model not in allowed_ids:
        raise IntegrityError(
            f"report.protocol.model_id {protocol_model!r} does not match the "
            f"served model lineage {sorted(str(value) for value in allowed_ids)}"
        )
    evidence = report.get("evidence")
    if not isinstance(evidence, dict):
        raise IntegrityError("report.evidence is required")
    grade = evidence.get("grade")
    if grade not in EVIDENCE_GRADES:
        raise IntegrityError("report.evidence.grade must be A, B, C or D")
    waivers = evidence.get("waivers")
    if not isinstance(waivers, list) or not all(isinstance(w, str) for w in waivers):
        raise IntegrityError("report.evidence.waivers must be a list of strings")
    if grade in ("A", "B") and any(w in BLOCKING_WAIVERS for w in waivers):
        raise IntegrityError(f"grade {grade} cannot carry a blocking waiver")
    if grade == "A" and waivers:
        raise IntegrityError("grade A cannot carry waivers")
    if not isinstance(evidence.get("provenance"), dict):
        raise IntegrityError("report.evidence.provenance is required")
    safety = evidence.get("safety")
    if not isinstance(safety, dict):
        raise IntegrityError("report.evidence.safety is required")
    if safety.get("sandbox") != comparability.get("sandbox"):
        raise IntegrityError("evidence safety sandbox disagrees with comparability")
    if safety.get("allow_unsafe") != comparability.get("allow_unsafe"):
        raise IntegrityError("evidence allow_unsafe disagrees with comparability")
    if grade in ("A", "B") and (
        comparability.get("allow_unsafe") is True
        or comparability.get("sandbox") == "none"
    ):
        raise IntegrityError(f"grade {grade} cannot be an unsafe run")


def comparable(left: dict[str, Any], right: dict[str, Any]) -> bool:
    for key in COMPARABILITY_KEYS:
        if (left.get("comparability") or {}).get(key) != (right.get("comparability") or {}).get(
            key
        ):
            return False
    return True


def write_report(path: str | Path, report: dict[str, Any]) -> Path:
    validate_report(report)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(target)
    return target


def read_report(path: str | Path, *, allow_legacy: bool = False) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise IntegrityError(f"report not found: {p}")
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise IntegrityError(f"cannot parse report {p}: {exc}") from exc
    validate_report(payload, allow_legacy=allow_legacy)
    return payload


def report_digest(report: dict[str, Any]) -> str:
    return sha256_json(report)


def summary_markdown(report: dict[str, Any], comparison: dict[str, Any] | None = None) -> str:
    lines = [
        "# Evaluation summary",
        "",
        f"- Run: `{report.get('run_id')}`",
        f"- Arm: `{report.get('arm')}`",
        f"- Mode: `{report.get('mode')}`",
        f"- Model: `{(report.get('model') or {}).get('id')}`",
        f"- Report hash: `{report_digest(report)}`",
        "",
        "| Leg | Passed | Total | Failed |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name in LEGS:
        leg = report["legs"][name]
        lines.append(
            f"| {name} | {leg.get('passed', 0)} | {leg.get('total', 0)} | "
            f"{leg.get('failed', 0)} |"
        )
    coding = report["legs"]["coding"]
    results = coding.get("benchmarks") or {}
    if results:
        lines.extend(["", "## Coding benchmarks", "", "| Benchmark | Metric | Value |", "| --- | --- | ---: |"])
        for name, result in results.items():
            for metric, value in (result.get("metrics") or {}).items():
                lines.append(f"| {name} | metric `{metric}` | {value} |")
    if comparison:
        lines.extend(
            [
                "",
                "## Base versus trained",
                "",
                f"- Verdict: `{comparison.get('verdict', 'unknown')}`",
            ]
        )
        unmeasured = comparison.get("unmeasured") or []
        if unmeasured:
            lines.append(f"- Not measured: {', '.join(unmeasured)}")
        lines.extend(
            [
                "",
                "| Leg | Base | Trained | Delta |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for name, delta in (comparison.get("deltas") or {}).items():
            value = delta.get("delta")
            rendered = f"{value:+d}" if isinstance(value, int) else "n/a"
            lines.append(
                f"| {name} | {delta.get('base')} | {delta.get('trained')} | {rendered} |"
            )
        failures = [
            gate for gate in (comparison.get("gates") or [])
            if gate.get("status") == "fail"
        ]
        if failures:
            lines.extend(["", "### Failed gates", ""])
            for gate in failures:
                lines.append(f"- `{gate.get('name')}`: {gate.get('detail')}")
    lines.append("")
    return "\n".join(lines)
