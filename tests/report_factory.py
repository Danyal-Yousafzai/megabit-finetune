"""Build valid v4 report fixtures without repeating the contract in every test."""

from __future__ import annotations

from typing import Any


def _leg_v4(leg: dict[str, Any]) -> dict[str, Any]:
    out = dict(leg)
    total = int(out.get("total") or 0)
    out.setdefault("status", "ran" if total else "not_run")
    if out["status"] == "not_run":
        out.setdefault("reason", "not_run")
    if "instrument" not in out and total:
        out["instrument"] = "live"
        out["cases_with_calls"] = total
        out["emitted_calls"] = total
    return out


def make_report(
    report: dict[str, Any],
    *,
    grade: str = "A",
    waivers: list[str] | None = None,
    protocol_model_id: str | None = None,
    environment: dict[str, Any] | None = None,
    evidence: bool = True,
    fill_legs: bool = True,
) -> dict[str, Any]:
    out = dict(report)
    out["schema_version"] = 4
    model = dict(out.get("model") or {})
    model.setdefault("revision_requested", "abc")
    model.setdefault("revision_resolved", "abc")
    model.setdefault("revision_source", "explicit")
    model.setdefault("revision_pinned", True)
    out["model"] = model
    out["protocol"] = {
        "model_id": protocol_model_id if protocol_model_id is not None else model.get("id"),
        "parser_version": 2,
    }
    out["environment"] = (
        environment
        if environment is not None
        else {"git": {"commit": "c", "dirty": False, "diff_sha256": None}}
    )
    if fill_legs:
        out["legs"] = {
            name: _leg_v4(leg) for name, leg in (out.get("legs") or {}).items()
        }
    if evidence:
        comparability = out.get("comparability") or {}
        out["evidence"] = {
            "grade": grade,
            "waivers": list(waivers or []),
            "provenance": {},
            "safety": {
                "sandbox": comparability.get("sandbox"),
                "allow_unsafe": comparability.get("allow_unsafe"),
            },
        }
    return out
