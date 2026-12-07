"""Gates must fail closed: dead instruments, missing legs and empty checks."""

from __future__ import annotations

import pytest
from report_factory import make_report

from mbft.checkpoint import (
    forgetting_check,
    run_postchecks,
    select_checkpoint,
    write_checkpoint_manifest,
)
from mbft.errors import ComparisonError
from mbft.eval_run import compare


def _leg(passed=5, total=10, **extra) -> dict:
    return {"total": total, "passed": passed, "failed": total - passed, **extra}


def _report(**kwargs) -> dict:
    legs = {
        name: _leg()
        for name in ("toolcall", "recovery", "notool", "instruct")
    }
    legs["coding"] = {
        "total": 0,
        "passed": 0,
        "failed": 0,
        "skipped": True,
        "available": False,
        "reason": "no_enabled_benchmarks",
        "benchmarks": {},
    }
    report = {
        "schema_version": 3,
        "run_id": "run",
        "mode": "real",
        "arm": "base",
        "model": {
            "kind": "base",
            "id": "base",
            "lineage": {"base_id": "base", "base_revision": "abc"},
        },
        "protocol_hash": "p",
        "comparability": {
            "system_hash": "s",
            "max_cases": None,
            "sandbox": "docker",
            "allow_unsafe": False,
            "benchmark_model_hash": None,
        },
        "fixtures": {"manifest": {"sha256": "m"}, "verified": True, "files": {}},
        "tools": {"sha256_canonical": "t"},
        "benchmarks": {"config_hash": "b", "enabled": [], "results": {}},
        "environment": {},
        "legs": legs,
    }
    return make_report(report, **kwargs)


def test_dead_instrument_is_a_hard_failure() -> None:
    dead = _leg(
        passed=0, status="ran", instrument="dead", cases_with_calls=0, emitted_calls=0
    )
    base = _report()
    trained = _report()
    base["legs"]["toolcall"] = dead
    trained["legs"]["toolcall"] = dict(dead)
    with pytest.raises(ComparisonError, match="instrument_dead"):
        compare(base, trained)


def test_unmeasured_leg_is_incomplete_not_green() -> None:
    missing = {
        "total": 0,
        "passed": 0,
        "failed": 0,
        "status": "not_run",
        "reason": "adapter not supplied",
    }
    base = _report()
    trained = _report()
    base["legs"]["recovery"] = dict(missing)
    trained["legs"]["recovery"] = dict(missing)
    result = compare(base, trained)
    assert result["verdict"] == "incomplete"
    assert result["comparable"] is False
    gate = next(g for g in result["gates"] if g["name"] == "leg.recovery")
    assert gate["status"] == "not_run"
    assert gate["ok"] is None
    assert compare(base, trained, allow_unmeasured=("recovery",))["verdict"] == "comparable"


def test_one_arm_measured_is_a_failure() -> None:
    base = _report()
    trained = _report()
    trained["legs"]["notool"] = {
        "total": 0,
        "passed": 0,
        "failed": 0,
        "status": "not_run",
        "reason": "missing",
    }
    with pytest.raises(ComparisonError, match="one arm only"):
        compare(base, trained)


def test_coding_disabled_is_reported_not_run_not_ok() -> None:
    result = compare(_report(), _report())
    gate = next(g for g in result["gates"] if g["name"] == "leg.coding")
    assert gate["status"] == "not_run"
    assert gate["ok"] is None
    assert gate["required"] is False


def test_enabled_benchmark_without_result_fails() -> None:
    base = _report()
    trained = _report()
    for report in (base, trained):
        report["benchmarks"]["enabled"] = ["evalplus"]
    with pytest.raises(ComparisonError, match="benchmark.evalplus"):
        compare(base, trained)


def test_unsafe_report_needs_an_explicit_waiver() -> None:
    base = _report()
    trained = _report()
    for report in (base, trained):
        report["comparability"]["sandbox"] = "none"
        report["comparability"]["allow_unsafe"] = True
        report["evidence"]["grade"] = "C"
        report["evidence"]["waivers"] = ["unsafe_execution"]
        report["evidence"]["safety"] = {"sandbox": "none", "allow_unsafe": True}
    with pytest.raises(ComparisonError, match="evidence"):
        compare(base, trained)
    assert compare(base, trained, allow_unsafe=True)["verdict"] == "comparable"


def test_forgetting_checks_every_measured_general_leg() -> None:
    base = _report()
    trained = _report()
    trained["legs"]["notool"] = _leg(passed=1)
    result = forgetting_check(base, trained, ["instruct", "notool"], 2)
    assert result["ok"] is False
    assert result["worst_drop"] == 4
    assert result["tolerance"] == 2


def test_forgetting_missing_leg_is_not_zero_drop() -> None:
    base = _report()
    trained = _report()
    trained["legs"]["notool"] = {
        "total": 0,
        "passed": 0,
        "failed": 0,
        "status": "not_run",
        "reason": "missing",
    }
    result = forgetting_check(base, trained, ["notool"], 2)
    assert result["ok"] is False
    assert result["missing"] == ["notool"]


def test_forgetting_with_no_legs_fails() -> None:
    result = forgetting_check(_report(), _report(), [], 2)
    assert result["ok"] is False
    assert result["status"] == "not_configured"


def test_merge_not_applicable_is_not_green(tmp_path) -> None:
    checkpoint = tmp_path / "run" / "final"
    checkpoint.mkdir(parents=True)
    (checkpoint / "model.bin").write_bytes(b"x")
    write_checkpoint_manifest(checkpoint, tmp_path / "run" / "checkpoint_manifest.json")
    record = run_postchecks(
        checkpoint,
        {
            "model": {"id": "base"},
            "evaluation": {"merge_adapter": False, "selection_requires_eval": False},
        },
        checkpoint_manifest=tmp_path / "run" / "checkpoint_manifest.json",
    )
    assert record["merge"]["status"] == "not_applicable"
    assert record["merge"]["ok"] is None
    assert "merge" in record["not_run"]
    assert record["ok"] is True
    assert record["complete"] is True


def test_verify_run_incomplete_when_eval_required_but_pending(tmp_path) -> None:
    checkpoint = tmp_path / "run" / "final"
    checkpoint.mkdir(parents=True)
    (checkpoint / "model.bin").write_bytes(b"x")
    write_checkpoint_manifest(checkpoint, tmp_path / "run" / "checkpoint_manifest.json")
    record = run_postchecks(
        checkpoint,
        {"model": {"id": "base"}, "evaluation": {"selection_requires_eval": True}},
        checkpoint_manifest=tmp_path / "run" / "checkpoint_manifest.json",
        allow_pending=True,
    )
    assert record["selection"]["status"] == "pending"
    assert record["selection"]["ok"] is None
    assert record["complete"] is False


def test_selection_refuses_dead_instruments() -> None:
    report = _report()
    report["legs"]["toolcall"] = _leg(
        passed=0, status="ran", instrument="dead", cases_with_calls=0, emitted_calls=0
    )
    with pytest.raises(ValueError, match="dead instrument"):
        select_checkpoint([{"path": "a", "eval_report": report}])


def test_selection_refuses_non_evidence_grades() -> None:
    report = _report(grade="C", waivers=["unsafe_execution"])
    with pytest.raises(ValueError, match="evidence grade"):
        select_checkpoint([{"path": "a", "eval_report": report}])
