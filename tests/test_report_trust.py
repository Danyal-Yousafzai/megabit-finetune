"""A report must not claim evidence it does not have."""

from __future__ import annotations

import json

import pytest
from report_factory import make_report

from mbft.errors import IntegrityError
from mbft.report import classify_evidence, read_report, validate_report


def _base(**kwargs) -> dict:
    legs = {
        name: {"total": 10, "passed": 5, "failed": 5}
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


def test_protocol_identity_must_match_the_served_model() -> None:
    with pytest.raises(IntegrityError, match="does not match"):
        validate_report(_base(protocol_model_id="some/other-model"))


def test_legacy_report_is_refused_as_evidence_but_readable_for_inspection(tmp_path) -> None:
    legacy = _base()
    legacy["schema_version"] = 3
    for key in ("protocol", "evidence"):
        legacy.pop(key, None)
    for key in ("revision_requested", "revision_resolved", "revision_source", "revision_pinned"):
        legacy["model"].pop(key, None)
    with pytest.raises(IntegrityError, match="legacy v3 report is not evidence"):
        validate_report(legacy)
    validate_report(legacy, allow_legacy=True)
    path = tmp_path / "report.json"
    path.write_text(json.dumps(legacy), encoding="utf-8")
    with pytest.raises(IntegrityError):
        read_report(path)
    assert read_report(path, allow_legacy=True)["schema_version"] == 3


def test_grade_a_cannot_carry_a_blocking_waiver() -> None:
    with pytest.raises(IntegrityError, match="blocking waiver"):
        validate_report(_base(grade="A", waivers=["dirty_tree"]))


def test_grade_a_cannot_be_an_unsafe_run() -> None:
    report = _base()
    report["comparability"]["allow_unsafe"] = True
    report["comparability"]["sandbox"] = "none"
    report["evidence"]["safety"] = {"sandbox": "none", "allow_unsafe": True}
    with pytest.raises(IntegrityError, match="unsafe"):
        validate_report(report)


def _evidence(environment, legs, benchmarks=None, model=None) -> dict:
    return classify_evidence(
        model=model or {"revision_pinned": True},
        comparability={"sandbox": "docker", "allow_unsafe": False},
        legs=legs,
        benchmarks=benchmarks or {"enabled": []},
        environment=environment,
    )


def test_evidence_grades_are_derived_from_what_was_recorded() -> None:
    clean_env = {"git": {"commit": "c", "dirty": False}}
    live = {
        "toolcall": {"status": "ran", "instrument": "live"},
        "recovery": {"status": "ran", "instrument": "live"},
        "coding": {"status": "ran"},
    }
    assert _evidence(clean_env, live)["grade"] == "A"

    coding_off = dict(live, coding={"status": "not_run"})
    assert _evidence(clean_env, coding_off)["grade"] == "B"

    dirty = {"git": {"commit": "c", "dirty": True}}
    assert _evidence(dirty, live)["grade"] == "C"

    dead = dict(live, toolcall={"status": "ran", "instrument": "dead"})
    assert _evidence(clean_env, dead)["grade"] == "B"

    unpinned = _evidence(clean_env, live, model={"revision_pinned": False})
    assert unpinned["grade"] == "C"
    assert "unpinned_revision" in unpinned["waivers"]
