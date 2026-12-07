from __future__ import annotations

import json

from mbft.fixtures import RECOVERY_ROW_BUDGET_BYTES, lint_fixtures


def _write(tmp_path, name: str, rows: list[dict]) -> None:
    (tmp_path / f"{name}.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )


def test_recovery_row_over_budget_is_linted(tmp_path) -> None:
    (tmp_path / "tools.json").write_text("[]", encoding="utf-8")
    for name in ("toolcall", "notool", "instruct"):
        _write(tmp_path, name, [{"id": "x", "prompt": "hi"}])
    _write(
        tmp_path,
        "recovery",
        [{"id": "small", "messages": [{"role": "user", "content": "x"}]}],
    )
    assert lint_fixtures(tmp_path)["ok"] is True

    _write(
        tmp_path,
        "recovery",
        [
            {
                "id": "huge",
                "messages": [
                    {"role": "user", "content": "x" * (RECOVERY_ROW_BUDGET_BYTES + 1)}
                ],
            }
        ],
    )
    result = lint_fixtures(tmp_path)
    assert result["ok"] is False
    assert any("budget" in error for error in result["errors"])
    assert result["sizes"]["recovery"]["max"] > RECOVERY_ROW_BUDGET_BYTES
