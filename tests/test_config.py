from __future__ import annotations

import pytest

from mbft.config import load_eval_config
from mbft.errors import ConfigError


def _write(tmp_path, payload: str):
    path = tmp_path / "eval.yaml"
    path.write_text(payload, encoding="utf-8")
    return path


def test_sandbox_none_with_enabled_benchmark_is_refused(tmp_path) -> None:
    path = _write(
        tmp_path,
        "evaluation:\n"
        "  sandbox: none\n"
        "  allow_unsafe_execution: true\n",
    )
    with pytest.raises(ConfigError, match="sandbox none cannot run benchmarks"):
        load_eval_config(path)


def test_sandbox_none_without_unsafe_permission_is_refused(tmp_path) -> None:
    path = _write(
        tmp_path,
        "evaluation:\n"
        "  sandbox: none\n"
        "  benchmarks:\n"
        "    evalplus:\n"
        "      enabled: false\n"
        "    livecodebench:\n"
        "      enabled: false\n",
    )
    with pytest.raises(ConfigError, match="allow_unsafe_execution"):
        load_eval_config(path)


def test_kaggle_configs_are_valid_and_disable_benchmarks() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    for name in ("kaggle-real.yaml", "kaggle.yaml"):
        config = load_eval_config(root / "configs" / name)
        assert config["sandbox"] == "none"
        assert not any(
            settings.get("enabled") for settings in config["benchmarks"].values()
        )
