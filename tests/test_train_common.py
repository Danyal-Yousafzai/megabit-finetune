from __future__ import annotations

import argparse

from mbft import cli, train_cpt, train_sft
from mbft.errors import ConfigError
from mbft.train_common import (
    check_protocol_model,
    collate_rows,
    gradient_checkpointing_enabled,
    precision_flags,
    training_argument_kwargs,
)


def test_collate_pads_attention_mask_and_labels() -> None:
    batch = [
        {"input_ids": [1, 2, 3], "labels": [1, -100, 3]},
        {"input_ids": [4], "labels": [4]},
    ]
    rows = collate_rows(batch, pad_id=0)
    assert rows["input_ids"] == [[1, 2, 3], [4, 0, 0]]
    assert rows["attention_mask"] == [[1, 1, 1], [1, 0, 0]]
    assert rows["labels"] == [[1, -100, 3], [4, -100, -100]]
    assert [sum(mask) for mask in rows["attention_mask"]] == [3, 1]


def test_collate_rejects_length_mismatch() -> None:
    try:
        collate_rows([{"input_ids": [1, 2], "labels": [1]}], 0)
    except ValueError as exc:
        assert "length differ" in str(exc)
    else:
        raise AssertionError("mismatched labels must be rejected")


def test_training_arguments_keep_gradient_checkpointing() -> None:
    training = {
        "learning_rate": 2e-5,
        "epochs": 1,
        "batch_size": 1,
        "gradient_accumulation": 8,
        "seed": 0,
        "max_grad_norm": 1.0,
        "save_strategy": "no",
        "logging_steps": 50,
        "gradient_checkpointing": True,
    }
    kwargs = training_argument_kwargs(training, "torch.float16", "runs/x")
    assert kwargs["gradient_checkpointing"] is True
    assert kwargs["gradient_checkpointing_kwargs"] == {"use_reentrant": False}
    assert kwargs["fp16"] is True and kwargs["bf16"] is False
    assert gradient_checkpointing_enabled(training) is True
    assert gradient_checkpointing_enabled({"gradient_checkpointing": False}) is False
    assert precision_flags("bfloat16") == {"bf16": True, "fp16": False}


def test_protocol_model_must_match_the_trained_model() -> None:
    check_protocol_model({"id": "m"}, {"model_id": "m"})
    check_protocol_model({"id": "m"}, {})
    try:
        check_protocol_model({"id": "m"}, {"model_id": "other"})
    except ConfigError as exc:
        assert "does not match" in str(exc)
    else:
        raise AssertionError("a mismatched protocol model must be refused")


def test_cli_train_dispatch_really_imports_both_modules(monkeypatch) -> None:
    calls: list[tuple[str, list[str]]] = []

    def fake_sft(argv):
        calls.append(("sft", argv))
        return 0

    def fake_cpt(argv):
        calls.append(("cpt", argv))
        return 0

    monkeypatch.setattr(train_sft, "main", fake_sft)
    monkeypatch.setattr(train_cpt, "main", fake_cpt)
    args = argparse.Namespace(
        config="configs/sft.yaml",
        data=None,
        out=None,
        eval_report=None,
        fixtures=None,
        tools=None,
    )
    assert cli._train("train-sft", args) == 0
    assert cli._train("train-cpt", args) == 0
    assert calls == [
        ("sft", ["--config", "configs/sft.yaml"]),
        ("cpt", ["--config", "configs/sft.yaml"]),
    ]
