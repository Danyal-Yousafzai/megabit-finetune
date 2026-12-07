"""Pure helpers shared by the CPT and SFT training entry points.

They live outside the training scripts so they can be tested on a CPU-only
machine without importing torch or transformers.
"""

from __future__ import annotations

from typing import Any

from .errors import ConfigError


def check_protocol_model(model: dict[str, Any], protocol: dict[str, Any]) -> None:
    """The protocol's tokenizer identity must be the model being trained."""
    model_id = model.get("id")
    protocol_id = protocol.get("model_id")
    if protocol_id and model_id and protocol_id != model_id:
        raise ConfigError(
            f"protocol.model_id {protocol_id!r} does not match model.id {model_id!r}"
        )


def collate_rows(batch: list[dict], pad_id: int) -> dict[str, list[list[int]]]:
    """Right-pad input ids and labels, and pad the attention mask with zeros.

    The mask must have the batch's padded width. A ragged mask is rejected by
    torch, and a mask of all ones tells the model to attend to padding.
    """
    if not batch:
        raise ValueError("cannot collate an empty batch")
    if not isinstance(pad_id, int) or isinstance(pad_id, bool):
        raise ValueError("pad_id must be an integer token id")
    width = max(len(row["input_ids"]) for row in batch)
    ids: list[list[int]] = []
    masks: list[list[int]] = []
    labels: list[list[int]] = []
    for row in batch:
        input_ids = list(row["input_ids"])
        row_labels = list(row["labels"])
        if len(row_labels) != len(input_ids):
            raise ValueError(
                f"input_ids and labels length differ: {len(input_ids)} != {len(row_labels)}"
            )
        padding = width - len(input_ids)
        ids.append(input_ids + [pad_id] * padding)
        masks.append([1] * len(input_ids) + [0] * padding)
        labels.append(row_labels + [-100] * padding)
    return {"input_ids": ids, "attention_mask": masks, "labels": labels}


def gradient_checkpointing_enabled(training: dict[str, Any]) -> bool:
    return bool(training.get("gradient_checkpointing", True))


def precision_flags(dtype_name: str) -> dict[str, bool]:
    """Map a resolved torch dtype name to Trainer flags."""
    name = dtype_name.replace("torch.", "")
    return {
        "bf16": name == "bfloat16",
        "fp16": name == "float16",
    }


def training_argument_kwargs(
    training: dict[str, Any], dtype_name: str, output_dir: str
) -> dict[str, Any]:
    """The TrainingArguments values this repo pins, testable without torch."""
    flags = precision_flags(dtype_name)
    return {
        "output_dir": output_dir,
        "learning_rate": float(training["learning_rate"]),
        "num_train_epochs": int(training["epochs"]),
        "per_device_train_batch_size": int(training["batch_size"]),
        "gradient_accumulation_steps": int(training["gradient_accumulation"]),
        "seed": int(training["seed"]),
        "max_grad_norm": float(training["max_grad_norm"]),
        "save_strategy": training["save_strategy"],
        "logging_steps": int(training["logging_steps"]),
        "report_to": [],
        "bf16": flags["bf16"],
        "fp16": flags["fp16"],
        "gradient_checkpointing": gradient_checkpointing_enabled(training),
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
    }
