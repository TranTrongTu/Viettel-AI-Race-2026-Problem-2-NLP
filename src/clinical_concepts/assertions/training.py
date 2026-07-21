"""Deterministic training and calibration for Phase 4 assertion classification."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

from clinical_concepts.assertions.classifier import (
    AssertionCollator,
    AssertionDataset,
    calibrate_assertion_thresholds,
    evaluate_assertion_probabilities,
    load_assertion_samples,
    stratified_sample,
)
from clinical_concepts.assertions.dataset import ENTITY_END_MARKER, ENTITY_START_MARKER
from clinical_concepts.assertions.rules import ASSERTION_ORDER
from clinical_concepts.io import read_json, write_json
from clinical_concepts.ner.training import set_training_seed
from clinical_concepts.transformers_compat import load_local_fast_tokenizer


def _device_from_config(name: str) -> Any:
    import torch

    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return torch.device(name)


def _freeze_encoder(model: Any, *, freeze_embeddings: bool, freeze_layers: int) -> int:
    base_model = model.base_model
    frozen_parameters = 0
    if freeze_embeddings:
        for parameter in base_model.embeddings.parameters():
            parameter.requires_grad = False
            frozen_parameters += parameter.numel()
    layers = getattr(getattr(base_model, "transformer", None), "layer", None)
    if layers is None:
        if freeze_layers:
            raise ValueError("configured encoder layer freezing is unsupported by this model")
        return frozen_parameters
    if not 0 <= freeze_layers <= len(layers):
        raise ValueError(f"freeze_encoder_layers must be between 0 and {len(layers)}")
    for layer in layers[:freeze_layers]:
        for parameter in layer.parameters():
            parameter.requires_grad = False
            frozen_parameters += parameter.numel()
    return frozen_parameters


def _positive_weights(samples: Sequence[dict[str, Any]], *, cap: float) -> list[float]:
    if cap < 1.0:
        raise ValueError("positive weight cap must be at least one")
    weights: list[float] = []
    for label_index in range(len(ASSERTION_ORDER)):
        positives = sum(int(sample["labels"][label_index]) for sample in samples)
        negatives = len(samples) - positives
        if positives == 0:
            raise ValueError(f"training data has no positive examples for {ASSERTION_ORDER[label_index]}")
        weights.append(min(cap, max(1.0, negatives / positives)))
    return weights


def _load_training_sources(config: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sources = config["train_sources"]
    if not isinstance(sources, list) or not sources:
        raise ValueError("train_sources must be a non-empty list")
    selected: list[dict[str, Any]] = []
    source_report: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seed = int(config["seed"])
    for source_index, source in enumerate(sources):
        if not isinstance(source, dict) or "path" not in source:
            raise ValueError("each train source requires a path")
        dataset_role = str(source.get("dataset_role", "synthetic_train"))
        loaded = load_assertion_samples(
            source["path"],
            allowed_dataset_roles=frozenset({dataset_role}),
        )
        maximum = source.get("max_samples")
        subset = stratified_sample(
            loaded,
            maximum=None if maximum is None else int(maximum),
            seed=seed + source_index * 1009,
        )
        duplicates = sorted(str(sample["sample_id"]) for sample in subset if sample["sample_id"] in seen_ids)
        if duplicates:
            raise ValueError(f"duplicate sample ids across sources: {duplicates[:3]}")
        seen_ids.update(str(sample["sample_id"]) for sample in subset)
        selected.extend(subset)
        source_report.append(
            {
                "path": str(Path(source["path"])).replace("\\", "/"),
                "available": len(loaded),
                "selected": len(subset),
                "dataset_role": dataset_role,
            }
        )
    return selected, source_report


def collect_probabilities(
    model: Any,
    samples: Sequence[dict[str, Any]],
    collator: AssertionCollator,
    *,
    batch_size: int,
    device: Any,
) -> tuple[list[list[float]], list[list[int]], float]:
    import torch
    from torch.utils.data import DataLoader

    loader = DataLoader(
        AssertionDataset(samples),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
    )
    model.eval()
    probabilities: list[list[float]] = []
    labels: list[list[int]] = []
    losses: list[float] = []
    loss_function = torch.nn.BCEWithLogitsLoss()
    with torch.no_grad():
        for batch in loader:
            target = batch.pop("labels").to(device)
            model_inputs = {key: value.to(device) for key, value in batch.items()}
            logits = model(**model_inputs).logits
            losses.append(float(loss_function(logits, target).item()))
            probabilities.extend(torch.sigmoid(logits).cpu().tolist())
            labels.extend(target.to(dtype=torch.int64).cpu().tolist())
    return probabilities, labels, sum(losses) / len(losses) if losses else 0.0


def validate_collator_markers(
    samples: Sequence[dict[str, Any]],
    collator: AssertionCollator,
    *,
    batch_size: int = 128,
) -> None:
    """Fail before training if any serialized context truncates its entity markers."""

    for start in range(0, len(samples), batch_size):
        collator(samples[start : start + batch_size])


def train_assertion_classifier(
    config: dict[str, Any],
    *,
    max_train_steps: int | None = None,
) -> dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader
    from transformers import (
        AutoModelForSequenceClassification,
        get_linear_schedule_with_warmup,
    )

    seed = int(config["seed"])
    set_training_seed(seed)
    device = _device_from_config(str(config.get("device", "auto")))
    train_samples, source_report = _load_training_sources(config)
    dev_samples = load_assertion_samples(
        config["dev_samples"],
        allowed_dataset_roles=frozenset(
            {str(config.get("dev_dataset_role", "independent_dev"))}
        ),
    )
    initial_model_dir = Path(config["initial_model_dir"])
    tokenizer = load_local_fast_tokenizer(initial_model_dir)
    if not tokenizer.is_fast:
        raise ValueError("assertion classifier requires a fast tokenizer")
    tokenizer.add_special_tokens(
        {"additional_special_tokens": [ENTITY_START_MARKER, ENTITY_END_MARKER]}
    )
    label2id = {label: index for index, label in enumerate(ASSERTION_ORDER)}
    id2label = {index: label for label, index in label2id.items()}
    model = AutoModelForSequenceClassification.from_pretrained(
        initial_model_dir,
        num_labels=len(ASSERTION_ORDER),
        label2id=label2id,
        id2label=id2label,
        problem_type="multi_label_classification",
        ignore_mismatched_sizes=True,
        local_files_only=True,
    )
    model.resize_token_embeddings(len(tokenizer))
    frozen_parameter_count = _freeze_encoder(
        model,
        freeze_embeddings=bool(config["freeze_embeddings"]),
        freeze_layers=int(config["freeze_encoder_layers"]),
    )
    model.to(device)
    collator = AssertionCollator(tokenizer, max_length=int(config["max_length"]))
    validate_collator_markers(train_samples, collator)
    validate_collator_markers(dev_samples, collator)
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        AssertionDataset(train_samples),
        batch_size=int(config["train_batch_size"]),
        shuffle=True,
        generator=generator,
        collate_fn=collator,
    )
    gradient_accumulation = int(config["gradient_accumulation_steps"])
    if gradient_accumulation < 1:
        raise ValueError("gradient_accumulation_steps must be positive")
    epochs = int(config["epochs"])
    updates_per_epoch = math.ceil(len(train_loader) / gradient_accumulation)
    total_updates = epochs * updates_per_epoch
    if max_train_steps is not None:
        if max_train_steps < 1:
            raise ValueError("max_train_steps must be positive")
        total_updates = min(total_updates, max_train_steps)
    warmup_steps = int(total_updates * float(config["warmup_ratio"]))
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_updates,
    )
    positive_weights = _positive_weights(
        train_samples,
        cap=float(config["positive_weight_cap"]),
    )
    loss_function = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(positive_weights, dtype=torch.float32, device=device)
    )
    threshold_grid = [float(value) for value in config["threshold_grid"]]
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    best_jaccard = -1.0
    best_macro_f1 = -1.0
    best_epoch = 0
    best_thresholds: tuple[float, ...] | None = None
    best_metrics: dict[str, Any] | None = None
    patience = 0
    optimizer_steps = 0
    stop_training = False
    optimizer.zero_grad(set_to_none=True)
    for epoch_index in range(epochs):
        model.train()
        epoch_losses: list[float] = []
        for batch_index, batch in enumerate(train_loader):
            target = batch.pop("labels").to(device)
            model_inputs = {key: value.to(device) for key, value in batch.items()}
            logits = model(**model_inputs).logits
            raw_loss = loss_function(logits, target)
            (raw_loss / gradient_accumulation).backward()
            epoch_losses.append(float(raw_loss.item()))
            is_last_batch = batch_index + 1 == len(train_loader)
            if (batch_index + 1) % gradient_accumulation == 0 or is_last_batch:
                torch.nn.utils.clip_grad_norm_(
                    trainable_parameters,
                    float(config["gradient_clip_norm"]),
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
                if max_train_steps is not None and optimizer_steps >= max_train_steps:
                    stop_training = True
                    break

        probabilities, labels, dev_loss = collect_probabilities(
            model,
            dev_samples,
            collator,
            batch_size=int(config["eval_batch_size"]),
            device=device,
        )
        thresholds, metrics = calibrate_assertion_thresholds(
            probabilities,
            labels,
            grid=threshold_grid,
        )
        metrics["loss"] = dev_loss
        record = {
            "epoch": epoch_index + 1,
            "optimizer_steps": optimizer_steps,
            "train_loss": sum(epoch_losses) / len(epoch_losses) if epoch_losses else 0.0,
            "dev": metrics,
        }
        history.append(record)
        print(
            f"epoch={epoch_index + 1} train_loss={record['train_loss']:.6f} "
            f"dev_loss={dev_loss:.6f} "
            f"dev_jaccard={metrics['mean_jaccard']:.6f} "
            f"dev_macro_f1={metrics['macro_f1']:.6f}",
            flush=True,
        )
        current_key = (float(metrics["mean_jaccard"]), float(metrics["macro_f1"]))
        best_key = (best_jaccard, best_macro_f1)
        if current_key > best_key:
            best_jaccard, best_macro_f1 = current_key
            best_epoch = epoch_index + 1
            best_thresholds = thresholds
            best_metrics = metrics
            patience = 0
            model.save_pretrained(output_dir, safe_serialization=True)
            tokenizer.save_pretrained(output_dir)
        else:
            patience += 1
        if patience >= int(config["early_stopping_patience"]):
            stop_training = True
        if stop_training:
            break

    if best_thresholds is None or best_metrics is None:
        raise RuntimeError("assertion training did not produce a checkpoint")
    metadata = {
        "metadata_version": 1,
        "experiment_name": config["experiment_name"],
        "assertion_order": list(ASSERTION_ORDER),
        "applicable_entity_types": sorted(
            {str(sample["entity_type"]) for sample in train_samples}
        ),
        "label2id": label2id,
        "id2label": {str(key): value for key, value in id2label.items()},
        "max_length": int(config["max_length"]),
        "left_chars": int(config["left_chars"]),
        "right_chars": int(config["right_chars"]),
        "selected_thresholds": dict(zip(ASSERTION_ORDER, best_thresholds)),
        "seed": seed,
        "device": str(device),
        "torch_version": torch.__version__,
        "training_config": config,
        "max_train_steps_override": max_train_steps,
        "train_source_report": source_report,
        "train_sample_count": len(train_samples),
        "dev_sample_count": len(dev_samples),
        "positive_weights": dict(zip(ASSERTION_ORDER, positive_weights)),
        "frozen_parameter_count": frozen_parameter_count,
        "trainable_parameter_count": sum(parameter.numel() for parameter in trainable_parameters),
        "optimizer_steps": optimizer_steps,
        "best_epoch": best_epoch,
        "best_dev_metrics": best_metrics,
        "history": history,
    }
    write_json(output_dir / "assertion_metadata.json", metadata)
    return metadata


def load_assertion_training_config(path: str | Path) -> dict[str, Any]:
    value = read_json(path)
    if not isinstance(value, dict):
        raise ValueError("assertion training config must be one JSON object")
    required = {
        "experiment_name",
        "initial_model_dir",
        "train_sources",
        "dev_samples",
        "output_dir",
        "max_length",
        "left_chars",
        "right_chars",
        "seed",
        "epochs",
        "train_batch_size",
        "eval_batch_size",
        "gradient_accumulation_steps",
        "learning_rate",
        "weight_decay",
        "warmup_ratio",
        "gradient_clip_norm",
        "early_stopping_patience",
        "positive_weight_cap",
        "threshold_grid",
        "freeze_embeddings",
        "freeze_encoder_layers",
        "device",
    }
    missing = sorted(required - set(value))
    if missing:
        raise ValueError(f"assertion training config is missing fields: {missing}")
    if min(int(value["left_chars"]), int(value["right_chars"])) < 0:
        raise ValueError("training config context windows must be non-negative")
    return value
