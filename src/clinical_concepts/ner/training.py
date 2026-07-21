"""Deterministic PyTorch training and exact-span evaluation for Phase 3 NER."""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from clinical_concepts.io import read_json, write_json
from clinical_concepts.ner.model_extractor import (
    ModelSpan,
    decode_model_window,
    merge_model_windows,
)
from clinical_concepts.ner.transformer_data import build_label_maps, iter_feature_dicts
from clinical_concepts.schema import ENTITY_TYPES
from clinical_concepts.transformers_compat import load_local_fast_tokenizer


PROTECTED_PATH_PARTS = frozenset(
    {
        "public_audit",
        "shadow_private",
        "shadow_compromised_v1",
        "manual_holdout_v1",
        "manual_holdout_review_v1",
    }
)


@dataclass(frozen=True, slots=True)
class ExactSpanMetrics:
    precision: float
    recall: float
    f1: float
    true_positive: int
    predicted: int
    gold: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "true_positive": self.true_positive,
            "predicted": self.predicted,
            "gold": self.gold,
        }


def _safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _exact_metrics(
    predicted: set[tuple[str, int, int, str]],
    gold: set[tuple[str, int, int, str]],
) -> ExactSpanMetrics:
    true_positive = len(predicted.intersection(gold))
    precision = _safe_divide(true_positive, len(predicted))
    recall = _safe_divide(true_positive, len(gold))
    f1 = _safe_divide(2 * precision * recall, precision + recall)
    return ExactSpanMetrics(
        precision=precision,
        recall=recall,
        f1=f1,
        true_positive=true_positive,
        predicted=len(predicted),
        gold=len(gold),
    )


def _validate_feature_path(path: str | Path) -> None:
    value = Path(path)
    protected = PROTECTED_PATH_PARTS.intersection(part.casefold() for part in value.parts)
    if protected:
        raise ValueError(f"refusing protected holdout/public/shadow features: {sorted(protected)}")


def load_features(
    path: str | Path,
    *,
    allowed_dataset_roles: frozenset[str],
) -> list[dict[str, Any]]:
    _validate_feature_path(path)
    features = list(iter_feature_dicts(path))
    if not features:
        raise ValueError(f"no transformer features found in {path}")
    required = {
        "document_id",
        "dataset_role",
        "window_index",
        "input_ids",
        "attention_mask",
        "labels",
        "offset_mapping",
    }
    for index, feature in enumerate(features):
        missing = sorted(required - set(feature))
        if missing:
            raise ValueError(f"feature {index} is missing fields {missing}")
        role = str(feature["dataset_role"])
        if role not in allowed_dataset_roles:
            raise ValueError(
                f"feature {index} has forbidden dataset_role {role!r}; "
                f"expected one of {sorted(allowed_dataset_roles)}"
            )
        lengths = {
            len(feature["input_ids"]),
            len(feature["attention_mask"]),
            len(feature["labels"]),
            len(feature["offset_mapping"]),
        }
        if len(lengths) != 1:
            raise ValueError(f"feature {index} has inconsistent sequence lengths")
    return features


class FeatureDataset:
    def __init__(self, features: Sequence[dict[str, Any]]) -> None:
        self.features = list(features)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.features[index]


class TokenClassificationCollator:
    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        if getattr(tokenizer, "padding_side", "right") != "right":
            raise ValueError("Phase 3 collator currently requires right padding")

    def __call__(self, features: Sequence[dict[str, Any]]) -> dict[str, Any]:
        import torch

        model_items: list[dict[str, list[int]]] = []
        labels: list[list[int]] = []
        for feature in features:
            item = {
                "input_ids": [int(value) for value in feature["input_ids"]],
                "attention_mask": [int(value) for value in feature["attention_mask"]],
            }
            token_type_ids = feature.get("token_type_ids")
            if token_type_ids is not None:
                item["token_type_ids"] = [int(value) for value in token_type_ids]
            model_items.append(item)
            labels.append([int(value) for value in feature["labels"]])
        batch = self.tokenizer.pad(model_items, padding=True, return_tensors="pt")
        sequence_length = int(batch["input_ids"].shape[1])
        batch["labels"] = torch.tensor(
            [values + [-100] * (sequence_length - len(values)) for values in labels],
            dtype=torch.long,
        )
        return batch


def set_training_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(True, warn_only=True)


def build_entity_type_class_weights(
    features: Sequence[dict[str, Any]],
    *,
    id2label: dict[int, str],
    outside_weight: float = 0.5,
    minimum_entity_weight: float = 0.75,
    maximum_entity_weight: float = 2.5,
) -> tuple[list[float], dict[str, Any]]:
    """Build conservative train-only weights without amplifying rare BILOU tags."""

    if not 0 < outside_weight <= 1:
        raise ValueError("outside_weight must satisfy 0 < value <= 1")
    if not 0 < minimum_entity_weight <= maximum_entity_weight:
        raise ValueError("entity weight bounds must satisfy 0 < minimum <= maximum")
    label_counts: Counter[int] = Counter()
    for feature in features:
        label_counts.update(int(value) for value in feature["labels"] if int(value) != -100)

    type_counts: Counter[str] = Counter()
    for label_id, count in label_counts.items():
        label = id2label[label_id]
        if label == "O":
            continue
        _, entity_type = label.split("-", 1)
        type_counts[entity_type] += count
    if not type_counts or any(count <= 0 for count in type_counts.values()):
        raise ValueError("training features do not contain usable entity labels")

    sorted_counts = sorted(type_counts.values())
    middle = len(sorted_counts) // 2
    if len(sorted_counts) % 2:
        median_count = float(sorted_counts[middle])
    else:
        median_count = (sorted_counts[middle - 1] + sorted_counts[middle]) / 2
    type_weights = {
        entity_type: min(
            maximum_entity_weight,
            max(minimum_entity_weight, math.sqrt(median_count / count)),
        )
        for entity_type, count in type_counts.items()
    }
    for entity_type in ENTITY_TYPES:
        type_weights.setdefault(entity_type, maximum_entity_weight)
    weights: list[float] = []
    for label_id in range(len(id2label)):
        label = id2label[label_id]
        if label == "O":
            weights.append(float(outside_weight))
        else:
            _, entity_type = label.split("-", 1)
            weights.append(float(type_weights[entity_type]))
    statistics = {
        "source": "train_features_only",
        "active_token_count": sum(label_counts.values()),
        "label_counts": {
            id2label[label_id]: label_counts.get(label_id, 0)
            for label_id in range(len(id2label))
        },
        "entity_type_token_counts": {
            entity_type: type_counts.get(entity_type, 0)
            for entity_type in sorted(ENTITY_TYPES)
        },
        "median_entity_type_token_count": median_count,
        "outside_weight": outside_weight,
        "minimum_entity_weight": minimum_entity_weight,
        "maximum_entity_weight": maximum_entity_weight,
        "entity_type_weights": dict(sorted(type_weights.items())),
        "label_weights": {
            id2label[label_id]: weight for label_id, weight in enumerate(weights)
        },
    }
    return weights, statistics


def _device_from_config(name: str) -> Any:
    import torch

    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return torch.device(name)


def evaluate_token_classifier(
    model: Any,
    features: Sequence[dict[str, Any]],
    tokenizer: Any,
    *,
    id2label: dict[int, str],
    batch_size: int,
    device: Any,
) -> dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader

    loader = DataLoader(
        FeatureDataset(features),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=TokenClassificationCollator(tokenizer),
    )
    model.eval()
    losses: list[float] = []
    active_correct = 0
    active_total = 0
    predicted_by_document: dict[str, list[ModelSpan]] = defaultdict(list)
    gold_by_document: dict[str, list[ModelSpan]] = defaultdict(list)
    feature_cursor = 0
    with torch.no_grad():
        for batch in loader:
            batch_size_actual = int(batch["input_ids"].shape[0])
            current_features = features[feature_cursor : feature_cursor + batch_size_actual]
            feature_cursor += batch_size_actual
            moved = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**moved)
            losses.append(float(outputs.loss.item()))
            probabilities = torch.softmax(outputs.logits, dim=-1)
            confidences, predictions = probabilities.max(dim=-1)
            labels = moved["labels"]
            active = labels != -100
            active_correct += int(((predictions == labels) & active).sum().item())
            active_total += int(active.sum().item())

            for row_index, feature in enumerate(current_features):
                length = len(feature["input_ids"])
                offsets = feature["offset_mapping"]
                gold_tags: list[str | None] = []
                predicted_tags: list[str | None] = []
                predicted_scores: list[float] = []
                for token_index in range(length):
                    gold_id = int(feature["labels"][token_index])
                    if gold_id == -100:
                        gold_tags.append(None)
                        predicted_tags.append(None)
                        predicted_scores.append(1.0)
                    else:
                        gold_tags.append(id2label[gold_id])
                        predicted_id = int(predictions[row_index, token_index].item())
                        predicted_tags.append(id2label[predicted_id])
                        predicted_scores.append(
                            float(confidences[row_index, token_index].item())
                        )
                document_id = str(feature["document_id"])
                gold_by_document[document_id].extend(
                    decode_model_window(
                        offsets,
                        gold_tags,
                        [1.0] * length,
                    )
                )
                predicted_by_document[document_id].extend(
                    decode_model_window(
                        offsets,
                        predicted_tags,
                        predicted_scores,
                    )
                )

    predicted_set: set[tuple[str, int, int, str]] = set()
    gold_set: set[tuple[str, int, int, str]] = set()
    for document_id, spans in predicted_by_document.items():
        predicted_set.update(
            (document_id, span.start, span.end, span.type)
            for span in merge_model_windows(spans)
        )
    for document_id, spans in gold_by_document.items():
        gold_set.update(
            (document_id, span.start, span.end, span.type)
            for span in merge_model_windows(spans)
        )

    aggregate = _exact_metrics(predicted_set, gold_set)
    per_type: dict[str, dict[str, float | int]] = {}
    for entity_type in sorted(ENTITY_TYPES):
        predicted_type = {item for item in predicted_set if item[3] == entity_type}
        gold_type = {item for item in gold_set if item[3] == entity_type}
        per_type[entity_type] = _exact_metrics(predicted_type, gold_type).to_dict()
    return {
        "loss": sum(losses) / len(losses) if losses else 0.0,
        "token_accuracy": _safe_divide(active_correct, active_total),
        "active_token_count": active_total,
        "exact_span": aggregate.to_dict(),
        "per_type": per_type,
    }


def train_token_classifier(
    config: dict[str, Any],
    *,
    max_train_steps: int | None = None,
) -> dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader
    from transformers import (
        AutoModelForTokenClassification,
        get_linear_schedule_with_warmup,
    )

    seed = int(config["seed"])
    set_training_seed(seed)
    device = _device_from_config(str(config.get("device", "auto")))
    train_dataset_roles = frozenset(
        str(role) for role in config.get("train_dataset_roles", ["synthetic_train"])
    )
    dev_dataset_roles = frozenset(
        str(role) for role in config.get("dev_dataset_roles", ["independent_dev"])
    )
    if not train_dataset_roles or not dev_dataset_roles:
        raise ValueError("train/dev dataset role lists must not be empty")
    train_features = load_features(
        config["train_features"],
        allowed_dataset_roles=train_dataset_roles,
    )
    dev_features = load_features(
        config["dev_features"],
        allowed_dataset_roles=dev_dataset_roles,
    )
    base_model_dir = Path(config["base_model_dir"])
    tokenizer = load_local_fast_tokenizer(base_model_dir)
    if not tokenizer.is_fast:
        raise ValueError("base model tokenizer must be fast")
    label2id, id2label = build_label_maps()
    model = AutoModelForTokenClassification.from_pretrained(
        base_model_dir,
        num_labels=len(label2id),
        label2id=label2id,
        id2label=id2label,
        ignore_mismatched_sizes=True,
        local_files_only=True,
    )
    model.to(device)

    loss_type = str(config.get("loss_type", "cross_entropy"))
    if loss_type not in {"cross_entropy", "entity_type_weighted_cross_entropy"}:
        raise ValueError(f"unsupported NER loss_type: {loss_type!r}")
    class_weights_tensor = None
    class_weight_statistics: dict[str, Any] | None = None
    if loss_type == "entity_type_weighted_cross_entropy":
        class_weights, class_weight_statistics = build_entity_type_class_weights(
            train_features,
            id2label=id2label,
            outside_weight=float(config.get("outside_class_weight", 0.5)),
            minimum_entity_weight=float(config.get("minimum_entity_class_weight", 0.75)),
            maximum_entity_weight=float(config.get("maximum_entity_class_weight", 2.5)),
        )
        class_weights_tensor = torch.tensor(
            class_weights,
            dtype=torch.float32,
            device=device,
        )
    label_smoothing = float(config.get("label_smoothing", 0.0))
    if not 0 <= label_smoothing < 1:
        raise ValueError("label_smoothing must satisfy 0 <= value < 1")

    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        FeatureDataset(train_features),
        batch_size=int(config["train_batch_size"]),
        shuffle=True,
        generator=generator,
        collate_fn=TokenClassificationCollator(tokenizer),
    )
    gradient_accumulation = int(config["gradient_accumulation_steps"])
    epochs = int(config["epochs"])
    updates_per_epoch = math.ceil(len(train_loader) / gradient_accumulation)
    total_updates = epochs * updates_per_epoch
    if max_train_steps is not None:
        if max_train_steps < 1:
            raise ValueError("max_train_steps must be positive")
        total_updates = min(total_updates, max_train_steps)
    warmup_steps = int(total_updates * float(config["warmup_ratio"]))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_updates,
    )

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    best_f1 = -1.0
    best_epoch = 0
    patience = 0
    optimizer_steps = 0
    stop_training = False
    optimizer.zero_grad(set_to_none=True)
    for epoch_index in range(epochs):
        model.train()
        epoch_losses: list[float] = []
        for batch_index, batch in enumerate(train_loader):
            moved = {key: value.to(device) for key, value in batch.items()}
            labels = moved.pop("labels")
            outputs = model(**moved)
            training_loss = torch.nn.functional.cross_entropy(
                outputs.logits.reshape(-1, len(label2id)),
                labels.reshape(-1),
                weight=class_weights_tensor,
                ignore_index=-100,
                label_smoothing=label_smoothing,
            )
            loss = training_loss / gradient_accumulation
            loss.backward()
            epoch_losses.append(float(training_loss.item()))
            is_last_batch = batch_index + 1 == len(train_loader)
            if (batch_index + 1) % gradient_accumulation == 0 or is_last_batch:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(config["gradient_clip_norm"])
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
                if max_train_steps is not None and optimizer_steps >= max_train_steps:
                    stop_training = True
                    break

        dev_metrics = evaluate_token_classifier(
            model,
            dev_features,
            tokenizer,
            id2label=id2label,
            batch_size=int(config["eval_batch_size"]),
            device=device,
        )
        epoch_record = {
            "epoch": epoch_index + 1,
            "optimizer_steps": optimizer_steps,
            "train_loss": sum(epoch_losses) / len(epoch_losses) if epoch_losses else 0.0,
            "dev": dev_metrics,
        }
        history.append(epoch_record)
        current_f1 = float(dev_metrics["exact_span"]["f1"])
        if current_f1 > best_f1:
            best_f1 = current_f1
            best_epoch = epoch_index + 1
            patience = 0
            model.save_pretrained(output_dir, safe_serialization=True)
            tokenizer.save_pretrained(output_dir)
        else:
            patience += 1
        if patience >= int(config["early_stopping_patience"]):
            stop_training = True
        if stop_training:
            break

    base_manifest_path = base_model_dir / "download_manifest.json"
    base_manifest = read_json(base_manifest_path) if base_manifest_path.is_file() else None
    metadata = {
        "metadata_version": 1,
        "experiment_name": config["experiment_name"],
        "tagging_scheme": config["tagging_scheme"],
        "max_length": int(config["max_length"]),
        "stride": int(config["stride"]),
        "minimum_span_confidence": float(config["minimum_span_confidence"]),
        "label2id": label2id,
        "id2label": {str(key): value for key, value in id2label.items()},
        "seed": seed,
        "device": str(device),
        "torch_version": torch.__version__,
        "training_config": config,
        "train_dataset_roles": sorted(train_dataset_roles),
        "dev_dataset_roles": sorted(dev_dataset_roles),
        "max_train_steps_override": max_train_steps,
        "train_feature_count": len(train_features),
        "dev_feature_count": len(dev_features),
        "optimizer_steps": optimizer_steps,
        "loss_type": loss_type,
        "label_smoothing": label_smoothing,
        "class_weight_statistics": class_weight_statistics,
        "best_epoch": best_epoch,
        "best_exact_span_f1": best_f1,
        "history": history,
        "base_model_manifest": base_manifest,
    }
    write_json(output_dir / "ner_metadata.json", metadata)
    return metadata


def load_training_config(path: str | Path) -> dict[str, Any]:
    value = read_json(path)
    if not isinstance(value, dict):
        raise ValueError("training config must be one JSON object")
    required = {
        "experiment_name",
        "base_model_dir",
        "train_features",
        "dev_features",
        "output_dir",
        "tagging_scheme",
        "max_length",
        "stride",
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
        "minimum_span_confidence",
        "device",
    }
    missing = sorted(required - set(value))
    if missing:
        raise ValueError(f"training config is missing fields: {missing}")
    return value
