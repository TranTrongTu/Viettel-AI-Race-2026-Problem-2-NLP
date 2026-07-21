"""Offline multi-label assertion classifier and calibrated metrics."""

from __future__ import annotations

import itertools
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from clinical_concepts.assertions.dataset import (
    ALLOWED_DATASET_ROLES,
    ENTITY_END_MARKER,
    ENTITY_START_MARKER,
    PROTECTED_PATH_PARTS,
    iter_assertion_samples,
    render_entity_context,
)
from clinical_concepts.assertions.rules import ASSERTION_ORDER
from clinical_concepts.io import read_json
from clinical_concepts.schema import (
    DIAGNOSIS,
    ENTITY_TYPES,
    MEDICATION,
    SYMPTOM,
    ASSERTION_ENTITY_TYPES,
    InternalSpan,
)
from clinical_concepts.transformers_compat import load_local_fast_tokenizer


def _safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _validate_sample_path(path: str | Path) -> None:
    value = Path(path)
    protected = PROTECTED_PATH_PARTS.intersection(part.casefold() for part in value.parts)
    if protected:
        raise ValueError(f"refusing protected assertion samples: {sorted(protected)}")


def load_assertion_samples(
    path: str | Path,
    *,
    allowed_dataset_roles: frozenset[str],
) -> list[dict[str, Any]]:
    _validate_sample_path(path)
    samples = list(iter_assertion_samples(path))
    if not samples:
        raise ValueError(f"no assertion samples found in {path}")
    required = {
        "sample_id",
        "dataset_role",
        "entity_type",
        "context",
        "assertions",
        "labels",
    }
    seen_ids: set[str] = set()
    for index, sample in enumerate(samples):
        missing = sorted(required - set(sample))
        if missing:
            raise ValueError(f"assertion sample {index} is missing fields {missing}")
        sample_id = str(sample["sample_id"])
        if sample_id in seen_ids:
            raise ValueError(f"duplicate assertion sample_id {sample_id!r}")
        seen_ids.add(sample_id)
        role = str(sample["dataset_role"])
        if role not in allowed_dataset_roles or role not in ALLOWED_DATASET_ROLES:
            raise ValueError(
                f"sample {sample_id} has forbidden dataset_role {role!r}; "
                f"expected one of {sorted(allowed_dataset_roles)}"
            )
        allowed_entity_types = (
            ENTITY_TYPES if role in {"official_train", "official_dev"} else ASSERTION_ENTITY_TYPES
        )
        if str(sample["entity_type"]) not in allowed_entity_types:
            raise ValueError(f"sample {sample_id} has unsupported entity type")
        context = str(sample["context"])
        if context.count(ENTITY_START_MARKER) != 1 or context.count(ENTITY_END_MARKER) != 1:
            raise ValueError(f"sample {sample_id} must contain exactly one entity marker pair")
        labels = sample["labels"]
        if not isinstance(labels, list) or len(labels) != len(ASSERTION_ORDER):
            raise ValueError(f"sample {sample_id} requires {len(ASSERTION_ORDER)} labels")
        if any(value not in (0, 1) for value in labels):
            raise ValueError(f"sample {sample_id} labels must be binary")
    return samples


def stratified_sample(
    samples: Sequence[dict[str, Any]],
    *,
    maximum: int | None,
    seed: int,
) -> list[dict[str, Any]]:
    """Cap a source while retaining every available assertion combination."""

    if maximum is None or maximum >= len(samples):
        return list(samples)
    if maximum < 1:
        raise ValueError("maximum assertion samples must be positive")
    groups: dict[tuple[int, ...], list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        groups[tuple(int(value) for value in sample["labels"])].append(sample)
    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    selected: list[dict[str, Any]] = []
    ordered_keys = sorted(groups)
    cursor = 0
    while len(selected) < maximum:
        made_progress = False
        for key in ordered_keys:
            group = groups[key]
            if cursor < len(group):
                selected.append(group[cursor])
                made_progress = True
                if len(selected) == maximum:
                    break
        if not made_progress:
            break
        cursor += 1
    rng.shuffle(selected)
    return selected


class AssertionDataset:
    def __init__(self, samples: Sequence[dict[str, Any]]) -> None:
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.samples[index]


class AssertionCollator:
    """Tokenize entity-centered contexts and reject truncated entity markers."""

    def __init__(self, tokenizer: Any, *, max_length: int) -> None:
        self.tokenizer = tokenizer
        self.max_length = int(max_length)
        if self.max_length < 16:
            raise ValueError("max_length is too small for assertion contexts")
        self.start_marker_id = tokenizer.convert_tokens_to_ids(ENTITY_START_MARKER)
        self.end_marker_id = tokenizer.convert_tokens_to_ids(ENTITY_END_MARKER)
        if self.start_marker_id == tokenizer.unk_token_id:
            raise ValueError("entity start marker is not registered with tokenizer")
        if self.end_marker_id == tokenizer.unk_token_id:
            raise ValueError("entity end marker is not registered with tokenizer")

    def __call__(self, samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
        import torch

        encoded = self.tokenizer(
            [str(sample["context"]) for sample in samples],
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        )
        for row_index, token_ids in enumerate(encoded["input_ids"].tolist()):
            if token_ids.count(self.start_marker_id) != 1 or token_ids.count(self.end_marker_id) != 1:
                sample_id = samples[row_index].get("sample_id", row_index)
                raise ValueError(f"entity markers were truncated for assertion sample {sample_id}")
        encoded["labels"] = torch.tensor(
            [[float(value) for value in sample["labels"]] for sample in samples],
            dtype=torch.float32,
        )
        return encoded


def evaluate_assertion_probabilities(
    probabilities: Sequence[Sequence[float]],
    labels: Sequence[Sequence[int]],
    thresholds: Sequence[float],
) -> dict[str, Any]:
    if len(probabilities) != len(labels):
        raise ValueError("probability and label row counts differ")
    if len(thresholds) != len(ASSERTION_ORDER):
        raise ValueError("one threshold is required per assertion label")
    per_label: dict[str, dict[str, float | int]] = {}
    micro_tp = micro_fp = micro_fn = 0
    exact_matches = 0
    jaccard_total = 0.0
    predicted_rows: list[tuple[int, ...]] = []
    gold_rows: list[tuple[int, ...]] = []
    for row_index, (probability_row, label_row) in enumerate(zip(probabilities, labels)):
        if len(probability_row) != len(ASSERTION_ORDER) or len(label_row) != len(ASSERTION_ORDER):
            raise ValueError(f"assertion row {row_index} has an invalid width")
        predicted = tuple(
            int(float(probability) >= float(threshold))
            for probability, threshold in zip(probability_row, thresholds)
        )
        gold = tuple(int(value) for value in label_row)
        predicted_rows.append(predicted)
        gold_rows.append(gold)
        if predicted == gold:
            exact_matches += 1
        predicted_set = {index for index, value in enumerate(predicted) if value}
        gold_set = {index for index, value in enumerate(gold) if value}
        union = predicted_set | gold_set
        jaccard_total += len(predicted_set & gold_set) / len(union) if union else 1.0

    f1_values: list[float] = []
    for label_index, label in enumerate(ASSERTION_ORDER):
        tp = sum(
            int(predicted[label_index] == 1 and gold[label_index] == 1)
            for predicted, gold in zip(predicted_rows, gold_rows)
        )
        fp = sum(
            int(predicted[label_index] == 1 and gold[label_index] == 0)
            for predicted, gold in zip(predicted_rows, gold_rows)
        )
        fn = sum(
            int(predicted[label_index] == 0 and gold[label_index] == 1)
            for predicted, gold in zip(predicted_rows, gold_rows)
        )
        precision = _safe_divide(tp, tp + fp)
        recall = _safe_divide(tp, tp + fn)
        f1 = _safe_divide(2 * precision * recall, precision + recall)
        f1_values.append(f1)
        micro_tp += tp
        micro_fp += fp
        micro_fn += fn
        per_label[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "support": tp + fn,
        }
    micro_precision = _safe_divide(micro_tp, micro_tp + micro_fp)
    micro_recall = _safe_divide(micro_tp, micro_tp + micro_fn)
    return {
        "sample_count": len(labels),
        "thresholds": {
            label: float(threshold) for label, threshold in zip(ASSERTION_ORDER, thresholds)
        },
        "mean_jaccard": _safe_divide(jaccard_total, len(labels)),
        "exact_set_accuracy": _safe_divide(exact_matches, len(labels)),
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "micro_f1": _safe_divide(
            2 * micro_precision * micro_recall,
            micro_precision + micro_recall,
        ),
        "macro_f1": _safe_divide(sum(f1_values), len(f1_values)),
        "per_label": per_label,
    }


def calibrate_assertion_thresholds(
    probabilities: Sequence[Sequence[float]],
    labels: Sequence[Sequence[int]],
    *,
    grid: Sequence[float],
) -> tuple[tuple[float, ...], dict[str, Any]]:
    values = tuple(sorted({float(value) for value in grid}))
    if not values or any(not 0.0 < value < 1.0 for value in values):
        raise ValueError("threshold grid values must be between zero and one")
    best_thresholds: tuple[float, ...] | None = None
    best_metrics: dict[str, Any] | None = None
    best_key: tuple[float, ...] | None = None
    for candidate in itertools.product(values, repeat=len(ASSERTION_ORDER)):
        metrics = evaluate_assertion_probabilities(probabilities, labels, candidate)
        key = (
            float(metrics["mean_jaccard"]),
            float(metrics["macro_f1"]),
            float(metrics["exact_set_accuracy"]),
            -sum(abs(value - 0.5) for value in candidate),
            *(-value for value in candidate),
        )
        if best_key is None or key > best_key:
            best_key = key
            best_thresholds = tuple(float(value) for value in candidate)
            best_metrics = metrics
    assert best_thresholds is not None and best_metrics is not None
    return best_thresholds, best_metrics


@dataclass(frozen=True, slots=True)
class AssertionPrediction:
    assertions: tuple[str, ...]
    probabilities: dict[str, float]


class TransformerAssertionClassifier:
    """Load one local multi-label checkpoint and classify extracted spans."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        device: str = "auto",
        batch_size: int = 16,
        thresholds: Sequence[float] | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification

        self.model_dir = Path(model_dir)
        metadata = read_json(self.model_dir / "assertion_metadata.json")
        if not isinstance(metadata, dict):
            raise ValueError("assertion metadata must be one JSON object")
        self.metadata = metadata
        configured_types = metadata.get("applicable_entity_types")
        self.applicable_entity_types = (
            frozenset(str(value) for value in configured_types)
            if isinstance(configured_types, list)
            else frozenset({SYMPTOM, DIAGNOSIS, MEDICATION})
        )
        self.max_length = int(metadata["max_length"])
        self.left_chars = int(metadata.get("left_chars", 220))
        self.right_chars = int(metadata.get("right_chars", 220))
        self.batch_size = int(batch_size)
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        stored_thresholds = metadata.get("selected_thresholds")
        if thresholds is None:
            if not isinstance(stored_thresholds, dict):
                raise ValueError("assertion metadata requires selected_thresholds")
            thresholds = [float(stored_thresholds[label]) for label in ASSERTION_ORDER]
        if len(thresholds) != len(ASSERTION_ORDER):
            raise ValueError("one assertion threshold is required per label")
        self.thresholds = tuple(float(value) for value in thresholds)
        self.tokenizer = load_local_fast_tokenizer(self.model_dir)
        self.start_marker_id = self.tokenizer.convert_tokens_to_ids(ENTITY_START_MARKER)
        self.end_marker_id = self.tokenizer.convert_tokens_to_ids(ENTITY_END_MARKER)
        if self.start_marker_id == self.tokenizer.unk_token_id:
            raise ValueError("assertion checkpoint is missing the entity start marker")
        if self.end_marker_id == self.tokenizer.unk_token_id:
            raise ValueError("assertion checkpoint is missing the entity end marker")
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_dir,
            local_files_only=True,
        )
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()

    def _render_fitted_context(self, text: str, span: InternalSpan) -> str:
        left_chars = self.left_chars
        right_chars = self.right_chars
        while True:
            context = render_entity_context(
                text,
                span.start,
                span.end,
                span.type,
                left_chars=left_chars,
                right_chars=right_chars,
            )
            token_ids = self.tokenizer(
                context,
                truncation=True,
                max_length=self.max_length,
                padding=False,
            )["input_ids"]
            if token_ids.count(self.start_marker_id) == 1 and token_ids.count(self.end_marker_id) == 1:
                return context
            if left_chars == 0 and right_chars == 0:
                raise ValueError(
                    f"entity markers cannot fit assertion model window for span "
                    f"[{span.start}, {span.end})"
                )
            left_chars //= 2
            right_chars //= 2

    def predict(
        self,
        text: str,
        spans: Sequence[InternalSpan],
    ) -> dict[tuple[int, int, str], AssertionPrediction]:
        import torch

        applicable = [span for span in spans if span.type in self.applicable_entity_types]
        results: dict[tuple[int, int, str], AssertionPrediction] = {}
        for batch_start in range(0, len(applicable), self.batch_size):
            batch = applicable[batch_start : batch_start + self.batch_size]
            contexts = [self._render_fitted_context(text, span) for span in batch]
            encoded = self.tokenizer(
                contexts,
                truncation=True,
                max_length=self.max_length,
                padding=True,
                return_tensors="pt",
            )
            model_inputs = {key: value.to(self.device) for key, value in encoded.items()}
            with torch.no_grad():
                probabilities = torch.sigmoid(self.model(**model_inputs).logits).cpu()
            for row_index, span in enumerate(batch):
                row = [float(value) for value in probabilities[row_index].tolist()]
                assertions = tuple(
                    label
                    for label, probability, threshold in zip(
                        ASSERTION_ORDER,
                        row,
                        self.thresholds,
                    )
                    if probability >= threshold
                )
                results[(span.start, span.end, span.type)] = AssertionPrediction(
                    assertions=assertions,
                    probabilities=dict(zip(ASSERTION_ORDER, row)),
                )
        return results
