"""Leakage-safe fine-tuning and ablation for the Phase 5 cross-encoder."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

from clinical_concepts.io import read_json, write_json
from clinical_concepts.ner.training import set_training_seed
from clinical_concepts.reranking.baseline import lexical_pair_score, load_pair_rows
from clinical_concepts.transformers_compat import load_local_fast_tokenizer


def _mean(values: Iterable[float]) -> float:
    items = list(values)
    return sum(items) / len(items) if items else 0.0


def summarize_group_scores(
    rows: Sequence[dict[str, Any]],
    scores: dict[str, float],
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        pair_id = str(row["pair_id"])
        if pair_id not in scores:
            raise ValueError(f"missing score for pair {pair_id}")
        grouped[str(row["group_id"])].append(row)
    results: list[dict[str, Any]] = []
    for group_id, group in sorted(grouped.items()):
        positives = [row for row in group if int(row["label"]) == 1]
        negatives = [row for row in group if int(row["label"]) == 0]
        if len(positives) != 1 or not negatives:
            raise ValueError(f"invalid candidate group {group_id}")
        ranked = sorted(
            group,
            key=lambda row: (-scores[str(row["pair_id"])], str(row["candidate_code"])),
        )
        positive = positives[0]
        positive_score = scores[str(positive["pair_id"])]
        positive_rank = next(
            rank for rank, row in enumerate(ranked, 1) if int(row["label"]) == 1
        )
        negative_scores = [scores[str(row["pair_id"])] for row in negatives]
        results.append(
            {
                "group_id": group_id,
                "vocabulary": str(positive["vocabulary"]),
                "positive_rank": positive_rank,
                "positive_margin": positive_score - max(negative_scores),
                "pairwise_accuracy": _mean(
                    1.0 if positive_score > score else 0.5 if positive_score == score else 0.0
                    for score in negative_scores
                ),
            }
        )

    def summarize(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
        return {
            "query_groups": len(items),
            "top_1_accuracy": _mean(float(item["positive_rank"] <= 1) for item in items),
            "top_3_accuracy": _mean(float(item["positive_rank"] <= 3) for item in items),
            "mean_reciprocal_rank": _mean(1.0 / item["positive_rank"] for item in items),
            "pairwise_accuracy": _mean(float(item["pairwise_accuracy"]) for item in items),
            "mean_positive_margin": _mean(float(item["positive_margin"]) for item in items),
        }

    return {
        "overall": summarize(results),
        "by_vocabulary": {
            vocabulary: summarize(
                [item for item in results if item["vocabulary"] == vocabulary]
            )
            for vocabulary in sorted({item["vocabulary"] for item in results})
        },
        "non_top1_group_count": sum(item["positive_rank"] > 1 for item in results),
    }


def evaluate_score_ablation(
    rows: Sequence[dict[str, Any]],
    model_scores: dict[str, float],
    *,
    alpha_grid: Sequence[float],
) -> dict[str, Any]:
    if not alpha_grid:
        raise ValueError("hybrid alpha grid must not be empty")
    lexical_scores = {
        str(row["pair_id"]): lexical_pair_score(
            str(row["mention"]), str(row["candidate_name"])
        )
        for row in rows
    }
    lexical = summarize_group_scores(rows, lexical_scores)
    model = summarize_group_scores(rows, model_scores)
    trials: list[dict[str, Any]] = []
    for raw_alpha in alpha_grid:
        alpha = float(raw_alpha)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("hybrid alpha values must be between zero and one")
        scores = {
            pair_id: alpha * model_scores[pair_id] + (1.0 - alpha) * lexical_score
            for pair_id, lexical_score in lexical_scores.items()
        }
        metrics = summarize_group_scores(rows, scores)
        trials.append({"alpha": alpha, "metrics": metrics})
    best = max(
        trials,
        key=lambda trial: (
            trial["metrics"]["overall"]["top_1_accuracy"],
            trial["metrics"]["overall"]["mean_reciprocal_rank"],
            trial["metrics"]["overall"]["pairwise_accuracy"],
            -abs(float(trial["alpha"]) - 0.5),
        ),
    )
    return {
        "lexical_only": lexical,
        "model_only": model,
        "hybrid": best["metrics"],
        "selected_hybrid_alpha": best["alpha"],
        "hybrid_trials": [
            {"alpha": trial["alpha"], "overall": trial["metrics"]["overall"]}
            for trial in trials
        ],
    }


class PairDataset:
    def __init__(self, rows: Sequence[dict[str, Any]]) -> None:
        self.rows = list(rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.rows[index]


class PairCollator:
    def __init__(self, tokenizer: Any, *, max_length: int) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
        import torch

        mentions = [str(row["mention"]) for row in rows]
        candidates = [
            f"{row['vocabulary']} | {row['candidate_name']}" for row in rows
        ]
        encoded = self.tokenizer(
            mentions,
            candidates,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor(
            [int(row["label"]) for row in rows], dtype=torch.long
        )
        encoded["pair_ids"] = [str(row["pair_id"]) for row in rows]
        return encoded


def _device(name: str) -> Any:
    import torch

    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return torch.device(name)


def _freeze_encoder(model: Any, *, freeze_embeddings: bool, freeze_layers: int) -> int:
    base = model.base_model
    frozen = 0
    if freeze_embeddings:
        for parameter in base.embeddings.parameters():
            parameter.requires_grad = False
            frozen += parameter.numel()
    layers = getattr(getattr(base, "transformer", None), "layer", None)
    if layers is None:
        if freeze_layers:
            raise ValueError("encoder layer freezing is unsupported by this model")
        return frozen
    if not 0 <= freeze_layers <= len(layers):
        raise ValueError(f"freeze_encoder_layers must be between 0 and {len(layers)}")
    for layer in layers[:freeze_layers]:
        for parameter in layer.parameters():
            parameter.requires_grad = False
            frozen += parameter.numel()
    return frozen


def collect_model_scores(
    model: Any,
    rows: Sequence[dict[str, Any]],
    collator: PairCollator,
    *,
    batch_size: int,
    device: Any,
) -> tuple[dict[str, float], float]:
    import torch
    from torch.utils.data import DataLoader

    loader = DataLoader(
        PairDataset(rows), batch_size=batch_size, shuffle=False, collate_fn=collator
    )
    model.eval()
    scores: dict[str, float] = {}
    losses: list[float] = []
    loss_function = torch.nn.CrossEntropyLoss()
    with torch.no_grad():
        for batch in loader:
            pair_ids = batch.pop("pair_ids")
            labels = batch.pop("labels").to(device)
            inputs = {key: value.to(device) for key, value in batch.items()}
            logits = model(**inputs).logits
            losses.append(float(loss_function(logits, labels).item()))
            probabilities = torch.softmax(logits, dim=-1)[:, 1].cpu().tolist()
            scores.update(zip(pair_ids, (float(value) for value in probabilities)))
    return scores, _mean(losses)


def train_reranker(
    config: dict[str, Any],
    *,
    max_train_steps: int | None = None,
    force: bool = False,
) -> dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader
    from transformers import (
        AutoModelForSequenceClassification,
        get_linear_schedule_with_warmup,
    )

    train_split = str(config.get("train_split", "train"))
    validation_split = str(config.get("validation_split", "synthetic_validation"))
    if train_split == validation_split:
        raise ValueError("reranker train and validation splits must differ")
    dataset_role = str(config.get("dataset_role", "synthetic_train"))
    if dataset_role not in {"synthetic_train", "official_train"}:
        raise ValueError(f"unsupported reranker dataset_role: {dataset_role!r}")
    rows = load_pair_rows(
        config["pairs_path"],
        allowed_dataset_roles=frozenset({dataset_role}),
        allowed_splits=frozenset({train_split, validation_split}),
    )
    train_rows = [row for row in rows if row["split"] == train_split]
    validation_rows = [row for row in rows if row["split"] == validation_split]
    if not train_rows or not validation_rows:
        raise ValueError(
            f"reranker data requires {train_split!r} and {validation_split!r} rows"
        )
    output_dir = Path(config["output_dir"])
    if (output_dir / "model.safetensors").exists() and not force:
        raise FileExistsError("reranker checkpoint exists; pass force=True to replace it")
    output_dir.mkdir(parents=True, exist_ok=True)
    seed = int(config["seed"])
    set_training_seed(seed)
    device = _device(str(config.get("device", "auto")))
    tokenizer = load_local_fast_tokenizer(config["initial_model_dir"])
    if not tokenizer.is_fast:
        raise ValueError("reranker requires a fast tokenizer")
    model = AutoModelForSequenceClassification.from_pretrained(
        config["initial_model_dir"],
        num_labels=2,
        label2id={"not_match": 0, "match": 1},
        id2label={0: "not_match", 1: "match"},
        ignore_mismatched_sizes=True,
        local_files_only=True,
    )
    frozen_parameters = _freeze_encoder(
        model,
        freeze_embeddings=bool(config["freeze_embeddings"]),
        freeze_layers=int(config["freeze_encoder_layers"]),
    )
    model.to(device)
    collator = PairCollator(tokenizer, max_length=int(config["max_length"]))
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        PairDataset(train_rows),
        batch_size=int(config["train_batch_size"]),
        shuffle=True,
        generator=generator,
        collate_fn=collator,
    )
    gradient_accumulation = int(config["gradient_accumulation_steps"])
    epochs = int(config["epochs"])
    updates_per_epoch = math.ceil(len(loader) / gradient_accumulation)
    total_updates = epochs * updates_per_epoch
    if max_train_steps is not None:
        if max_train_steps < 1:
            raise ValueError("max_train_steps must be positive")
        total_updates = min(total_updates, max_train_steps)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_updates * float(config["warmup_ratio"])),
        num_training_steps=total_updates,
    )
    label_counts = [
        sum(int(row["label"]) == label for row in train_rows) for label in (0, 1)
    ]
    class_weights = [len(train_rows) / (2 * count) for count in label_counts]
    loss_function = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
    )
    best_key = (-1.0, -1.0, -1.0)
    best_epoch = 0
    history: list[dict[str, Any]] = []
    optimizer_steps = 0
    patience = 0
    stop = False
    optimizer.zero_grad(set_to_none=True)
    for epoch_index in range(epochs):
        model.train()
        losses: list[float] = []
        for batch_index, batch in enumerate(loader):
            batch.pop("pair_ids")
            labels = batch.pop("labels").to(device)
            inputs = {key: value.to(device) for key, value in batch.items()}
            loss = loss_function(model(**inputs).logits, labels)
            (loss / gradient_accumulation).backward()
            losses.append(float(loss.item()))
            is_last = batch_index + 1 == len(loader)
            if (batch_index + 1) % gradient_accumulation == 0 or is_last:
                torch.nn.utils.clip_grad_norm_(trainable, float(config["gradient_clip_norm"]))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
                if max_train_steps is not None and optimizer_steps >= max_train_steps:
                    stop = True
                    break
        validation_scores, validation_loss = collect_model_scores(
            model,
            validation_rows,
            collator,
            batch_size=int(config["eval_batch_size"]),
            device=device,
        )
        metrics = summarize_group_scores(validation_rows, validation_scores)
        overall = metrics["overall"]
        key = (
            float(overall["top_1_accuracy"]),
            float(overall["mean_reciprocal_rank"]),
            float(overall["pairwise_accuracy"]),
        )
        history.append(
            {
                "epoch": epoch_index + 1,
                "optimizer_steps": optimizer_steps,
                "train_loss": _mean(losses),
                "synthetic_validation_loss": validation_loss,
                "model_only": metrics,
            }
        )
        print(
            f"epoch={epoch_index + 1} train_loss={_mean(losses):.6f} "
            f"validation_top1={overall['top_1_accuracy']:.6f} "
            f"validation_mrr={overall['mean_reciprocal_rank']:.6f}",
            flush=True,
        )
        if key > best_key:
            best_key = key
            best_epoch = epoch_index + 1
            patience = 0
            model.save_pretrained(output_dir, safe_serialization=True)
            tokenizer.save_pretrained(output_dir)
        else:
            patience += 1
        if patience >= int(config["early_stopping_patience"]):
            stop = True
        if stop:
            break
    if best_epoch == 0:
        raise RuntimeError("reranker training produced no checkpoint")

    best_model = AutoModelForSequenceClassification.from_pretrained(
        output_dir, local_files_only=True
    ).to(device)
    best_tokenizer = load_local_fast_tokenizer(output_dir)
    best_collator = PairCollator(best_tokenizer, max_length=int(config["max_length"]))
    best_scores, best_loss = collect_model_scores(
        best_model,
        validation_rows,
        best_collator,
        batch_size=int(config["eval_batch_size"]),
        device=device,
    )
    ablation = evaluate_score_ablation(
        validation_rows,
        best_scores,
        alpha_grid=[float(value) for value in config["hybrid_alpha_grid"]],
    )
    metadata = {
        "metadata_version": 1,
        "experiment_name": config["experiment_name"],
        "dataset_role": dataset_role,
        "train_split": train_split,
        "selection_split": validation_split,
        "candidate_holdout_used": False,
        "public_test_used": False,
        "shadow_private_used": False,
        "manual_holdout_used": False,
        "pairs_path": str(Path(config["pairs_path"])).replace("\\", "/"),
        "train_pair_count": len(train_rows),
        "validation_pair_count": len(validation_rows),
        "train_query_group_count": len({row["group_id"] for row in train_rows}),
        "validation_query_group_count": len(
            {row["group_id"] for row in validation_rows}
        ),
        "max_length": int(config["max_length"]),
        "selected_hybrid_alpha": ablation["selected_hybrid_alpha"],
        "best_epoch": best_epoch,
        "optimizer_steps": optimizer_steps,
        "best_validation_loss": best_loss,
        "validation_ablation": ablation,
        "history": history,
        "class_weights": {"not_match": class_weights[0], "match": class_weights[1]},
        "frozen_parameter_count": frozen_parameters,
        "trainable_parameter_count": sum(parameter.numel() for parameter in trainable),
        "seed": seed,
        "device": str(device),
        "torch_version": torch.__version__,
        "max_train_steps_override": max_train_steps,
        "training_config": config,
    }
    write_json(output_dir / "reranker_metadata.json", metadata)
    if config.get("report_path"):
        write_json(config["report_path"], metadata)
    return metadata


def load_reranker_training_config(path: str | Path) -> dict[str, Any]:
    value = read_json(path)
    if not isinstance(value, dict):
        raise ValueError("reranker training config must be one object")
    required = {
        "experiment_name",
        "initial_model_dir",
        "pairs_path",
        "output_dir",
        "report_path",
        "max_length",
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
        "freeze_embeddings",
        "freeze_encoder_layers",
        "hybrid_alpha_grid",
        "device",
    }
    missing = sorted(required - set(value))
    if missing:
        raise ValueError(f"reranker config is missing fields: {missing}")
    return value
