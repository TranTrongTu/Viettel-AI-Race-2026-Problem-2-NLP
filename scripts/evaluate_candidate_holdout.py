"""Open and evaluate the sealed Phase 5 candidate holdout exactly once."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.io import read_json, write_json
from clinical_concepts.reranking.holdout import (
    load_candidate_holdout_rows,
    record_candidate_holdout_evaluation,
    verify_candidate_holdout,
)
from clinical_concepts.reranking.training import (
    PairCollator,
    collect_model_scores,
    evaluate_score_ablation,
)
from clinical_concepts.transformers_compat import load_local_fast_tokenizer
from scripts.model_artifact_manifest import verify_model_manifest


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate_candidate_holdout(
    *,
    holdout_dir: str | Path,
    model_dir: str | Path,
    model_manifest: str | Path,
    report_path: str | Path,
    batch_size: int = 64,
    device_name: str = "auto",
) -> dict:
    import torch
    from transformers import AutoModelForSequenceClassification

    verification = verify_candidate_holdout(holdout_dir)
    if not verification["valid"]:
        raise ValueError(f"candidate holdout seal is invalid: {verification['issues']}")
    if verification["opened_for_model_evaluation"]:
        raise RuntimeError("candidate holdout has already been opened")
    model_check = verify_model_manifest(model_dir, model_manifest)
    if not model_check["valid"]:
        raise ValueError(f"model manifest is invalid: {model_check['issues']}")
    target = Path(report_path)
    if target.exists():
        raise FileExistsError(f"holdout evaluation report already exists: {target}")
    metadata = read_json(Path(model_dir) / "reranker_metadata.json")
    if not isinstance(metadata, dict) or metadata.get("candidate_holdout_used") is not False:
        raise ValueError("reranker metadata does not prove holdout-free checkpoint selection")
    alpha = float(metadata["selected_hybrid_alpha"])
    rows = load_candidate_holdout_rows(holdout_dir)
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(device_name)
    tokenizer = load_local_fast_tokenizer(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, local_files_only=True
    ).to(device)
    collator = PairCollator(tokenizer, max_length=int(metadata["max_length"]))
    model_scores, loss = collect_model_scores(
        model,
        rows,
        collator,
        batch_size=batch_size,
        device=device,
    )
    ablation = evaluate_score_ablation(rows, model_scores, alpha_grid=[alpha])
    report = {
        "artifact_version": 1,
        "evaluation_role": "one_time_candidate_holdout",
        "holdout_dir": str(Path(holdout_dir)).replace("\\", "/"),
        "holdout_pairs_sha256": _sha256(Path(holdout_dir) / "pairs.jsonl"),
        "model_dir": str(Path(model_dir)).replace("\\", "/"),
        "model_manifest": str(Path(model_manifest)).replace("\\", "/"),
        "model_manifest_sha256": _sha256(model_manifest),
        "checkpoint_selection_used_holdout": False,
        "selected_hybrid_alpha_frozen_before_open": alpha,
        "pair_count": len(rows),
        "query_group_count": len({row["group_id"] for row in rows}),
        "model_loss": loss,
        "ablation": ablation,
        "limitations": "KB-derived synthetic holdout; does not replace human-reviewed clinical evaluation",
    }
    write_json(target, report)
    record_candidate_holdout_evaluation(
        holdout_dir,
        report_path=target,
        model_manifest_path=model_manifest,
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout-dir", default="data/candidate_holdout_v1")
    parser.add_argument("--model-dir", default="models/reranker/phase5-distilmbert-v1")
    parser.add_argument(
        "--model-manifest",
        default="models/reranker/phase5-distilmbert-v1/artifact_manifest.json",
    )
    parser.add_argument(
        "--report-path", default="logs/phase5_candidate_holdout_v1_evaluation.json"
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args()
    try:
        report = evaluate_candidate_holdout(
            holdout_dir=args.holdout_dir,
            model_dir=args.model_dir,
            model_manifest=args.model_manifest,
            report_path=args.report_path,
            batch_size=args.batch_size,
            device_name=args.device,
        )
    except Exception as exc:
        print(f"Candidate holdout evaluation failed: {exc}", file=sys.stderr)
        return 1
    for name in ("lexical_only", "model_only", "hybrid"):
        metrics = report["ablation"][name]["overall"]
        print(
            f"{name}: top1={metrics['top_1_accuracy']:.6f} "
            f"top3={metrics['top_3_accuracy']:.6f} "
            f"mrr={metrics['mean_reciprocal_rank']:.6f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
