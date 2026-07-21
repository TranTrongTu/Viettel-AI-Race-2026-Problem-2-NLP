"""Run clinical concept extraction for every text file in a directory."""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
import time
import tracemalloc
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.io import iter_input_files, read_input_text, write_json
from clinical_concepts.knowledge_base import CandidateMapper
from clinical_concepts.ner.model_extractor import (
    parse_confidence_thresholds,
    parse_entity_types,
    parse_maximum_characters,
)
from clinical_concepts.pipeline import PipelineConfig, extract_entities
from clinical_concepts.runtime import (
    Phase6Config,
    load_phase6_config,
    runtime_versions,
    set_runtime_seed,
    verify_phase6_artifacts,
)
from clinical_concepts.schema import CANDIDATE_ENTITY_TYPES
from clinical_concepts.validator import validate_output_entities

if TYPE_CHECKING:
    from clinical_concepts.assertions.classifier import TransformerAssertionClassifier
    from clinical_concepts.ner.model_extractor import TransformerNerExtractor
    from clinical_concepts.reranking.model import TransformerCandidateReranker


@dataclass(frozen=True, slots=True)
class RunSummary:
    input_count: int
    output_count: int
    failed_files: tuple[str, ...]
    elapsed_seconds: float = 0.0
    entity_count: int = 0
    runtime_log_path: str | None = None


def _legacy_defaults() -> dict[str, Any]:
    return {
        "input_dir": "input",
        "output_dir": "output",
        "runtime_log": None,
        "icd_index": "data/knowledge_base/icd10/index.sqlite3",
        "rxnorm_index": "data/knowledge_base/rxnorm/index.sqlite3",
        "entity_lexicon": None,
        "entity_lexicon_minimum_type_purity": 0.8,
        "entity_lexicon_minimum_frequency": 1,
        "entity_lexicon_spans": False,
        "entity_lexicon_expand_model_spans": False,
        "mode": "rule",
        "kb_span_mode": "off",
        "ner_model_dir": "models/ner/phase3-distilmbert-v3",
        "ner_backend": "transformer",
        "ner_device": "auto",
        "ner_batch_size": 8,
        "ner_min_confidence": None,
        "ner_min_confidence_by_type": {},
        "ner_maximum_characters_by_type": {},
        "ner_reject_leading_punctuation": False,
        "gliner_label_profile": "discovery",
        "gliner_maximum_words": 300,
        "gliner_overlap_words": 48,
        "model_candidate_gate_types": (),
        "assertion_mode": "rule",
        "assertion_memory_minimum_agreement": None,
        "assertion_model_dir": "models/assertion/phase4-distilmbert-v2",
        "assertion_device": "auto",
        "assertion_batch_size": 16,
        "candidate_mode": "lexical",
        "reranker_model_dir": "models/reranker/phase5-distilmbert-v1",
        "reranker_device": "auto",
        "reranker_batch_size": 16,
        "reranker_vocabularies": ("RXNORM",),
        "seed": 20260724,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config")
    config_args, _ = config_parser.parse_known_args(argv)
    phase6_config = (
        load_phase6_config(config_args.config) if config_args.config is not None else None
    )
    defaults = _legacy_defaults()
    if phase6_config is not None:
        defaults.update(phase6_config.inference_defaults())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Frozen Phase 6 production JSON config")
    parser.add_argument("--input-dir", default=defaults["input_dir"], help="Directory containing input .txt files")
    parser.add_argument("--output-dir", default=defaults["output_dir"], help="Directory for prediction .json files")
    parser.add_argument(
        "--runtime-log",
        default=defaults["runtime_log"],
        help="Aggregate structured runtime report; contains no clinical text",
    )
    parser.add_argument(
        "--icd-index",
        default=defaults["icd_index"],
        help="Generated ICD-10 SQLite index; omitted automatically when missing",
    )
    parser.add_argument(
        "--rxnorm-index",
        default=defaults["rxnorm_index"],
        help="Generated RxNorm SQLite index; omitted automatically when missing",
    )
    parser.add_argument(
        "--entity-lexicon",
        default=defaults["entity_lexicon"],
        help="Optional supervised official-train mention/candidate memory artifact",
    )
    parser.add_argument(
        "--entity-lexicon-minimum-type-purity",
        type=float,
        default=defaults["entity_lexicon_minimum_type_purity"],
    )
    parser.add_argument(
        "--entity-lexicon-minimum-frequency",
        type=int,
        default=defaults["entity_lexicon_minimum_frequency"],
    )
    parser.add_argument(
        "--entity-lexicon-spans",
        action=argparse.BooleanOptionalAction,
        default=defaults["entity_lexicon_spans"],
        help="Allow the supervised lexicon to propose spans; candidate memory is independent",
    )
    parser.add_argument(
        "--entity-lexicon-expand-model-spans",
        action=argparse.BooleanOptionalAction,
        default=defaults["entity_lexicon_expand_model_spans"],
        help="Use train aliases only to expand contained model spans",
    )
    parser.add_argument(
        "--mode",
        choices=("rule", "model", "hybrid"),
        default=defaults["mode"],
        help="Extraction source; rule remains the stable default",
    )
    parser.add_argument(
        "--kb-span-mode",
        choices=("off", "rxnorm", "all"),
        default=defaults["kb_span_mode"],
        help="Add exact spans from frozen RxNorm aliases or both RxNorm and ICD-10",
    )
    parser.add_argument(
        "--ner-model-dir",
        default=defaults["ner_model_dir"],
        help="Local token-classification checkpoint for model or hybrid mode",
    )
    parser.add_argument(
        "--ner-backend",
        choices=("transformer", "gliner"),
        default=defaults["ner_backend"],
    )
    parser.add_argument(
        "--ner-device",
        choices=("auto", "cpu", "cuda"),
        default=defaults["ner_device"],
    )
    parser.add_argument("--ner-batch-size", type=int, default=defaults["ner_batch_size"])
    parser.add_argument("--ner-min-confidence", type=float, default=defaults["ner_min_confidence"])
    parser.add_argument(
        "--ner-min-confidence-by-type",
        type=parse_confidence_thresholds,
        default=defaults["ner_min_confidence_by_type"],
        help="Comma-separated type=value thresholds; ASCII aliases are supported",
    )
    parser.add_argument(
        "--ner-maximum-characters-by-type",
        type=parse_maximum_characters,
        default=defaults["ner_maximum_characters_by_type"],
        help="Comma-separated type=integer span-length gates",
    )
    parser.add_argument(
        "--ner-reject-leading-punctuation",
        action=argparse.BooleanOptionalAction,
        default=defaults["ner_reject_leading_punctuation"],
    )
    parser.add_argument(
        "--gliner-label-profile",
        choices=("discovery",),
        default=defaults["gliner_label_profile"],
    )
    parser.add_argument(
        "--gliner-maximum-words",
        type=int,
        default=defaults["gliner_maximum_words"],
    )
    parser.add_argument(
        "--gliner-overlap-words",
        type=int,
        default=defaults["gliner_overlap_words"],
    )
    parser.add_argument(
        "--model-candidate-gate-types",
        type=parse_entity_types,
        default=defaults["model_candidate_gate_types"],
        help="Comma-separated model entity types that require ontology candidates",
    )
    parser.add_argument(
        "--assertion-mode",
        choices=("rule", "model", "hybrid"),
        default=defaults["assertion_mode"],
        help="Assertion source; hybrid preserves rules and adds model historical labels",
    )
    parser.add_argument(
        "--assertion-model-dir",
        default=defaults["assertion_model_dir"],
    )
    parser.add_argument(
        "--assertion-memory-minimum-agreement",
        type=float,
        default=defaults["assertion_memory_minimum_agreement"],
        help="Override assertions with high-agreement official-train mention memory",
    )
    parser.add_argument(
        "--assertion-device",
        choices=("auto", "cpu", "cuda"),
        default=defaults["assertion_device"],
    )
    parser.add_argument("--assertion-batch-size", type=int, default=defaults["assertion_batch_size"])
    parser.add_argument(
        "--candidate-mode",
        choices=("lexical", "hybrid"),
        default=defaults["candidate_mode"],
        help="Candidate ranking source; hybrid uses the frozen Phase 5 cross-encoder",
    )
    parser.add_argument(
        "--reranker-model-dir",
        default=defaults["reranker_model_dir"],
    )
    parser.add_argument(
        "--reranker-device",
        choices=("auto", "cpu", "cuda"),
        default=defaults["reranker_device"],
    )
    parser.add_argument("--reranker-batch-size", type=int, default=defaults["reranker_batch_size"])
    parser.add_argument(
        "--reranker-vocabularies",
        nargs="+",
        choices=("ICD10", "RXNORM"),
        default=defaults["reranker_vocabularies"],
        help="Ontologies promoted after the one-time holdout gate; default: RXNORM only",
    )
    parser.add_argument("--seed", type=int, default=defaults["seed"])
    args = parser.parse_args(argv)
    args.phase6_config = phase6_config
    return args


def _validate_frozen_cli(args: argparse.Namespace, config: Phase6Config) -> None:
    expected = config.inference_defaults()
    path_fields = {
        "icd_index",
        "rxnorm_index",
        "ner_model_dir",
        "assertion_model_dir",
        "reranker_model_dir",
    }
    critical_fields = {
        "mode",
        "kb_span_mode",
        "ner_backend",
        "ner_min_confidence",
        "ner_min_confidence_by_type",
        "ner_maximum_characters_by_type",
        "ner_reject_leading_punctuation",
        "gliner_label_profile",
        "gliner_maximum_words",
        "gliner_overlap_words",
        "model_candidate_gate_types",
        "assertion_mode",
        "candidate_mode",
        "reranker_vocabularies",
        "seed",
        *path_fields,
    }
    for field in critical_fields:
        actual = getattr(args, field)
        frozen = expected[field]
        if field in path_fields:
            same = Path(actual).resolve() == Path(frozen).resolve()
        elif field == "reranker_vocabularies":
            same = tuple(actual) == tuple(frozen)
        else:
            same = actual == frozen
        if not same:
            raise ValueError(f"--{field.replace('_', '-')} cannot override frozen Phase 6 behavior")


def pipeline_config_for_mode(
    mode: str,
    *,
    assertion_mode: str = "rule",
    enable_kb_dictionary: bool = False,
    model_candidate_gate_types: tuple[str, ...] = (),
    enable_supervised_lexicon: bool = False,
    supervised_lexicon_expand_model_spans: bool = False,
    assertion_memory_minimum_agreement: float | None = None,
) -> PipelineConfig:
    if mode == "rule":
        return PipelineConfig(
            assertion_mode=assertion_mode,
            enable_kb_dictionary=enable_kb_dictionary,
            model_candidate_gate_types=model_candidate_gate_types,
            enable_supervised_lexicon=enable_supervised_lexicon,
            assertion_memory_minimum_agreement=assertion_memory_minimum_agreement,
            supervised_lexicon_expand_model_spans=supervised_lexicon_expand_model_spans,
        )
    if mode == "model":
        return PipelineConfig(
            enable_pattern_rules=False,
            enable_lab_parser=False,
            enable_section_parser=False,
            enable_model_ner=True,
            enable_kb_dictionary=enable_kb_dictionary,
            assertion_mode=assertion_mode,
            model_candidate_gate_types=model_candidate_gate_types,
            enable_supervised_lexicon=enable_supervised_lexicon,
            assertion_memory_minimum_agreement=assertion_memory_minimum_agreement,
            supervised_lexicon_expand_model_spans=supervised_lexicon_expand_model_spans,
        )
    if mode == "hybrid":
        return PipelineConfig(
            enable_model_ner=True,
            enable_kb_dictionary=enable_kb_dictionary,
            assertion_mode=assertion_mode,
            model_candidate_gate_types=model_candidate_gate_types,
            enable_supervised_lexicon=enable_supervised_lexicon,
            assertion_memory_minimum_agreement=assertion_memory_minimum_agreement,
            supervised_lexicon_expand_model_spans=supervised_lexicon_expand_model_spans,
        )
    raise ValueError(f"unsupported inference mode: {mode}")


def run_directory(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    icd10_index: str | Path | None = None,
    rxnorm_index: str | Path | None = None,
    entity_lexicon_path: str | Path | None = None,
    entity_lexicon_minimum_type_purity: float = 0.8,
    entity_lexicon_minimum_frequency: int = 1,
    entity_lexicon_spans: bool = False,
    entity_lexicon_expand_model_spans: bool = False,
    mode: str = "rule",
    kb_span_mode: str = "off",
    ner_model_dir: str | Path | None = None,
    ner_backend: str = "transformer",
    ner_device: str = "auto",
    ner_batch_size: int = 8,
    ner_min_confidence: float | None = None,
    ner_min_confidence_by_type: dict[str, float] | None = None,
    ner_maximum_characters_by_type: dict[str, int] | None = None,
    ner_reject_leading_punctuation: bool = False,
    gliner_label_profile: str = "discovery",
    gliner_maximum_words: int = 300,
    gliner_overlap_words: int = 48,
    model_candidate_gate_types: tuple[str, ...] = (),
    model_extractor: TransformerNerExtractor | None = None,
    assertion_mode: str = "rule",
    assertion_memory_minimum_agreement: float | None = None,
    assertion_model_dir: str | Path | None = None,
    assertion_device: str = "auto",
    assertion_batch_size: int = 16,
    assertion_classifier: TransformerAssertionClassifier | None = None,
    candidate_mode: str = "lexical",
    reranker_model_dir: str | Path | None = None,
    reranker_device: str = "auto",
    reranker_batch_size: int = 16,
    candidate_reranker: TransformerCandidateReranker | None = None,
    reranker_vocabularies: tuple[str, ...] = ("RXNORM",),
    seed: int = 20260724,
    runtime_log_path: str | Path | None = None,
    runtime_context: dict[str, Any] | None = None,
    strict_output_set: bool = True,
) -> RunSummary:
    started_at = datetime.now(timezone.utc)
    started = time.perf_counter()
    set_runtime_seed(seed)
    input_paths = iter_input_files(input_dir)
    output_root = Path(output_dir)
    expected_stems = {path.stem for path in input_paths}
    if strict_output_set and output_root.is_dir():
        unexpected = sorted(
            path.name
            for path in output_root.iterdir()
            if path.is_dir() or path.suffix.casefold() != ".json"
        )
        if unexpected:
            raise ValueError(
                f"output directory contains unexpected items: {unexpected}"
            )
        stale = sorted(
            path.name
            for path in output_root.glob("*.json")
            if path.stem not in expected_stems
        )
        if stale:
            raise ValueError(
                f"output directory contains {len(stale)} stale JSON files; use a clean output directory"
            )
    if runtime_log_path is not None:
        tracemalloc.start()
    failed_files: list[str] = []
    failure_types: Counter[str] = Counter()
    output_count = 0
    entity_type_counts: Counter[str] = Counter()
    assertion_counts: Counter[str] = Counter()
    candidate_entity_count = 0
    mapped_candidate_entity_count = 0
    file_durations: list[float] = []
    total_input_characters = 0

    if kb_span_mode not in {"off", "rxnorm", "all"}:
        raise ValueError(f"unsupported KB span mode: {kb_span_mode}")
    pipeline_config = pipeline_config_for_mode(
        mode,
        assertion_mode=assertion_mode,
        enable_kb_dictionary=kb_span_mode != "off",
        model_candidate_gate_types=model_candidate_gate_types,
        enable_supervised_lexicon=(
            entity_lexicon_path is not None
            and (entity_lexicon_spans or entity_lexicon_expand_model_spans)
        ),
        supervised_lexicon_expand_model_spans=entity_lexicon_expand_model_spans,
        assertion_memory_minimum_agreement=assertion_memory_minimum_agreement,
    )
    supervised_lexicon = None
    if entity_lexicon_path is not None:
        from clinical_concepts.entity_extraction.supervised_lexicon import (
            SupervisedEntityLexicon,
        )

        supervised_lexicon = SupervisedEntityLexicon(
            entity_lexicon_path,
            minimum_type_purity=entity_lexicon_minimum_type_purity,
            minimum_frequency=entity_lexicon_minimum_frequency,
        )
    if ner_backend not in {"transformer", "gliner"}:
        raise ValueError(f"unsupported NER backend: {ner_backend}")
    if pipeline_config.enable_model_ner and model_extractor is None:
        if ner_model_dir is None:
            raise ValueError("model and hybrid modes require ner_model_dir")
        if ner_backend == "transformer":
            from clinical_concepts.ner.model_extractor import TransformerNerExtractor

            model_extractor = TransformerNerExtractor(
                ner_model_dir,
                device=ner_device,
                batch_size=ner_batch_size,
                minimum_confidence=ner_min_confidence,
                minimum_confidence_by_type=ner_min_confidence_by_type,
                maximum_characters_by_type=ner_maximum_characters_by_type,
                reject_leading_punctuation=ner_reject_leading_punctuation,
            )
        else:
            if gliner_label_profile != "discovery":
                raise ValueError(
                    f"unsupported GLiNER label profile: {gliner_label_profile}"
                )
            from clinical_concepts.ner.gliner_extractor import (
                DISCOVERY_GLINER_LABELS,
                GlinerNerExtractor,
            )

            model_extractor = GlinerNerExtractor(
                ner_model_dir,
                label_mapping=DISCOVERY_GLINER_LABELS,
                device=ner_device,
                minimum_confidence=(
                    0.25 if ner_min_confidence is None else ner_min_confidence
                ),
                minimum_confidence_by_type=ner_min_confidence_by_type,
                maximum_words=gliner_maximum_words,
                overlap_words=gliner_overlap_words,
            )
    kb_extractor = None
    if pipeline_config.enable_kb_dictionary:
        from clinical_concepts.entity_extraction.kb_dictionary import (
            KnowledgeBaseSpanExtractor,
        )

        kb_extractor = KnowledgeBaseSpanExtractor(
            icd10_index=icd10_index if kb_span_mode == "all" else None,
            rxnorm_index=rxnorm_index,
        )
    if assertion_mode in {"model", "hybrid"} and assertion_classifier is None:
        if assertion_model_dir is None:
            raise ValueError("model and hybrid assertion modes require assertion_model_dir")
        from clinical_concepts.assertions.classifier import TransformerAssertionClassifier

        assertion_classifier = TransformerAssertionClassifier(
            assertion_model_dir,
            device=assertion_device,
            batch_size=assertion_batch_size,
        )

    if candidate_mode not in {"lexical", "hybrid"}:
        raise ValueError(f"unsupported candidate mode: {candidate_mode}")
    if candidate_mode == "hybrid" and candidate_reranker is None:
        if reranker_model_dir is None:
            raise ValueError("hybrid candidate mode requires reranker_model_dir")
        from clinical_concepts.reranking.model import TransformerCandidateReranker

        candidate_reranker = TransformerCandidateReranker(
            reranker_model_dir,
            device=reranker_device,
            batch_size=reranker_batch_size,
        )

    mapper = CandidateMapper(
        icd10_index=icd10_index,
        rxnorm_index=rxnorm_index,
        candidate_reranker=candidate_reranker,
        reranker_vocabularies=frozenset(reranker_vocabularies),
        supervised_lexicon=supervised_lexicon,
    )
    setup_seconds = time.perf_counter() - started
    try:
        for input_path in input_paths:
            file_started = time.perf_counter()
            output_path = output_root / f"{input_path.stem}.json"
            if output_path.exists():
                output_path.unlink()
            try:
                input_text = read_input_text(input_path)
                total_input_characters += len(input_text)
                entities = extract_entities(
                    input_text,
                    pipeline_config,
                    candidate_mapper=mapper,
                    model_extractor=model_extractor,
                    kb_extractor=kb_extractor,
                    supervised_lexicon=supervised_lexicon,
                    assertion_classifier=assertion_classifier,
                )
                issues = validate_output_entities(entities, input_text)
                if issues:
                    details = "; ".join(f"{issue.path}: {issue.message}" for issue in issues)
                    raise ValueError(f"pipeline produced invalid output: {details}")

                write_json(output_path, entities)
                output_count += 1
                for entity in entities:
                    entity_type_counts[str(entity["type"])] += 1
                    assertion_counts.update(str(value) for value in entity["assertions"])
                    if entity["type"] in CANDIDATE_ENTITY_TYPES:
                        candidate_entity_count += 1
                        if entity["candidates"]:
                            mapped_candidate_entity_count += 1
            except Exception as exc:
                failed_files.append(input_path.name)
                failure_types[type(exc).__name__] += 1
                print(f"{input_path}: inference failed: {exc}", file=sys.stderr)
            finally:
                file_durations.append(time.perf_counter() - file_started)
    finally:
        mapper.close()

    elapsed = time.perf_counter() - started
    runtime_log_value: str | None = None
    if runtime_log_path is not None:
        current_memory, peak_memory = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        sorted_durations = sorted(file_durations)

        def percentile95(values: list[float]) -> float:
            if not values:
                return 0.0
            return values[max(0, math.ceil(len(values) * 0.95) - 1)]

        output_digest = hashlib.sha256()
        for path in sorted(output_root.glob("*.json"), key=lambda item: item.name):
            if path.stem not in expected_stems:
                continue
            output_digest.update(path.name.encode("utf-8"))
            output_digest.update(hashlib.sha256(path.read_bytes()).digest())
        report = {
            "report_version": 1,
            "report_role": "aggregate_runtime_only",
            "contains_clinical_text": False,
            "contains_input_file_names": False,
            "started_at_utc": started_at.isoformat(),
            "runtime": {
                "artifact_verification_seconds": float(
                    (runtime_context or {})
                    .get("artifact_gate", {})
                    .get("verification_seconds", 0.0)
                ),
                "setup_seconds": setup_seconds,
                "processing_seconds": max(0.0, elapsed - setup_seconds),
                "elapsed_seconds": elapsed,
                "cold_start_elapsed_seconds": elapsed
                + float(
                    (runtime_context or {})
                    .get("artifact_gate", {})
                    .get("verification_seconds", 0.0)
                ),
                "files_per_second": output_count / elapsed if elapsed else 0.0,
                "python_tracemalloc_current_bytes": current_memory,
                "python_tracemalloc_peak_bytes": peak_memory,
                "file_seconds": {
                    "minimum": min(sorted_durations) if sorted_durations else 0.0,
                    "mean": sum(sorted_durations) / len(sorted_durations)
                    if sorted_durations
                    else 0.0,
                    "p95": percentile95(sorted_durations),
                    "maximum": max(sorted_durations) if sorted_durations else 0.0,
                },
            },
            "batch": {
                "input_count": len(input_paths),
                "output_count": output_count,
                "failed_file_count": len(failed_files),
                "failure_types": dict(sorted(failure_types.items())),
                "total_input_characters": total_input_characters,
                "entity_count": sum(entity_type_counts.values()),
                "entity_type_counts": dict(sorted(entity_type_counts.items())),
                "assertion_counts": dict(sorted(assertion_counts.items())),
                "candidate_entity_count": candidate_entity_count,
                "mapped_candidate_entity_count": mapped_candidate_entity_count,
                "output_set_sha256": output_digest.hexdigest(),
            },
            "effective_pipeline": {
                "extraction_mode": mode,
                "kb_span_mode": kb_span_mode,
                "entity_lexicon_enabled": entity_lexicon_path is not None,
                "entity_lexicon_minimum_type_purity": entity_lexicon_minimum_type_purity,
                "entity_lexicon_minimum_frequency": entity_lexicon_minimum_frequency,
                "entity_lexicon_spans": entity_lexicon_spans,
                "entity_lexicon_expand_model_spans": entity_lexicon_expand_model_spans,
                "ner_backend": ner_backend,
                "ner_min_confidence": ner_min_confidence,
                "ner_min_confidence_by_type": dict(ner_min_confidence_by_type or {}),
                "ner_maximum_characters_by_type": dict(
                    ner_maximum_characters_by_type or {}
                ),
                "ner_reject_leading_punctuation": ner_reject_leading_punctuation,
                "gliner_label_profile": gliner_label_profile,
                "gliner_maximum_words": gliner_maximum_words,
                "gliner_overlap_words": gliner_overlap_words,
                "model_candidate_gate_types": list(model_candidate_gate_types),
                "assertion_mode": assertion_mode,
                "assertion_memory_minimum_agreement": assertion_memory_minimum_agreement,
                "candidate_mode": candidate_mode,
                "reranker_vocabularies": list(reranker_vocabularies),
                "seed": seed,
            },
            "environment": runtime_versions(),
            "configuration": runtime_context or {"profile_name": "legacy_cli"},
        }
        write_json(runtime_log_path, report)
        runtime_log_value = str(runtime_log_path)

    return RunSummary(
        input_count=len(input_paths),
        output_count=output_count,
        failed_files=tuple(failed_files),
        elapsed_seconds=elapsed,
        entity_count=sum(entity_type_counts.values()),
        runtime_log_path=runtime_log_value,
    )


def main() -> int:
    try:
        args = parse_args()
        artifact_report: dict[str, Any] = {
            "strict": False,
            "verified": False,
            "artifacts": {},
        }
        runtime_context: dict[str, Any] | None = None
        if args.phase6_config is not None:
            _validate_frozen_cli(args, args.phase6_config)
            verification_started = time.perf_counter()
            artifact_report = verify_phase6_artifacts(args.phase6_config)
            artifact_report["verification_seconds"] = (
                time.perf_counter() - verification_started
            )
            runtime_context = args.phase6_config.log_context(artifact_report)
    except Exception as exc:
        print(f"Inference configuration failed: {exc}", file=sys.stderr)
        return 1
    icd_index = Path(args.icd_index)
    rxnorm_index = Path(args.rxnorm_index)
    try:
        summary = run_directory(
            args.input_dir,
            args.output_dir,
            icd10_index=icd_index if icd_index.is_file() else None,
            rxnorm_index=rxnorm_index if rxnorm_index.is_file() else None,
            entity_lexicon_path=args.entity_lexicon,
            entity_lexicon_minimum_type_purity=args.entity_lexicon_minimum_type_purity,
            entity_lexicon_minimum_frequency=args.entity_lexicon_minimum_frequency,
            entity_lexicon_spans=args.entity_lexicon_spans,
            entity_lexicon_expand_model_spans=args.entity_lexicon_expand_model_spans,
            mode=args.mode,
            kb_span_mode=args.kb_span_mode,
            ner_model_dir=args.ner_model_dir,
            ner_backend=args.ner_backend,
            ner_device=args.ner_device,
            ner_batch_size=args.ner_batch_size,
            ner_min_confidence=args.ner_min_confidence,
            ner_min_confidence_by_type=dict(args.ner_min_confidence_by_type),
            ner_maximum_characters_by_type=dict(args.ner_maximum_characters_by_type),
            ner_reject_leading_punctuation=args.ner_reject_leading_punctuation,
            gliner_label_profile=args.gliner_label_profile,
            gliner_maximum_words=args.gliner_maximum_words,
            gliner_overlap_words=args.gliner_overlap_words,
            model_candidate_gate_types=tuple(args.model_candidate_gate_types),
            assertion_mode=args.assertion_mode,
            assertion_memory_minimum_agreement=args.assertion_memory_minimum_agreement,
            assertion_model_dir=args.assertion_model_dir,
            assertion_device=args.assertion_device,
            assertion_batch_size=args.assertion_batch_size,
            candidate_mode=args.candidate_mode,
            reranker_model_dir=args.reranker_model_dir,
            reranker_device=args.reranker_device,
            reranker_batch_size=args.reranker_batch_size,
            reranker_vocabularies=tuple(args.reranker_vocabularies),
            seed=args.seed,
            runtime_log_path=args.runtime_log,
            runtime_context=runtime_context,
        )
    except Exception as exc:
        print(f"Inference failed before batch completion: {exc}", file=sys.stderr)
        return 1

    if summary.input_count == 0:
        print(f"No .txt input files found in {args.input_dir}", file=sys.stderr)
        return 1

    print(
        f"Processed {summary.input_count} files: "
        f"{summary.output_count} outputs, {len(summary.failed_files)} failures, "
        f"{summary.elapsed_seconds:.3f}s."
    )
    if summary.runtime_log_path:
        print(f"runtime_log={summary.runtime_log_path}")
    return 1 if summary.failed_files else 0


if __name__ == "__main__":
    raise SystemExit(main())
