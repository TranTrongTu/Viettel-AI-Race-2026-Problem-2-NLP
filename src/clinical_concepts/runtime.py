"""Phase 6 production configuration, deterministic seeds, and artifact gates."""

from __future__ import annotations

import hashlib
import os
import platform
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from clinical_concepts.io import read_json


PROTECTED_ARTIFACT_PARTS = frozenset(
    {
        "public_audit",
        "shadow_private",
        "shadow_compromised_v1",
        "manual_holdout_v1",
        "manual_holdout_review_v1",
        "candidate_holdout_v1",
    }
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _portable(path: str | Path) -> str:
    return str(path).replace("\\", "/")


def _validate_artifact_path(path: str | Path) -> None:
    parts = tuple(part.casefold() for part in Path(path).parts)
    protected = set(PROTECTED_ARTIFACT_PARTS.intersection(parts))
    protected.update(part for part in parts if "candidate_holdout" in part)
    if protected:
        raise ValueError(f"production artifact points to protected data: {sorted(protected)}")


@dataclass(frozen=True, slots=True)
class Phase6Config:
    source_path: Path
    project_root: Path
    raw: dict[str, Any]
    config_sha256: str

    def resolve(self, value: str | Path) -> Path:
        path = Path(value)
        return path if path.is_absolute() else self.project_root / path

    def inference_defaults(self) -> dict[str, Any]:
        paths = self.raw["paths"]
        pipeline = self.raw["pipeline"]
        runtime = self.raw["runtime"]
        models = self.raw["models"]
        knowledge = self.raw["knowledge_base"]
        return {
            "input_dir": str(self.resolve(paths["input_dir"])),
            "output_dir": str(self.resolve(paths["output_dir"])),
            "runtime_log": str(self.resolve(paths["runtime_log"])),
            "icd_index": str(self.resolve(knowledge["icd10"]["index_path"])),
            "rxnorm_index": str(self.resolve(knowledge["rxnorm"]["index_path"])),
            "mode": pipeline["extraction_mode"],
            "kb_span_mode": pipeline.get("kb_span_mode", "off"),
            "ner_model_dir": str(self.resolve(models["ner"]["model_dir"])),
            "ner_backend": str(models["ner"].get("backend", "transformer")),
            "ner_device": runtime["device"],
            "ner_batch_size": int(runtime["ner_batch_size"]),
            "ner_min_confidence": models["ner"].get("minimum_confidence"),
            "ner_min_confidence_by_type": dict(
                models["ner"].get("minimum_confidence_by_type", {})
            ),
            "ner_maximum_characters_by_type": dict(
                models["ner"].get("maximum_characters_by_type", {})
            ),
            "ner_reject_leading_punctuation": bool(
                models["ner"].get("reject_leading_punctuation", False)
            ),
            "gliner_label_profile": str(
                models["ner"].get("label_profile", "discovery")
            ),
            "gliner_maximum_words": int(
                models["ner"].get("maximum_words", 300)
            ),
            "gliner_overlap_words": int(
                models["ner"].get("overlap_words", 48)
            ),
            "model_candidate_gate_types": tuple(
                pipeline.get("model_candidate_gate_types", ())
            ),
            "assertion_mode": pipeline["assertion_mode"],
            "assertion_model_dir": str(
                self.resolve(models["assertion"]["model_dir"])
            ),
            "assertion_device": runtime["device"],
            "assertion_batch_size": int(runtime["assertion_batch_size"]),
            "candidate_mode": pipeline["candidate_mode"],
            "reranker_model_dir": str(self.resolve(models["reranker"]["model_dir"])),
            "reranker_device": runtime["device"],
            "reranker_batch_size": int(runtime["reranker_batch_size"]),
            "reranker_vocabularies": tuple(pipeline["reranker_vocabularies"]),
            "seed": int(self.raw["seed"]),
        }

    def log_context(self, artifact_report: dict[str, Any]) -> dict[str, Any]:
        return {
            "profile_name": self.raw["profile_name"],
            "config_path": _portable(self.source_path.relative_to(self.project_root)),
            "config_sha256": self.config_sha256,
            "seed": int(self.raw["seed"]),
            "pipeline": self.raw["pipeline"],
            "artifact_gate": artifact_report,
        }


def load_phase6_config(path: str | Path) -> Phase6Config:
    source = Path(path).resolve()
    value = read_json(source)
    if not isinstance(value, dict):
        raise ValueError("Phase 6 config must be one JSON object")
    required = {
        "schema_version",
        "profile_name",
        "seed",
        "paths",
        "pipeline",
        "runtime",
        "knowledge_base",
        "models",
        "artifact_gate",
    }
    missing = sorted(required - set(value))
    if missing:
        raise ValueError(f"Phase 6 config is missing fields: {missing}")
    if value["schema_version"] != 1:
        raise ValueError("unsupported Phase 6 config schema")
    pipeline = value["pipeline"]
    expected_pipelines = {
        "phase6-production-v1": {
            "extraction_mode": "rule",
            "assertion_mode": "hybrid",
            "candidate_mode": "hybrid",
            "reranker_vocabularies": ["RXNORM"],
            "icd10_policy": "lexical",
        },
        "phase7-production-v2": {
            "extraction_mode": "hybrid",
            "kb_span_mode": "all",
            "assertion_mode": "rule",
            "candidate_mode": "hybrid",
            "reranker_vocabularies": ["RXNORM"],
            "icd10_policy": "lexical",
        },
        "phase7-production-v3": {
            "extraction_mode": "hybrid",
            "kb_span_mode": "all",
            "assertion_mode": "rule",
            "candidate_mode": "hybrid",
            "reranker_vocabularies": ["RXNORM"],
            "icd10_policy": "lexical",
        },
        "phase7-production-v4": {
            "extraction_mode": "hybrid",
            "kb_span_mode": "all",
            "model_candidate_gate_types": ["CHẨN_ĐOÁN"],
            "assertion_mode": "rule",
            "candidate_mode": "hybrid",
            "reranker_vocabularies": ["RXNORM"],
            "icd10_policy": "lexical",
        },
        "phase7-production-v5": {
            "extraction_mode": "hybrid",
            "ner_backend": "gliner",
            "kb_span_mode": "all",
            "model_candidate_gate_types": ["CHẨN_ĐOÁN"],
            "assertion_mode": "rule",
            "candidate_mode": "hybrid",
            "reranker_vocabularies": ["RXNORM"],
            "icd10_policy": "lexical",
        },
    }
    expected_pipeline = expected_pipelines.get(str(value["profile_name"]))
    if expected_pipeline is None:
        raise ValueError("unexpected production profile")
    if pipeline != expected_pipeline:
        raise ValueError("production pipeline differs from the frozen promotion policy")
    runtime = value["runtime"]
    if runtime.get("device") not in {"auto", "cpu", "cuda"}:
        raise ValueError("runtime.device must be auto, cpu, or cuda")
    for field in ("ner_batch_size", "assertion_batch_size", "reranker_batch_size"):
        if int(runtime.get(field, 0)) < 1:
            raise ValueError(f"runtime.{field} must be positive")
    project_root = source.parent.parent
    return Phase6Config(
        source_path=source,
        project_root=project_root,
        raw=value,
        config_sha256=sha256_file(source),
    )


def _verify_expected_file(
    config: Phase6Config,
    spec: dict[str, Any],
    *,
    path_key: str,
) -> dict[str, Any]:
    configured_path = str(spec[path_key])
    _validate_artifact_path(configured_path)
    path = config.resolve(configured_path)
    if not path.is_file():
        raise FileNotFoundError(f"required artifact not found: {configured_path}")
    actual = sha256_file(path)
    expected = str(spec["sha256"]).casefold()
    if actual != expected:
        raise ValueError(f"artifact checksum mismatch: {configured_path}")
    return {
        "path": _portable(configured_path),
        "size": path.stat().st_size,
        "sha256": actual,
    }


def _verify_model_manifest(model_dir: Path, manifest_path: Path) -> dict[str, Any]:
    manifest = read_json(manifest_path)
    if not isinstance(manifest, dict) or manifest.get("manifest_version") != 1:
        raise ValueError(f"unsupported model manifest: {manifest_path}")
    entries = manifest.get("files")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"model manifest has no files: {manifest_path}")
    expected_paths: set[str] = set()
    total_size = 0
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f"invalid model manifest entry: {manifest_path}")
        relative = str(entry["path"])
        expected_paths.add(relative)
        artifact = model_dir / relative
        if not artifact.is_file():
            raise FileNotFoundError(f"model artifact missing: {artifact}")
        if artifact.stat().st_size != entry.get("size"):
            raise ValueError(f"model artifact size mismatch: {artifact}")
        if sha256_file(artifact) != entry.get("sha256"):
            raise ValueError(f"model artifact checksum mismatch: {artifact}")
        total_size += artifact.stat().st_size
    actual_paths = {
        _portable(path.relative_to(model_dir))
        for path in model_dir.rglob("*")
        if path.is_file() and path.resolve() != manifest_path.resolve()
    }
    if actual_paths != expected_paths:
        raise ValueError(f"model directory contents differ from manifest: {model_dir}")
    return {"file_count": len(entries), "total_size": total_size, "valid": True}


def verify_phase6_artifacts(config: Phase6Config) -> dict[str, Any]:
    """Verify frozen model, KB, and promotion artifacts before inference."""

    if not bool(config.raw["artifact_gate"].get("strict", False)):
        return {"strict": False, "verified": False, "artifacts": {}}
    artifacts: dict[str, Any] = {}
    for vocabulary in ("icd10", "rxnorm"):
        spec = config.raw["knowledge_base"][vocabulary]
        index_report = _verify_expected_file(config, spec, path_key="index_path")
        manifest_spec = {
            "manifest_path": spec["build_manifest_path"],
            "sha256": spec["build_manifest_sha256"],
        }
        manifest_report = _verify_expected_file(
            config, manifest_spec, path_key="manifest_path"
        )
        artifacts[vocabulary] = {
            "index": index_report,
            "build_manifest": manifest_report,
        }

    model_names = ["assertion", "reranker"]
    if bool(config.raw["models"]["ner"].get("enabled", False)):
        model_names.append("ner")
    for name in model_names:
        spec = config.raw["models"][name]
        manifest_spec = {
            "manifest_path": spec["manifest_path"],
            "sha256": spec["manifest_sha256"],
        }
        manifest_report = _verify_expected_file(
            config, manifest_spec, path_key="manifest_path"
        )
        model_dir = config.resolve(spec["model_dir"])
        _validate_artifact_path(spec["model_dir"])
        internal = _verify_model_manifest(
            model_dir, config.resolve(spec["manifest_path"])
        )
        artifacts[name] = {"manifest": manifest_report, "internal": internal}

    promotion_spec = config.raw["artifact_gate"]["promotion_decision"]
    promotion_report = _verify_expected_file(
        config, promotion_spec, path_key="path"
    )
    promotion = read_json(config.resolve(promotion_spec["path"]))
    if promotion.get("promoted_vocabularies") != ["RXNORM"]:
        raise ValueError("promotion decision does not authorize RXNORM-only reranking")
    if promotion.get("lexical_only_vocabularies") != ["ICD10"]:
        raise ValueError("promotion decision does not preserve lexical ICD10")
    artifacts["promotion_decision"] = promotion_report
    extraction_spec = config.raw["artifact_gate"].get("extraction_decision")
    if extraction_spec is not None:
        extraction_report = _verify_expected_file(
            config, extraction_spec, path_key="path"
        )
        extraction = read_json(config.resolve(extraction_spec["path"]))
        selected = extraction.get("selected_pipeline", {})
        if selected.get("extraction_mode") != config.raw["pipeline"]["extraction_mode"]:
            raise ValueError("extraction decision does not authorize extraction mode")
        if selected.get("kb_span_mode") != config.raw["pipeline"].get("kb_span_mode"):
            raise ValueError("extraction decision does not authorize KB span mode")
        if selected.get("assertion_mode") != config.raw["pipeline"].get("assertion_mode"):
            raise ValueError("extraction decision does not authorize assertion mode")
        if selected.get("ner_backend", "transformer") != config.raw["pipeline"].get(
            "ner_backend", "transformer"
        ):
            raise ValueError("extraction decision does not authorize NER backend")
        if selected.get("model_candidate_gate_types", []) != config.raw["pipeline"].get(
            "model_candidate_gate_types", []
        ):
            raise ValueError("extraction decision does not authorize model candidate gates")
        ner_spec = config.raw["models"]["ner"]
        if selected.get("ner_minimum_confidence_by_type", {}) != ner_spec.get(
            "minimum_confidence_by_type", {}
        ):
            raise ValueError("extraction decision does not authorize NER type thresholds")
        if selected.get("ner_maximum_characters_by_type", {}) != ner_spec.get(
            "maximum_characters_by_type", {}
        ):
            raise ValueError("extraction decision does not authorize NER length gates")
        if selected.get("gliner_label_profile", "discovery") != ner_spec.get(
            "label_profile", "discovery"
        ):
            raise ValueError("extraction decision does not authorize GLiNER labels")
        if int(selected.get("gliner_maximum_words", 300)) != int(
            ner_spec.get("maximum_words", 300)
        ):
            raise ValueError("extraction decision does not authorize GLiNER window size")
        if int(selected.get("gliner_overlap_words", 48)) != int(
            ner_spec.get("overlap_words", 48)
        ):
            raise ValueError("extraction decision does not authorize GLiNER overlap")
        artifacts["extraction_decision"] = extraction_report
    return {"strict": True, "verified": True, "artifacts": artifacts}


def set_runtime_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy

        numpy.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def runtime_versions() -> dict[str, Any]:
    versions: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    for module_name in (
        "torch",
        "transformers",
        "tokenizers",
        "gliner",
        "onnxruntime",
        "sentencepiece",
    ):
        try:
            module = __import__(module_name)
            versions[module_name] = getattr(module, "__version__", "unknown")
        except ImportError:
            versions[module_name] = None
    return versions
