"""Generate independent hard-scope and multi-label assertion documents."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.io import write_json
from clinical_concepts.schema import (
    DIAGNOSIS,
    IS_FAMILY,
    IS_HISTORICAL,
    IS_NEGATED,
    MEDICATION,
    SYMPTOM,
)
from clinical_concepts.validator import validate_output_entities
from scripts.generate_phase3_ner_data import (
    SYMPTOMS,
    load_icd_diagnoses,
    load_rxnorm_medications,
)


SOURCE_PROVENANCE = "manually_authored_assertion_scope_templates_and_frozen_kb_v1"
GENERATOR_VERSION = 1
TEMPLATE_FAMILIES = (
    "scope_contrast_family_history_a",
    "scope_contrast_family_history_b",
    "scope_contrast_family_history_c",
    "scope_contrast_family_history_d",
)


class Builder:
    def __init__(self) -> None:
        self.parts: list[str] = []
        self.entities: list[dict[str, object]] = []
        self.length = 0

    def text(self, value: str) -> None:
        self.parts.append(value)
        self.length += len(value)

    def entity(self, value: str, entity_type: str, assertions: Sequence[str] = ()) -> None:
        start = self.length
        self.text(value)
        self.entities.append(
            {
                "text": value,
                "type": entity_type,
                "candidates": [],
                "assertions": list(assertions),
                "position": [start, self.length],
            }
        )

    def build(self) -> tuple[str, list[dict[str, object]]]:
        return "".join(self.parts), self.entities


CUE_VARIANTS = (
    {
        "current": "Khám hiện tại ghi nhận ",
        "negated": " nhưng không có ",
        "current_diagnosis": "Chẩn đoán trong đợt này là ",
        "family": "Mẹ bệnh nhân đang điều trị ",
        "history": "Bệnh án cũ ghi nhận ",
        "negated_history": "Hồ sơ trước đây không ghi nhận ",
        "family_history": "Cha bệnh nhân từng mắc ",
        "negated_family": "Gia đình phủ nhận có người mắc ",
        "all_three": "Theo hồ sơ cũ, mẹ bệnh nhân chưa từng mắc ",
        "medication": "Thuốc đã dùng trước nhập viện gồm ",
    },
    {
        "current": "Người bệnh hiện than ",
        "negated": "; tuy nhiên phủ nhận ",
        "current_diagnosis": "Nhận định hiện tại xác định ",
        "family": "Chị gái bệnh nhân có ",
        "history": "Tiền căn cá nhân có ",
        "negated_history": "Trong quá khứ chưa từng có ",
        "family_history": "Anh trai trước đây được chẩn đoán ",
        "negated_family": "Bên nội không ghi nhận ai bị ",
        "all_three": "Hồ sơ gia đình cũ cho biết cha chưa từng bị ",
        "medication": "Đơn thuốc cũ của bệnh nhân có ",
    },
    {
        "current": "Biểu hiện nổi bật là ",
        "negated": ", riêng ",
        "negated_suffix": " thì chưa xuất hiện",
        "current_diagnosis": "Kết luận mới nhất là ",
        "family": "Con trai bệnh nhân mang chẩn đoán ",
        "history": "Nhiều năm trước người bệnh từng mắc ",
        "negated_history": "Bệnh án nhiều năm trước phủ nhận ",
        "family_history": "Một người cô từng điều trị ",
        "negated_family": "Họ hàng không có trường hợp ",
        "all_three": "Theo giấy tờ cũ, chị ruột chưa từng mắc ",
        "medication": "Trước đợt khám này người bệnh sử dụng ",
    },
    {
        "current": "CURRENT: ",
        "negated": " | DENIES: ",
        "current_diagnosis": "ACTIVE DIAGNOSIS: ",
        "family": "FAMILY CONDITION: ",
        "history": "PAST CONDITION: ",
        "negated_history": "PAST RECORD NEGATIVE FOR: ",
        "family_history": "FAMILY HISTORY: ",
        "negated_family": "NO FAMILY MEMBER WITH: ",
        "all_three": "OLD FAMILY RECORD NEGATIVE FOR: ",
        "medication": "HOME MEDICATION: ",
    },
)


def build_scope_document(
    symptoms: Sequence[str],
    diagnoses: Sequence[str],
    medication: str,
    *,
    variant_index: int,
) -> tuple[str, list[dict[str, object]]]:
    if len(symptoms) < 2 or len(diagnoses) < 7:
        raise ValueError("scope document requires two symptoms and seven diagnoses")
    cues = CUE_VARIANTS[variant_index % len(CUE_VARIANTS)]
    b = Builder()
    b.text(cues["current"])
    b.entity(symptoms[0], SYMPTOM)
    b.text(cues["negated"])
    b.entity(symptoms[1], SYMPTOM, (IS_NEGATED,))
    b.text(cues.get("negated_suffix", ""))
    b.text(". ")

    b.text(cues["current_diagnosis"])
    b.entity(diagnoses[0], DIAGNOSIS)
    b.text(". ")
    b.text(cues["family"])
    b.entity(diagnoses[1], DIAGNOSIS, (IS_FAMILY,))
    b.text(". ")
    b.text(cues["history"])
    b.entity(diagnoses[2], DIAGNOSIS, (IS_HISTORICAL,))
    b.text(". ")
    b.text(cues["negated_history"])
    b.entity(diagnoses[3], DIAGNOSIS, (IS_NEGATED, IS_HISTORICAL))
    b.text(". ")
    b.text(cues["family_history"])
    b.entity(diagnoses[4], DIAGNOSIS, (IS_FAMILY, IS_HISTORICAL))
    b.text(". ")
    b.text(cues["negated_family"])
    b.entity(diagnoses[5], DIAGNOSIS, (IS_NEGATED, IS_FAMILY))
    b.text(". ")
    b.text(cues["all_three"])
    b.entity(
        diagnoses[6],
        DIAGNOSIS,
        (IS_NEGATED, IS_FAMILY, IS_HISTORICAL),
    )
    b.text(". ")
    b.text(cues["medication"])
    b.entity(medication, MEDICATION, (IS_HISTORICAL,))
    b.text(". Hẹn kiểm tra lại sau 30 ngày.\n")
    return b.build()


def generate_scope_dataset(
    output_root: str | Path,
    *,
    icd_index: str | Path,
    rxnorm_index: str | Path,
    count: int,
    seed: int,
    force: bool = False,
) -> dict[str, object]:
    if count < 1:
        raise ValueError("count must be positive")
    root = Path(output_root)
    input_dir = root / "input"
    labels_dir = root / "labels"
    existing = [*input_dir.glob("*.txt"), *labels_dir.glob("*.json")]
    if existing and not force:
        raise FileExistsError(f"refusing to replace {root}; pass force=True")
    input_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    diagnoses = load_icd_diagnoses(icd_index, limit=240, seed=seed + 31)
    medications = load_rxnorm_medications(rxnorm_index, limit=160, seed=seed + 47)
    rng = random.Random(seed)
    assertion_counts: Counter[str] = Counter()
    combination_counts: Counter[str] = Counter()
    entity_type_counts: Counter[str] = Counter()
    provenance_rows: list[dict[str, object]] = []
    for index in range(1, count + 1):
        document_id = f"{index:04d}"
        symptoms = rng.sample(SYMPTOMS, 2)
        document_diagnoses = rng.sample(diagnoses, 7)
        medication = rng.choice(medications)
        variant_index = (index - 1) % len(CUE_VARIANTS)
        text, entities = build_scope_document(
            symptoms,
            document_diagnoses,
            medication,
            variant_index=variant_index,
        )
        issues = validate_output_entities(entities, text)
        if issues:
            raise ValueError(f"generated scope document {document_id} is invalid: {issues}")
        (input_dir / f"{document_id}.txt").write_text(text, encoding="utf-8")
        write_json(labels_dir / f"{document_id}.json", entities)
        for entity in entities:
            assertions = tuple(sorted(str(item) for item in entity["assertions"]))
            assertion_counts.update(assertions)
            combination_counts["+".join(assertions) if assertions else "empty"] += 1
            entity_type_counts[str(entity["type"])] += 1
        provenance_rows.append(
            {
                "document_id": document_id,
                "dataset_role": "synthetic_train",
                "template_family": TEMPLATE_FAMILIES[variant_index],
                "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            }
        )

    (root / "provenance.jsonl").write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in provenance_rows
        ),
        encoding="utf-8",
    )
    metadata: dict[str, object] = {
        "dataset_role": "synthetic_train",
        "source_provenance": SOURCE_PROVENANCE,
        "generator_version": GENERATOR_VERSION,
        "seed": seed,
        "document_count": count,
        "entity_count": sum(entity_type_counts.values()),
        "candidate_labels_complete": False,
        "template_families": list(TEMPLATE_FAMILIES),
        "entity_type_counts": dict(sorted(entity_type_counts.items())),
        "assertion_counts": dict(sorted(assertion_counts.items())),
        "assertion_combination_counts": dict(sorted(combination_counts.items())),
        "concept_partition": "assertion_scope_external_kb_v1",
        "holdout_exclusions": ["dev_holdout_concepts_v1", "shadow_holdout_concepts_v1"],
    }
    write_json(root / "dataset_metadata.json", metadata)
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="data/synthetic/assertion_scope_v1")
    parser.add_argument("--icd-index", default="data/knowledge_base/icd10/index.sqlite3")
    parser.add_argument("--rxnorm-index", default="data/knowledge_base/rxnorm/index.sqlite3")
    parser.add_argument("--count", type=int, default=240)
    parser.add_argument("--seed", type=int, default=20260718)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    try:
        metadata = generate_scope_dataset(
            args.output_root,
            icd_index=args.icd_index,
            rxnorm_index=args.rxnorm_index,
            count=args.count,
            seed=args.seed,
            force=args.force,
        )
    except Exception as exc:
        print(f"Assertion scope generation failed: {exc}", file=sys.stderr)
        return 1
    print(f"documents={metadata['document_count']}")
    print(f"entities={metadata['entity_count']}")
    print(f"assertion_counts={metadata['assertion_counts']}")
    print(f"combination_counts={metadata['assertion_combination_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
