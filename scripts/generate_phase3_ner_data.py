"""Generate diverse, leakage-checked synthetic NER training data for Phase 3."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sqlite3
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.io import write_json
from clinical_concepts.knowledge_base.text import normalize_term
from clinical_concepts.schema import DIAGNOSIS, LAB_RESULT, LAB_TEST, MEDICATION, SYMPTOM
from clinical_concepts.validator import validate_output_entities
from scripts.generate_synthetic_data import DEV_CONCEPTS, SHADOW_CONCEPTS


GENERATOR_VERSION = 2
SOURCE_PROVENANCE = (
    "frozen_icd10_rxnorm_knowledge_bases_and_manually_authored_clinical_lexicons_v2"
)
RXNORM_STRENGTH_RE = re.compile(
    r"\d+(?:[.,]\d+)?\s*(?:mg|mcg|ug|g|ml|meq|unit)",
    re.IGNORECASE,
)


SYMPTOMS = (
    "đau lưng",
    "đau cổ",
    "khó thở khi gắng sức",
    "sốt cao",
    "ho có đờm",
    "đau ngực trái",
    "nôn ói",
    "phù hai chân",
    "tiểu nhiều lần",
    "khát nước liên tục",
    "yếu nửa người",
    "co giật toàn thân",
    "phát ban đỏ",
    "ù tai",
    "chóng mặt khi đứng dậy",
    "sưng khớp cổ chân",
    "đau cơ lan tỏa",
    "chuột rút về đêm",
    "vàng da",
    "táo bón kéo dài",
    "đầy bụng sau ăn",
    "khó nuốt",
    "nuốt đau",
    "khàn tiếng",
    "chảy máu cam",
    "đi ngoài ra máu",
    "tiểu ra máu",
    "mất ngủ",
    "lo âu",
    "lú lẫn",
    "giảm trí nhớ",
    "đổ mồ hôi đêm",
    "khó tập trung",
    "đau hạ sườn phải",
    "cảm giác kiến bò",
    "phù mi mắt",
    "ngất thoáng qua",
    "đau khi hít sâu",
    "khạc đờm vàng",
    "chảy nước mắt sống",
)

LABS = (
    ("WBC", "13,6 G/L"),
    ("RBC", "4,52 T/L"),
    ("HGB", "126 g/L"),
    ("HCT", "0,39 L/L"),
    ("MCV", "86 fL"),
    ("MCH", "29 pg"),
    ("MCHC", "332 g/L"),
    ("RDW", "14,1 %"),
    ("NEUT%", "78,2 %"),
    ("LYMPH%", "15,4 %"),
    ("MONO%", "5,8 %"),
    ("EOS%", "0,5 %"),
    ("BASO%", "0,1 %"),
    ("Ure máu", "7,4 mmol/L"),
    ("Bilirubin toàn phần", "18 µmol/L"),
    ("Bilirubin trực tiếp", "4,2 µmol/L"),
    ("GGT", "61 U/L"),
    ("ALP", "108 U/L"),
    ("LDL-C", "3,2 mmol/L"),
    ("HDL-C", "1,1 mmol/L"),
    ("Triglyceride", "2,3 mmol/L"),
    ("D-dimer", "680 ng/mL"),
    ("Troponin I", "0,08 ng/mL"),
    ("Procalcitonin", "0,42 ng/mL"),
    ("INR", "1,16"),
    ("PT", "13,2 giây"),
    ("aPTT", "31 giây"),
    ("Lactate", "2,1 mmol/L"),
    ("Calci toàn phần", "2,24 mmol/L"),
    ("Phosphat máu", "1,12 mmol/L"),
    ("Magnesi máu", "0,81 mmol/L"),
    ("NT-proBNP", "460 pg/mL"),
)


@dataclass(frozen=True, slots=True)
class Sample:
    positive_symptom: str
    negated_symptom: str
    current_diagnosis: str
    historical_diagnosis: str
    family_diagnosis: str
    medication: str
    lab_name: str
    lab_result: str


class Builder:
    def __init__(self) -> None:
        self.parts: list[str] = []
        self.entities: list[dict[str, object]] = []
        self.length = 0

    def text(self, value: str) -> None:
        self.parts.append(value)
        self.length += len(value)

    def entity(
        self,
        value: str,
        entity_type: str,
        assertions: Sequence[str] = (),
    ) -> None:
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


def _held_out_terms() -> tuple[set[str], set[str]]:
    exact: set[str] = set()
    medication_ingredients: set[str] = set()
    for partition in (DEV_CONCEPTS, SHADOW_CONCEPTS):
        exact.update(normalize_term(value) for value in partition.symptoms)
        exact.update(normalize_term(value) for value in partition.diagnoses)
        exact.update(normalize_term(name) for name, _ in partition.labs)
        for name, _ in partition.medications:
            normalized = normalize_term(name)
            exact.add(normalized)
            medication_ingredients.add(normalized)
    return exact, medication_ingredients


def _is_held_out(value: str, exact: set[str]) -> bool:
    normalized = normalize_term(value)
    return any(
        normalized == held_out
        or normalized.startswith(f"{held_out} ")
        or held_out.startswith(f"{normalized} ")
        for held_out in exact
    )


def validate_manual_lexicons() -> None:
    exact, _ = _held_out_terms()
    overlaps = sorted(
        value
        for value in [*SYMPTOMS, *(name for name, _ in LABS)]
        if _is_held_out(value, exact)
    )
    if overlaps:
        raise ValueError(f"manual Phase 3 lexicon overlaps dev/shadow: {overlaps}")


def load_icd_diagnoses(
    index_path: str | Path,
    *,
    limit: int,
    seed: int,
) -> list[str]:
    exact, _ = _held_out_terms()
    connection = sqlite3.connect(f"file:{Path(index_path).resolve()}?mode=ro", uri=True)
    try:
        rows = connection.execute(
            "SELECT code, preferred_name FROM concepts ORDER BY code"
        ).fetchall()
    finally:
        connection.close()
    candidates: list[str] = []
    seen: set[str] = set()
    for code, raw_name in rows:
        name = str(raw_name).strip()
        normalized = normalize_term(name)
        if not str(code) or str(code)[0] not in "ABCDEFGHIJKLMNOPQ":
            continue
        if "." not in str(code) or not 5 <= len(name) <= 72:
            continue
        if "không xác định" in normalized or "/" in name or "(" in name:
            continue
        if _is_held_out(name, exact) or normalized in seen:
            continue
        seen.add(normalized)
        candidates.append(name)
    if len(candidates) < limit:
        raise ValueError(f"ICD pool has only {len(candidates)} eligible diagnoses")
    rng = random.Random(seed)
    rng.shuffle(candidates)
    return candidates[:limit]


def load_rxnorm_medications(
    index_path: str | Path,
    *,
    limit: int,
    seed: int,
) -> list[str]:
    _, forbidden_ingredients = _held_out_terms()
    connection = sqlite3.connect(f"file:{Path(index_path).resolve()}?mode=ro", uri=True)
    try:
        rows = connection.execute(
            """
            SELECT preferred_name
            FROM concepts
            WHERE concept_type = 'SCD'
            ORDER BY CAST(code AS INTEGER), code
            """
        ).fetchall()
    finally:
        connection.close()
    candidates: list[str] = []
    seen: set[str] = set()
    for (raw_name,) in rows:
        name = str(raw_name).strip()
        normalized = normalize_term(name)
        if not 6 <= len(name) <= 90 or not RXNORM_STRENGTH_RE.search(name):
            continue
        if "[" in name or "/" in name or not name.isascii():
            continue
        if any(ingredient in normalized.split(";")[0] for ingredient in forbidden_ingredients):
            continue
        if normalized in seen:
            continue
        seen.add(normalized)
        candidates.append(name)
    if len(candidates) < limit:
        raise ValueError(f"RxNorm pool has only {len(candidates)} eligible medications")
    rng = random.Random(seed)
    rng.shuffle(candidates)
    return candidates[:limit]


def _case_variant(value: str, rng: random.Random, *, upper_probability: float) -> str:
    if rng.random() < upper_probability:
        return value.upper()
    return value


def _sample(
    rng: random.Random,
    diagnoses: Sequence[str],
    medications: Sequence[str],
) -> Sample:
    positive, negated = rng.sample(SYMPTOMS, 2)
    current, historical, family = rng.sample(list(diagnoses), 3)
    lab_name, lab_result = rng.choice(LABS)
    return Sample(
        positive_symptom=positive,
        negated_symptom=negated,
        current_diagnosis=current,
        historical_diagnosis=historical,
        family_diagnosis=family,
        medication=_case_variant(rng.choice(medications), rng, upper_probability=0.08),
        lab_name=_case_variant(lab_name, rng, upper_probability=0.18),
        lab_result=lab_result,
    )


def _emergency(sample: Sample) -> tuple[str, list[dict[str, object]]]:
    b = Builder()
    b.text("Phiếu tiếp nhận cấp cứu ghi nhận ")
    b.entity(sample.positive_symptom, SYMPTOM)
    b.text(". Qua khai thác, bệnh nhân phủ nhận ")
    b.entity(sample.negated_symptom, SYMPTOM, ("isNegated",))
    b.text(". Bệnh án cũ có ")
    b.entity(sample.historical_diagnosis, DIAGNOSIS, ("isHistorical",))
    b.text("; người bác ruột đang điều trị ")
    b.entity(sample.family_diagnosis, DIAGNOSIS, ("isFamily",))
    b.text(". Túi thuốc cá nhân gồm ")
    b.entity(sample.medication, MEDICATION, ("isHistorical",))
    b.text(". Cận lâm sàng: ")
    b.entity(sample.lab_name, LAB_TEST)
    b.text(" đạt ")
    b.entity(sample.lab_result, LAB_RESULT)
    b.text(". Chẩn đoán tại khoa: ")
    b.entity(sample.current_diagnosis, DIAGNOSIS)
    b.text(". Tuổi người bệnh: 47.\n")
    return b.build()


def _discharge(sample: Sample) -> tuple[str, list[dict[str, object]]]:
    b = Builder()
    b.text("TÓM TẮT RA VIỆN\nBiểu hiện còn lại: ")
    b.entity(sample.positive_symptom, SYMPTOM)
    b.text("\nKhông xuất hiện: ")
    b.entity(sample.negated_symptom, SYMPTOM, ("isNegated",))
    b.text("\nChẩn đoán đã biết: ")
    b.entity(sample.historical_diagnosis, DIAGNOSIS, ("isHistorical",))
    b.text("\nTiền căn bên ngoại: ")
    b.entity(sample.family_diagnosis, DIAGNOSIS, ("isFamily",))
    b.text("\nThuốc trước đợt điều trị: ")
    b.entity(sample.medication, MEDICATION, ("isHistorical",))
    b.text("\nThông số kiểm tra: ")
    b.entity(sample.lab_name, LAB_TEST)
    b.text(" - ")
    b.entity(sample.lab_result, LAB_RESULT)
    b.text("\nChẩn đoán ra viện: ")
    b.entity(sample.current_diagnosis, DIAGNOSIS)
    b.text("\nHẹn tái khám sau 14 ngày.\n")
    return b.build()


def _key_value(sample: Sample) -> tuple[str, list[dict[str, object]]]:
    b = Builder()
    b.text("PRESENTING FEATURE = ")
    b.entity(sample.positive_symptom, SYMPTOM)
    b.text(" | ABSENT FEATURE = ")
    b.entity(sample.negated_symptom, SYMPTOM, ("isNegated",))
    b.text("\nPRIOR CONDITION = ")
    b.entity(sample.historical_diagnosis, DIAGNOSIS, ("isHistorical",))
    b.text(" | RELATIVE CONDITION = ")
    b.entity(sample.family_diagnosis, DIAGNOSIS, ("isFamily",))
    b.text("\nHOME DRUG = ")
    b.entity(sample.medication, MEDICATION, ("isHistorical",))
    b.text("\nLAB = ")
    b.entity(sample.lab_name, LAB_TEST)
    b.text(" : ")
    b.entity(sample.lab_result, LAB_RESULT)
    b.text("\nFINAL DIAGNOSIS = ")
    b.entity(sample.current_diagnosis, DIAGNOSIS)
    b.text("\n")
    return b.build()


def _telegraphic(sample: Sample) -> tuple[str, list[dict[str, object]]]:
    b = Builder()
    b.text("Hiện tại ")
    b.entity(sample.positive_symptom, SYMPTOM)
    b.text("; chưa biểu hiện ")
    b.entity(sample.negated_symptom, SYMPTOM, ("isNegated",))
    b.text(" | TS cá nhân: ")
    b.entity(sample.historical_diagnosis, DIAGNOSIS, ("isHistorical",))
    b.text(" | TS gia đình: ")
    b.entity(sample.family_diagnosis, DIAGNOSIS, ("isFamily",))
    b.text(" | Thuốc nhà: ")
    b.entity(sample.medication, MEDICATION, ("isHistorical",))
    b.text(" | ")
    b.entity(sample.lab_name, LAB_TEST)
    b.text(" ")
    b.entity(sample.lab_result, LAB_RESULT)
    b.text(" | CĐ: ")
    b.entity(sample.current_diagnosis, DIAGNOSIS)
    b.text(". Mạch 82 lần/phút.\n")
    return b.build()


def _specialist(sample: Sample) -> tuple[str, list[dict[str, object]]]:
    b = Builder()
    b.text("Ý kiến chuyên khoa: người bệnh than ")
    b.entity(sample.positive_symptom, SYMPTOM)
    b.text(", đồng thời xác nhận chưa có ")
    b.entity(sample.negated_symptom, SYMPTOM, ("isNegated",))
    b.text(". Hồ sơ từ tuyến dưới nêu ")
    b.entity(sample.historical_diagnosis, DIAGNOSIS, ("isHistorical",))
    b.text(". Con trai bệnh nhân mang chẩn đoán ")
    b.entity(sample.family_diagnosis, DIAGNOSIS, ("isFamily",))
    b.text(". Danh mục dùng tại nhà có ")
    b.entity(sample.medication, MEDICATION, ("isHistorical",))
    b.text(". Kết quả định lượng ")
    b.entity(sample.lab_name, LAB_TEST)
    b.text(" là ")
    b.entity(sample.lab_result, LAB_RESULT)
    b.text(". Tổng hợp dữ kiện xác định ")
    b.entity(sample.current_diagnosis, DIAGNOSIS)
    b.text(".\n")
    return b.build()


def _numbered(sample: Sample) -> tuple[str, list[dict[str, object]]]:
    b = Builder()
    b.text("A) Lý do theo dõi: ")
    b.entity(sample.positive_symptom, SYMPTOM)
    b.text(". B) Dấu hiệu loại trừ: ")
    b.entity(sample.negated_symptom, SYMPTOM, ("isNegated",))
    b.text(". C) Bệnh từng mắc: ")
    b.entity(sample.historical_diagnosis, DIAGNOSIS, ("isHistorical",))
    b.text(". D) Bệnh của chị ruột: ")
    b.entity(sample.family_diagnosis, DIAGNOSIS, ("isFamily",))
    b.text(". E) Đơn cũ: ")
    b.entity(sample.medication, MEDICATION, ("isHistorical",))
    b.text(". F) ")
    b.entity(sample.lab_name, LAB_TEST)
    b.text("/giá trị ")
    b.entity(sample.lab_result, LAB_RESULT)
    b.text(". G) Kết luận: ")
    b.entity(sample.current_diagnosis, DIAGNOSIS)
    b.text(".\n")
    return b.build()


Template = Callable[[Sample], tuple[str, list[dict[str, object]]]]
TEMPLATES: tuple[tuple[str, Template], ...] = (
    ("phase3_v2_emergency_form", _emergency),
    ("phase3_v2_discharge_summary", _discharge),
    ("phase3_v2_bilingual_key_value", _key_value),
    ("phase3_v2_telegraphic_record", _telegraphic),
    ("phase3_v2_specialist_opinion", _specialist),
    ("phase3_v2_numbered_assessment", _numbered),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def generate_dataset(
    output_root: str | Path,
    *,
    icd_index: str | Path,
    rxnorm_index: str | Path,
    count: int,
    seed: int,
    diagnosis_pool_size: int = 400,
    medication_pool_size: int = 400,
    force: bool = False,
) -> dict[str, object]:
    if count < 1:
        raise ValueError("count must be positive")
    validate_manual_lexicons()
    root = Path(output_root)
    input_dir = root / "input"
    labels_dir = root / "labels"
    existing = [*input_dir.glob("*.txt"), *labels_dir.glob("*.json")]
    if existing and not force:
        raise FileExistsError(f"refusing to replace {root}; pass force=True")
    input_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    diagnoses = load_icd_diagnoses(
        icd_index,
        limit=diagnosis_pool_size,
        seed=seed + 11,
    )
    medications = load_rxnorm_medications(
        rxnorm_index,
        limit=medication_pool_size,
        seed=seed + 23,
    )
    rng = random.Random(seed)
    entity_counts: Counter[str] = Counter()
    provenance_rows: list[dict[str, object]] = []
    expected_names: set[str] = set()
    for index in range(1, count + 1):
        document_id = f"{index:04d}"
        expected_names.add(document_id)
        template_name, template = TEMPLATES[(index - 1) % len(TEMPLATES)]
        sample = _sample(rng, diagnoses, medications)
        text, entities = template(sample)
        issues = validate_output_entities(entities, text)
        if issues:
            raise ValueError(f"generated document {document_id} is invalid: {issues}")
        (input_dir / f"{document_id}.txt").write_text(text, encoding="utf-8")
        write_json(labels_dir / f"{document_id}.json", entities)
        entity_counts.update(str(entity["type"]) for entity in entities)
        provenance_rows.append(
            {
                "document_id": document_id,
                "dataset_role": "synthetic_train",
                "template_family": template_name,
                "concept_partition": "phase3_train_v2_external_kb",
                "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            }
        )

    if force:
        for path in input_dir.glob("*.txt"):
            if path.stem not in expected_names:
                path.unlink()
        for path in labels_dir.glob("*.json"):
            if path.stem not in expected_names:
                path.unlink()

    provenance_path = root / "provenance.jsonl"
    provenance_path.write_text(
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
        "entity_count": sum(entity_counts.values()),
        "candidate_labels_complete": False,
        "concept_partition": "phase3_train_v2_external_kb",
        "template_families": [name for name, _ in TEMPLATES],
        "entity_type_counts": dict(sorted(entity_counts.items())),
        "concept_pool_sizes": {
            "symptoms": len(SYMPTOMS),
            "diagnoses": len(diagnoses),
            "medications": len(medications),
            "labs": len(LABS),
        },
        "holdout_exclusions": ["dev_holdout_concepts_v1", "shadow_holdout_concepts_v1"],
        "knowledge_base_inputs": {
            "icd10_index": str(Path(icd_index)).replace("\\", "/"),
            "icd10_sha256": _sha256(Path(icd_index)),
            "rxnorm_index": str(Path(rxnorm_index)).replace("\\", "/"),
            "rxnorm_sha256": _sha256(Path(rxnorm_index)),
        },
    }
    write_json(root / "dataset_metadata.json", metadata)
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="data/synthetic/phase3_train_v2")
    parser.add_argument("--icd-index", default="data/knowledge_base/icd10/index.sqlite3")
    parser.add_argument("--rxnorm-index", default="data/knowledge_base/rxnorm/index.sqlite3")
    parser.add_argument("--count", type=int, default=600)
    parser.add_argument("--seed", type=int, default=20260716)
    parser.add_argument("--diagnosis-pool-size", type=int, default=400)
    parser.add_argument("--medication-pool-size", type=int, default=400)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    try:
        metadata = generate_dataset(
            args.output_root,
            icd_index=args.icd_index,
            rxnorm_index=args.rxnorm_index,
            count=args.count,
            seed=args.seed,
            diagnosis_pool_size=args.diagnosis_pool_size,
            medication_pool_size=args.medication_pool_size,
            force=args.force,
        )
    except Exception as exc:
        print(f"Phase 3 data generation failed: {exc}", file=sys.stderr)
        return 1
    print(f"documents={metadata['document_count']}")
    print(f"entities={metadata['entity_count']}")
    print(f"concept_pool_sizes={metadata['concept_pool_sizes']}")
    print(f"output_root={args.output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
