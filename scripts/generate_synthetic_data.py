"""Generate independent train, development, and shadow-private clinical notes."""

from __future__ import annotations

import argparse
import hashlib
import random
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.io import write_json
from clinical_concepts.schema import DIAGNOSIS, LAB_RESULT, LAB_TEST, MEDICATION, SYMPTOM
from clinical_concepts.validator import validate_output_entities

SOURCE_PROVENANCE = "manually_authored_general_clinical_seed_v1"
GENERATOR_VERSION = 1


@dataclass(frozen=True, slots=True)
class ConceptPartition:
    symptoms: tuple[str, ...]
    diagnoses: tuple[str, ...]
    medications: tuple[tuple[str, str], ...]
    labs: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class ClinicalSample:
    positive_symptom: str
    negated_symptom: str
    current_diagnosis: str
    historical_diagnosis: str
    family_diagnosis: str
    medication: str
    lab_name: str
    lab_result: str


class AnnotatedTextBuilder:
    def __init__(self) -> None:
        self._parts: list[str] = []
        self._entities: list[dict[str, object]] = []
        self._length = 0

    def text(self, value: str) -> None:
        self._parts.append(value)
        self._length += len(value)

    def entity(
        self,
        value: str,
        entity_type: str,
        assertions: tuple[str, ...] = (),
    ) -> None:
        start = self._length
        self.text(value)
        self._entities.append(
            {
                "text": value,
                "type": entity_type,
                "candidates": [],
                "assertions": list(assertions),
                "position": [start, self._length],
            }
        )

    def build(self) -> tuple[str, list[dict[str, object]]]:
        return "".join(self._parts), list(self._entities)


TRAIN_CONCEPTS = ConceptPartition(
    symptoms=(
        "đau đầu",
        "ho khan",
        "buồn nôn",
        "đau bụng âm ỉ",
        "chóng mặt",
        "mệt mỏi",
        "khó ngủ",
        "tiêu chảy",
        "đau khớp gối",
        "nghẹt mũi",
        "đau họng",
        "chán ăn",
    ),
    diagnoses=(
        "viêm phế quản cấp",
        "đái tháo đường type 2",
        "viêm dạ dày",
        "hen phế quản",
        "thiếu máu thiếu sắt",
        "viêm khớp dạng thấp",
        "suy giáp",
        "rối loạn lipid máu",
        "viêm mũi dị ứng",
        "đau nửa đầu",
    ),
    medications=(
        ("paracetamol", "500 mg"),
        ("metformin", "500 mg"),
        ("omeprazole", "20 mg"),
        ("salbutamol", "2 mg"),
        ("levothyroxine", "50 mcg"),
        ("atorvastatin", "20 mg"),
        ("amoxicillin", "500 mg"),
        ("ibuprofen", "400 mg"),
        ("loratadine", "10 mg"),
        ("ferrous sulfate", "325 mg"),
    ),
    labs=(
        ("Glucose huyết", "7,8 mmol/L"),
        ("Hemoglobin", "112 g/L"),
        ("Creatinine huyết thanh", "96 µmol/L"),
        ("Bạch cầu", "11,2 G/L"),
        ("Tiểu cầu", "245 G/L"),
        ("ALT", "48 U/L"),
        ("AST", "42 U/L"),
        ("Cholesterol toàn phần", "5,9 mmol/L"),
        ("Natri máu", "138 mmol/L"),
        ("Kali máu", "3,7 mmol/L"),
    ),
)

DEV_CONCEPTS = ConceptPartition(
    symptoms=(
        "đau vùng thượng vị",
        "khò khè",
        "tê đầu ngón tay",
        "hồi hộp",
        "tiểu buốt",
        "ngứa da",
        "sụt cân không chủ ý",
        "đau vai trái",
        "ợ chua",
        "nhìn mờ thoáng qua",
    ),
    diagnoses=(
        "viêm xoang mạn tính",
        "bệnh thận mạn giai đoạn 3",
        "trào ngược dạ dày thực quản",
        "hội chứng ống cổ tay",
        "nhiễm trùng đường tiểu",
        "cường giáp",
        "vảy nến thể mảng",
        "rối loạn nhịp trên thất",
    ),
    medications=(
        ("losartan", "50 mg"),
        ("pantoprazole", "40 mg"),
        ("cetirizine", "10 mg"),
        ("gabapentin", "300 mg"),
        ("nitrofurantoin", "100 mg"),
        ("bisoprolol", "5 mg"),
        ("methimazole", "5 mg"),
        ("calcipotriol", "50 mcg/g"),
    ),
    labs=(
        ("TSH", "0,18 mIU/L"),
        ("FT4", "26 pmol/L"),
        ("eGFR", "52 mL/phút/1,73m2"),
        ("CRP", "18 mg/L"),
        ("HbA1c", "7,1 %"),
        ("Ferritin", "24 ng/mL"),
        ("Acid uric", "465 µmol/L"),
        ("Protein niệu", "0,42 g/24 giờ"),
    ),
)

SHADOW_CONCEPTS = ConceptPartition(
    symptoms=(
        "đau quanh rốn",
        "ho ra máu lượng ít",
        "cứng khớp buổi sáng",
        "tiểu đêm nhiều lần",
        "bỏng rát sau xương ức",
        "nghe kém một bên",
        "đau bắp chân khi đi bộ",
        "run đầu chi",
    ),
    diagnoses=(
        "viêm tụy mạn",
        "giãn phế quản",
        "lupus ban đỏ hệ thống",
        "tăng sản tuyến tiền liệt lành tính",
        "co thắt tâm vị",
        "u dây thần kinh thính giác",
        "bệnh động mạch ngoại biên",
        "bệnh Parkinson",
    ),
    medications=(
        ("pancrelipase", "25000 units"),
        ("azithromycin", "250 mg"),
        ("hydroxychloroquine", "200 mg"),
        ("tamsulosin", "0,4 mg"),
        ("nifedipine", "10 mg"),
        ("carbidopa levodopa", "25/100 mg"),
        ("cilostazol", "100 mg"),
        ("prednisolone", "5 mg"),
    ),
    labs=(
        ("Lipase huyết thanh", "180 U/L"),
        ("Bổ thể C3", "0,72 g/L"),
        ("PSA toàn phần", "6,4 ng/mL"),
        ("Kháng thể ANA", "1:320"),
        ("Tốc độ máu lắng", "48 mm/giờ"),
        ("CA 19-9", "52 U/mL"),
        ("CK toàn phần", "310 U/L"),
        ("Albumin niệu", "86 mg/g"),
    ),
)


def _sample_concepts(rng: random.Random, concepts: ConceptPartition) -> ClinicalSample:
    positive_symptom, negated_symptom = rng.sample(concepts.symptoms, 2)
    current_diagnosis, historical_diagnosis, family_diagnosis = rng.sample(
        concepts.diagnoses,
        3,
    )
    medication_name, strength = rng.choice(concepts.medications)
    lab_name, lab_result = rng.choice(concepts.labs)
    return ClinicalSample(
        positive_symptom=positive_symptom,
        negated_symptom=negated_symptom,
        current_diagnosis=current_diagnosis,
        historical_diagnosis=historical_diagnosis,
        family_diagnosis=family_diagnosis,
        medication=f"{medication_name} {strength}",
        lab_name=lab_name,
        lab_result=lab_result,
    )


def _train_structured(sample: ClinicalSample) -> tuple[str, list[dict[str, object]]]:
    b = AnnotatedTextBuilder()
    b.text("1. Lý do khám\nNgười bệnh đến khám vì ")
    b.entity(sample.positive_symptom, SYMPTOM)
    b.text(". Không ghi nhận ")
    b.entity(sample.negated_symptom, SYMPTOM, ("isNegated",))
    b.text(".\n2. Tiền sử\nĐã từng được chẩn đoán ")
    b.entity(sample.historical_diagnosis, DIAGNOSIS, ("isHistorical",))
    b.text(". Mẹ người bệnh mắc ")
    b.entity(sample.family_diagnosis, DIAGNOSIS, ("isFamily",))
    b.text(". Thuốc đã dùng trước đợt khám: ")
    b.entity(sample.medication, MEDICATION, ("isHistorical",))
    b.text(".\n3. Cận lâm sàng\n")
    b.entity(sample.lab_name, LAB_TEST)
    b.text(": ")
    b.entity(sample.lab_result, LAB_RESULT)
    b.text(".\nChẩn đoán hiện tại: ")
    b.entity(sample.current_diagnosis, DIAGNOSIS)
    b.text(".\n")
    return b.build()


def _train_bullets(sample: ClinicalSample) -> tuple[str, list[dict[str, object]]]:
    b = AnnotatedTextBuilder()
    b.text("TRIỆU CHỨNG\n- ")
    b.entity(sample.positive_symptom, SYMPTOM)
    b.text("\n- Không có ")
    b.entity(sample.negated_symptom, SYMPTOM, ("isNegated",))
    b.text("\nBỆNH SỬ CŨ\n- ")
    b.entity(sample.historical_diagnosis, DIAGNOSIS, ("isHistorical",))
    b.text("\n- Cha bệnh nhân đang điều trị ")
    b.entity(sample.family_diagnosis, DIAGNOSIS, ("isFamily",))
    b.text("\n- Thuốc từng sử dụng: ")
    b.entity(sample.medication, MEDICATION, ("isHistorical",))
    b.text("\nXÉT NGHIỆM\n- ")
    b.entity(sample.lab_name, LAB_TEST)
    b.text(" = ")
    b.entity(sample.lab_result, LAB_RESULT)
    b.text("\nKẾT LUẬN\n- ")
    b.entity(sample.current_diagnosis, DIAGNOSIS)
    b.text("\n")
    return b.build()


def _train_compact(sample: ClinicalSample) -> tuple[str, list[dict[str, object]]]:
    b = AnnotatedTextBuilder()
    b.text("Khám hiện tại: ")
    b.entity(sample.positive_symptom, SYMPTOM)
    b.text("; không thấy ")
    b.entity(sample.negated_symptom, SYMPTOM, ("isNegated",))
    b.text(". Tiền căn: ")
    b.entity(sample.historical_diagnosis, DIAGNOSIS, ("isHistorical",))
    b.text(". Gia đình có người mắc ")
    b.entity(sample.family_diagnosis, DIAGNOSIS, ("isFamily",))
    b.text(". Trước đây dùng ")
    b.entity(sample.medication, MEDICATION, ("isHistorical",))
    b.text(". ")
    b.entity(sample.lab_name, LAB_TEST)
    b.text(" ")
    b.entity(sample.lab_result, LAB_RESULT)
    b.text(". Đánh giá: ")
    b.entity(sample.current_diagnosis, DIAGNOSIS)
    b.text(".\n")
    return b.build()


def _dev_narrative(sample: ClinicalSample) -> tuple[str, list[dict[str, object]]]:
    b = AnnotatedTextBuilder()
    b.text("Trong lần khám này, người bệnh mô tả ")
    b.entity(sample.positive_symptom, SYMPTOM)
    b.text(" nhưng phủ nhận ")
    b.entity(sample.negated_symptom, SYMPTOM, ("isNegated",))
    b.text(". Hồ sơ cũ ghi nhận ")
    b.entity(sample.historical_diagnosis, DIAGNOSIS, ("isHistorical",))
    b.text(". Về gia đình, chị gái bệnh nhân đang điều trị ")
    b.entity(sample.family_diagnosis, DIAGNOSIS, ("isFamily",))
    b.text(". Trước đợt này người bệnh từng sử dụng ")
    b.entity(sample.medication, MEDICATION, ("isHistorical",))
    b.text(". Kết quả ")
    b.entity(sample.lab_name, LAB_TEST)
    b.text(" là ")
    b.entity(sample.lab_result, LAB_RESULT)
    b.text(". Bác sĩ kết luận ")
    b.entity(sample.current_diagnosis, DIAGNOSIS)
    b.text(".\n")
    return b.build()


def _dev_consult(sample: ClinicalSample) -> tuple[str, list[dict[str, object]]]:
    b = AnnotatedTextBuilder()
    b.text("Ghi nhận khi hội chẩn\nBiểu hiện nổi bật là ")
    b.entity(sample.positive_symptom, SYMPTOM)
    b.text(". Người bệnh nói không hề có ")
    b.entity(sample.negated_symptom, SYMPTOM, ("isNegated",))
    b.text(". Một chẩn đoán trong bệnh án trước là ")
    b.entity(sample.historical_diagnosis, DIAGNOSIS, ("isHistorical",))
    b.text(". Anh trai được theo dõi vì ")
    b.entity(sample.family_diagnosis, DIAGNOSIS, ("isFamily",))
    b.text(". Đơn thuốc cũ có ")
    b.entity(sample.medication, MEDICATION, ("isHistorical",))
    b.text(". Chỉ số ")
    b.entity(sample.lab_name, LAB_TEST)
    b.text(" đo được ")
    b.entity(sample.lab_result, LAB_RESULT)
    b.text(". Nhận định sau hội chẩn: ")
    b.entity(sample.current_diagnosis, DIAGNOSIS)
    b.text(".\n")
    return b.build()


def _shadow_referral_prose(sample: ClinicalSample) -> tuple[str, list[dict[str, object]]]:
    b = AnnotatedTextBuilder()
    b.text("Ghi chú chuyển tuyến: Theo lời kể, ")
    b.entity(sample.positive_symptom, SYMPTOM)
    b.text(" xuất hiện rải rác. Người bệnh cho biết ")
    b.entity(sample.negated_symptom, SYMPTOM, ("isNegated",))
    b.text(" chưa từng xảy ra. Nhiều năm trước bác sĩ từng xác định ")
    b.entity(sample.historical_diagnosis, DIAGNOSIS, ("isHistorical",))
    b.text(". Trong họ hàng có một người cô được chẩn đoán ")
    b.entity(sample.family_diagnosis, DIAGNOSIS, ("isFamily",))
    b.text(". Toa mang theo khi đến khám gồm ")
    b.entity(sample.medication, MEDICATION, ("isHistorical",))
    b.text(". Phiếu sinh hóa ghi ")
    b.entity(sample.lab_name, LAB_TEST)
    b.text(" với mức ")
    b.entity(sample.lab_result, LAB_RESULT)
    b.text(". Kết luận chuyên môn nghiêng về ")
    b.entity(sample.current_diagnosis, DIAGNOSIS)
    b.text(".\n")
    return b.build()


def _shadow_pipe_form(sample: ClinicalSample) -> tuple[str, list[dict[str, object]]]:
    b = AnnotatedTextBuilder()
    b.text("VẤN ĐỀ CHÍNH | ")
    b.entity(sample.positive_symptom, SYMPTOM)
    b.text("\nĐIỀU KHÔNG XUẤT HIỆN | ")
    b.entity(sample.negated_symptom, SYMPTOM, ("isNegated",))
    b.text("\nBỆNH ĐÃ MẮC | ")
    b.entity(sample.historical_diagnosis, DIAGNOSIS, ("isHistorical",))
    b.text("\nTHÔNG TIN HỌ HÀNG | ")
    b.entity(sample.family_diagnosis, DIAGNOSIS, ("isFamily",))
    b.text("\nTOA MANG THEO | ")
    b.entity(sample.medication, MEDICATION, ("isHistorical",))
    b.text("\nSINH HÓA | ")
    b.entity(sample.lab_name, LAB_TEST)
    b.text(" | ")
    b.entity(sample.lab_result, LAB_RESULT)
    b.text("\nCHẨN ĐOÁN RA VIỆN | ")
    b.entity(sample.current_diagnosis, DIAGNOSIS)
    b.text("\n")
    return b.build()


def _shadow_patient_letter(sample: ClinicalSample) -> tuple[str, list[dict[str, object]]]:
    b = AnnotatedTextBuilder()
    b.text("Thư gửi bác sĩ tiếp nhận. Gần đây người bệnh thường gặp ")
    b.entity(sample.positive_symptom, SYMPTOM)
    b.text(", riêng ")
    b.entity(sample.negated_symptom, SYMPTOM, ("isNegated",))
    b.text(" thì chưa từng gặp. Khoảng nhiều năm về trước đã xác lập ")
    b.entity(sample.historical_diagnosis, DIAGNOSIS, ("isHistorical",))
    b.text(". Một thành viên bên ngoại hiện mang chẩn đoán ")
    b.entity(sample.family_diagnosis, DIAGNOSIS, ("isFamily",))
    b.text(". Trong túi thuốc người bệnh mang theo có ")
    b.entity(sample.medication, MEDICATION, ("isHistorical",))
    b.text(". Phiếu kiểm tra ghi nhận ")
    b.entity(sample.lab_name, LAB_TEST)
    b.text(" ở mức ")
    b.entity(sample.lab_result, LAB_RESULT)
    b.text(". Chẩn đoán khi chuyển tiếp là ")
    b.entity(sample.current_diagnosis, DIAGNOSIS)
    b.text(".\n")
    return b.build()


Template = Callable[[ClinicalSample], tuple[str, list[dict[str, object]]]]

TRAIN_TEMPLATES: tuple[tuple[str, Template], ...] = (
    ("train_structured_sections", _train_structured),
    ("train_bullet_sections", _train_bullets),
    ("train_compact_summary", _train_compact),
)
DEV_TEMPLATES: tuple[tuple[str, Template], ...] = (
    ("dev_narrative_note", _dev_narrative),
    ("dev_consult_note", _dev_consult),
)
SHADOW_TEMPLATES: tuple[tuple[str, Template], ...] = (
    ("shadow_v2_referral_prose", _shadow_referral_prose),
    ("shadow_v2_pipe_form", _shadow_pipe_form),
    ("shadow_v2_patient_letter", _shadow_patient_letter),
)


def _concept_values(partition: ConceptPartition) -> set[str]:
    values = set(partition.symptoms) | set(partition.diagnoses)
    values.update(name for name, _ in partition.medications)
    values.update(name for name, _ in partition.labs)
    return {value.casefold() for value in values}


def validate_concept_holdout() -> None:
    partitions = {
        "train": _concept_values(TRAIN_CONCEPTS),
        "dev": _concept_values(DEV_CONCEPTS),
        "shadow": _concept_values(SHADOW_CONCEPTS),
    }
    names = list(partitions)
    for index, left_name in enumerate(names):
        for right_name in names[index + 1 :]:
            overlap = partitions[left_name] & partitions[right_name]
            if overlap:
                raise ValueError(
                    f"concept partitions {left_name}/{right_name} overlap: {sorted(overlap)}"
                )


def _write_dataset(
    root: Path,
    *,
    role: str,
    partition_name: str,
    concepts: ConceptPartition,
    templates: tuple[tuple[str, Template], ...],
    count: int,
    seed: int,
) -> dict[str, object]:
    input_root = root / "input"
    label_root = root / "labels"
    input_root.mkdir(parents=True, exist_ok=True)
    label_root.mkdir(parents=True, exist_ok=True)
    expected_names = {f"{index:04d}" for index in range(1, count + 1)}
    stale_inputs = {path.stem for path in input_root.glob("*.txt")} - expected_names
    stale_labels = {path.stem for path in label_root.glob("*.json")} - expected_names
    if stale_inputs or stale_labels:
        raise ValueError(f"{root} contains stale generated files; use a clean output directory")

    rng = random.Random(seed)
    records: list[dict[str, object]] = []
    type_counts: Counter[str] = Counter()
    text_hashes: set[str] = set()
    entity_count = 0

    for index in range(1, count + 1):
        template_name, template = templates[(index - 1) % len(templates)]
        sample = _sample_concepts(rng, concepts)
        text, entities = template(sample)
        issues = validate_output_entities(entities, text)
        if issues:
            details = "; ".join(f"{issue.path}: {issue.message}" for issue in issues)
            raise ValueError(f"generated record {index} is invalid: {details}")

        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if text_hash in text_hashes:
            raise ValueError(f"duplicate generated document in {role}: {index}")
        text_hashes.add(text_hash)
        stem = f"{index:04d}"
        (input_root / f"{stem}.txt").write_text(text, encoding="utf-8")
        write_json(label_root / f"{stem}.json", entities)
        for entity in entities:
            type_counts[str(entity["type"])] += 1
        entity_count += len(entities)
        records.append(
            {
                "file": f"{stem}.txt",
                "template_family": template_name,
                "concept_partition": partition_name,
            }
        )

    metadata: dict[str, object] = {
        "dataset_role": role,
        "source_provenance": SOURCE_PROVENANCE,
        "generator_version": GENERATOR_VERSION,
        "seed": seed,
        "document_count": count,
        "entity_count": entity_count,
        "candidate_labels_complete": False,
        "concept_partition": partition_name,
        "template_families": [name for name, _ in templates],
        "entity_type_counts": dict(sorted(type_counts.items())),
    }
    write_json(root / "dataset_metadata.json", metadata)
    write_json(root / "records.json", records)
    return metadata


def generate_all(
    output_root: str | Path,
    *,
    train_count: int,
    dev_count: int,
    shadow_count: int,
    seed: int,
) -> dict[str, dict[str, object]]:
    if min(train_count, dev_count, shadow_count) <= 0:
        raise ValueError("all split counts must be positive")

    validate_concept_holdout()
    root = Path(output_root)
    results = {
        "train": _write_dataset(
            root / "synthetic" / "train",
            role="synthetic_train",
            partition_name="train_concepts_v1",
            concepts=TRAIN_CONCEPTS,
            templates=TRAIN_TEMPLATES,
            count=train_count,
            seed=seed,
        ),
        "dev": _write_dataset(
            root / "dev",
            role="independent_dev",
            partition_name="dev_holdout_concepts_v1",
            concepts=DEV_CONCEPTS,
            templates=DEV_TEMPLATES,
            count=dev_count,
            seed=seed + 1,
        ),
        "shadow": _write_dataset(
            root / "shadow_private",
            role="shadow_private",
            partition_name="shadow_holdout_concepts_v1",
            concepts=SHADOW_CONCEPTS,
            templates=SHADOW_TEMPLATES,
            count=shadow_count,
            seed=seed + 2,
        ),
    }

    template_sets = [set(result["template_families"]) for result in results.values()]
    if any(left & right for index, left in enumerate(template_sets) for right in template_sets[index + 1 :]):
        raise ValueError("template families must be disjoint across splits")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="data")
    parser.add_argument("--train-count", type=int, default=300)
    parser.add_argument("--dev-count", type=int, default=30)
    parser.add_argument("--shadow-count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260714)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        results = generate_all(
            args.output_root,
            train_count=args.train_count,
            dev_count=args.dev_count,
            shadow_count=args.shadow_count,
            seed=args.seed,
        )
    except Exception as exc:
        print(f"Synthetic generation failed: {exc}", file=sys.stderr)
        return 1

    for split, metadata in results.items():
        print(
            f"{split}: {metadata['document_count']} documents, "
            f"{metadata['entity_count']} entities"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
