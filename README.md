# Viettel AI Race: Clinical Concept Extraction, Normalization & Ontological Reasoning

Dự án phát triển hệ thống trí tuệ nhân tạo (AI) xử lý văn bản y khoa tự do tiếng Việt/Anh để tự động nhận diện thực thể lâm sàng, phát hiện quan hệ ngữ cảnh (assertions), và chuẩn hóa mã định danh (normalization) theo chuẩn quốc tế ICD-10 và RxNorm.

Đây là giải pháp tham gia cuộc thi **Viettel AI Race** với thiết kế lai (hybrid pipeline) chạy ngoại tuyến (offline) hoàn chỉnh, kết hợp sức mạnh của mô hình Deep Learning (GLiNER, DistilBERT) và các bộ luật suy luận y học (rule-based reasoning).

---

## 1. Bài toán & Mục tiêu

Hệ thống xử lý các hồ sơ EHR, ghi chú bác sĩ, kết quả xét nghiệm... dạng văn bản tự do để trả về cấu trúc dữ liệu JSON chuẩn hóa gồm các thành phần:

1. **Nhận diện thực thể (Clinical NER):** Nhận diện 5 loại thực thể chính:
   - `TRIỆU_CHỨNG` (ho đờm xanh, sốt, đau ngực...)
   - `TÊN_XÉT_NGHIỆM` (WBC, NEUT%, Glucose...)
   - `KẾT_QUẢ_XÉT_NGHIỆM` (14.43, 76.4, 8.2 mmol/L...)
   - `CHẨN_ĐOÁN` (trào ngược dạ dày, tăng huyết áp...)
   - `THUỐC` (amlodipine 10 mg, Capsaicin 0.38 MG/ML...)
2. **Xác định ngữ cảnh (Assertion Detection):** Gán các nhãn bổ trợ:
   - `isNegated`: Thực thể bị phủ định (ví dụ: *không ho*).
   - `isFamily`: Liên quan đến gia đình/người nhà bệnh nhân.
   - `isHistorical`: Tiền sử bệnh lý hoặc tiền sử sử dụng thuốc.
3. **Chuẩn hóa khái niệm (Concept Normalization):**
   - Ánh xạ thực thể `CHẨN_ĐOÁN` sang mã chuẩn **ICD-10**.
   - Ánh xạ thực thể `THUỐC` sang mã chuẩn **RxNorm**.

---

## 2. Kiến trúc Hệ thống (Pipeline Architecture)

Hệ thống được thiết kế dạng **Hybrid Pipeline** thay vì sử dụng LLM end-to-end nhằm đảm bảo độ chính xác cao về span ký tự, hạn chế hiện tượng ảo giác (hallucination) mã ICD/RxNorm, và hoạt động mượt mà offline.

```mermaid
graph TD
    A[Văn bản Y khoa Đầu vào] --> B[Chuẩn hóa văn bản nội bộ]
    B --> C[Phát hiện thực thể ứng cử]
    C --> C1[Rule-based drug/lab spans]
    C --> C2[Transformer NER / GLiNER]
    C --> C3[Dictionary / Supervised Lexicon]
    C1 & C2 & C3 --> D[Merge & Giải quyết xung đột Span]
    D --> E[Phân loại loại thực thể - Type Classification]
    E --> F[Bộ suy luận Assertion - Rules + Transformer]
    F --> G[Chuẩn hóa Khái niệm - Normalization]
    G --> G1[Diagnosis -> ICD-10 SQLite FTS5]
    G --> G2[Drug -> RxNorm SQLite + Cross-Encoder Reranker]
    G1 & G2 --> H[Bộ lọc Schema - Output Validator]
    H --> I[Xuất file JSON chuẩn hóa]
```

---

## 3. Cấu trúc Thư mục Dự án

```text
├── configs/                  # Các cấu hình chạy production (v1 -> v5)
├── src/
│   └── clinical_concepts/    # Mã nguồn chính của pipeline xử lý
│       ├── assertions/       # Mô hình phân loại assertion
│       ├── entity_extraction/# Trích xuất thực thể (rule-based, lab parser...)
│       ├── knowledge_base/   # Ánh xạ từ điển ICD-10 và RxNorm
│       ├── ner/              # Nhận diện thực thể bằng mô hình transformer
│       ├── postprocessing/   # Gom nhóm span và giải quyết chồng lấn
│       ├── reranking/        # Tái xếp hạng candidate bằng cross-encoder
│       └── schema.py         # Định nghĩa cấu trúc dữ liệu thực thể
├── scripts/                  # Các kịch bản chạy chạy inference, training, eval
│   ├── run_inference.py      # Entrypoint chạy suy luận chính
│   ├── package_submission.py # Đóng gói zip nộp bài deterministic
│   └── validate_output.py    # Kiểm tra tính hợp lệ của schema output
├── requirements-lock.txt     # Danh sách thư viện bị khóa phiên bản
└── README.md                 # Hướng dẫn này
```

---

## 4. Nhật ký Phát triển & Tài liệu Kỹ thuật Chi tiết (Lịch sử)

## Production v5 GLiNER discovery

Profile đang dùng để nộp lại là `configs/phase7_production_v5.json`:

| Thành phần | Chính sách v5 |
| --- | --- |
| Extraction | GLiNER multilingual 209M zero-shot kết hợp rule và alias từ ICD-10/RxNorm đã khóa |
| NER precision gate | Chỉ giữ chẩn đoán do model đề xuất khi local ICD-10 retrieval trả candidate |
| Assertion | rule có scope; Phase 4 classifier không được promote vì giảm điểm robustness |
| ICD-10 | SQLite FTS5 lexical retrieval |
| RxNorm | SQLite FTS5 + Phase 5 cross-encoder |
| Runtime | offline, seed `20260724`, strict artifact checksum gate |

V1 đạt leaderboard `4.06840`; v2 đạt `9.90450` với `WER=91.1566`, assertion
Jaccard `10.6298` và candidate Jaccard `10.1562`. Các chỉ số public chỉ được dùng
như tín hiệu aggregate, không dùng nhãn, lỗi hay nội dung từng file để tinh chỉnh.

V3 calibrate confidence theo type trên independent dev và 25 LLM draft độc lập.
Threshold `CHẨN_ĐOÁN=0.90` và `THUỐC=0.80` làm full dev tăng từ
`0.922782` lên `0.952108`; robustness final tăng từ `0.128906` lên `0.135053`,
exact-span F1 tăng từ `0.128778` lên `0.136778`.

V3 đạt leaderboard `13.23600`. V4 đạt `14.30090` với `WER=88.1607`, assertion
Jaccard `13.2411` và candidate Jaccard `16.9419`. V5 thay token classifier bằng
GLiNER multilingual cho span discovery. Trên independent dev, final tăng
`0.952108 → 0.961824`; trên 25 LLM draft khó, final tăng
`0.138029 → 0.310484` và text score tăng `0.200298 → 0.468088`.

## Candidate supervised từ dữ liệu chính thức Part 2

Dữ liệu `input_part2` được khóa bằng seed `20260718` thành `70 train / 15 dev /
15 final_holdout`. Final holdout được đánh dấu sealed và chưa dùng để chọn model
hoặc threshold. Pipeline v5 nguyên trạng trên dev đạt `final=0.193172`, trong khi
checkpoint `models/ner/phase3-official-part2-distilmbert-v1` tại threshold `0.60`
đạt `final=0.323228`, `text=0.532259`, `assertion=0.401431` và
`candidate=0.107801`. Mức tăng final tuyệt đối là `0.130056`, tương đối khoảng
`67.3%`; inference giảm từ `519.0 s` xuống khoảng `173.3 s` cho 15 file.

GT Part 2 có nhiễu biên span: 1.033 entity train/dev có whitespace đầu/cuối,
32 bản ghi trùng và 6 span bắt đầu/kết thúc giữa model token. Artifact huấn luyện
chuẩn hóa các trường hợp này có audit count nhưng không sửa label nguồn. GT cũng
có assertion trên lab test/result trái với đặc tả cũ, nên evaluator hỗ trợ cả
`--assertion-scope legacy` và `--assertion-scope all`.

Candidate mới chưa được promote thành release cuối vì candidate label Part 2 còn
thưa và final holdout chưa được đánh giá. Báo cáo chính nằm tại
`logs/official_part2_distilmbert_v1_threshold_selection.json`.

Vòng supervised v2 chỉ dùng 70 file train đã bổ sung mention memory có provenance,
positive-only candidate memory và assertion classifier theo context. Trên 15 file dev,
cấu hình tốt nhất giữ NER threshold toàn cục `0.60`, không cho lexicon tạo entity mới,
nhưng cho alias train mở rộng span model cùng type khi alias bao trọn span. Profile dùng
candidate memory, assertion model và assertion memory agreement `0.80`. Kết quả là
`text=0.589627`, `assertion=0.599346`, `candidate=0.158369`, `final=0.420039`.
Lexicon span độc lập và threshold triệu chứng `0.70` đều bị loại vì làm final giảm.

Vòng generalization v2 bổ sung ensemble bảo thủ: GLiNER chỉ được thêm chẩn đoán khi
span không chồng lấn dự đoán chính và đã có ICD candidate độc lập. Policy thêm 54 entity,
tăng matched entity `1693 → 1722` và đạt `text=0.598103`, `assertion=0.609706`,
`candidate=0.151557`, `final=0.422966`. Weighted NER v2 giảm final còn `0.398336` nên
bị loại. Reranker huấn luyện từ official train với concept-disjoint internal validation
không làm thay đổi candidate/final trên dev nên chưa được promote.

Official dev được freeze sau vòng này; không tiếp tục tune threshold/rule/model bằng dev.
Sealed final holdout vẫn chưa được mở; `0.422966` chưa đủ cơ sở tuyên bố hệ thống đạt
70-80%.

Lệnh dưới đây tạo primary prediction `0.420039`. Profile ensemble tốt nhất sau đó dùng
`scripts/merge_prediction_ensembles.py` để thêm candidate-backed diagnosis từ một lượt
GLiNER v5 độc lập và dùng `scripts/apply_assertion_model.py` để gán lại assertion.

```powershell
python scripts/run_inference.py `
  --input-dir data/official_part2/dev/input `
  --output-dir outputs/official_part2_best `
  --mode hybrid --kb-span-mode all `
  --entity-lexicon data/knowledge_base/official_part2/entity_lexicon_v1.json `
  --no-entity-lexicon-spans `
  --entity-lexicon-expand-model-spans `
  --ner-model-dir models/ner/phase3-official-part2-distilmbert-v1 `
  --ner-min-confidence 0.60 `
  --assertion-mode model `
  --assertion-model-dir models/assertion/phase4-official-part2-distilmbert-v1 `
  --assertion-memory-minimum-agreement 0.80 `
  --candidate-mode hybrid `
  --reranker-model-dir models/reranker/phase5-distilmbert-v1 `
  --reranker-vocabularies RXNORM `
  --seed 20260718
```

Decision log aggregate-only của vòng này nằm tại
`logs/official_part2_generalization_round_v2_decision.json`. Các vòng tiếp theo phải chọn
kiến trúc bằng document/concept-disjoint cross-validation chỉ trong official train.

Artifact v5 đã validate đủ 100 file là `output_v5.zip`, SHA-256
`e0f1f82236339f23877ddee618f1d3ae5a734bdb2fe4121cb6ec09e65fe3ed62`.
V5 chưa có điểm leaderboard; manual holdout review vẫn đang chờ đồng nghiệp hoàn tất.

Hệ thống offline trích xuất khái niệm y khoa từ văn bản Việt/Anh, xác định
span nguyên văn, loại thực thể, assertion và ánh xạ chẩn đoán/thuốc sang
ICD-10/RxNorm. Đây là gói tái lập Phase 7; đặc tả đầy đủ nằm trong
`DEBAI.md`, còn quyết định kỹ thuật và lịch sử phase nằm trong `PLAN.md`.

## Trạng thái release v1 (lịch sử)

Production profile v1 được khóa tại `configs/phase6_production.json`:

| Thành phần | Chính sách production |
| --- | --- |
| Extraction | rule-based, giữ offset nguyên bản |
| Assertion | hybrid rule + Phase 4 classifier |
| ICD-10 | SQLite FTS5 lexical retrieval |
| RxNorm | SQLite FTS5 + Phase 5 cross-encoder |
| NER Phase 3 | có artifact để tái lập nhưng bị tắt trong production |
| Runtime | offline, deterministic seed `20260724`, không cần API key |

Phase 6 đạt trên independent dev 30 tài liệu: `text=1.0`,
`assertions=1.0`, `candidates=0.936170`, `final=0.974468`. Đây là dev
synthetic độc lập nhỏ, không phải bằng chứng về chất lượng private test.
Việc đồng nghiệp duyệt `manual_holdout_review_v1` vẫn đang diễn ra; vì vậy
gói kỹ thuật đã tái lập được nhưng chưa được tuyên bố đạt gate tổng quát hóa
cuối cùng.

## Cấu trúc chính

```text
configs/phase7_production_v5.json   production profile v5 đã khóa
configs/release_inventory_v5.json   allowlist artifact Phase 7 v5
src/clinical_concepts/              pipeline và thư viện
scripts/run_inference.py            entrypoint inference
scripts/validate_output.py          kiểm tra schema/span/toàn bộ batch
scripts/package_submission.py       tạo ZIP deterministic
scripts/verify_reproducibility.py   preflight release offline
models/ner/gliner-multi-v2.1/
models/assertion/phase4-distilmbert-v2/
models/reranker/phase5-distilmbert-v1/
data/knowledge_base/icd10/
data/knowledge_base/rxnorm/
release/phase7-v5/reproducibility_manifest.json
```

Release inventory không chứa public test, output public audit, shadow set,
manual holdout hay candidate holdout. Verifier từ chối các đường dẫn này kể
cả khi chúng bị thêm nhầm vào config sau này.

## Yêu cầu hệ thống

- Python `3.10`; release đã kiểm thử bằng `3.10.5`.
- Tối thiểu 5 GB dung lượng cho source, model, KB và training artifact; wheelhouse
  offline cần thêm dung lượng riêng.
- Runtime CPU được hỗ trợ; CUDA là tùy chọn nếu bộ wheel tương ứng đã được
  chuẩn bị trên máy có mạng.
- UTF-8 và SQLite có FTS5. Python chính thức trên Windows đã dùng trong lần
  kiểm thử có FTS5.

Dependency trực tiếp nằm trong `requirements.txt`. Toàn bộ dependency runtime
đã khóa phiên bản trong `requirements-lock.txt`. `requirements-training.txt`
thêm `pypdf` để dựng lại dữ liệu ICD từ PDF.

## Chuẩn bị môi trường offline

Trên máy staging có mạng và cùng hệ điều hành/kiến trúc với máy đích:

```powershell
py -3.10 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip download `
  --requirement requirements-training.txt `
  --dest wheelhouse
```

Chuyển toàn bộ repository cùng thư mục `wheelhouse/` sang máy offline. Cài
đặt mà không truy cập package index:

```powershell
py -3.10 -m venv .venv
.venv\Scripts\python -m pip install `
  --no-index `
  --find-links wheelhouse `
  --requirement requirements-training.txt
```

Nếu máy đích chỉ chạy inference, có thể dùng `requirements-lock.txt` thay cho
`requirements-training.txt`. Wheelhouse không được commit trong release hiện
tại vì phụ thuộc hệ điều hành; phải tạo trên máy staging phù hợp trước khi
chuyển sang môi trường offline.

## Kiểm tra release

Chạy tại thư mục gốc repository:

```powershell
$env:PYTHONPATH = "src"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
python scripts/verify_reproducibility.py `
  --report-path logs/phase7_preflight_v5.json
```

Preflight chỉ thành công khi đồng thời thỏa mãn:

1. Mọi file trong allowlist có đúng size và SHA-256.
2. Dependency runtime khớp lockfile.
3. Ba model production khớp model manifest nội bộ.
4. Hai SQLite KB và promotion decision khớp production config.
5. Không có dữ liệu protected trong release inventory.

Sau bất kỳ thay đổi hợp lệ nào đối với source/tài liệu/config, người phát
hành phải sinh lại manifest rồi chạy preflight:

```powershell
python scripts/build_reproducibility_manifest.py --force
python scripts/verify_reproducibility.py
```

Không sinh lại manifest để che một thay đổi không rõ nguồn gốc trong model,
KB hoặc dữ liệu huấn luyện.

## Chạy inference

Đặt các file `.txt` trực tiếp trong `input/`, sau đó chạy:

```powershell
$env:PYTHONPATH = "src"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
python scripts/run_inference.py `
  --config configs/phase7_production_v5.json `
  --input-dir input `
  --output-dir output_v5 `
  --runtime-log logs/phase7_v5_runtime.json
```

Production config không cho phép CLI thay đổi mode, model, KB, seed hay phạm
vi reranker. Chỉ input/output/log, device và batch size là tham số vận hành.
Mỗi lỗi file được cô lập; một batch có lỗi sẽ không được package thành công.

Kiểm tra output và tạo ZIP:

```powershell
python scripts/validate_output.py `
  --input-dir input `
  --output-dir output_v5

python scripts/package_submission.py `
  --input-dir input `
  --output-dir output_v5 `
  --zip-path output_v5.zip `
  --report-path logs/phase7_v5_submission.json `
  --force
```

ZIP được tạo với thứ tự file và timestamp cố định. Cùng một output hợp lệ sẽ
cho cùng SHA-256.

## Dựng lại knowledge base

Nguồn đã khóa và manifest nguồn nằm trong `data/external/icd10/` và
`data/external/rxnorm/`. Việc dựng index không gọi mạng:

```powershell
python scripts/build_icd_index.py `
  --source-dir data/external/icd10 `
  --output-dir data/knowledge_base/icd10_rebuilt

python scripts/build_rxnorm_index.py `
  --source-dir data/external/rxnorm `
  --output-dir data/knowledge_base/rxnorm_rebuilt
```

Không thay index production bằng bản rebuild cho tới khi so sánh schema,
thống kê concept/alias và cập nhật production config cùng checksum theo một
release mới.

## Tái huấn luyện

Các lệnh dưới đây ghi checkpoint vào thư mục mới, không đè artifact đã khóa:

```powershell
python scripts/train_ner.py `
  --config configs/phase3_distilmbert_v3.json `
  --output-dir models/retrained/phase3-distilmbert-v3

python scripts/train_ner.py `
  --config configs/phase3_official_part2_distilmbert_v1.json `
  --output-dir models/retrained/phase3-official-part2-distilmbert-v1

python scripts/train_assertion.py `
  --config configs/phase4_distilmbert_v2.json `
  --output-dir models/retrained/phase4-distilmbert-v2

python scripts/train_reranker.py `
  --config configs/phase5_distilmbert_v1.json `
  --output-dir models/retrained/phase5-distilmbert-v1
```

Training dùng seed trong từng config. Kết quả có thể khác nhẹ giữa CPU/GPU,
phiên bản driver hoặc kernel toán học dù dữ liệu và seed giống nhau. Một
checkpoint retrain chỉ được đưa vào production sau ablation độc lập, candidate
gate tương ứng và một release manifest mới.

## Kiểm thử

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```

Test bao phủ offset, schema, extraction/assertion/candidate, model data,
holdout isolation, deterministic packaging, production config lock và Phase 7
manifest.

## Benchmark tham khảo

Máy đo: Windows `10.0.26200`, Intel Core Ultra 5 125H, 18 logical processor,
15.50 GiB RAM, Python `3.10.5`, PyTorch `2.13.0+cpu`; không phát hiện NVIDIA
CLI nên phép đo dùng CPU.

- Independent dev 30 file: cold run `124.68 s`, processing `51.50 s`, p95
  `2.18 s/file`.
- Public runtime audit 100 file: cold run `468.24 s`, processing `398.24 s`,
  p95 `10.42 s/file`, không crash và 100/100 output hợp lệ.
- `tracemalloc` peak khoảng `247 MB`; đây chỉ là Python allocation, không phải
  RSS hay toàn bộ tensor/native memory.

Public audit chỉ dùng để đo runtime/schema sau khi freeze. Nội dung và lỗi từng
file không được dùng để viết rule, dictionary, threshold hoặc candidate.

## Provenance và giới hạn

- ICD-10: phụ lục Việt Nam 2026 đã khóa checksum, cộng synonym bổ sung có
  provenance trong source manifest.
- RxNorm: Current Prescribable Content `2026-07-06`, lưu ZIP và checksum cục bộ.
- NER production: `urchade/gliner_multi-v2.1`, 209M parameters, Apache-2.0;
  checkpoint và tokenizer được đóng gói cục bộ để chạy offline.
- Encoder nền: `distilbert-base-multilingual-cased`, resolved revision và
  license nằm trong `models/base/.../download_manifest.json`.
- Không gọi API inference ngoài; các script download chỉ phục vụ chuẩn bị nguồn
  trên máy có mạng và không tham gia production runtime.
- Phase 3 DistilBERT NER không được promote; GLiNER được promote sau ablation
  trên independent dev và LLM draft khó.
- GLiNER hiện dùng cửa sổ 300 từ; runtime public ghi nhận hai cửa sổ bị backend
  truncate ở 384 subword. Cần chuyển sang token-budget window ở release sau.
- Candidate holdout Phase 5 là KB-derived synthetic; ICD reranker bị giữ ngoài
  production vì regression, chỉ RxNorm được promote.
- Manual clinical holdout vẫn chờ human review. Không được đổi trạng thái thành
  `human approved` nếu chưa có người thật duyệt.
