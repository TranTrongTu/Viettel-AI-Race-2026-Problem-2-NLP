# PLAN.md — Viettel AI Race: Clinical Concept Extraction, Normalization and Ontological Reasoning

## 1. Mục tiêu của tài liệu

Tài liệu này là nguồn ngữ cảnh trung tâm để Codex và các thành viên trong nhóm hiểu đầy đủ bài toán, ràng buộc, chiến lược kỹ thuật, cấu trúc mã nguồn, thứ tự triển khai và tiêu chí hoàn thành của dự án.

Codex phải đọc tài liệu này trước khi:

- Tạo mới hoặc chỉnh sửa mã nguồn.
- Đề xuất kiến trúc hệ thống.
- Thêm dependency.
- Huấn luyện hoặc thay đổi mô hình.
- Thay đổi schema dữ liệu.
- Thêm rule, dictionary hoặc knowledge base.
- Viết script inference, evaluation hoặc packaging.
- Tạo dữ liệu synthetic.
- Thay đổi logic ánh xạ ICD-10 hoặc RxNorm.

Mục tiêu cuối cùng là xây dựng một hệ thống có thể chạy offline, tái lập được, xử lý 100 file văn bản y khoa tự do và sinh đúng 100 file JSON theo format Ban Tổ chức. Hệ thống phải đủ ổn định để Ban Tổ chức dựng lại trên private test từ source code, dữ liệu, model weights và README do nhóm cung cấp.

---

## 2. Tóm tắt bài toán

Đầu vào là văn bản y khoa tự do, có thể là:

- Ghi chú bác sĩ.
- Giấy xuất viện.
- Kết quả xét nghiệm.
- Kết quả chẩn đoán hình ảnh.
- Hồ sơ sức khỏe điện tử.
- Danh sách thuốc trước nhập viện.
- Mô tả triệu chứng.
- Chẩn đoán.
- Tiền sử bệnh hoặc tiền sử dùng thuốc.
- Thông tin người nhà.
- Văn bản tiếng Việt, tiếng Anh hoặc trộn Việt–Anh.

Hệ thống phải thực hiện đồng thời các nhiệm vụ sau:

1. Phát hiện các khái niệm y tế trong văn bản.
2. Xác định loại khái niệm.
3. Xác định chính xác span ký tự của khái niệm trong input.
4. Phát hiện ngữ cảnh assertion:
   - Phủ định.
   - Liên quan đến người nhà.
   - Liên quan đến tiền sử.
5. Ánh xạ chẩn đoán sang mã ICD-10.
6. Ánh xạ thuốc sang mã RxNorm.
7. Trả về danh sách candidate phù hợp nhất.
8. Sinh JSON đúng schema.
9. Chạy được offline, không gọi API bên ngoài.
10. Dùng mô hình self-host tối đa 9B parameters nếu sử dụng LLM.

Đây không phải chỉ là bài toán Named Entity Recognition. Hệ thống phải kết hợp:

- Medical NER.
- Span extraction.
- Entity type classification.
- Assertion detection.
- Concept normalization.
- Candidate retrieval.
- Candidate reranking.
- Rule-based parsing.
- Ontological/context reasoning.
- Output validation.

---

## 3. Nhãn thực thể

Hệ thống chỉ được sử dụng 5 loại thực thể sau:

### 3.1 `TRIỆU_CHỨNG`

Mô tả biểu hiện, dấu hiệu hoặc triệu chứng bệnh nhân đang hoặc từng gặp.

Ví dụ:

- `ho`
- `ho đờm xanh`
- `tức ngực`
- `đau thượng vị`
- `ợ hơi`
- `sốt`
- `đau nhức`
- `lo âu`
- `mất ngủ`
- `táo bón`

### 3.2 `TÊN_XÉT_NGHIỆM`

Tên xét nghiệm, chỉ số xét nghiệm hoặc phép đo cận lâm sàng.

Ví dụ:

- `WBC`
- `NEUT%`
- `LYMPH%`
- `HbA1c`
- `Glucose`
- `Creatinine`
- `Tỷ lệ % bạch cầu trung tính`

### 3.3 `KẾT_QUẢ_XÉT_NGHIỆM`

Giá trị kết quả xét nghiệm, có thể kèm đơn vị hoặc khoảng giá trị.

Ví dụ:

- `14,43`
- `76,4`
- `12,8`
- `8,2 mmol/L`
- `120-140 mg/dL`

### 3.4 `CHẨN_ĐOÁN`

Tên bệnh hoặc chẩn đoán của bác sĩ.

Ví dụ:

- `bệnh trào ngược dạ dày - thực quản`
- `tăng huyết áp`
- `đái tháo đường type 2`
- `viêm phổi`

Các thực thể loại này cần có trường `candidates` chứa mã ICD-10.

### 3.5 `THUỐC`

Tên thuốc, hoạt chất, biệt dược hoặc biểu thức thuốc đầy đủ có thể bao gồm:

- Hoạt chất.
- Hàm lượng.
- Đơn vị.
- Dạng bào chế.
- Đường dùng.
- Tần suất.
- Chỉ dẫn dùng thuốc.

Ví dụ:

- `amlodipine 10 mg po daily`
- `aspirin 81 mg po daily`
- `metoprolol succinate xl 50 mg po daily`
- `Chlorpheniramine 0.4 MG/ML`
- `Capsaicin 0.38 MG/ML`

Các thực thể loại này cần có trường `candidates` chứa mã RxNorm.

---

## 4. Assertion

Trường `assertions` chỉ áp dụng cho:

- `TRIỆU_CHỨNG`
- `CHẨN_ĐOÁN`
- `THUỐC`

Giá trị là một danh sách có thể rỗng hoặc chứa tối đa các phần tử sau:

### 4.1 `isNegated`

Khái niệm bị phủ định trong văn bản.

Ví dụ:

- `không ho`
- `không ghi nhận sốt`
- `phủ nhận đau ngực`
- `chưa có khó thở`

### 4.2 `isFamily`

Khái niệm liên quan đến người nhà, gia đình hoặc họ hàng, không phải trực tiếp bệnh nhân.

Ví dụ:

- `mẹ bệnh nhân bị tăng huyết áp`
- `bố bệnh nhân đau bụng tương tự`
- `gia đình có tiền sử đái tháo đường`

### 4.3 `isHistorical`

Khái niệm thuộc tiền sử, trước nhập viện hoặc đã xảy ra trong quá khứ.

Ví dụ:

- `có tiền sử hen suyễn`
- `trước nhập viện sử dụng amlodipine`
- `đã từng điều trị lao`
- `danh sách thuốc trước nhập viện`

Một thực thể có thể mang nhiều assertion đồng thời nếu ngữ cảnh phù hợp.

---

## 5. Candidate mapping

### 5.1 Chẩn đoán → ICD-10

Mỗi thực thể `CHẨN_ĐOÁN` phải có:

```json
"candidates": ["K21.0", "K21.9"]
```

Candidate phải là mã ICD-10 phù hợp nhất với nội dung và ngữ cảnh của thực thể.

Ví dụ:

- `bệnh trào ngược dạ dày - thực quản`
- Candidate có thể gồm `K21.0`, `K21.9`

Không được yêu cầu LLM tự nhớ mã ICD-10. Mã phải được lấy từ knowledge base hoặc index cục bộ.

### 5.2 Thuốc → RxNorm

Mỗi thực thể `THUỐC` phải có:

```json
"candidates": ["308135"]
```

RxNorm mapping phải ưu tiên mức độ cụ thể nhất có thể dựa trên:

- Ingredient.
- Strength.
- Unit.
- Dose form.
- Extended release hoặc immediate release.
- Concentration.
- Brand hoặc generic name.

Ví dụ:

- `amlodipine 10 mg po daily` → `308135`
- `aspirin 81 mg po daily` → `243670`
- `metoprolol succinate xl 50 mg po daily` → `866436`
- `clonazepam 0.5 mg po qam:prn` → `197527`
- `clonazepam 1.5 mg po qhs` → `197528`

`route` và `frequency` có thể giúp xác định span nhưng không phải lúc nào cũng quyết định RxCUI. Strength và dose form thường quan trọng hơn.

---

## 6. Schema output

Mỗi file JSON là một list các dictionary.

Ví dụ:

```json
[
  {
    "text": "amlodipine 10 mg po daily",
    "type": "THUỐC",
    "candidates": ["308135"],
    "assertions": ["isHistorical"],
    "position": [58, 83]
  }
]
```

### 6.1 Quy tắc trường `text`

- Phải là substring liên tục xuất hiện nguyên văn trong input.
- Không được sửa lỗi chính tả trong trường này.
- Không được đổi chữ hoa/chữ thường.
- Không được chuẩn hóa dấu câu.
- Không được xóa hoặc thêm khoảng trắng.
- Không được thay `,` thành `.`.
- Không được rút gọn span nếu ground truth sử dụng cụm dài hơn.

### 6.2 Quy tắc trường `position`

`position` có dạng:

```json
[start, end]
```

Quy ước là end-exclusive theo Python slicing:

```python
input_text[start:end] == entity["text"]
```

Ví dụ:

```python
input_text[58:83] == "amlodipine 10 mg po daily"
```

Đây là yêu cầu bắt buộc. Mọi module hậu xử lý phải kiểm tra lại điều kiện này.

### 6.3 Quy tắc trường `type`

Phải thuộc đúng một trong 5 nhãn:

```python
{
    "TRIỆU_CHỨNG",
    "TÊN_XÉT_NGHIỆM",
    "KẾT_QUẢ_XÉT_NGHIỆM",
    "CHẨN_ĐOÁN",
    "THUỐC"
}
```

Sai loại thực thể bị phạt rất nặng vì một dự đoán đúng text nhưng sai type bị tính thành cả false positive và false negative.

### 6.4 Quy tắc `assertions`

- Phải là list.
- Có thể rỗng.
- Không được chứa giá trị ngoài:
  - `isNegated`
  - `isFamily`
  - `isHistorical`

### 6.5 Quy tắc `candidates`

- Chỉ áp dụng cho `CHẨN_ĐOÁN` và `THUỐC`.
- Phải là list các string.
- Không nên trả quá nhiều candidate.
- Candidate thừa làm giảm Jaccard.
- Candidate thiếu cũng làm giảm Jaccard.
- Cần tối ưu top-k theo dữ liệu dev.

---

## 7. Cấu trúc dữ liệu thi

Đầu vào vòng 1:

```text
test/
└── input/
    ├── 1.txt
    ├── 2.txt
    ├── ...
    └── 100.txt
```

Đầu ra cần nộp:

```text
output/
├── 1.json
├── 2.json
├── ...
└── 100.json
```

Sau đó nén:

```text
output.zip
```

File zip phải chứa trực tiếp thư mục `output/`.

---

## 8. Metric đánh giá

Điểm cuối:

```text
final_score
= 0.3 × text_score
+ 0.3 × assertions_score
+ 0.4 × candidates_score
```

### 8.1 `text_score`

Dựa trên Word Error Rate:

```text
text_score = mean(1 - WER)
```

Hệ quả:

- Span gần đúng vẫn có thể nhận một phần điểm.
- Tuy nhiên span quá dài hoặc quá ngắn vẫn làm giảm điểm đáng kể.
- Cần giữ nguyên văn text.
- Cần thống nhất cách tokenize khi tự xây evaluator local.

### 8.2 `assertions_score`

Dùng Jaccard similarity.

Quy tắc:

```python
if len(gt) == 0 and len(pred) == 0:
    score = 1.0
elif len(gt) == 0 and len(pred) != 0:
    score = 0.0
else:
    score = len(gt & pred) / len(gt | pred)
```

Hệ quả:

- Không được gán assertion bừa.
- Precision và recall đều quan trọng.
- Scope detection quan trọng hơn keyword matching đơn thuần.

### 8.3 `candidates_score`

Dùng Jaccard similarity, có trọng số theo:

```text
len(ground_truth_candidates) + 1
```

Candidate mapping chiếm 40% tổng điểm, cao nhất trong ba thành phần.

Hệ quả:

- ICD-10 và RxNorm phải là ưu tiên kỹ thuật chính.
- Không nên trả top-10 hoặc top-20 trực tiếp.
- Retrieval có thể lấy nhiều candidate nội bộ, nhưng output chỉ nên giữ top-k tối ưu.
- Phải có confidence threshold.
- Cần đánh giá top-1, top-2, top-3 trên dev.

### 8.4 Sai type

Nếu text đúng nhưng type sai:

- Entity dự đoán bị tính là một entity mới.
- Entity ground truth bị tính là một entity bị bỏ sót.
- Cả ba metric của hai phía đều có thể bằng 0.

Do đó, type classification là một nút thắt quan trọng.

---

## 9. Ràng buộc thi

### 9.1 Không dùng API ngoài

Nếu dùng LLM hoặc agent:

- Chỉ được self-host.
- Không gọi OpenAI API.
- Không gọi Gemini API.
- Không gọi Claude API.
- Không gọi bất kỳ inference API bên ngoài nào trong pipeline cuối.

### 9.2 Giới hạn mô hình

- Model self-host tối đa 9B parameters.
- Cần kiểm tra kích thước mô hình trước khi thêm.
- Không chọn model vượt 9B dù chỉ dùng quantization.

### 9.3 Khả năng tái lập

Top khoảng 15 đội phải gửi:

- Toàn bộ source code.
- Data sử dụng.
- Model weights.
- README hướng dẫn cài đặt.
- Script training nếu có.
- Script inference.
- Script preprocessing.
- Knowledge base hoặc script dựng knowledge base.

Không được phụ thuộc vào:

- File nằm ngoài repository mà không có hướng dẫn.
- Đường dẫn tuyệt đối trên máy cá nhân.
- API key.
- Package không khóa phiên bản.
- Notebook cần chạy thủ công nhiều bước.
- Model tải tự động từ nguồn không ổn định mà không có fallback.

---

## 10. Chiến lược tổng thể

Kiến trúc ưu tiên là hybrid pipeline thay vì một LLM end-to-end.

```text
Raw clinical text
        ↓
Input normalization for internal processing
        ↓
Candidate span generation
        ├── Rule-based drug spans
        ├── Rule-based lab spans
        ├── Dictionary matching
        ├── Statistical/transformer NER
        └── Optional LLM span extraction
        ↓
Span merge and conflict resolution
        ↓
Entity type classification
        ↓
Assertion detection
        ↓
Concept normalization
        ├── Diagnosis → ICD-10 retrieval
        └── Drug → RxNorm retrieval
        ↓
Candidate reranking
        ↓
Post-processing and span restoration
        ↓
Schema validation
        ↓
JSON output
```

### 10.1 Vì sao không dùng LLM end-to-end làm nguồn duy nhất

LLM dễ:

- Hallucinate mã ICD/RxNorm.
- Sửa text làm sai span.
- Bỏ sót entity ngắn.
- Gộp hoặc tách entity không ổn định.
- Gán assertion theo toàn câu thay vì đúng scope.
- Sinh JSON sai format.
- Thay đổi output giữa các lần chạy.
- Tốn tài nguyên và khó debug.

LLM, nếu dùng, chỉ nên đảm nhận một hoặc nhiều vai trò giới hạn:

- Span proposal.
- Type classification.
- Assertion classification.
- Candidate reranking.
- Synthetic data generation.
- Error analysis.

---

## 11. Các module bắt buộc

### 11.1 Input reader

Trách nhiệm:

- Đọc UTF-8.
- Giữ nguyên toàn bộ text gốc.
- Không strip nội dung gốc dùng để tính offset.
- Có thể tạo bản normalized riêng cho matching.
- Duy trì mapping giữa normalized text và original text nếu normalization làm thay đổi độ dài.

Yêu cầu:

```python
original_text = path.read_text(encoding="utf-8")
```

Không được gọi `.strip()` trên `original_text` trước khi tính position.

### 11.2 Text normalization

Normalization chỉ dùng nội bộ.

Có thể thực hiện:

- Lowercase.
- Unicode normalization.
- Chuẩn hóa khoảng trắng.
- Chuẩn hóa đơn vị.
- Chuyển dấu phẩy thập phân sang dấu chấm trong bản dùng để parse.
- Chuẩn hóa từ viết tắt đường dùng và tần suất.
- Chuẩn hóa tên thuốc.

Nhưng phải giữ:

- `original_text`.
- Offset mapping từ normalized sang original.

Ưu tiên tránh normalization làm thay đổi chiều dài nếu chưa có offset mapper ổn định.

### 11.3 Entity extraction

Cần hỗ trợ nhiều nguồn entity:

- Regex.
- Dictionary.
- NER model.
- LLM optional.
- Section-aware rules.
- Pattern matching.

Output nội bộ chuẩn:

```python
{
    "start": int,
    "end": int,
    "text": str,
    "type": str,
    "source": str,
    "confidence": float,
    "metadata": dict
}
```

### 11.4 Span merge

Phải giải quyết:

- Hai nguồn phát hiện cùng entity.
- Span chồng lấn.
- Span thuốc chứa tên triệu chứng trong phần chỉ định.
- Tên xét nghiệm nằm sát kết quả.
- Chẩn đoán và triệu chứng có cùng từ.
- Entity lồng nhau.

Cần có policy rõ ràng:

1. Cùng type và overlap cao → merge.
2. Khác type → dùng confidence, lexical pattern và context.
3. Không tự động loại entity chỉ vì nằm trong câu thuốc.
4. Giữ các triệu chứng sau cụm `điều trị`.
5. Ưu tiên span nguyên văn đúng pattern của BTC.

### 11.5 Type classification

Có thể kết hợp:

- Rule.
- Lexicon.
- Context classifier.
- Transformer sequence classifier.
- LLM reranker.

Các ví dụ khó:

- `tăng huyết áp` có thể là chẩn đoán hiện tại hoặc tiền sử.
- `đau ngực` thường là triệu chứng.
- `ho` trong `điều trị ho` vẫn được gán triệu chứng theo ví dụ.
- Tên thuốc có thể chứa từ thông thường.
- `WBC` là tên xét nghiệm.
- `14,43` chỉ là kết quả xét nghiệm nếu có quan hệ gần với tên xét nghiệm.

### 11.6 Assertion detection

Không chỉ dùng keyword. Phải có scope.

Pipeline đề xuất:

```text
entity + sentence/section context
→ rule detector
→ contextual classifier
→ conflict resolution
```

Rule mạnh:

- `không`, `chưa`, `không ghi nhận`, `phủ nhận`, `âm tính`
- `tiền sử`, `trước nhập viện`, `đã từng`, `trước đây`
- `mẹ`, `bố`, `cha`, `gia đình`, `anh chị em`

Cần xử lý:

```text
Bệnh nhân không sốt nhưng vẫn ho và đau ngực.
```

Chỉ `sốt` bị phủ định.

Cần xử lý section-level history:

```text
Danh sách thuốc trước nhập viện chính xác và đầy đủ.
1. amlodipine ...
2. aspirin ...
```

Toàn bộ thuốc trong section có thể mang `isHistorical`.

### 11.7 ICD-10 retrieval

Pipeline đề xuất:

```text
diagnosis span
→ canonicalization
→ lexical retrieval
→ embedding retrieval
→ candidate union
→ reranking
→ calibrated top-k output
```

Các nguồn signal:

- Exact match.
- Normalized exact match.
- Alias/synonym match.
- BM25.
- Character n-gram similarity.
- Multilingual embedding.
- Context-aware reranking.
- Parent-child ICD hierarchy.

Không dùng LLM memory để sinh mã.

### 11.8 RxNorm retrieval

Phải parse medication thành các thành phần:

```python
{
    "ingredient": "...",
    "strength_value": "...",
    "strength_unit": "...",
    "dose_form": "...",
    "release_type": "...",
    "route": "...",
    "frequency": "...",
    "brand": "..."
}
```

Ưu tiên matching:

1. Ingredient exact.
2. Strength exact hoặc tương đương.
3. Dose form.
4. Release type.
5. Brand.
6. Route.
7. Frequency chỉ hỗ trợ context.

Cần hỗ trợ:

- `mg`
- `mg/ml`
- `mcg`
- `g`
- `tablet`
- `oral suspension`
- `xl`
- `er`
- `sr`
- `po`
- `iv`
- `bid`
- `qid`
- `qhs`
- `qam`
- `prn`
- Dải liều như `325-650 mg`

### 11.9 Lab parser

Nên dùng rule-based parser mạnh vì dữ liệu xét nghiệm thường có cấu trúc.

Cần trích:

- Tên chỉ số.
- Giá trị.
- Đơn vị.
- Cặp test-result.

Ví dụ:

```text
WBC:14,43; NEUT%:76,4; LYMPH%:12,8;
```

Kết quả:

- `WBC` → `TÊN_XÉT_NGHIỆM`
- `14,43` → `KẾT_QUẢ_XÉT_NGHIỆM`
- `NEUT%` → `TÊN_XÉT_NGHIỆM`
- `76,4` → `KẾT_QUẢ_XÉT_NGHIỆM`

Không được đánh dấu mọi số trong văn bản là kết quả xét nghiệm.

### 11.10 Output validator

Mọi file output phải qua validator trước khi ghi.

Kiểm tra:

```python
assert isinstance(data, list)
assert original_text[start:end] == text
assert type_ in VALID_TYPES
assert all(a in VALID_ASSERTIONS for a in assertions)
```

Ngoài ra:

- Không trùng hoàn toàn cùng type và position.
- Không có start âm.
- Không có end vượt độ dài.
- Không có candidate không phải string.
- Không có NaN.
- Không có JSON serialization error.
- Có đủ 100 file.
- Không sinh thêm file rác trong `output/`.

---

## 12. Cấu trúc repository đề xuất

```text
viettel-medical-nlp/
├── PLAN.md
├── README.md
├── requirements.txt
├── pyproject.toml
├── configs/
│   ├── default.yaml
│   ├── entity_rules.yaml
│   ├── assertion_rules.yaml
│   └── retrieval.yaml
├── data/
│   ├── raw/
│   │   └── test/
│   │       └── input/
│   ├── public_audit/       # public test, không dùng train/tune/rule writing
│   ├── synthetic/
│   │   └── train/
│   ├── dev/
│   │   ├── input/
│   │   └── labels/
│   ├── shadow_private/     # sealed holdout, chỉ chạy sau khi freeze version
│   ├── external/
│   └── knowledge_base/
│       ├── icd10/
│       ├── rxnorm/
│       ├── lab_terms/
│       └── symptom_lexicon/
├── models/
│   ├── ner/
│   ├── assertion/
│   ├── reranker/
│   └── embeddings/
├── src/
│   └── medical_nlp/
│       ├── __init__.py
│       ├── schema.py
│       ├── io.py
│       ├── normalization.py
│       ├── offsets.py
│       ├── pipeline.py
│       ├── entity_extraction/
│       │   ├── base.py
│       │   ├── regex_extractor.py
│       │   ├── dictionary_extractor.py
│       │   ├── model_extractor.py
│       │   ├── drug_extractor.py
│       │   └── lab_extractor.py
│       ├── assertions/
│       │   ├── rules.py
│       │   ├── classifier.py
│       │   └── scope.py
│       ├── normalization/
│       │   ├── icd_retriever.py
│       │   ├── rxnorm_retriever.py
│       │   ├── lexical.py
│       │   ├── embeddings.py
│       │   └── reranker.py
│       ├── postprocessing/
│       │   ├── merge.py
│       │   ├── conflicts.py
│       │   ├── candidate_policy.py
│       │   └── validator.py
│       └── evaluation/
│           ├── wer.py
│           ├── jaccard.py
│           ├── matching.py
│           └── scorer.py
├── scripts/
│   ├── inspect_test.py
│   ├── build_icd_index.py
│   ├── build_rxnorm_index.py
│   ├── build_lab_lexicon.py
│   ├── generate_synthetic_data.py
│   ├── train_ner.py
│   ├── train_assertion.py
│   ├── train_reranker.py
│   ├── evaluate_local.py
│   ├── validate_output.py
│   ├── run_inference.py
│   └── package_submission.py
├── tests/
│   ├── test_offsets.py
│   ├── test_schema.py
│   ├── test_assertions.py
│   ├── test_drug_parser.py
│   ├── test_lab_parser.py
│   ├── test_icd_retrieval.py
│   ├── test_rxnorm_retrieval.py
│   └── test_end_to_end.py
├── outputs/
├── notebooks/
└── logs/
```

---

## 13. Thứ tự triển khai

Các phase dưới đây không phải là các sản phẩm rời rạc. Chúng là các lớp phụ thuộc tuần tự của cùng một pipeline duy nhất:

```text
Phase 0 → Phase 1 → Phase 2 → Phase 3 → Phase 4 → Phase 5 → Phase 6 → Phase 7
```

Mỗi phase phải kế thừa kết quả của phase trước, không viết lại pipeline từ đầu và không tạo nhánh triển khai riêng. Sản phẩm hoàn thiện chỉ được xem là đạt ở Phase 7. Các phase trước chỉ là các mốc tích lũy năng lực kỹ thuật để tiến dần đến sản phẩm cuối.

Nguyên tắc xuyên suốt:

- `scripts/run_inference.py` luôn là entrypoint inference chính khi bắt đầu có pipeline end-to-end.
- `scripts/validate_output.py` luôn là kiểm tra bắt buộc sau inference.
- Mỗi module mới phải gắn vào pipeline hiện có hoặc có config bật/tắt rõ ràng.
- Rule baseline là nền, model không thay thế hoàn toàn rule nếu rule vẫn giúp ổn định span hoặc precision.
- Không train/fine-tune model trước khi có schema, validator, dev set và evaluator đủ dùng.

## Phase 0 — Khóa yêu cầu và nền tảng

### Mục tiêu

- Repository chạy được.
- Schema được định nghĩa.
- Có validator.
- Có local evaluator gần đúng.
- Có script phân tích test.
- Có ít nhất 20–30 mẫu dev độc lập, không lấy từ public test.

### Task

1. Tạo repository structure.
2. Định nghĩa dataclass hoặc Pydantic model.
3. Viết input reader giữ nguyên offset.
4. Viết output validator.
5. Viết Jaccard metric.
6. Viết WER metric.
7. Viết matching logic tạm thời.
8. Viết `inspect_test.py` chỉ xuất thống kê tổng hợp.
9. Tạo dev set thủ công hoặc synthetic độc lập với public test.
10. Tạo unit test cho end-exclusive offset.

### Tiêu chí hoàn thành

- `pytest` pass.
- `validate_output.py` bắt được lỗi span.
- `evaluate_local.py` sinh đủ 4 score.
- Có thể chạy trên một thư mục dev.
- Không có dependency vào API ngoài.

---

## Phase 1 — Baseline rule-based

### Mục tiêu

Sinh output hợp lệ với các thực thể dễ nhận diện.

### Task

1. Drug span extraction bằng regex và dictionary.
2. Lab name/result extraction.
3. Assertion rules:
   - history section.
   - negation keywords.
   - family keywords.
4. Basic symptom dictionary.
5. Basic diagnosis dictionary.
6. Span merge.
7. JSON output.

### Tiêu chí hoàn thành

- Chạy được end-to-end.
- Sinh đủ 100 JSON.
- Không crash.
- 100% span hợp lệ.
- Có baseline score trên dev.

### Kết quả baseline `phase1-v3`

- Synthetic train v1: `text/assertions/final = 1.0`.
- Independent dev v1: `text/assertions/final = 1.0`, nhưng đây vẫn là dev synthetic sạch và không được xem là bằng chứng đủ về generalization.
- Shadow v1 bị loại vì các template cue đã hiện diện trong rule trước khi freeze; artifact được cách ly tại `data/shadow_compromised_v1`.
- Shadow v2 được tạo sau khi freeze `phase1-v3`, chỉ chấm aggregate và đạt `0.0` trên cả bốn score.
- Public runtime audit: 100/100 output hợp lệ, không crash, 380 entity ở mức aggregate; không dùng để sửa rule.

Kết luận: pipeline cấu trúc, span validation và assertion baseline đã hoạt động, nhưng rule hiện chưa tổng quát sang document style/cue chưa biết. Không được tối ưu tiếp theo shadow v2. Cần bổ sung nguồn từ điển độc lập, knowledge base và model ở các phase sau; đồng thời tạo holdout mới cho mỗi vòng đánh giá đã freeze.

---

## Phase 2 — Knowledge base và retrieval

### Mục tiêu

Tăng `candidates_score`.

### Task ICD-10

1. Chuẩn hóa ICD-10 dataset.
2. Tạo bảng:
   - code.
   - title.
   - description.
   - synonyms.
   - language.
3. Xây BM25 index.
4. Xây embedding index.
5. Merge candidate.
6. Rerank.
7. Chọn top-k.

### Task RxNorm

1. Chuẩn hóa RxNorm data.
2. Tạo bảng:
   - rxcui.
   - ingredient.
   - strength.
   - dose form.
   - release type.
   - synonym.
3. Parse drug mention.
4. Exact and fuzzy matching.
5. BM25/embedding retrieval.
6. Rerank.
7. Chọn top-k.

### Tiêu chí hoàn thành

- Có top-k accuracy trên dev.
- Có error report cho candidate mapping.
- Candidate thừa được kiểm soát.
- Không có hallucinated code.

### Trạng thái triển khai 2026-07-14

- Đã khóa candidate annotation v1 tại `data/dev/candidate_annotations.json` với provenance riêng cho từng concept.
- 14/16 concept đã ở trạng thái `adjudicated`, tương ứng 105/120 occurrence; 2 concept còn lại (`rối loạn nhịp trên thất`, `nitrofurantoin 100 mg`) bị loại khỏi mẫu số chính và chờ chuyên gia duyệt.
- Baseline lexical v1 đạt occurrence top-1/Jaccard `0.533333` và unique-concept top-1/Jaccard `0.642857` trên phần đã duyệt.
- V2 bổ sung ICD parent-to-child policy, synonym có provenance từ phụ lục ICD, synonym NLM `calcipotriol` → `calcipotriene`, và chuẩn hóa nồng độ `mcg/g` ↔ `mg/mg`.
- V2 đạt occurrence và unique-concept top-1/top-2/top-3/Jaccard `1.0` trên phần đã duyệt; `unknown_knowledge_base_codes = 0`.
- Báo cáo: `logs/dev_phase2_candidate_evaluation.json` và `logs/dev_phase2_candidate_evaluation_v2.json`.

Kết quả `1.0` chỉ đóng lỗi trên independent dev synthetic nhỏ, không chứng minh generalization và không được dùng để tuyên bố Phase 2 hoàn tất trên dữ liệu thực. Không mở hoặc tune theo `shadow_private`; cần clinician review hai concept còn treo và một manual holdout mới trước khi freeze.

---

## Phase 3 — Model-based NER và type classification

### Mục tiêu

Tăng recall và giảm nhầm type.

Đây là phase đầu tiên bắt đầu train hoặc fine-tune model chính cho extraction. Không thực hiện fine-tune NER trước Phase 3, vì các phase trước cần hoàn thiện validator, dev set, baseline và knowledge-base retrieval để có nền đánh giá ổn định.

### Hướng ưu tiên

- Fine-tune encoder model cho token classification.
- Có thể dùng multilingual model hoặc Vietnamese biomedical model nếu phù hợp.
- Không bắt buộc dùng LLM.
- Nếu dùng LLM ≤ 9B, chỉ dùng như module phụ.

### Task

1. Chuẩn hóa dữ liệu huấn luyện theo BIO/BILOU.
2. Tạo synthetic data có kiểm soát.
3. Fine-tune NER.
4. Đánh giá theo từng type.
5. Kết hợp model với rule.
6. Calibrate threshold.
7. Phân tích confusion:
   - symptom vs diagnosis.
   - drug vs non-drug.
   - lab name vs result.

### Tiêu chí hoàn thành

- NER model tăng score so với rule baseline.
- Không làm giảm độ chính xác span.
- Có ablation rule-only, model-only, hybrid.

### Trạng thái chuẩn bị Phase 3 ngày 2026-07-14

- Đã thêm bộ căn chỉnh character span sang `BIO`/`BILOU` dùng chung cho tokenizer kiểm toán và fast tokenizer của model sau này.
- Alignment dừng ngay khi entity bị truncate, chồng lấn, cắt giữa token, sai exact span hoặc không round-trip được về global character offset.
- Đã thêm sliding token window có overlap và global character range; không giả định entity kết thúc ở newline.
- Đã thêm `scripts/export_ner_dataset.py`, chỉ chấp nhận `synthetic_train`, `independent_dev` và `manual_holdout`; script chủ động từ chối đường dẫn public/shadow.
- Đã xuất artifact BILOU v1 cho synthetic train: 300 tài liệu, 2.400 entity, 18.077 token; toàn bộ offset round-trip hợp lệ.
- Đã xuất artifact BILOU v1 cho independent dev: 30 tài liệu, 240 entity, 2.327 token; toàn bộ offset round-trip hợp lệ.
- Đã dựng protocol `data/manual_holdout_v1`; hiện có 5 tài liệu pilot độc lập và chưa đủ điều kiện đóng Phase 2.
- Đã thêm quality gate `validate_manual_holdout.py`: kiểm tra cặp input/labels, exact span, type/assertion, candidate trong KB, provenance hai người và overlap với train/dev.
- Đã thêm `freeze_manual_holdout.py`: chỉ seal khi mọi lỗi chặn bằng 0, tạo SHA-256 manifest cho holdout/pipeline/KB và có chế độ verify-only.
- Đã nhập pilot manual 5 tài liệu/51 entity với provenance đầy đủ; candidate đều tồn tại trong KB sau khi đổi mã ICD-10-CM `J45.901` sang ICD-10 Việt Nam `J45.9`.
- Báo cáo hiện tại `logs/manual_holdout_v1_validation.json` có `ready_to_freeze=false`, 2 lỗi chặn và 8 cảnh báo: mới có 5/30 tài liệu và concept `K21.9` của tài liệu 0003 đã xuất hiện trong dev; metadata vẫn `sealed=false`.
- Báo cáo điều chỉnh và hàng đợi review thủ công nằm tại `logs/manual_holdout_v1_pilot_import_review.json`; chưa tự động thêm các mention có khả năng bị bỏ sót.
- Đã tạo `data/manual_holdout_review_v1` từ 25 tài liệu `benh.txt` như một workspace chờ người duyệt, không phải holdout. Hai occurrence thiếu đã được bổ sung với exact offset; workspace hiện không còn lỗi completeness và có 95 candidate chờ adjudication.
- Đã thêm ba gate `prepare_llm_holdout_review.py`, `validate_llm_holdout_review.py` và `promote_llm_holdout_review.py`. Chỉ tài liệu có hai người duyệt, candidate hợp lệ và không vi phạm split isolation mới được nhập; provenance vẫn ghi `llm_assisted_human_adjudicated`.
- Theo quyết định triển khai ngày 2026-07-14, baseline Phase 3 được phép train song song trong khi đồng nghiệp tiếp tục review `manual_holdout_review_v1`. Workspace review vẫn bị chặn khỏi exporter, trainer và ablation; checkpoint chưa được chạy trên manual holdout và không làm thay đổi điều kiện freeze `phase2-v2`.

### Kết quả baseline Phase 3 `phase3-distilmbert-v1` ngày 2026-07-14

- Đã khóa `distilbert-base-multilingual-cased` revision `45c032ab32cc946ad88a166f7cb282f58c753c2e` vào `models/base/distilbert-base-multilingual-cased`, kèm SHA-256 manifest; inference chỉ đọc file cục bộ.
- Đã retokenize bằng fast tokenizer và `offset_mapping`: synthetic train có 300 document/2.400 entity, independent dev có 30 document/240 entity; tất cả entity có đúng một owner window và không bị truncate.
- Mỗi transformer window mang `dataset_role`; trainer chỉ chấp nhận `synthetic_train` ở train và `independent_dev` ở dev, đồng thời từ chối cả `manual_holdout_v1` lẫn workspace review kể cả khi truyền nhầm đường dẫn.
- Đã thêm PyTorch trainer deterministic, sliding token window có overlap, global character-offset restoration, tolerant BILOU decoder và checkpoint metadata. Cấu hình v1 dùng seed `20260714`, 3 epoch, batch 4, gradient accumulation 4 và 57 optimizer step trên CPU.
- Checkpoint tốt nhất ở epoch 3 đạt exact-span precision `0.465465`, recall `0.645833`, F1 `0.541012` trên independent dev theo evaluator token-classification nội bộ.
- Đã nối `scripts/run_inference.py` với ba mode `rule`, `model`, `hybrid`; mode mặc định vẫn là `rule`.
- Ablation trên independent dev bằng pipeline end-to-end: `rule=0.974468`, `model=0.719885`, `hybrid=0.898535` theo final score gần đúng của local evaluator. Báo cáo nằm tại `logs/phase3_distilmbert_v1_ablation.json`.
- Threshold sweep `0.55/0.75/0.85/0.95` không tìm được cấu hình hybrid vượt rule. Ở `0.75`, hybrid đạt `0.966306`; từ `0.85`, hybrid chỉ hòa `0.974468` vì không còn span model nào được thêm. Các báo cáo `logs/phase3_distilmbert_v1_threshold_*.json` lưu threshold runtime và số entity tương ứng.
- Baseline model chưa vượt rule, do đó chưa đạt tiêu chí hoàn thành Phase 3 và không được bật làm production default. Cần cải thiện độ đa dạng dữ liệu/model rồi đánh giá lại trên independent dev; manual holdout chỉ được chạy một lần sau khi review, promotion và freeze hợp lệ.

### Vòng cải thiện Phase 3 v2/v3 ngày 2026-07-14

- Đã tạo `data/synthetic/phase3_train_v2` gồm 600 tài liệu/4.800 entity bằng 6 template mới, 400 chẩn đoán lấy từ ICD-10, 400 thuốc định liều lấy từ RxNorm, 40 triệu chứng và 32 xét nghiệm có provenance độc lập. Generator loại trừ concept partition của dev và shadow trước khi ghi file.
- V2 tăng exact-span F1 của output model từ `0.580508` lên `0.681452`, đặc biệt `TÊN_XÉT_NGHIỆM` từ `0.0` lên `0.965517` và `TRIỆU_CHỨNG` từ `0.450450` lên `0.627119`; tuy nhiên chẩn đoán/thuốc giảm nhẹ và model final chỉ đạt `0.724995` ở threshold `0.55`.
- Đã hợp nhất 300 feature v1 và 600 feature v2 thành 900 feature `synthetic_train`, prefix document ID và lưu SHA-256 từng nguồn tại `logs/phase3_train_v3_feature_combine.json`; dev/holdout bị từ chối bởi role gate.
- V3 train từ encoder nền trong 2 epoch/114 optimizer step; checkpoint tốt nhất là epoch 1 với internal exact-span F1 `0.651429`.
- Threshold model-only được calibrate trên independent dev qua 7 mức `0.45–0.75`; `0.60` được khóa vào metadata với evidence tại `logs/phase3_distilmbert_v3_threshold_calibration.json`. Không dùng manual holdout hoặc public test.
- V3 calibrated đạt model final `0.774758`, text `0.712951`, assertion `0.743169`, candidate `0.844804`; hybrid đạt `0.922782`. Cả hai vẫn thấp hơn rule final `0.974468`, vì vậy production default tiếp tục là `rule`.
- Breakdown exact-span calibrated của v3: chẩn đoán `0.701571`, kết quả xét nghiệm `0.906250`, thuốc `0.866667`, triệu chứng `0.587156`, tên xét nghiệm `0.0`. V2 vẫn tốt hơn v3 ở tên xét nghiệm/triệu chứng, nên chưa có một checkpoint đơn lẻ tổng quát tốt trên mọi type.
- Dừng tuning trên independent dev sau v3 để tránh biến 30 tài liệu thành leaderboard nội bộ. Bước model tiếp theo cần nguồn train/dev độc lập mới hoặc external medical NER corpus được phép; manual holdout đang review vẫn chưa được mở để đánh giá.

### Supervised NER trên dữ liệu chính thức Part 2 ngày 2026-07-18

- Đã xác minh 100 cặp input/GT và khóa split seed `20260718`: 70 train, 15 dev, 15 final holdout. Ba split không giao nhau; final holdout được đánh dấu sealed và chưa dùng để tune/evaluate.
- Baseline production v5 nguyên trạng trên 15 dev: 2.436 gold, 1.218 prediction, 888 match; `text=0.300598`, `assertion=0.225316`, `candidate=0.088496`, `final=0.193172`.
- Đã mở exporter cho role `official_train`/`official_dev` nhưng tiếp tục từ chối `final_holdout`. Artifact BILOU giữ 10.615 entity train và 2.430 entity dev sau chuẩn hóa chỉ dành cho model.
- Audit dữ liệu phát hiện 763/270 span có whitespace ở biên, 26/6 duplicate hoàn toàn và 5/1 span cần mở rộng theo fast-tokenizer. Label nguồn trong `input_part2` và `data/official_part2/*/labels` không bị sửa.
- Fine-tune từ `phase3-distilmbert-v3`, max length 384, stride 192, 4 epoch/260 optimizer step trên CPU. Best epoch 4 đạt exact-span precision `0.3824`, recall `0.5243`, F1 `0.442208` trên dev chuẩn hóa.
- Per-type F1: chẩn đoán `0.4640`, kết quả xét nghiệm `0.1404`, thuốc `0.5699`, triệu chứng `0.4647`, tên xét nghiệm `0.3047`.
- End-to-end hybrid tại threshold `0.60`: 2.178 prediction, 1.584 match; `text=0.532259`, `assertion=0.401431`, `candidate=0.107801`, `final=0.323228`. Final tăng tuyệt đối `0.130056`, tương đối khoảng `67.3%` so với v5 baseline.
- Threshold `0.50/0.60/0.70` lần lượt đạt final `0.318113/0.323228/0.274557`; đã khóa `0.60` trong model metadata. Final holdout chưa được mở nên checkpoint mới chỉ là promotion candidate, chưa phải release cuối.
- GT Part 2 có assertion trên lab test/result trái với đặc tả cũ. Evaluator giữ mode `legacy` mặc định và thêm `--assertion-scope all`; ở mode all, baseline/new final lần lượt là `0.189925/0.323327`.
- Báo cáo: `logs/official_part2_v5_dev_baseline_evaluation.json`, `logs/official_part2_distilmbert_v1_dev_hybrid_t060_evaluation.json`, `logs/official_part2_distilmbert_v1_threshold_selection.json`.

---

## Phase 4 — Assertion classifier

### Mục tiêu

Tăng `assertions_score`.

Đây là phase bắt đầu train hoặc fine-tune model cho assertion classification. Assertion ở Phase 1 chỉ là rule baseline; Phase 4 phải kế thừa rule đó và phát triển thành hybrid rule + classifier.

### Task

1. Tạo training samples theo entity context window.
2. Dùng multi-label classifier.
3. Kết hợp rule với classifier.
4. Thêm section-level features.
5. Thêm dependency/scope heuristics nếu cần.
6. Đánh giá riêng từng assertion.

### Tiêu chí hoàn thành

- Có precision, recall, F1 cho:
  - `isNegated`
  - `isFamily`
  - `isHistorical`
- Không gán assertion tràn sang entity khác.
- Rule và model có conflict policy rõ ràng.

### Trạng thái Phase 4 ngày 2026-07-14

- Đã thêm exporter entity-centered với marker `[ENTITY]`/`[/ENTITY]`, kiểm tra data boundary và từ chối `public_audit`, shadow cùng hai workspace manual holdout.
- Đã xuất 1.800 mẫu synthetic v1, 3.600 mẫu Phase 3 v2, 2.400 mẫu hard-scope đa nhãn và 180 mẫu independent dev. Hard-scope bao phủ đủ tám tổ hợp empty/đơn nhãn/đa nhãn với exact offset.
- Classifier dùng `distilbert-base-multilingual-cased`, `BCEWithLogitsLoss`, class weight, threshold riêng từng nhãn và checkpoint selection theo dev Jaccard. Inference hoàn toàn offline.
- V1 train 2.700 mẫu trong 3 epoch/507 optimizer step, best epoch 2; model-only đạt Jaccard `0.658333`. V1 phát hiện lỗi kiến trúc: special-token marker mới bị khóa cùng embedding, khiến model học cue cấp tài liệu và gán tràn entity.
- V2 kế thừa v1, mở embedding marker, tăng hard-scope lên 1.800/2.400 mẫu và train một full epoch/150 optimizer step. Model-only tăng lên Jaccard `0.677778`; false positive `isNegated` giảm từ 30 xuống 26 nhưng model vẫn thấp hơn rule.
- Gold-span ablation v2: rule `0.916667`, model `0.677778`, union mọi nhãn `0.761111`. Production hybrid dùng conflict policy bảo thủ: rule quyết định `isNegated`/`isFamily`, model chỉ bổ sung `isHistorical`; kết quả dev Jaccard/exact-set/macro-F1 đều `1.0` trên 180 entity.
- End-to-end independent dev bằng production hybrid: 30/30 file hợp lệ, 240/240 entity matched, text `1.0`, assertion `1.0`, candidate `0.936170`, final `0.974468`. Candidate score nằm ngoài phạm vi cải tiến Phase 4.

### Supervised memory và assertion trên Part 2 ngày 2026-07-18

- Train→dev aggregate cho thấy normalized mention cùng type phủ `58.2512%` entity dev. Positive candidate memory phủ `45%` entity dev có candidate và đạt Jaccard `0.930556` trên phần phủ được.
- Đã build `data/knowledge_base/official_part2/entity_lexicon_v1.json` chỉ từ 70 file official train. Artifact từ chối provenance khác `official_train`; lexicon span tắt mặc định vì sinh quá nhiều false positive.
- Candidate memory override 70 prediction và tăng candidate score `0.107801 → 0.144681`; final tăng `0.323327 → 0.338079` theo assertion scope all.
- Assertion memory agreement `0.80` tăng assertion score lên `0.502666` và final lên `0.368350`.
- Assertion classifier mới dùng 3.500 mẫu stratified từ official train, context 100 ký tự mỗi phía, 219 optimizer steps. Dev dataset-level mean Jaccard `0.844622`, macro-F1 `0.215731`.
- End-to-end với assertion model rồi memory override đạt 2.178 prediction, 1.584 match; `text=0.532259`, `assertion=0.555373`, `candidate=0.144681`, `final=0.384162`.
- Đã thêm lexicon boundary expansion: alias train chỉ được mở rộng span model cùng type khi bao trọn span, không được tạo entity độc lập hoặc rút span. Profile này đạt 2.256 prediction, 1.693 match; `text=0.589627`, `assertion=0.599346`, `candidate=0.158369`, `final=0.420039`.
- Type threshold `symptom=0.70` bị loại vì final giảm còn `0.347030`. Final holdout vẫn sealed và chưa được dùng.
- Vòng generalization v2 thử weighted NER bằng phân bố nhãn chỉ từ official train. Exact-span F1 nội bộ tăng nhẹ `0.442208 → 0.444559` nhưng end-to-end dev giảm còn `0.398336`, vì vậy checkpoint không được promote.
- Ensemble ontology bảo thủ chỉ thêm 54 chẩn đoán GLiNER không overlap và có ICD candidate độc lập. Matched entity tăng `1.693 → 1.722`; profile đạt `text=0.598103`, `assertion=0.609706`, `candidate=0.151557`, `final=0.422966` và là dev candidate tốt nhất hiện tại.
- Đã tạo 969 official-train reranker pair thuộc 243 group; internal validation giữ riêng 42 concept code, không giao với 150 code train. Hybrid internal top-1 đạt `0.645833`, nhưng promotion dev không đổi candidate/final (`0.151557/0.422966`), nên reranker v2 chưa được promote.
- Official dev được freeze sau vòng v2. Không tiếp tục tune threshold, rule, lexicon hoặc model trên split này; vòng sau phải chọn bằng document/concept-disjoint cross-validation bên trong official train hoặc holdout mới. `final_holdout` vẫn chưa được mở.
- Mốc `0.70–0.80` chưa đạt. Nút thắt còn lại là span/type extraction và candidate coverage; exact-span F1 gốc của NER là `0.442208`, đặc biệt lab result/name còn yếu.
- Báo cáo chính: `logs/phase4_assertion_ablation_v1.json`, `logs/phase4_assertion_ablation_v2.json`, `logs/dev_phase4_hybrid_v2_evaluation.json`; checkpoint tại `models/assertion/phase4-distilmbert-v2`.
- 85 unit/integration/regression test pass. Kết quả `1.0` vẫn chỉ thuộc independent dev synthetic; không mở manual holdout đang review và chưa tuyên bố generalization/private-test score.

---

## Phase 5 — Candidate reranking

### Mục tiêu

Tối ưu 40% candidate score.

Đây là phase có thể train reranker hoặc cross-encoder/lightweight model cho ICD/RxNorm candidate selection. Reranker phải dùng candidate được sinh từ knowledge base ở Phase 2, không sinh mã từ trí nhớ model.

### Task

1. Sinh positive/negative pairs.
2. Train cross-encoder hoặc lightweight reranker.
3. Dùng context toàn câu hoặc toàn section.
4. So sánh:
   - lexical only.
   - embedding only.
   - hybrid.
   - hybrid + reranker.
5. Tune top-k output.
6. Tune confidence threshold.

### Tiêu chí hoàn thành

- Top-1 và Jaccard trên dev tăng.
- Không trả candidate dài vô hạn.
- Có fallback khi confidence thấp.

### Trạng thái chuẩn bị Phase 5 ngày 2026-07-15

- Đã checksum và verify checkpoint đầu vào Phase 4 v2 bằng `models/assertion/phase4-distilmbert-v2/artifact_manifest.json`: 5 file, tổng 544.253.526 byte, không có mismatch.
- Error analysis trên output end-to-end tách rõ reference completeness: 105 occurrence đã adjudicate đạt top-1/Jaccard `1.0`, không có actionable mapping error; 15 occurrence còn lại đều có gold candidate rỗng vì hai concept chưa expert-adjudicate nhưng mapper vẫn trả candidate.
- Vì vậy candidate score end-to-end `0.936170` hiện không chứng minh retrieval sai. Không được tune mapper để trả rỗng theo 15 occurrence này; chúng chỉ là incomplete-reference diagnostics.
- Đã thêm hard-negative API vào SQLite retrieval mà không thay đổi hành vi production `retrieve`. Miner bypass exact shortcut, loại positive/dev codes và lấy lexical candidate khó theo score hiện có.
- Đã sinh `data/processed/reranker/phase5_kb_pairs_v1.jsonl`: 4.564 pair thuộc 1.142 query group, gồm 1.142 positive và 3.422 hard negative; cân bằng 571 ICD-10/571 RxNorm group.
- Dữ liệu chỉ dùng alias từ hai knowledge base đã khóa. Toàn bộ 21 candidate code và 16 mention trong independent dev được dùng để loại trừ, không làm nhãn train; public, shadow và manual holdout không được đọc.
- Chia theo concept hash: 4.096 pair train và 468 pair synthetic-validation. Hard-negative score trung bình `0.794787`, khoảng `0.285833–0.99`; 42 alias mơ hồ nhiều mã và 16 query không có negative bị loại.
- Lexical candidate-name baseline trên 1.142 group đạt top-1 `0.409807`, top-3 `0.803853`, MRR `0.622300`; riêng 117 validation group đạt top-1 `0.350427`, MRR `0.588319`. Đây là synthetic pair baseline, không phải điểm private/generalization.
- Artifact chính: `logs/phase5_candidate_error_analysis_v1.json`, `logs/phase5_kb_pairs_v1.json`, `logs/phase5_pair_lexical_baseline_v1.json`.
- Validation gate xác nhận SHA-256, 4.564 pair/1.142 group, đúng một positive mỗi group, 1–3 negative, split nhất quán và không có dev code/mention leakage; mốc chuẩn bị này có 91 test pass.
- Đã hoàn tất phần chuẩn bị; kết quả huấn luyện, holdout gate và tích hợp được ghi ở mục bên dưới.

### Kết quả Phase 5 `phase5-distilmbert-v1` ngày 2026-07-15

- Đã tạo và niêm phong `data/candidate_holdout_v1` trước khi train: 300 query group cân bằng 150 ICD-10/150 RxNorm, 1.191 pair, không có positive code nào từng xuất hiện trong 4.243 training candidate code. SHA-256 pair là `71ff295b185987134bec8fa65b4c333e94e4b57690314759cd7c9a82e8f8b4b5`.
- Fine-tune cross-encoder DistilBERT đa ngôn ngữ trong 2 epoch/256 optimizer step; chỉ cập nhật encoder layer cuối và classification head. Checkpoint được chọn hoàn toàn bằng 117 synthetic-validation group, không dùng candidate/manual/shadow/public holdout.
- Synthetic-validation: lexical top-1/MRR `0.350427/0.588319`; model-only `0.350427/0.602564`; hybrid khóa trước holdout với `alpha=0.5` đạt `0.401709/0.612536`.
- Checkpoint đã được freeze tại `models/reranker/phase5-distilmbert-v1` và checksum bằng `artifact_manifest.json`: 5 file, tổng 544.250.356 byte, verify không có mismatch.
- Candidate holdout được mở đúng một lần sau khi freeze. Overall lexical top-1/top-3/MRR là `0.456667/0.806667/0.656667`; hybrid là `0.476667/0.833333/0.676667`.
- Theo ontology, RxNorm hybrid tăng top-1 từ `0.533333` lên `0.600000`, còn ICD-10 giảm từ `0.380000` xuống `0.353333`. Vì vậy promotion policy chỉ bật reranker cho `RXNORM`; ICD-10 giữ lexical. Đây là quyết định gate, không train lại hoặc đổi alpha sau khi xem holdout.
- Tích hợp production có cờ `--candidate-mode lexical|hybrid`, pool tối đa 4 candidate, exact match không qua model và số candidate output vẫn do ambiguity policy cũ quyết định. `lexical` tiếp tục là mặc định thận trọng; hybrid có lexical fallback.
- Non-regression trên đúng baseline rule extraction + hybrid assertion: 30/30 file hợp lệ, 240/240 entity matched, text/assertion `1.0`; 105/105 candidate occurrence đã adjudicate đạt top-1/Jaccard `1.0`, không có actionable error. Final vẫn `0.974468` do 15 incomplete candidate reference.
- Báo cáo chính: `logs/phase5_distilmbert_v1.json`, `logs/phase5_candidate_holdout_v1_evaluation.json`, `logs/dev_phase5_candidate_hybrid_v1.json`, `logs/phase5_candidate_error_analysis_hybrid_v1_corrected.json`.
- Quyết định promotion có checksum và scope riêng tại `logs/phase5_promotion_decision_v1.json`; full repository sau tích hợp có 97 test pass.
- Candidate holdout này sinh từ alias của KB nên chỉ kiểm tra concept-disjoint retrieval, không thay thế manual holdout hoặc bằng chứng generalization trên hồ sơ lâm sàng thật.

---

## Phase 6 — Full integration

### Mục tiêu

Pipeline ổn định, deterministic và dễ dựng lại.

### Task

1. Hợp nhất mọi module.
2. Thiết lập seed.
3. Tối ưu batch inference.
4. Thêm structured logging.
5. Thêm config.
6. Thêm error isolation per file.
7. Validate toàn bộ output.
8. Package submission.

### Tiêu chí hoàn thành

Lệnh:

```bash
python scripts/run_inference.py \
  --config configs/phase6_production.json
```

Sau đó:

```bash
python scripts/validate_output.py \
  --input-dir input \
  --output-dir output
```

Và:

```bash
python scripts/package_submission.py \
  --input-dir input \
  --output-dir output \
  --zip-path output.zip
```

Tất cả phải chạy thành công.

### Kết quả Phase 6 `phase6-production-v1` ngày 2026-07-15

- Đã tạo config production duy nhất tại `configs/phase6_production.json`: rule extraction, hybrid assertion, RxNorm hybrid reranker và ICD-10 lexical; seed khóa ở `20260724`.
- Artifact gate strict kiểm tra SHA-256 của hai SQLite knowledge base, hai build manifest, assertion/reranker manifest, toàn bộ file model bên trong manifest và Phase 5 promotion decision trước inference. CLI chỉ được override input/output/log/device/batch; không được đổi model hoặc hành vi đã freeze.
- `run_inference.py` ghi structured runtime log aggregate, không chứa tên file đầu vào hoặc nội dung y khoa; log gồm version môi trường, config hash, artifact provenance, cold-start time, throughput, p95, entity/assertion/candidate counts và aggregate output hash.
- Error isolation giữ batch tiếp tục khi một file lỗi; output cũ cùng tên bị xóa trước khi chạy lại để không thể giả làm kết quả mới. Output directory có JSON thừa, file rác hoặc thư mục con bị từ chối.
- `validate_output.py` kiểm tra đủ/đúng tập filename, JSON/schema/span và từ chối missing/extra output. `package_submission.py` tạo ZIP deterministic với đúng member `output/*.json`, timestamp cố định và SHA-256 report.
- Independent dev bằng production config: 30/30 file hợp lệ, 240/240 entity matched; text/assertion `1.0`, candidates `0.936170`, final `0.974468`, không thay đổi so với Phase 5.
- Public runtime audit chỉ ở mức aggregate: 100/100 file, 0 lỗi, 380 entity, cold start `97.249675s`, throughput `1.046970 file/s`, p95 `1.942113s/file`. Không dùng kết quả này để tune pipeline.
- `tracemalloc` peak là `217.329.349` byte nhưng chỉ phản ánh Python allocations, không phải toàn bộ process RSS hoặc tensor memory; cần benchmark RSS/GPU riêng ở Phase 7 nếu BTC công bố giới hạn tài nguyên.
- ZIP runtime audit có 100 JSON, size `36.027` byte, SHA-256 `131a238d956bd583d674d4c4f14707cd14ac222a49cae533d14f03d22bddb65f`.
- Artifact chính: `logs/dev_phase6_runtime_v1.json`, `logs/dev_phase6_evaluation_v1.json`, `logs/public_audit_phase6_v1.json`, `logs/public_audit_phase6_package_v1.json`. Full repository có 101 test pass.

Kết luận: Phase 6 hoàn tất về tích hợp kỹ thuật. Manual holdout review vẫn tiếp tục độc lập và phải hoàn tất trước khi tuyên bố generalization hoặc đóng gói sản phẩm cuối ở Phase 7.

---

## Phase 7 — Reproducibility package

### Mục tiêu

Chuẩn bị để BTC dựng lại.

Đây là phase đóng gói sản phẩm hoàn thiện. Chỉ đến phase này hệ thống mới được xem là hoàn chỉnh để bàn giao: source code, data, model weights, knowledge base, config, README và lệnh chạy offline phải khớp nhau.

### Nội dung bắt buộc

- `README.md`.
- `PLAN.md`.
- `requirements.txt` hoặc lockfile.
- Model weights.
- Knowledge base.
- Config.
- Lệnh inference.
- Lệnh training.
- Cấu hình phần cứng.
- Thời gian chạy tham khảo.
- Hướng dẫn offline.
- Checksum model/data nếu cần.

### Tiêu chí hoàn thành

Một máy mới có thể:

1. Cài môi trường.
2. Chạy inference.
3. Tạo đúng output.
4. Không cần chỉnh code.
5. Không cần API key.

### Kết quả triển khai Phase 7 `phase7-v1` ngày 2026-07-15

- Đã tạo `README.md` mô tả cài đặt offline bằng wheelhouse, preflight, inference, validation, deterministic packaging, rebuild knowledge base và tái huấn luyện vào thư mục mới.
- Đã khóa dependency trực tiếp ở `requirements.txt`, dependency runtime đầy đủ ở `requirements-lock.txt` và dependency training/KB ở `requirements-training.txt`.
- Đã tạo allowlist `configs/release_inventory_v1.json`. Public audit, public output, shadow, manual holdout, candidate holdout, input/output và artifact phát sinh không thể đi vào release inventory; source code/test quản trị holdout vẫn được phép bàn giao.
- Đã thêm `scripts/build_reproducibility_manifest.py` và `scripts/verify_reproducibility.py`. Preflight kiểm tra SHA-256 toàn release, lockfile, model manifest, SQLite KB và Phase 5 promotion decision trước inference.
- Đã thêm `--output-dir` cho Phase 4/5 trainer để một lần tái huấn luyện không ghi đè checkpoint production đã khóa.
- Release inventory hiện giải được 202 file thuộc 12 category, không chứa dữ liệu protected. Toàn bộ 104 unit/integration/regression test pass.
- Benchmark CPU tham khảo được ghi trong README: Intel Core Ultra 5 125H, 15,50 GiB RAM, Python 3.10.5, PyTorch CPU; dev 30 file cold run `62,53 s`, public runtime audit 100 file cold run `97,25 s`.

Kết luận: gói tái lập kỹ thuật Phase 7 đã hoàn thành. Tuy nhiên `manual_holdout_review_v1` vẫn đang được đồng nghiệp duyệt, nên release chưa được dùng để tuyên bố generalization/private-test quality. Sau khi review hoàn tất, chỉ được mở holdout theo protocol đã khóa và ghi kết quả thành một release kế tiếp nếu promotion policy thay đổi.

---

## 14. Tạo dữ liệu huấn luyện

BTC chỉ cung cấp test, vì vậy nhóm phải tự tạo dữ liệu.

### 14.1 Dev set thủ công

Ưu tiên đầu tiên:

- 20–30 file.
- Tự viết, sinh có kiểm soát hoặc lấy từ nguồn ngoài được phép sử dụng.
- Không sao chép, diễn giải lại hoặc gán nhãn bất kỳ file nào trong public test.
- Gán nhãn kỹ.
- Bao phủ toàn bộ type và assertion.
- Có ICD/RxNorm candidate.
- Dùng để debug và so sánh phiên bản.

Sau đó mở rộng lên:

- 100–300 file nếu đủ thời gian.

### 14.2 Synthetic template

Ví dụ:

```text
Bệnh nhân {gender} {age} tuổi nhập viện vì {symptom_1}, {symptom_2}.
Không ghi nhận {negated_symptom}.
Tiền sử {historical_diagnosis}.
Trước nhập viện dùng {drug_name} {strength} {route} {frequency}.
Xét nghiệm {test_name}: {value} {unit}.
Được chẩn đoán {diagnosis}.
```

Ưu điểm:

- Ground truth rõ.
- Offset có thể tự tính.
- Kiểm soát distribution.
- Có thể sinh hàng nghìn mẫu.

### 14.3 Synthetic bằng LLM self-host

Chỉ dùng nếu:

- Model ≤ 9B.
- Output được validate.
- Entity được lấy từ knowledge base thật.
- Không dùng mã do model tự bịa.
- Có deduplication.
- Có quality filter.

### 14.4 Data augmentation

Có thể thêm:

- Lỗi chính tả.
- Không dấu.
- Dấu phẩy/dấu chấm thập phân.
- Viết tắt.
- Viết hoa ngẫu nhiên.
- Thiếu khoảng trắng.
- Việt–Anh trộn.
- Tần suất thuốc viết tắt.
- Dạng section.
- Danh sách đánh số.
- Dấu `:` `;` `,`.

Không được làm thay đổi label logic.

---

## 14.5 Chiến lược tổng quát hóa cho private test và chống data leakage

### Public test usage policy

Public test chỉ được dùng để:

- Kiểm tra encoding, cấu trúc thư mục và schema output.
- Thống kê tổng hợp về độ dài, số dòng và dạng cấu trúc; báo cáo không chứa tên file hoặc cụm từ cụ thể.
- Kiểm tra pipeline chạy đủ batch, không crash, đúng giới hạn tốc độ và bộ nhớ.
- Kiểm tra validator, packaging và khả năng tái lập sau khi version đã được freeze.

Public test không được dùng để:

- Gán nhãn thành train/dev hoặc pseudo-label để fine-tune.
- Viết rule, dictionary, normalization replacement hoặc candidate từ cụm từ quan sát được.
- Chọn ICD-10/RxNorm bằng cách nhìn nội dung từng file.
- Tune threshold, top-k, config hoặc chọn model theo public test/leaderboard mà không có dev độc lập.
- Phân tích lỗi từng file rồi sửa cùng version để tăng điểm public.
- Tự động đưa output của `inspect_test.py` vào production rule hoặc knowledge base.

Mọi artifact đã tạo từ public test phải nằm trong `data/public_audit`, `outputs/public_audit` hoặc log có tên `public_audit`. Production code trong `src/` không được import hoặc đọc các đường dẫn này.

### Nguồn dữ liệu và ranh giới tập

```text
external/permitted knowledge + manual/synthetic data
                    │
                    ├── synthetic/train   dùng xây rule và train model
                    ├── dev               debug, tune threshold/top-k
                    └── shadow_private    sealed generalization check

public test ───────────> public_audit      schema/runtime/final frozen audit only
```

Không chia ngẫu nhiên từng câu nếu chúng cùng template. Việc chia tập phải ưu tiên holdout theo:

- Template family và cách diễn đạt.
- Disease/drug concept.
- Document style và section convention.
- Source domain hoặc chuyên khoa khi có metadata.

`shadow_private` không được dùng để viết rule, tune threshold hoặc chọn checkpoint. Sau khi xem lỗi shadow, phải coi các sửa đổi là version mới và chỉ đánh giá bằng một shadow split chưa mở khác.

### Rule provenance policy

Mỗi nhóm rule production phải có metadata tối thiểu:

```yaml
name: historical_medication_section
family: section_semantics
source: clinical_conventions_and_independent_dev
applies_to: [THUỐC]
evidence: [synthetic_train, independent_dev]
```

Nguồn hợp lệ gồm quy ước ngôn ngữ lâm sàng, knowledge base độc lập, dữ liệu synthetic/manual và external data được phép. `found_in_public_test` hoặc tên file public không phải provenance hợp lệ.

Rule phải biểu diễn lớp ý nghĩa hoặc cấu trúc, ví dụ section semantics, `drug + strength + route + frequency`, `test : value unit`, negation cue và scope. Một câu đầy đủ hoặc một tên thuốc/bệnh lấy từ public test không được trở thành production rule.

### Robustness gate

Trước khi merge rule/model mới, phải kiểm tra tối thiểu các biến thể:

- Chữ hoa/chữ thường, khoảng trắng và dấu câu.
- Có dấu/không dấu và lỗi chính tả nhẹ có kiểm soát.
- Viết tắt lâm sàng và Việt–Anh trộn.
- Dấu chấm/dấu phẩy thập phân, đơn vị và thứ tự trường.
- Section heading đồng nghĩa nhưng thuộc template family khác.
- Negation, historical và family cue với scope khác nhau.

Robustness fixture phải được tạo từ dữ liệu độc lập. Không dùng nguyên câu public test làm nguồn perturbation.

### Candidate mapping

Candidate chỉ được sinh từ bản phát hành ICD-10/RxNorm đã khóa và có provenance. Ví dụ BTC được dùng làm unit test theo đặc tả, không được dùng như knowledge base. Retrieval phải hỗ trợ concept chưa xuất hiện trong train thông qua lexical/structured retrieval và reranking trên toàn knowledge base.

---

## 15. Chiến lược candidate output

Do dùng Jaccard:

- Trả quá nhiều candidate gây hại.
- Chỉ trả top-k sau reranking.
- `k` phải tune trên dev.
- Có thể khác nhau theo type.

Đề xuất khởi đầu:

```yaml
candidate_policy:
  icd:
    max_candidates: 3
    min_confidence: 0.35
  rxnorm:
    max_candidates: 2
    min_confidence: 0.45
```

Đây chỉ là giá trị ban đầu, không phải giá trị cuối.

Có thể dùng dynamic top-k:

- Top-1 nếu chênh lệch score lớn.
- Top-2 nếu hai candidate gần nhau.
- Top-3 chỉ khi ambiguity thật sự cao.

---

## 16. Chiến lược span

Span là nguồn lỗi phổ biến.

### Quy tắc

1. Luôn giữ `original_text`.
2. Mọi span cuối cùng phải trỏ vào original text.
3. Không sinh `text` từ normalized form.
4. Không dùng `.strip()` rồi giữ offset cũ.
5. Không nối hai span rời rạc thành một entity.
6. Khi entity lặp lại, mỗi occurrence phải có position riêng.
7. Dùng exact substring recovery trước khi output.
8. Nếu model trả text nhưng không có offset, tìm bằng context-aware search.
9. Nếu có nhiều occurrence giống nhau, dùng vị trí gần context model dự đoán.
10. Nếu không thể align chắc chắn, không output entity đó hoặc dùng fallback có kiểm soát.

### 16.1 Chiến lược xử lý lỗi văn bản và normalization noise

File `PUBLIC_TEST_AUDIT.md` là artifact audit đã tạo từ public test. File này chỉ dùng truy vết chất lượng dữ liệu và không được làm nguồn production rule, dictionary, replacement hay test tuning.

Nguyên tắc xử lý:

1. Không sửa trực tiếp file trong `input/` nếu output vẫn tính `position` trên text gốc.
2. Tạo lớp normalization nội bộ, ví dụ `normalize_for_matching`, chỉ dùng cho matching, retrieval và rule parsing.
3. Mọi normalization làm thay đổi độ dài phải có offset mapping từ normalized text về `original_text`.
4. Với lỗi từ dính, chỉ tách bằng thuật toán tổng quát và lexicon độc lập có provenance; không thêm cặp sửa vì thấy nó trong public test.
5. Với lỗi lặp từ, chỉ dùng normalized form để tăng recall; span output vẫn phải lấy substring nguyên văn trong input.
6. Với placeholder trong ngoặc vuông, mặc định bỏ qua khi extract entity, trừ khi nằm trong span bắt buộc của một khái niệm.
7. Với dấu câu bị dính câu, sentence splitter nội bộ cần tách được nhưng không thay đổi `original_text`.
8. Với chỉ số sinh tồn và xét nghiệm bị dính, cần parser riêng để tách nhiệt độ, huyết áp, mạch, nhịp thở, SpO2, đơn vị và giá trị.
9. Mọi rule xử lý noise phải có test synthetic độc lập, provenance và log evidence để debug.
10. Một public-test example có thể xác nhận pipeline không crash, nhưng không đủ bằng chứng để thêm hoặc thay đổi production rule.

---

## 17. Kiểm thử bắt buộc

### Unit tests

- End-exclusive offset.
- Unicode Vietnamese.
- Repeated entity.
- Overlapping spans.
- Drug strength parsing.
- Range dose parsing.
- Lab value parsing.
- Negation scope.
- Family scope.
- Historical section.
- ICD candidate format.
- RxNorm candidate format.
- Empty assertions.
- Empty candidate list.
- JSON serialization.

### Integration tests

- Một file danh sách thuốc.
- Một file xét nghiệm.
- Một file chẩn đoán và triệu chứng.
- Một file phủ định.
- Một file family history.
- Một file mixed language.
- Một file có lỗi chính tả.
- Một file dài.

### Regression tests

Mọi bug đã sửa phải có test tương ứng.

---

## 18. Logging và error analysis

Mỗi entity nên lưu debug metadata nội bộ:

```python
{
    "source": "drug_regex",
    "confidence": 0.92,
    "normalized": "amlodipine 10 mg",
    "retrieved_candidates": [...],
    "selected_candidates": [...],
    "assertion_evidence": [...],
    "type_evidence": [...]
}
```

Metadata này không đưa vào JSON nộp.

Cần có error report:

```text
logs/error_analysis/
├── false_positive.jsonl
├── false_negative.jsonl
├── type_confusion.jsonl
├── assertion_errors.jsonl
├── icd_errors.jsonl
├── rxnorm_errors.jsonl
└── span_errors.jsonl
```

---

## 19. Nguyên tắc coding cho Codex

Codex phải tuân thủ:

1. Không sửa schema nếu chưa cập nhật tài liệu.
2. Không thêm dependency nặng nếu chưa giải thích lợi ích.
3. Không hard-code theo 100 file test.
4. Không dùng API ngoài.
5. Không thêm model vượt 9B.
6. Không dùng đường dẫn tuyệt đối.
7. Mọi script phải có CLI rõ ràng.
8. Mọi hàm public phải có type hints.
9. Mọi module quan trọng phải có unit test.
10. Không nuốt exception im lặng.
11. Mỗi file lỗi không được làm hỏng toàn bộ batch.
12. Không thay đổi `original_text`.
13. Không sinh candidate từ trí nhớ LLM.
14. Không output span chưa validate.
15. Không trả candidate thừa chỉ để tăng recall.
16. Mọi thay đổi scoring phải được benchmark trên dev.
17. Mọi random process phải có seed.
18. Ưu tiên code đơn giản, giải thích được và tái lập được.
19. README phải luôn được cập nhật khi lệnh chạy thay đổi.
20. Mỗi phase phải có tiêu chí hoàn thành cụ thể.
21. Production code không được đọc `data/public_audit`, `outputs/public_audit` hoặc artifact gán nhãn từ public test.
22. Mỗi nhóm rule phải có provenance từ nguồn độc lập và test robustness tương ứng.
23. Chỉ benchmark/tune trên independent dev; shadow private chỉ chạy sau khi freeze version.

---

## 20. Những việc không nên làm

Không nên:

- Fine-tune LLM 7B/9B ngay từ đầu.
- Xây agent phức tạp trước khi có baseline.
- Dùng LLM tạo trực tiếp mã ICD/RxNorm.
- Tối ưu public test bằng hard-code.
- Gán nhãn public test rồi dùng làm dev/train hoặc error-analysis loop.
- Chuyển lỗi/cụm từ quan sát trong public test thành normalization replacement hay dictionary.
- Dùng regex cho toàn bộ triệu chứng/chẩn đoán.
- Dùng embedding retrieval mà không có lexical signal.
- Trả tất cả candidate retrieval được.
- Bỏ qua span validation.
- Dùng API ngoài trong pipeline cuối.
- Để pipeline phụ thuộc internet ở runtime.
- Dùng quá nhiều framework khi chưa cần.
- Chỉ đánh giá bằng NER F1 thông thường.
- Chỉ nhìn final score mà không phân tích từng thành phần.

---

## 21. Ưu tiên hiện tại

Thứ tự công việc ngay bây giờ:

### Trạng thái triển khai hiện tại

- [x] Schema, input reader, validator và normalization có offset mapping.
- [x] Script phân tích public test chỉ xuất báo cáo thống kê tổng hợp.
- [x] Entrypoint inference chạy đủ 100 file và validator kiểm tra output end-to-end.
- [x] Local evaluator gần đúng gồm WER, Jaccard, matching một-một và bốn score.
- [x] Cách ly 20 tài liệu từng lấy từ public test thành `data/public_audit`; không dùng để tune.
- [x] Gỡ exact public-test replacements khỏi production normalization.
- [x] Tạo synthetic train v1 gồm 300 tài liệu, seed cố định và provenance rõ ràng.
- [x] Tạo independent dev v1 gồm 30 tài liệu synthetic với concept/template holdout.
- [x] Cách ly shadow v1 thành `shadow_compromised_v1` sau khi phát hiện template leakage.
- [x] Tạo sealed `shadow_private` v2 sau khi freeze Phase 1; aggregate score trung thực là `0.0`.
- [x] Thêm aggregate-only `run_robustness_tests.py`; không xuất lỗi từng file shadow.
- [ ] Rà soát một phần independent dev bằng chuyên gia/người gán nhãn trước khi train model.
- [x] Bổ sung candidate ICD-10/RxNorm có provenance cho 14/16 concept independent dev và đo top-k/Jaccard trên phần đã adjudicate.
- [ ] Clinician-adjudicate `rối loạn nhịp trên thất` và `nitrofurantoin 100 mg`; chỉ sau đó mới đặt `candidate_labels_complete=true`.
- [x] Thêm cue rules, lab parser, section parser, assertion scope và span merge vào pipeline.
- [x] Khóa RxNorm Current Prescribable Content `2026-07-06`, kiểm MD5 và lưu manifest nguồn.
- [x] Trích danh mục ICD-10 tiếng Việt từ phụ lục Thông tư `06/2026/TT-BYT`, kiểm tra mã có dấu/không dấu và lưu manifest.
- [x] Build SQLite FTS5 index thật: ICD-10 `15.844` concept/`31.535` alias; RxNorm `82.429` concept/`160.085` alias.
- [x] Nối exact/BM25 lexical retrieval và candidate policy vào inference; không gọi mạng lúc runtime.
- [x] Independent dev Phase 2 chạy 30/30 không lỗi: diagnosis mapping coverage `90/90`, drug mapping coverage `26/30`.
- [x] Gán candidate gold độc lập và đo top-k accuracy trên 105 occurrence đã adjudicate; coverage không được xem là accuracy.
- [ ] Bổ sung semantic retrieval/reranker cho các paraphrase như nhiễm trùng đường tiểu và vảy nến thể mảng.
- [ ] Bổ sung drug/symptom/diagnosis lexicon từ nguồn độc lập được phép; không lấy từ dev/shadow/public.
- [x] Dựng `data/manual_holdout_v1` với metadata và protocol chống tune theo holdout; hiện có 5 tài liệu pilot.
- [x] Thêm holdout validator cho schema/span, KB membership, provenance, two-person review và split leakage; báo cáo JSON có `ready_to_freeze`.
- [x] Thêm freeze/verify script với SHA-256 manifest, xác nhận seal bắt buộc và policy tối đa một lần đánh giá.
- [x] Nhập 5 tài liệu pilot manual đầu tiên, tính exact offset, ánh xạ assertion và xác minh candidate bằng KB.
- [ ] Người gán nhãn xác nhận completeness cho các mention được nêu trong `manual_holdout_v1_pilot_import_review.json`.
- [ ] Thay tài liệu 0003 bằng concept chẩn đoán chưa xuất hiện trong train/dev vì `K21.9` vi phạm concept holdout.
- [x] Audit `benh.txt` thành tập synthetic robustness riêng `data/synthetic/llm_drafts_v1`: 25/25 tài liệu, 385 entity, 0 lỗi parse/schema; occurrence audit sau khi tính span bao phủ còn 2 cảnh báo thực cần xem lại.
- [x] Tạo candidate review queue cho 68 chẩn đoán và 26 thuốc; 94/94 occurrence có lexical retrieval proposal nhưng chưa được xem là candidate gold.
- [x] Chạy rule baseline trên 25 draft: 25/25 output hợp lệ, exact-span F1 `0.082005`, text score `0.066406`, assertion score `0.040230`; candidate và official final score không chấm.
- [x] Tạo `data/manual_holdout_review_v1` và promotion gate; đã bổ sung `suy tim mạn` cùng occurrence `Hb`, nên `uncovered_occurrence_count=0`.
- [ ] Duyệt 25 tài liệu và adjudicate 95 candidate trong workspace trước khi promotion; hiện `0/25` tài liệu approved, `0/95` candidate adjudicated và `ready_to_promote=false`.
- [x] Chạy candidate triage không ràng buộc: 11 exact-single, 12 lexical-high-margin và 72 manual-required; 23 system proposal chỉ để hỗ trợ review, không tự ghi `selected_candidates` hoặc `adjudicated`.
- [ ] Soạn, gán nhãn và review 30–50 tài liệu thật sự độc lập cho `manual_holdout_v1`, sau đó seal trước lần đánh giá đầu tiên.
- [x] Thêm BIO/BILOU exporter, strict offset validator và sliding token-window specification cho Phase 3.
- [x] Xuất BILOU artifact cho synthetic train và independent dev; báo cáo ở `logs/synthetic_train_ner_export_v1.json` và `logs/independent_dev_ner_export_v1.json`.
- [x] Khóa encoder `distilbert-base-multilingual-cased` revision cụ thể, checksum file model/tokenizer và dependency Phase 3.
- [x] Retokenize train/dev bằng fast tokenizer: 2.400/2.400 và 240/240 entity có đúng một owner window.
- [x] Fine-tune baseline `phase3-distilmbert-v1`, lưu checkpoint/metadata và exact-span metric từng epoch.
- [x] Nối sliding-window model inference vào mode `model`/`hybrid` và giữ `rule` làm mặc định.
- [x] Chạy ablation independent dev: rule `0.974468`, model `0.719885`, hybrid `0.898535`.
- [x] Tạo synthetic train v2 độc lập: 600 tài liệu, 4.800 entity, 872 concept từ KB/lexicon và 6 template family mới.
- [x] Fine-tune/evaluate v2 và lập exact-span error report theo từng type.
- [x] Hợp nhất 900 feature synthetic v1+v2, fine-tune v3 và calibrate threshold bằng evidence report.
- [x] Khóa checkpoint thử nghiệm tốt nhất `phase3-distilmbert-v3` ở threshold `0.60`; model final `0.774758`, hybrid `0.922782`.
- [ ] Cải thiện NER để model hoặc hybrid vượt rule baseline mà không làm giảm exact-span precision.
- [x] Xuất assertion dataset entity-centered và tạo 2.400 hard-scope sample bao phủ đủ tổ hợp đa nhãn.
- [x] Fine-tune assertion classifier v1/v2, calibrate threshold riêng từng nhãn và lưu metadata tái lập.
- [x] Nối assertion `rule`/`model`/`hybrid` vào inference; production hybrid chỉ cho model bổ sung `isHistorical`.
- [x] Chạy gold-span ablation và end-to-end dev Phase 4; hybrid assertions đạt `1.0`, 85 test pass.
- [ ] Đánh giá Phase 4 đúng một lần trên manual holdout sau khi đồng nghiệp hoàn tất review, promotion và freeze; chưa dùng kết quả dev synthetic để tuyên bố generalization.
- [x] Checksum/verify checkpoint Phase 4 v2 trước khi dùng làm đầu vào thí nghiệm tiếp theo.
- [x] Lập candidate error report tách 105 complete references khỏi 15 incomplete references; actionable error hiện bằng 0.
- [x] Thêm KB hard-negative miner và sinh 4.564 positive/negative pair Phase 5 với concept-level split, checksum và dev exclusion.
- [x] Đo lexical pair baseline: validation top-1 `0.350427`, MRR `0.588319`.
- [x] Fine-tune và ablate cross-encoder trên pair dataset Phase 5; checkpoint chỉ được chọn theo synthetic-validation, không dùng manual/public/shadow holdout.
- [x] Tạo và niêm phong candidate holdout 300 group trước training, mở đúng một lần sau khi freeze checkpoint/alpha.
- [x] Tích hợp reranker có lexical fallback và promotion gate theo ontology: RxNorm hybrid, ICD-10 lexical.
- [x] Tạo `phase6-production-v1` config với seed và strict checksum gate cho KB/model/promotion artifacts.
- [x] Thêm structured aggregate runtime logging, stale-output protection và error isolation theo file.
- [x] Siết validator cho toàn bộ output set và thêm deterministic `package_submission.py`.
- [x] Chạy dev non-regression và public runtime audit 100/100 file; package ZIP hợp lệ, 101 test pass.
- [x] Khóa dependency runtime/training, viết README offline và thêm Phase 7 release inventory chống leakage.
- [x] Thêm deterministic reproducibility manifest cùng preflight kiểm tra 3 lớp: release, dependency và Phase 6 production artifacts.
- [x] Chạy toàn bộ 104 test; release inventory giải được 202 file thuộc 12 category và không chứa dữ liệu protected.
- [ ] Freeze `phase2-v2` và chạy `manual_holdout_v1` đúng một lần sau khi annotation hoàn tất.

### Priority 1

- Tạo repository structure.
- Viết `schema.py`.
- Viết `io.py`.
- Viết `validator.py`.
- Viết `normalize_for_matching` tổng quát với lexicon độc lập và offset mapping.
- Viết unit test offset.

### Priority 2

- Viết `inspect_test.py`.
- Phân tích 100 input ở mức tổng hợp, không xuất cụm từ hoặc thông tin từng file.
- Xuất báo cáo thống kê không được production code tiêu thụ.
- Xác định tỷ trọng thuốc, xét nghiệm, chẩn đoán, triệu chứng.

### Priority 3

- Tạo 20–30 mẫu independent dev, không lấy từ public test.
- Tạo shadow-private theo template/concept/style holdout.
- Viết local evaluator.
- Chốt matching strategy.

### Priority 4

- Làm drug extraction + RxNorm retrieval baseline.
- Làm lab parser.
- Làm historical assertion cho medication section.

### Priority 5

- Làm diagnosis extraction + ICD retrieval.
- Làm symptom extraction.
- Làm negation/family/history scope.

### Priority 6

- Thêm model-based NER.
- Thêm assertion classifier.
- Thêm reranker.

---

## 22. Definition of Done cho baseline đầu tiên

Baseline đầu tiên được xem là hoàn thành khi:

- Chạy được bằng một lệnh.
- Đọc toàn bộ thư mục input.
- Sinh đủ 100 JSON.
- Mọi JSON hợp lệ.
- Mọi `position` đúng end-exclusive.
- Không gọi API ngoài.
- Có log.
- Có config.
- Có unit test.
- Có dev score.
- Có report lỗi.
- Có thể package thành `output.zip`.

Baseline chưa cần điểm cao, nhưng phải là nền tảng ổn định cho mọi cải tiến tiếp theo.

---

## 23. Lệnh CLI mục tiêu

### Phân tích dữ liệu

```bash
python scripts/inspect_test.py \
  --input-dir data/raw/test/input \
  --report-path logs/public_audit_summary.json
```

### Build knowledge base

```bash
python scripts/build_icd_index.py \
  --source-dir data/external/icd10 \
  --output-dir data/knowledge_base/icd10
```

```bash
python scripts/build_rxnorm_index.py \
  --source-dir data/external/rxnorm \
  --output-dir data/knowledge_base/rxnorm
```

### Evaluate local

```bash
python scripts/evaluate_local.py \
  --gold-dir data/dev/labels \
  --pred-dir outputs/dev
```

### Generate independent data

```bash
python scripts/generate_synthetic_data.py \
  --output-root data \
  --train-count 300 \
  --dev-count 30 \
  --shadow-count 20 \
  --seed 20260714
```

### Export BIO/BILOU dataset cho Phase 3

```bash
python scripts/export_ner_dataset.py \
  --input-dir data/synthetic/train/input \
  --labels-dir data/synthetic/train/labels \
  --output-path data/processed/ner/synthetic_train_v1.bilou.jsonl \
  --dataset-role synthetic_train \
  --report-path logs/synthetic_train_ner_export_v1.json \
  --scheme BILOU \
  --max-tokens 256 \
  --overlap-tokens 64
```

Chạy tương tự với `data/dev` và `--dataset-role independent_dev`. Script không được chạy trên `public_audit`, `shadow_private` hoặc `shadow_compromised_v1`.

### Fine-tune và đánh giá NER Phase 3

Tải một lần model nền và khóa revision/checksum:

```bash
python scripts/download_phase3_model.py \
  --output-dir models/base/distilbert-base-multilingual-cased
```

Tạo feature dùng fast-tokenizer offset cho train; chạy tương tự với independent dev:

```bash
python scripts/prepare_transformer_ner_data.py \
  --source-path data/processed/ner/synthetic_train_v1.bilou.jsonl \
  --output-path data/processed/ner/transformer/synthetic_train_distilmbert_v1.jsonl \
  --tokenizer-path models/base/distilbert-base-multilingual-cased \
  --report-path logs/synthetic_train_distilmbert_alignment_v1.json \
  --max-length 256 \
  --stride 64 \
  --force
```

Sinh pool train v2 độc lập từ knowledge base, sau đó export/retokenize như các lệnh trên:

```bash
python scripts/generate_phase3_ner_data.py \
  --output-root data/synthetic/phase3_train_v2 \
  --count 600 \
  --seed 20260716
```

Hợp nhất feature synthetic v1 và v2 cho checkpoint v3:

```bash
python scripts/combine_transformer_ner_features.py \
  --input data/processed/ner/transformer/synthetic_train_distilmbert_v1.jsonl \
  --input data/processed/ner/transformer/phase3_train_v2_distilmbert.jsonl \
  --output-path data/processed/ner/transformer/phase3_train_v3_mixed_distilmbert.jsonl \
  --report-path logs/phase3_train_v3_feature_combine.json \
  --force
```

Fine-tune checkpoint cục bộ:

```bash
python scripts/train_ner.py \
  --config configs/phase3_distilmbert_v3.json
```

Chạy ablation chỉ trên independent dev:

```bash
python scripts/evaluate_ner_ablation.py \
  --input-dir data/dev/input \
  --gold-dir data/dev/labels \
  --ner-model-dir models/ner/phase3-distilmbert-v3 \
  --report-path logs/phase3_distilmbert_v3_calibrated_ablation.json
```

Threshold được chọn bằng `scripts/calibrate_ner_threshold.py` từ các ablation report trên independent dev và được ghi vào `ner_metadata.json`; v3 hiện khóa ở `0.60`.

Các script feature/train/ablation chủ động từ chối đường dẫn public audit, shadow, `manual_holdout_v1` và `manual_holdout_review_v1`.

### Fine-tune và đánh giá assertion Phase 4

Xuất entity-centered samples cho từng nguồn; lệnh dưới đây minh họa independent dev, train dùng cùng script với `--dataset-role synthetic_train`:

```bash
python scripts/export_assertion_dataset.py \
  --input-dir data/dev/input \
  --labels-dir data/dev/labels \
  --output-path data/processed/assertions/independent_dev_v1.jsonl \
  --dataset-role independent_dev \
  --source-id independent_dev_v1 \
  --report-path logs/independent_dev_v1_assertion_export.json \
  --force
```

Sinh dữ liệu hard-scope độc lập và fine-tune checkpoint v2:

```bash
python scripts/generate_assertion_scope_data.py \
  --output-root data/synthetic/assertion_scope_v1 \
  --count 240 \
  --seed 20260718

python scripts/train_assertion.py \
  --config configs/phase4_distilmbert_v2.json
```

Chạy ablation trên gold span độc lập:

```bash
python scripts/evaluate_assertion_ablation.py \
  --input-dir data/dev/input \
  --labels-dir data/dev/labels \
  --model-dir models/assertion/phase4-distilmbert-v2 \
  --report-path logs/phase4_assertion_ablation_v2.json
```

`--assertion-mode hybrid` giữ rule cho `isNegated`/`isFamily` và chỉ nhận model addition cho `isHistorical`. `rule` vẫn là mặc định CLI cho tới khi manual holdout được review, promotion và freeze hợp lệ.

### Chuẩn bị dữ liệu và baseline Phase 5

Khóa checksum checkpoint Phase 4 trước thí nghiệm tiếp theo:

```bash
python scripts/model_artifact_manifest.py \
  --model-dir models/assertion/phase4-distilmbert-v2 \
  --force

python scripts/model_artifact_manifest.py \
  --model-dir models/assertion/phase4-distilmbert-v2 \
  --verify
```

Phân tích candidate error trên independent dev và tách incomplete reference:

```bash
python scripts/analyze_candidate_errors.py \
  --gold-dir data/dev/labels \
  --pred-dir outputs/dev_phase4_hybrid_v2 \
  --annotations data/dev/candidate_annotations.json \
  --report-path logs/phase5_candidate_error_analysis_v1.json \
  --force
```

Sinh KB-only positive/hard-negative pair với dev concept/mention exclusion:

```bash
python scripts/build_phase5_reranker_dataset.py \
  --queries-per-vocabulary 600 \
  --hard-negatives 3 \
  --min-negative-score 0.05 \
  --validation-percent 10 \
  --seed 20260721 \
  --force
```

Xác minh checksum, group invariants và dev exclusions của artifact:

```bash
python scripts/validate_phase5_reranker_dataset.py \
  --pairs data/processed/reranker/phase5_kb_pairs_v1.jsonl \
  --report logs/phase5_kb_pairs_v1.json \
  --annotations data/dev/candidate_annotations.json
```

Đo lexical pair baseline trước khi train reranker:

```bash
python scripts/evaluate_phase5_pair_baseline.py \
  --pairs data/processed/reranker/phase5_kb_pairs_v1.jsonl \
  --report-path logs/phase5_pair_lexical_baseline_v1.json \
  --force
```

Dataset builder chỉ đọc knowledge base đã khóa và candidate annotations để loại trừ concept/mention dev. Script chủ động từ chối public, shadow và manual holdout path.

### Train, freeze và đánh giá reranker Phase 5

Tạo candidate holdout concept-disjoint trước khi train và chỉ kiểm tra seal:

```bash
python scripts/build_candidate_holdout.py
python scripts/verify_candidate_holdout.py
```

Fine-tune cross-encoder rồi khóa checksum checkpoint:

```bash
python scripts/train_reranker.py \
  --config configs/phase5_distilmbert_v1.json

python scripts/model_artifact_manifest.py \
  --model-dir models/reranker/phase5-distilmbert-v1

python scripts/model_artifact_manifest.py \
  --model-dir models/reranker/phase5-distilmbert-v1 \
  --verify
```

Chỉ sau khi checkpoint và `alpha` đã freeze, mở candidate holdout đúng một lần:

```bash
python scripts/evaluate_candidate_holdout.py
```

Chạy production candidate hybrid đã promotion cho RxNorm; ICD-10 vẫn lexical:

```bash
python scripts/run_inference.py \
  --input-dir data/dev/input \
  --output-dir outputs/dev_phase5_candidate_hybrid_v1 \
  --mode rule \
  --assertion-mode hybrid \
  --candidate-mode hybrid \
  --reranker-vocabularies RXNORM
```

Không chạy lại `evaluate_candidate_holdout.py`: seal đã ghi model manifest và hash của báo cáo lần mở duy nhất.

### Validate và freeze manual holdout

```bash
python scripts/validate_manual_holdout.py \
  --holdout-root data/manual_holdout_v1 \
  --report-path logs/manual_holdout_v1_validation.json \
  --force
```

Chỉ khi báo cáo có `ready_to_freeze=true`:

```bash
python scripts/freeze_manual_holdout.py \
  --holdout-root data/manual_holdout_v1 \
  --frozen-pipeline-version phase2-v2 \
  --validation-report logs/manual_holdout_v1_validation.json \
  --confirm-seal
```

Kiểm tra lại checksum trước lần đánh giá duy nhất:

```bash
python scripts/freeze_manual_holdout.py \
  --holdout-root data/manual_holdout_v1 \
  --verify-only
```

### Audit và thử nghiệm LLM-assisted draft

```bash
python scripts/import_llm_draft_batch.py \
  --source benh.txt \
  --output-root data/synthetic/llm_drafts_v1 \
  --force
```

Tạo workspace review một lần, không ghi trực tiếp vào manual holdout:

```bash
python scripts/prepare_llm_holdout_review.py \
  --draft-root data/synthetic/llm_drafts_v1 \
  --review-root data/manual_holdout_review_v1
```

Sau khi hai người đã review document và adjudicate candidate:

```bash
python scripts/triage_llm_holdout_review.py \
  --review-root data/manual_holdout_review_v1 \
  --report-path logs/manual_holdout_review_v1_triage.json
```

Triage chỉ thêm đề xuất không ràng buộc. Sau khi người duyệt xác nhận:

```bash
python scripts/validate_llm_holdout_review.py \
  --review-root data/manual_holdout_review_v1 \
  --report-path logs/manual_holdout_review_v1_validation.json
```

Chỉ khi `ready_to_promote=true` mới được chạy:

```bash
python scripts/promote_llm_holdout_review.py \
  --review-root data/manual_holdout_review_v1 \
  --holdout-root data/manual_holdout_v1 \
  --report-path logs/manual_holdout_review_v1_validation.json \
  --confirm-promotion
```

Promotion giữ nguyên provenance AI-assisted; script từ chối mọi tài liệu còn
thiếu completeness review, span/type/assertion review, candidate adjudication,
hai người duyệt độc lập hoặc vi phạm concept/template split.

```bash
python scripts/run_inference.py \
  --input-dir data/synthetic/llm_drafts_v1/input \
  --output-dir outputs/llm_drafts_v1_rule
```

```bash
python scripts/evaluate_draft_extraction.py \
  --gold-dir data/synthetic/llm_drafts_v1/labels \
  --pred-dir outputs/llm_drafts_v1_rule \
  --report-path logs/llm_drafts_v1_rule_extraction_evaluation.json
```

Không báo cáo candidate score hoặc official final score trên tập này trước khi 94 candidate được chuyên gia adjudicate.

### Shadow robustness after freezing a version

```bash
python scripts/run_robustness_tests.py \
  --frozen-version phase1-v1 \
  --summary-path logs/shadow_phase1_v1.json
```

### Inference

```bash
python scripts/run_inference.py \
  --config configs/phase6_production.json
```

### Validate

```bash
python scripts/validate_output.py \
  --input-dir input \
  --output-dir output
```

### Package

```bash
python scripts/package_submission.py \
  --input-dir input \
  --output-dir output \
  --zip-path output.zip
```

---

## 24. Câu hỏi mở cần xác minh thêm

Các điểm chưa hoàn toàn rõ từ đề và cần theo dõi thông báo BTC:

1. Cách matching entity giữa prediction và ground truth khi tính WER.
2. Có bắt buộc mọi entity phải có đủ các key hay không.
3. Với type không dùng `candidates`, có được thêm `"candidates": []` hay phải bỏ key.
4. Với type không dùng `assertions`, có được thêm `"assertions": []` hay phải bỏ key.
5. Thứ tự entity trong JSON có ảnh hưởng hay không.
6. Candidate ICD dùng ICD-10 quốc tế hay biến thể cụ thể.
7. RxNorm dataset hoặc release version nào được dùng.
8. Có yêu cầu quan hệ riêng ngoài assertions hay không.
9. Có giới hạn thời gian inference trên private test hay không.
10. Có được sử dụng dữ liệu bên ngoài công khai hay không và cần khai báo đến mức nào.

Cho đến khi có câu trả lời chính thức, code phải linh hoạt qua config và không khóa cứng giả định không cần thiết.

---

## 25. Kết luận kỹ thuật

Chiến lược tốt nhất cho bài toán này là:

```text
Hybrid system
= rules
+ dictionaries
+ medical NER
+ assertion classifier
+ ICD/RxNorm retrieval
+ reranking
+ strict validation
```

Mục tiêu không phải xây một hệ thống phức tạp nhất, mà là xây một hệ thống:

- Đúng schema.
- Đúng span.
- Phân loại type ổn định.
- Assertion có scope.
- Candidate mapping chính xác.
- Offline.
- Tái lập được.
- Có thể debug.
- Có thể cải tiến theo từng module.
- Đủ rõ để BTC dựng lại.

Codex phải ưu tiên xây nền móng đánh giá và pipeline ổn định trước, sau đó mới tối ưu mô hình.

## 26. Phục hồi production v2 sau phản hồi leaderboard

Leaderboard của ZIP v1 đạt `4.06840`, với `WER=94.3311`, assertion Jaccard
`7.6223` và candidate Jaccard `0.2026`. Chỉ số này chỉ được dùng như tín hiệu lỗi
aggregate; không đọc ground truth, lỗi hay nội dung từng file public để viết rule.

Các thay đổi đã khóa trong `configs/phase7_production_v2.json`:

- Bật Phase 3 NER theo chế độ hybrid ở threshold `0.60`.
- Thêm span proposal tổng quát từ 15.788 alias RxNorm và 26.001 alias ICD-10
  trong knowledge base đã khóa, luôn phục hồi offset trên original text.
- Giữ assertion rule-only vì classifier làm assertion score trên LLM draft giảm
  từ `0.210682` xuống `0.121662`.
- Giữ candidate policy Phase 5: RxNorm hybrid reranker, ICD-10 lexical.
- Thêm manifest SHA-256 cho checkpoint NER và recovery decision có provenance.

Evidence độc lập:

- LLM draft hybrid baseline: text `0.166323`, exact-span F1 `0.119728`.
- V2 hybrid + KB: text `0.206387`, exact-span F1 `0.128778`.
- Independent dev full pipeline: text `0.931634`, assertions `0.937173`,
  candidates `0.905350`, final `0.922782`.
- Full test suite: `108/108` pass.

Public runtime audit sau khi freeze chỉ ở mức aggregate: 100/100 file, 0 lỗi,
2.745 entity, 215 thuốc, 2.020 chẩn đoán. Số chẩn đoán tăng mạnh là rủi ro false
positive đã biết; không tune tiếp theo public audit. ZIP v2 có 100 JSON, size
`114.961` byte, SHA-256
`072a5a970b67f78d8e7dae49826bd74815b0fe7826900c1bc7a0f7ba81421c0e`.

Manual holdout review vẫn chưa hoàn tất và không được ghi là human-approved.
Vì vậy v2 là bản phục hồi có evidence tốt hơn v1, chưa phải bằng chứng đảm bảo
generalization hoặc điểm leaderboard sẽ tăng.

## 27. Production v3 precision tuning

V2 đạt leaderboard `9.90450`, tăng từ `4.06840` của v1. Candidate Jaccard tăng
mạnh lên `10.1562`, nhưng `WER=91.1566` và aggregate runtime có 2.020 chẩn đoán,
cho thấy false positive của NER chẩn đoán vẫn là bottleneck. Không dùng lỗi hay
nội dung từng file public để viết gate.

V3 bổ sung cơ chế threshold theo type trong `TransformerNerExtractor`, giữ mặc
định tương thích v1/v2 và khóa production như sau:

- Global NER threshold: `0.60`.
- `CHẨN_ĐOÁN`: `0.90`.
- `THUỐC`: `0.80`; RxNorm dictionary vẫn là nguồn span thuốc chính.
- Assertion: rule-only.
- Candidate: RxNorm hybrid reranker, ICD-10 lexical.

Threshold được chọn bằng sweep trên 25 LLM draft độc lập, sau đó qua cổng dev:

- V2 robustness final `0.128906`, exact-span F1 `0.128778`.
- V3 robustness final `0.135053`, exact-span F1 `0.136778`.
- V2 full dev final `0.922782`.
- V3 full dev: text `0.957930`, assertions `0.972826`, candidates `0.932203`,
  final `0.952108`.
- Full test suite: `116/116` pass.

Public aggregate audit chỉ chạy sau freeze: 100/100 file, 0 lỗi, tổng entity giảm
từ 2.745 xuống 1.783; chẩn đoán giảm từ 2.020 xuống 1.016; thuốc gần như giữ
nguyên `215 → 210`; triệu chứng tăng `470 → 516`. Không tune tiếp theo audit này.

ZIP v3 có 100 JSON, size `89.176` byte, SHA-256
`c51c1b51fa87afe84bb2a28e9be5f4dbeadeea4c284c9b104601afbd254bda12`.
Manual holdout review vẫn chưa hoàn tất; do đó chưa được tuyên bố đảm bảo điểm
private test hoặc generalization.

## 28. Production v4 source-aware ontology gate

V3 đạt leaderboard `13.23600`, với `WER=89.0066`, assertion Jaccard `12.6876`
và candidate Jaccard `15.3287`. Cả ba thành phần đều tăng so với v2, tiếp tục
ủng hộ hướng giảm false positive có kiểm soát. Chỉ dùng các số aggregate này để
xác định bottleneck; không xem lỗi, nhãn hoặc nội dung từng file public.

V4 thêm gate chỉ áp dụng cho span `CHẨN_ĐOÁN` có source `transformer_ner`: span
phải có ít nhất một candidate từ local ICD-10 knowledge base. Span rule/KB và
span thuốc do model đề xuất không bị gate. Candidate được cache và tái sử dụng
khi tạo output, nên không có hai lần retrieval cho cùng entity.

Evidence độc lập trước khi freeze:

- Candidate-presence analysis trên dev không làm mất exact match đúng; trên LLM
  draft, diagnosis exact F1 tăng `0.183406 → 0.247059`.
- Full independent dev giữ nguyên final `0.952108`.
- LLM-draft BTC-like final tăng `0.135053 → 0.138029`; exact-span F1 tăng
  `0.136778 → 0.149254`.
- Diagnosis threshold `0.90` tốt hơn `0.92` (`0.138029` so với `0.137466`).

Public aggregate audit chỉ chạy một lần sau freeze: 100/100 file, 0 lỗi; tổng
entity giảm `1.783 → 1.463`, toàn bộ chênh lệch là chẩn đoán không có candidate
(`1.016 → 696`), còn số entity có candidate hợp lệ giữ nguyên `901`. Không tune
tiếp theo audit này.

ZIP v4 có 100 JSON, size `75.921` byte, SHA-256
`f3d755164f96fd193f05d8aef6567a44558084b7f743e5524336af2e3fc0515b`.
V4 đạt leaderboard `14.30090`, với `WER=88.1607`, assertion Jaccard `13.2411`
và candidate Jaccard `16.9419`. Manual holdout review vẫn chưa hoàn tất, nên
kết quả public này không được xem là bằng chứng bảo đảm generalization.

## 29. Production v5 zero-shot GLiNER discovery

V4 tiếp tục tăng điểm nhưng mức tăng nhỏ, trong khi LLM-draft hard set cho thấy
rule và Phase 3 DistilBERT chỉ đạt exact-span F1 `0.149254`. V5 thay proposal
model bằng `urchade/gliner_multi-v2.1` 209M parameters, giữ nguyên các thành phần
precision cao của pipeline:

- GLiNER chỉ đề xuất `TRIỆU_CHỨNG`, `CHẨN_ĐOÁN` và `TÊN_XÉT_NGHIỆM`.
- Rule/KB vẫn là nguồn chính cho thuốc, kết quả xét nghiệm và exact aliases.
- Chẩn đoán do GLiNER đề xuất vẫn phải qua local ICD-10 candidate gate.
- Assertion giữ rule-only; RxNorm giữ Phase 5 reranker; ICD-10 giữ lexical policy.
- Tài liệu dài được chia cửa sổ chồng lấn và phục hồi global character offset.

Ba label profile zero-shot được so sánh trên 25 LLM draft độc lập. Profile
`discovery` đạt exact-span F1 `0.386124`, cao hơn profile 5 nhãn đơn giản
`0.354029` và profile mô tả lâm sàng `0.230343`. Cấu hình production chọn global
threshold `0.25`, diagnosis `0.30`, symptom `0.25`, lab test `0.30`, cửa sổ 300
từ và overlap 48 từ.

Evidence trước khi freeze:

- Independent dev: text `0.979592`, assertions `0.978261`, candidates
  `0.936170`, final `0.961824`; cao hơn v4 `0.952108`.
- LLM-draft hard set: text `0.468088`, assertions `0.555363`, final `0.310484`;
  cao hơn v4 lần lượt `0.200298`, `0.251908`, `0.138029`.
- Pipeline entrypoint chạy 30/30 dev, 0 lỗi; full test suite `125/125` pass.
- Tokenizer loader có compatibility guard cho Transformers 5.1 mà không sửa
  artifact đã khóa checksum.

Public runtime audit chỉ chạy sau freeze: 100/100 output, 0 lỗi, 1.972 entity,
713 entity cần candidate và 705 entity map thành công. GLiNER backend cảnh báo hai
cửa sổ dài bị truncate ở 384 subword; đây là giới hạn kỹ thuật đã ghi nhận cho
token-budget window ở release sau, không dùng nội dung file public để viết rule.

ZIP v5 có 100 JSON, size `71.494` byte, SHA-256
`e0f1f82236339f23877ddee618f1d3ae5a734bdb2fe4121cb6ec09e65fe3ed62`.
V5 chưa có điểm leaderboard và manual holdout review vẫn chưa hoàn tất.
