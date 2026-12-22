# Kế hoạch thực nghiệm: generation vs classification cho IE tiếng Việt

Lập ngày 2026-12-16; **cập nhật 2026-12-22** theo mục 1c (luận điểm, dataset, hệ thống). Các file phụ: `luan-diem-bai-bao.md`, `audit-chat-luong-dataset-2026-12-22.md`, `novelty-ideas-2026-12-21.md`, `methods-2022-2026.md`. Đây là bản khung để chốt trước khi viết code và trước khi có bất kỳ kết quả nào (quy tắc 1 của research-workflow: quyết định phép so sánh trước khi chạy). Các file chi tiết cùng thư mục: `methods-classification.md`, `methods-generation.md`, `eval-dimensions.md`, `protocol.md`, `ner-inventory.md`, `re-ee-inventory.md`, `novelty-deep.md`. Mọi con số GPU-giờ và USD dưới đây là ước lượng chưa qua pilot.

Quyết định đã chốt với người dùng ngày 2026-12-16: (1) NER làm lõi trên nhiều domain, EE (BKEE, VHE) làm phần hai, RE chỉ thêm khi có dữ liệu VLSP RelEx; (2) paradigm định nghĩa theo cách formulate output, có các cặp cầu nối cùng backbone; (3) có 2 model API, chỉ ICL, chạy 3 lần.

## 1. Mục tiêu và đóng góp

Đóng góp 1: bảng so sánh có hệ thống các phương pháp IE tiếng Việt chia hai paradigm, classification-based (gán nhãn token, span hoặc cặp) và generation-based (sinh chuỗi có cấu trúc rồi parse về span), trên các benchmark đa domain, chấm từ prediction đã lưu bằng một scorer chung.

Đóng góp 2: đánh giá đa chiều thay vì chỉ F1: độ bền theo evaluation contract, generalization (seen/unseen, độ dài, long-tail), error taxonomy (gồm lỗi ranh giới do segmentation và span bịa), output validity, efficiency/chi phí, calibration, độ bền với nhiễu đặc thù tiếng Việt, contamination. Các phát hiện về chính benchmark (leakage và nhiễu gold của BKEE, dấu thanh, ranh giới word/syllable) là phần làm bài vượt mức "bảng so sánh".

Lưu ý định vị: MASSIE (Findings ACL 2025, https://aclanthology.org/2025.findings-acl.182/) đã dùng PhoNER, VLSP 2020 RE và BKEE trong mixture và đề xuất soft metric LF1 vì exact match phạt LLM quá nặng. Phải trích và đọc kỹ trước khi viết related work; không đặt đóng góp vào trục matcher. Việc kiểm: MASSIE có báo số riêng từng dataset tiếng Việt không (mục 9, tuần 0).

## 1b. Đóng khung novelty (cập nhật 2026-12-17, sau `novelty-pillars.md`)

Bảng so sánh và đánh giá đa chiều là phương tiện, không phải đóng góp chính. Đóng góp chính dựa trên một mâu thuẫn đã công bố: cùng nhóm Zagreb, cùng thiết kế "một backbone decoder, gán nhãn so với sinh output", nhưng Dukić và Šnajder (Findings ACL 2024, https://arxiv.org/abs/2401.14556) thấy gán nhãn hơn, còn SIFT (arXiv-only, https://arxiv.org/abs/2509.00921) thấy sinh output hơn trên năm backbone. Cặp decoder (K2) vì thế không còn mới ở tiếng Anh; không claim cặp cầu nối là phương pháp mới và trích hai bài này ngay ở phần mở đầu.

Câu hỏi trung tâm: hiệu ứng paradigm trên cùng backbone có ổn định không khi đổi (a) kiến trúc (encoder-decoder ViT5 cùng checkpoint, chưa thấy ai làm, so với decoder-only), (b) recipe generation (instruction thuần so với SIFT), (c) đơn vị căn ranh giới (syllable, word theo gold segmentation, ký tự), trong một ngôn ngữ mà đơn vị chữ viết khác đơn vị từ? Kết quả có giá trị ngoài tiếng Việt và giải thích được vì sao các bài trước mâu thuẫn.

Ba đóng góp, theo thứ tự ưu tiên:
1. Điều kiện làm hiệu ứng paradigm đổi chiều, qua kiến trúc, recipe và đơn vị căn (open với ViT5 và trục căn; K2 là replication có chủ đích).
2. Trục căn ranh giới word/syllable/ký tự: cùng bảng prediction chấm dưới ba contract, đếm cặp đảo xếp hạng; kiểm lại trên một ngôn ngữ thứ hai cũng phải tách từ (tiếng Thái hoặc tiếng Trung, chỉ chạy các cặp cầu nối). Open; gần nhất là Constrained Tagging (https://arxiv.org/abs/2610.28922, arXiv-only), vốn không so với encoder.
3. Đóng góp phụ: test nhỏ từ tin tức sau cải cách hành chính 1/7/2025 (63 tỉnh còn 34, tạo lớp tên địa danh mới; xem ViAdminShift https://arxiv.org/abs/2611.03171) để kiểm khoảng cách giữa hai paradigm có co lại hay đổi chiều trên văn bản sau cutoff, tách được phần memorization ở entity LOCATION.

Hạ cấp: audit split (đã có Random Splitting NER, Findings ACL 2025, và EMPIRE https://openreview.net/forum?id=0olLNq4Hkm, ICLR 2027 submission) chỉ dùng làm công cụ tạo test khử trùng, không claim; G3c (constrained decoding) là áp dụng phương pháp đã có, trích 2610.28922; nhiễu chính tả cho NER là phân tích mở rộng (đã có cho text classification ở https://arxiv.org/abs/2610.31422, nhóm UIT); meta-evaluation matcher chỉ là công cụ (MASSIE, En-ViMedNER).

## 1c. Cập nhật 2026-12-22 (luận điểm, tạp chí, điều chỉnh)

Chi tiết và điều kiện bác bỏ ở `luan-diem-bai-bao.md`; kiểm novelty ở `novelty-ideas-2026-12-21.md` (chỉ bằng chứng snippet, chưa tra sâu).

- **Tạp chí:** chính là Language Resources and Evaluation, dự phòng ACM TALLIP (quartile SCImago: LRE Q1 trong Linguistics and Language, TALLIP Q2 trong Computer Science miscellaneous, theo `JOURNALS.md` của NghienCuu; JCR chưa kiểm). Quy tắc rẽ nhánh sau pilot: kết quả mạnh thì nộp ARR trước.
- **Luận điểm:** dấu và độ lớn của khoảng cách giữa hai paradigm là hàm của (backbone, quy mô model và dữ liệu, đơn vị căn ranh giới khi chấm), nên các bài trước mâu thuẫn nhau. Ba tầng: hiện tượng, cơ chế, giao thức báo cáo.
- **Đóng góp 2 được định nghĩa lại** thành trục **alignment contract** (đơn vị căn, segmenter tự động, NFC/NFD, vị trí dấu thanh, khoảng trắng). Lý do: trên PhoNER chỉ 14/11.735 entity test (0,12%) cắt ngang ranh giới word, nên so gold word với gold syllable gần như không đổi gì; sai khác thật nằm ở segmenter tự động, chuẩn hoá dấu (2,9% slot PhoATIS khác surface giữa hai bản) và xoá khoảng trắng của LLM.
- **Thêm trục độ tự do của output** (head, constrained copy, inline tag, JSON tự do, trên cùng backbone) và trục quy mô × dữ liệu (đưa từ "mở rộng" vào lõi nếu ngân sách đủ).
- **Hạ cấp:** routing tagger/LLM (đã có LinkNER, WebConf 2024) chỉ là họ lai và phân tích bù trừ; audit nhiễu gold chỉ là phân tích (có tiền lệ CoNLL#); tokenizer fertility chỉ ở mức tương quan.
- **Nguyên tắc dataset:** ưu tiên có công bố; mọi bộ qua audit trực tiếp (`audit-chat-luong-dataset-2026-12-22.md`) trước khi vào lõi.

## 2. Câu hỏi và các phép so sánh chốt trước

Họ khẳng định (confirmatory, hiệu chỉnh Holm trong họ, mỗi dataset lõi một phép):

- K1. Cặp cầu nối ViT5-base: encoder + token classification so với seq2seq sinh output. Cùng backbone, cùng dữ liệu train, chỉ khác paradigm.
- K2. Cặp cầu nối Qwen2.5-7B (QLoRA): head token classification so với sinh JSON. Ghi rõ lệch về phía decoder chỉ thấy ngữ cảnh trái.
- K3. Classification tốt nhất trên dev so với generation fine-tune tốt nhất trên dev (chọn theo quy tắc dev nêu trước, mục 4).

Họ khẳng định bổ sung (cập nhật 2026-12-22, hiệu chỉnh Holm cùng họ; điều kiện bác bỏ ở `luan-diem-bai-bao.md` mục 4 và 10):

- H1. Hiệu ứng paradigm không ổn định theo alignment contract: có ít nhất một cặp cùng backbone đổi dấu khi đổi contract. Bác bỏ nếu không cặp nào đảo và khoảng F1 giữa contract dưới 0,5 trên mọi hệ.
- H2. Đảo xếp hạng tập trung ở cặp khác nhau về cách xử lý đơn vị (tagger nhận input word-segmented, generation sinh chuỗi bề mặt).

Họ khám phá (exploratory, báo riêng, không gắn chữ "significant" vào kết luận chính): mọi cặp còn lại, trục kích thước (Qwen 1.5B so với 7B; API rẻ so với API mạnh), fine-tune so với ICL trên cùng checkpoint, có và không constrained decoding.

Họ khám phá bổ sung: H3 (tokenizer fertility, chỉ tương quan), H4 (phase diagram quy mô × dữ liệu), H5 (nhiễu gold bằng bất đồng giữa các hệ), H6 (dạng lỗi đơn điệu theo độ tự do của output). Họ lai (X1 đến X3) báo riêng, không tính vào K1 đến K3.

Câu hỏi đa chiều (mỗi câu chốt metric trước):

- D1. Khoảng cách F1 giữa entity đã thấy và chưa thấy trong train có khác nhau giữa hai paradigm không (tương tác paradigm × seen).
- D2. Tỉ lệ lỗi ranh giới, và phần do segmentation, ở mỗi paradigm.
- D3. Output validity: tỉ lệ parse lỗi, span không có trong input, nhãn ngoài inventory (generation), BIO không hợp lệ (classification).
- D4. Efficiency: F1 theo chi phí (giây, GB, USD trên 1.000 câu), báo bằng Pareto frontier.
- D5. Độ bền với nhiễu tiếng Việt: bỏ dấu, đổi vị trí dấu thanh, chữ thường, segmentation lỗi.
- D6. Calibration: AURC và ECE từ logit (classification) và logprob (generation).
- D7. Contamination của LLM với test công khai.

Hệ quả của từng kết quả (ghi trước): nếu K1 và K2 không khác biệt mà K3 khác biệt lớn, kết luận là chênh lệch đến từ backbone và dữ liệu pretrain chứ không từ paradigm; nếu K1, K2 cùng hướng, có bằng chứng cho hiệu ứng paradigm; nếu D1 cho thấy encoder hơn chủ yếu ở entity đã thấy, kết luận "encoder tốt hơn" phải viết lại theo hướng memorization.

## 3. Dataset

Giai đoạn 1, NER. Phân hạng theo audit trực tiếp trên dữ liệu (`audit-chat-luong-dataset-2026-12-22.md`); chỉ bộ có công bố vào lõi.

| Dataset | Domain | Công bố | Xử lý bắt buộc trước khi chấm | Ghi chú |
|---|---|---|---|---|
| PhoNER_COVID19 | Tin tức y tế COVID | NAACL 2021 | Báo cả syllable và word | Tải tự do, cấm phân phối lại kể cả bản sửa; 77,5% entity test đã thấy trong train (surface và type, phân biệt hoa thường; 78,9% nếu hạ chữ thường và chuẩn hoá NFC, xem audit) |
| VietMed-NER | Hội thoại y tế (transcript) | NAACL 2025 Industry | Chọn mô hình không chỉ dựa trên dev | Dev dễ hơn test: entity đã thấy 93,3% ở dev, 68,3% ở test; số entity lệch paper 5,7% |
| PAP_NER | Hành chính, pháp luật | PLOS ONE 2026 | **Khử trùng câu rồi mới cap train** | Train chỉ 17% câu duy nhất; test báo trên 6.943 câu duy nhất; 50% nhãn sinh bằng luật, 30% pre-label LLM |
| En-ViMedNER mini-test | Y sinh dịch máy | Findings EMNLP 2026 | Chỉ dùng mini-test gold 450 câu làm test | Phần train là silver |
| VLSP 2016, 2018, 2021 | Tin tức (2021 có nested) | JCC 2018; VNU JCSCE 2022 | Chờ agreement; hỏi có test có nhãn không | Không phát hành prediction chứa token (điều 4 agreement) |
| UNER Chinese-GSDSIMP | Ngôn ngữ thứ hai | NAACL 2024 | Kiểm cách tách từ của bộ này | CC BY-SA 4.0 theo kế hoạch cũ, chưa xác nhận lại |

Bổ sung nhỏ, không vào họ khẳng định: VietBioNER (LREC 2022; 706/300/700 câu; khử trùng vì 12,6% câu test nằm trong train), WikiANN-vi (silver, chỉ phụ lục).

Không dùng làm lõi: ViMedNER và ViMQ (có công bố nhưng tín hiệu nhiễu nhãn, hạng C); ViEcomNER và Post-merger NER (không có paper, hạng D; Post-merger còn dính dấu câu vào entity nên không dùng được cho phép đo ranh giới); Nested NER COVID-19 và các dataset miền hẹp của arXiv 2605.04489 (không có đường truy cập công khai).

Giai đoạn 2, EE: BKEE (chạy cả test gốc và test khử trùng 811 câu trùng train; kiểm `data.gz` trước), VHE (gold do LLM gán, dùng làm ca phân tích riêng). RE: VLSP 2020 RelEx nếu xin được.

## 4. Hệ thống

Danh sách hệ chuẩn nằm ở `methods-2022-2026.md` mục 4 và 4.2b (ID C1 đến C8, G1 đến G10, X1 đến X3); bảng C1 đến C7, G1 đến G8 của bản 2026-12-16 đã bị thay. Tóm tắt:

Classification (NER):

| ID | Hệ | Vai trò |
|---|---|---|
| CR | PhoBERT-large và XLM-R-large + softmax | Reference, neo reproduce (PhoNER 0,945 và 0,938), không tính là phương pháp |
| C1 | BamiBERT hoặc mmBERT + softmax | Backbone trong cửa sổ 2022 đến 2026 |
| C2 | SpanMarker (PL-Marker) | Họ span |
| C3 | W2NER | Họ grid; thay bằng CNN-NER hoặc Nested-as-SL khi chạy nested |
| C4 | Binder | Họ contrastive |
| C5 | GLiNER-multi fine-tune | Label-conditioned span |
| C6 | ViT5-base encoder + token classification | Cầu nối K1 |
| C7 | Qwen + head token classification, bỏ causal mask | Cầu nối K2 (bf16 trên RTX 6000 PRO) |
| C8 | C7 với Sequence Repetition hoặc JPT | Tuỳ chọn |

Generation (NER):

| ID | Hệ | Vai trò |
|---|---|---|
| G1 | ViT5-base seq2seq | Cầu nối K1 |
| G1c | G1 với constrained decoding | Điểm giữa trên thang độ tự do output |
| G2 | mT0-base | Seq2seq đa ngôn ngữ |
| G3 | Qwen QLoRA/LoRA sinh JSON | Cầu nối K2 |
| G4 | Format GNER | Tách ảnh hưởng của format |
| G5 | SIFT | Trục recipe |
| G6 | Constrained tagging trên Qwen | Tách lỗi chép khỏi lỗi nhận diện |
| G7, G8 | API mạnh và rẻ, ICL | Trần không fine-tune, trục kích thước |
| G9 | RL (GRPO, theo ReasoningNER), 1,5B trước | Đại diện generation hiện đại; code không license, tự cài |
| G10 | Vistral, SeaLLMs-v3 | Chờ kiểm license tái phân phối lên Kaggle Models |
| X1 đến X3 | Họ lai (LinkNER-style và biến thể) | Báo riêng, khám phá |

Điều kiện ablation giữ thêm: Qwen2.5-1.5B (và 0,5B, 14B cho trục quy mô, nếu H4 vào lõi), Qwen2.5-7B ICL không fine-tune.

Ngôn ngữ thứ hai (đóng góp 2): UNER Chinese-GSDSIMP (Universal NER, NAACL 2024; CC BY-SA 4.0; câu thô kèm gold word segmentation của UD; 3.997/500/500 câu), chỉ chạy C6 thay bằng tagger tiếng Trung tương ứng, G1 tương ứng, C7, G3, G3s với 5 seed. Dự phòng: ThaiNER v2.2 (CC BY 3.0, chưa rõ segmentation thủ công hay tự động). Không dùng LST20 vì license cấm phân phối lại bản sửa. Kiểm ở tuần 0 xem Constrained Tagging (2610.28922) đã dùng bộ này chưa và báo gì.

Đóng khung trục căn ranh giới sau lượt CCL/ANLP (`novelty-ccl-anlp.md`): ý "cách chấm ảnh hưởng điểm của LLM sinh" đã được nêu rải rác (ANLP 2024 C11-1 Exact/Partial cho NER y khoa tiếng Nhật; CCL 2025 cùng backbone GLM4 lệch khoảng 5,9 F1 do format; ANLP 2024 A3-5 inline tag hơn liệt kê; ANLP 2026 Q3-8 căn span ký tự bằng heuristic). Phần còn mới và là thứ duy nhất claim: phép đo có hệ thống trên cùng một bảng prediction dưới nhiều đơn vị căn (ký tự, word gold, word segmenter tự động, syllable), đếm cặp đảo xếp hạng giữa tagger và LLM sinh, trên hai ngôn ngữ. Trích các bài trên trong related work.

Test sau cải cách hành chính (đóng góp 3): khoảng 500 đến 1.000 câu tin tức viết sau 1/7/2025, gán theo guideline PhoNER hoặc VLSP, hai annotator cộng phân xử; chỉ dùng làm test, chấm mọi hệ đã train ở giai đoạn 1.

Phiên bản model cụ thể (Qwen2.5 hay Qwen3, model API nào) chốt ở tuần 0 sau khi kiểm license và giá; ghi model id và revision vào run config.

EE giai đoạn 2: OneIE và pipeline TextEE (classification, neo BKEE 55,8/62,8/53,0), một seq2seq EE (DEGREE hoặc Text2Event trên ViT5/mT5), Qwen QLoRA sinh JSON, ICL API.

## 5. Quy tắc công bằng

- Cùng train/dev/test cố định cho mọi hệ. Dev chỉ dùng để chọn checkpoint, hyperparameter, prompt; test chỉ dùng để báo cáo.
- Ngân sách tinh chỉnh ngang nhau: mỗi hệ fine-tune được một lưới nhỏ cố định (ví dụ 4 cấu hình learning rate × epoch) chạy trên seed 42, chọn theo dev F1; hệ ICL được cùng số biến thể prompt (3) chọn theo dev. Ghi lưới vào file protocol trước khi chạy.
- Quy tắc chọn K3 nêu trước: hệ có dev F1 trung bình cao nhất trong mỗi paradigm; nếu chênh dưới 1 SD thì chọn hệ đơn giản hơn.
- Input: PhoBERT nhận bản word-segmented gold (bản phát hành) làm mặc định; biến thể RDRSegmenter tự động là một knob, không phải mặc định. Hệ syllable nhận bản syllable.
- Generation: mọi output parse về span trên văn bản syllable bằng một aligner deterministic duy nhất; chuỗi không khớp input, nhãn ngoài inventory, JSON hỏng đều tính là lỗi và được đếm riêng (D3). Parser phải round-trip gold về 100% F1 trước khi chạy.
- ICL chỉ lấy demo từ train; không dùng dev/test làm demo.
- Một run set cho mỗi model, dùng cho mọi bảng và phân tích (quy tắc 3). Mọi metric tính lại từ prediction đã lưu (quy tắc 5).

## 6. Seed và lặp

Hệ fine-tune: 5 seed (42, 123, 2024, 7, 99) cho mọi hệ trên mọi dataset, kể cả C7, G3 (người dùng chốt 2026-12-17). Hệ ICL mở: decoding greedy, 3 bộ demo khác nhau (kNN với 3 seed phá hoà). API: 3 lần chạy với cùng prompt. Thống kê theo `references/statistics.md` của research-workflow: so sánh paired theo seed và paired bootstrap trên câu test, Holm trong họ khẳng định.

## 7. Các chiều đánh giá

Lõi (chủ yếu CPU, chấm lại trên prediction đã lưu): contract robustness (12 knob trong `protocol.md`, mọi chiều khác báo dưới contract tham chiếu và một contract nới), generalization (seen/unseen theo surface+type, độ dài entity theo syllable, long-tail type, bucketing kiểu ExplainaBoard), error taxonomy (nervaluate cộng lớp lỗi ranh giới do segmentation và span bịa), output validity, efficiency (log từ run chính), calibration (từ logit/logprob lưu ở run chính), contamination (guided completion và Min-K% Prob, dưới 2 GPU-giờ), nhiễu tiếng Việt bản rút gọn (10 đến 20 GPU-giờ).

Mở rộng (làm nếu còn ngân sách): cross-domain transfer giữa các domain y tế và hành chính, learning curve 1%/5%/10%/25%/100% train, prompt và demo-order sensitivity, time-split.

Báo cáo: bảng profile nhiều cột có khoảng tin cậy và không có cột tổng hay cột xếp hạng; small-multiple dot plot mỗi chiều một panel; biểu đồ F1 theo chi phí. Không dùng radar chart.

## 8. Harness, output và schema

Repo code riêng (tên đề xuất `vn-ie-bench`). Đọc `~/Desktop/Workspace/PROJECTS.md` trước khi tạo, đăng ký vào sổ, commit không ghi công Claude.

Layout: `outputs/<system>_<dataset>_<variant>/seed_<s>/` gồm `predictions.jsonl`, `run_config.json`, `metrics.json` (chỉ để tham khảo, metric báo cáo tính lại bằng scorer), `history.json`, log, timings.

Schema mỗi dòng `predictions.jsonl`: `id`, `tokens_syllable`, `tokens_word` (nếu có), `gold_spans` [start, end, type] theo syllable, `pred_spans`, `raw_generation` (generation), `parse_status`, `span_scores` hoặc `token_logprobs`, `latency_ms`, `input_tokens`, `output_tokens`.

`run_config.json`: lệnh, git commit, version package, GPU, model id và revision, hyperparameter, decoding settings, prompt id, demo ids, hash dữ liệu, best epoch, thời gian, peak memory.

Scorer tách khỏi code train, nhận prediction và một file contract (YAML) mô tả knob; xuất bảng cho mọi contract.

## 9. Lịch

Tuần 0 (từ nay đến cuối tháng 1, xen kẽ shared task, việc nhẹ không cần GPU):
- Ký agreement VLSP (NER 2016/2018/2021, RelEx 2020); hỏi VinAI về phát hành bản phân xử lại PhoNER; kiểm license ViMQ, Vistral, Qwen, API logprobs.
- Đọc MASSIE: có số riêng từng dataset tiếng Việt không, contract nào.
- Kiểm leakage BKEE trên `data.gz` gốc.
- Viết loader cho các dataset lõi ở mục 3 về một format chung (syllable + word, span theo syllable; kèm bước khử trùng câu), aligner, parser cho từng output format, scorer với contract YAML (knob alignment contract ở mục 1c).
- Smoke test CPU: parser round-trip gold 100%; aligner word↔syllable không mất span; scorer khớp seqeval trên contract tham chiếu; run tí hon end-to-end cho một hệ mỗi họ.

Tuần 1 (cuối tháng 1, go/no-go trên PhoNER_COVID19, seed 42): C1, C3, C6, G1, G5, G7. Đo một bước train và peak memory của C7, G3 trên T4. Chấm lại dưới các knob tiếng Việt. Nếu knob tiếng Việt đổi F1 dưới khoảng 0,5 và không đảo cặp nào, chuyển trọng tâm sang D1, D2 và phần EE. Hiệu chỉnh lại ước lượng thời gian từ log thật.

Tháng 2: ma trận lõi NER (6 dataset × 15 hệ). Tháng 3: chiều mở rộng và giai đoạn EE. Tháng 4: thống kê, phân tích, viết. Nộp tháng 4 hoặc 5/2027 (LRE hoặc TALLIP; có thể ARR trước).

## 9b. Ràng buộc hạ tầng Kaggle (từ phiên research-workflow, đo trong đợt ASQP 20–21/12/2026)

Cập nhật 2026-12-21: người dùng xác nhận hạ tầng là RTX 6000 PRO (96 GB). Các con số theo T4 ở mục 10 và ở `methods-2022-2026.md` là cũ; QLoRA 4-bit không còn bắt buộc cho 7B và có thể chạy LoRA bf16 để bỏ confound lượng tử hoá. Phiên research-workflow (22/12, 11:40) báo ba tài khoản T4 (KIRZEA 19h42, BI9 19h07, ZERNEAS 19h01) đang trống và quota tuần hết hạn 07:00 ngày 26/12/2026, nên pool vẫn còn T4 x2 (16 GB, không bf16); phù hợp encoder và seq2seq nhỏ, không phù hợp LoRA decoder 7B (cần RTX hoặc 4-bit QLoRA, ghi rõ lệch). Release chỉ tạo khi người dùng cho phép.

Quy trình đầy đủ: `~/Desktop/Workspace/knowledge-base/70_Van-hanh/kaggle-offline-rtx-quy-trinh.md` (mục 1–4 và 6).

- Sức chứa: 3 tài khoản RTX (2152, BI1, BAO) và 3 tài khoản T4 (BI9, KIRZEA, ZERNEAS). Mỗi tài khoản chỉ chạy một version của cùng notebook một lúc; mỗi session chạy từng job một (một GPU), tối đa 12 giờ. Hàng đợi RTX có thể dài hàng giờ.
- Số đo duy nhất hiện có: Gemma-7B + LoRA (Unsloth), 5 epoch, 15.155 dòng train mất 71 phút trên RTX Pro 6000; gán nhãn bằng LLM 7–14B khoảng 4,5 text/giây ở batch 16. Chưa đủ để ngoại suy; tính lại sau pilot.
- Đóng gói: với 5 seed cho mọi hệ fine-tune, gom job thành session cân bằng khoảng 6 giờ, không dồn vào vài session dài.
- Model: ViT5-base và PhoBERT-base-v2 đã có trên Kaggle Models (kit2003). Qwen2.5 7B và 1.5B có bản chính thức. PhoBERT-large, XLM-R-large, mT0, mT5, mmBERT, BamiBERT, GLiNER phải tải từ HF, upload thành Kaggle Model public, rồi xóa bản tải về. Model gated làm bản public như Gemma và Llama đã làm.
- Dữ liệu có license hạn chế (PhoNER cấm phân phối lại bản sửa, VLSP cần agreement): không để trong git, vì dataset code của bot tạo bằng git archive. Đưa vào dataset Kaggle riêng tư và chia sẻ cho từng tài khoản chạy; đường này chưa có, cần thiết kế ở tuần 0.
- Mọi dataset gắn vào notebook phải chia sẻ cho từng tài khoản chạy, nếu không Kaggle bỏ qua âm thầm và job chết vì thiếu file.
- Release tốn quota GPU, chỉ tạo khi người dùng cho phép.
- Khi repo có `kaggle-run.yml` và plan (`kaggle_queue.py` hoặc tương đương), báo phiên "Quy trình nghiên cứu research workflow fork" để kiểm khối offline, dataset và model cần chia sẻ, ước tính thời gian trước khi release; nếu note quy trình sai so với repo mới thì báo để phiên đó sửa.

## 9c. Quyết định ngày 2026-12-21

Người dùng đồng ý: giữ PhoBERT-large/XLM-R-large + softmax và OneIE làm reference baseline ngoài cửa sổ 2022–2026 (dùng để kiểm reproduce với số đã công bố, ghi rõ trong bảng là không tính là phương pháp). Danh sách hệ chính theo `methods-2022-2026.md`, giữ thêm Qwen 1.5B và Qwen 7B ICL làm điều kiện ablation. Code và thực nghiệm chuyển sang repo `~/Desktop/Workspace/vn-ie-bench` (xem `HANDOFF.md` trong repo).

## 10. Ngân sách ước lượng và các quyết định còn mở

Classification khoảng 100 đến 140 GPU-giờ T4, generation fine-tune khoảng 80 đến 200 (QLoRA 7B chiếm phần lớn), chiều đánh giá lõi thêm 12 đến 25, mở rộng 15 đến 40; API 60 đến 200 USD. Tổng khoảng 200 đến 400 GPU-giờ, tức nhiều tuần quota Kaggle của một tài khoản, nên cần chia trên pool tài khoản. Số chính xác chỉ có sau tuần 1.

Quyết định còn mở:
1. PAP_NER: train 139.685 câu nhưng chỉ 23.782 câu duy nhất. Đề xuất: **khử trùng trước, rồi cap chung** (ví dụ 20.000 câu duy nhất) cho mọi hệ; test báo trên 6.943 câu duy nhất.
2. 5 hay 3 seed cho C7, G3 trên dataset lớn.
3. Qwen2.5 hay Qwen3; model API cụ thể.
4. Có giữ WikiANN-vi (silver) trong bảng chính không. Đề xuất: chỉ ở phụ lục.
5. VietMed-NER có dev dễ hơn test (entity đã thấy 93,3% so với 68,3%): chọn mô hình bằng cross-validation trên train thay vì dev, hay giữ dev và ghi rõ giới hạn.
6. Phạm vi lõi: 3 đến 4 dataset factorial đầy đủ, phần còn lại ở phụ lục (`luan-diem-bai-bao.md` mục 8); EE để bài sau hay giữ như ca phân tích riêng.
7. Trục quy mô × dữ liệu (H4) vào lõi hay ở mở rộng; ước lượng khoảng 12 GPU-giờ một dataset, chưa đo.
8. G10 (Vistral, SeaLLMs-v3): chờ người dùng kiểm điều khoản tái phân phối lên Kaggle Models.
9. Ai lấy mẫu khoảng 100 câu mỗi dataset lõi để đối chiếu guideline (audit chưa gán lại nhãn bằng người).
