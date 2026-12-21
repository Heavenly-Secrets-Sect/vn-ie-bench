# Kế hoạch thực nghiệm: generation vs classification cho IE tiếng Việt

Lập ngày 2026-12-16. Đây là bản khung để chốt trước khi viết code và trước khi có bất kỳ kết quả nào (quy tắc 1 của research-workflow: quyết định phép so sánh trước khi chạy). Các file chi tiết cùng thư mục: `methods-classification.md`, `methods-generation.md`, `eval-dimensions.md`, `protocol.md`, `ner-inventory.md`, `re-ee-inventory.md`, `novelty-deep.md`. Mọi con số GPU-giờ và USD dưới đây là ước lượng chưa qua pilot.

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

## 2. Câu hỏi và các phép so sánh chốt trước

Họ khẳng định (confirmatory, hiệu chỉnh Holm trong họ, mỗi dataset lõi một phép):

- K1. Cặp cầu nối ViT5-base: encoder + token classification so với seq2seq sinh output. Cùng backbone, cùng dữ liệu train, chỉ khác paradigm.
- K2. Cặp cầu nối Qwen2.5-7B (QLoRA): head token classification so với sinh JSON. Ghi rõ lệch về phía decoder chỉ thấy ngữ cảnh trái.
- K3. Classification tốt nhất trên dev so với generation fine-tune tốt nhất trên dev (chọn theo quy tắc dev nêu trước, mục 4).

Họ khám phá (exploratory, báo riêng, không gắn chữ "significant" vào kết luận chính): mọi cặp còn lại, trục kích thước (Qwen 1.5B so với 7B; API rẻ so với API mạnh), fine-tune so với ICL trên cùng checkpoint, có và không constrained decoding.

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

Giai đoạn 1, NER (dùng ngay được):

| Dataset | Domain | Gold | License, truy cập | Ghi chú |
|---|---|---|---|---|
| PhoNER_COVID19 | Tin tức y tế COVID | Người | Tải tự do, cấm phân phối lại | 77,5% entity test đã có trong train; có bản syllable và word |
| VietMed-NER | Hội thoại y tế (transcript) | Người | Hugging Face | 18 type |
| ViMQ | Câu hỏi bệnh nhân | Người | GitHub, chưa thấy license | Cần kiểm license |
| PAP_NER | Thủ tục hành chính, văn bản pháp luật | Người | Zenodo, CC BY 4.0 | 162.801 câu, cần quyết cap train (mục 10) |
| En-ViMedNER | Y sinh (bản dịch PubMed) | Silver, mini-test gold 450 câu | Hugging Face | Chỉ báo chính trên mini-test gold |
| WikiANN-vi | Wikipedia | Silver | Hugging Face | Bổ sung, không vào họ khẳng định |

Chờ agreement: VLSP 2016, 2018, 2021 NER (tin tức; VLSP 2021 có nested). Khi có thì thêm vào giai đoạn 1 với cùng protocol.

Giai đoạn 2, EE: BKEE (chạy cả test gốc và test khử trùng 811 câu trùng train; kiểm `data.gz` trước), VHE (gold do LLM gán, dùng làm ca phân tích riêng). RE: VLSP 2020 RelEx nếu xin được.

## 4. Hệ thống

Classification (NER):

| ID | Hệ | Vai trò |
|---|---|---|
| C1 | PhoBERT-large + softmax (input word-segmented) | Neo reproduce (PhoNER 0,945 đã công bố) |
| C2 | PhoBERT-large + CRF | Biến thể head |
| C3 | XLM-R-large + softmax (input syllable) | Neo reproduce (PhoNER 0,938), không cần segment |
| C4 | Span model (SpanMarker hoặc biaffine cài trên HF) | Họ span-based |
| C5 | GLiNER-multi (fine-tune) | Span classification có prompt nhãn |
| C6 | ViT5-base encoder + token classification | Cầu nối K1 |
| C7 | Qwen2.5-7B + head token classification (4-bit, LoRA) | Cầu nối K2 |

Generation (NER):

| ID | Hệ | Vai trò |
|---|---|---|
| G1 | ViT5-base seq2seq (output dạng inline tag hoặc danh sách) | Cầu nối K1; ViT5 đã đạt 94,5 trên PhoNER |
| G2 | mT5-base hoặc mT0-base seq2seq | Encoder-decoder đa ngôn ngữ |
| G3 | Qwen2.5-7B QLoRA sinh JSON | Cầu nối K2 |
| G4 | Qwen2.5-1.5B QLoRA sinh JSON | Trục kích thước |
| G5 | Qwen2.5-7B ICL, 10 demo chọn kNN từ train | Fine-tune so với ICL cùng checkpoint |
| G6 | SeaLLMs-v3 hoặc Vistral ICL | LLM thiên Đông Nam Á/tiếng Việt (Vistral gated) |
| G7 | API model mạnh, ICL | Mốc trần không fine-tune |
| G8 | API model rẻ cùng nhà cung cấp, ICL | Trục kích thước phía API |
| G3c | G3 có constrained decoding ép span lấy từ input | Tách lỗi sao chép khỏi lỗi nhận diện (áp dụng 2610.28922) |
| G3s | Qwen2.5-7B fine-tune theo recipe SIFT (có demo trong lúc fine-tune) | Trục recipe; để generation không bị chê là chưa tối ưu |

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
- Viết loader cho 6 dataset về một format chung (syllable + word, span theo syllable), aligner, parser cho từng output format, scorer với contract YAML.
- Smoke test CPU: parser round-trip gold 100%; aligner word↔syllable không mất span; scorer khớp seqeval trên contract tham chiếu; run tí hon end-to-end cho một hệ mỗi họ.

Tuần 1 (cuối tháng 1, go/no-go trên PhoNER_COVID19, seed 42): C1, C3, C6, G1, G5, G7. Đo một bước train và peak memory của C7, G3 trên T4. Chấm lại dưới các knob tiếng Việt. Nếu knob tiếng Việt đổi F1 dưới khoảng 0,5 và không đảo cặp nào, chuyển trọng tâm sang D1, D2 và phần EE. Hiệu chỉnh lại ước lượng thời gian từ log thật.

Tháng 2: ma trận lõi NER (6 dataset × 15 hệ). Tháng 3: chiều mở rộng và giai đoạn EE. Tháng 4: thống kê, phân tích, viết. Nộp tháng 4 hoặc 5/2027 (LRE hoặc TALLIP; có thể ARR trước).

## 9b. Ràng buộc hạ tầng Kaggle (từ phiên research-workflow, đo trong đợt ASQP 20–21/12/2026)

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
1. PAP_NER có 162.801 câu: dùng full train cho mọi hệ (QLoRA 7B rất tốn) hay cap train chung (ví dụ 20.000 câu) cho mọi hệ và ghi rõ? Đề xuất: cap chung, vì công bằng quan trọng hơn số tuyệt đối.
2. 5 hay 3 seed cho C7, G3 trên dataset lớn.
3. Qwen2.5 hay Qwen3; model API cụ thể.
4. Có giữ WikiANN-vi (silver) trong bảng chính không. Đề xuất: chỉ ở phụ lục.
