# Bàn giao: vn-ie-bench

Từ phiên NghienCuu (Claude Code, `~/Desktop/Workspace/NghienCuu`), ngày 2026-12-21. Người dùng: Kiet Nguyen. Đây là bài first-author của Kiet, nhắm tạp chí Q1/Q2 (Language Resources and Evaluation hoặc ACM TALLIP; có thể nộp ARR trước).

Đọc theo thứ tự: file này, `CLAUDE.md`, `docs/plan/ke-hoach-thuc-nghiem.md` (kế hoạch chính, đặc biệt mục 1b, 2, 4, 5, 8, 9, 9b, 9c), rồi các file khác trong `docs/plan/` khi cần.

## 1. Bài này là gì

So sánh có kiểm soát hai paradigm IE trên benchmark tiếng Việt đa domain: classification-based (gán nhãn token, span hoặc cặp) và generation-based (sinh chuỗi có cấu trúc rồi parse về span). Paradigm định nghĩa theo cách formulate output, không theo kiến trúc. Đánh giá đa chiều, không chỉ F1.

Câu hỏi trung tâm: hiệu ứng paradigm trên cùng backbone có giữ chiều không khi đổi (a) kiến trúc (ViT5 cùng checkpoint, chưa ai làm, so với decoder-only), (b) recipe generation (instruction thuần so với SIFT), (c) đơn vị căn ranh giới khi chấm (ký tự, word theo gold segmentation, word theo segmenter tự động, syllable). Dựa trên mâu thuẫn đã công bố: Dukić và Šnajder 2024 (Findings ACL, https://arxiv.org/abs/2401.14556) thấy gán nhãn hơn, SIFT 2025 (https://arxiv.org/abs/2509.00921, arXiv-only) thấy sinh hơn.

Đóng góp chính: (1) điều kiện làm hiệu ứng paradigm đổi chiều; (2) phép đo có hệ thống trục căn ranh giới trên tiếng Việt và tiếng Trung (UNER Chinese-GSDSIMP). Đóng góp phụ: test nhỏ từ tin tức sau cải cách hành chính 1/7/2025.

Không claim: cặp decoder cùng backbone (đã có ở tiếng Anh, chỉ là replication), audit split (Random Splitting NER, EMPIRE), constrained decoding (Constrained Tagging, https://arxiv.org/abs/2610.28922), meta-evaluation matcher (MASSIE Findings ACL 2025, En-ViMedNER). Chi tiết novelty: `docs/plan/novelty-pillars.md`, `novelty-ccl-anlp.md`, `novelty-deep.md`.

## 2. Đã chốt với người dùng

- NER làm lõi trên nhiều domain; EE (BKEE, VHE) là giai đoạn 2; RE (VLSP 2020 RelEx) chỉ khi có dữ liệu.
- Mọi hệ fine-tune chạy 5 seed (42, 123, 2024, 7, 99), kể cả Qwen 7B.
- Phương pháp so sánh scope trong 2022–2026 (`docs/plan/methods-2022-2026.md`). Reference baseline ngoài cửa sổ được giữ để kiểm reproduce, không tính là phương pháp: PhoBERT-large và XLM-R-large + softmax (PhoNER 0,945 và 0,938 đã công bố), OneIE trên BKEE (55,8 / 62,8 / 53,0).
- 2 model API, chỉ ICL, chạy 3 lần.
- Điều kiện ablation giữ thêm: Qwen2.5-1.5B QLoRA (trục kích thước) và Qwen2.5-7B ICL không fine-tune (fine-tune so với ICL).

Danh sách hệ NER (chi tiết và lý do ở `methods-2022-2026.md`):
- Classification: CR PhoBERT-large/XLM-R-large + softmax (reference), C1 BamiBERT hoặc mmBERT + softmax, C2 SpanMarker/PL-Marker, C3 W2NER, C4 Binder, C5 GLiNER-multi fine-tune, C6 ViT5 encoder + token classification (cầu nối K1), C7 Qwen bỏ causal mask theo Dukić 2024 / LS-LLaMA (cầu nối K2), C8 tuỳ chọn.
- Generation: G1 ViT5 seq2seq (K1), G2 mT0, G3 Qwen2.5-7B QLoRA sinh JSON (K2), G4 format GNER, G5 SIFT, G6 constrained tagging, G7/G8 API ICL mạnh/rẻ.
- EE trên BKEE: TagPrime, PAIE qua TextEE (+ OneIE reference); X-Gear (mT5), Qwen JSON.

## 3. Dataset

Giai đoạn 1 (NER): PhoNER_COVID19 (license cấm phân phối lại bản sửa), VietMed-NER, ViMQ (chưa rõ license), PAP_NER (162.801 câu; quyết cap train chung cho mọi hệ, đề xuất 20.000 câu), En-ViMedNER (báo chính trên mini-test gold 450 câu), WikiANN-vi (chỉ phụ lục). VLSP 2016/2018/2021 NER chờ người dùng ký agreement. Ngôn ngữ thứ hai: UNER Chinese-GSDSIMP (CC BY-SA 4.0), dự phòng ThaiNER v2.2.

Giai đoạn 2 (EE): BKEE (https://github.com/nhungnt7/BKEE, CC BY-NC 4.0). Đã tự đo trên bản GitHub: 811/3.736 câu test (21,7%) trùng nguyên văn câu train; trong 334 câu trùng có event ở ít nhất một bản, chỉ 147 khớp nhãn. Phải đối chiếu `data.gz` gốc trước khi dùng con số này. Chạy cả test gốc và test khử trùng.

Inventory đầy đủ: `docs/plan/ner-inventory.md`, `re-ee-inventory.md`. Script đo đã dùng: `scripts/analysis/vn_ner_overlap.py`, `scripts/analysis/stats_bkee.py` (viết cho layout thư mục của NghienCuu, cần sửa đường dẫn khi dùng lại).

## 4. Việc của tuần 0 (bắt đầu ở đây)

Thứ tự đề xuất, chưa có gì được làm:

1. Khung repo: package Python trong `src/`, `pyproject.toml` hoặc `requirements.txt` có pin version, `configs/` cho dataset, hệ thống và contract chấm điểm.
2. Loader cho 6 dataset tiếng Việt và UNER Chinese về một format chung: mỗi câu có `id`, `tokens_syllable` (hoặc character cho tiếng Trung), `tokens_word` nếu có, `gold_spans` [start, end, type] theo syllable. Dữ liệu không vào git (`data/` đã gitignore); ghi script tải và hash.
3. Aligner deterministic word ↔ syllable ↔ ký tự, và parser cho từng output format generation (JSON list, inline tag `@@...##`, per-token GNER). Output không parse được, span không có trong input, nhãn ngoài inventory đều là lỗi và được đếm riêng.
4. Scorer tách khỏi code train, đọc `predictions.jsonl` và một contract YAML (knob: matcher, đơn vị căn, chuẩn hoá NFC/NFD, vị trí dấu thanh, xử lý output hỏng, micro/macro; danh sách đủ 12 knob ở `docs/plan/protocol.md`).
5. Smoke test trên CPU: parser round-trip gold về 100% F1 cho mọi format; aligner không mất span; scorer khớp seqeval dưới contract tham chiếu; một run tí hon end-to-end cho một hệ mỗi họ.
6. Schema output (mục 8 của kế hoạch): `outputs/<system>_<dataset>_<variant>/seed_<s>/` gồm `predictions.jsonl`, `run_config.json`, `metrics.json`, `history.json`, log, timings. Mỗi dòng prediction có `raw_generation`, `parse_status`, `span_scores` hoặc `token_logprobs`, `latency_ms`, số token.
7. Việc người dùng phải tự làm (nhắc họ, không tự làm thay): ký agreement VLSP; hỏi VinAI về phát hành bản sửa PhoNER; kiểm license ViMQ, Vistral; đọc MASSIE xem có số riêng từng dataset tiếng Việt không.

Pilot go/no-go cuối tháng 1/2027, sau khi người dùng xong shared task SemEval/NSLP: PhoNER_COVID19, seed 42, các hệ CR, C6, G1, G5 (Qwen 7B ICL), G7; đo một bước train và peak memory của C7, G3. Nếu các knob tiếng Việt đổi F1 dưới khoảng 0,5 và không đảo cặp nào, chuyển trọng tâm sang seen/unseen và phần EE.

## 5. Chạy trên Kaggle

Không train trên Mac. Ràng buộc đo được trong đợt ASQP (20–21/12/2026) nằm ở mục 9b của kế hoạch; quy trình đầy đủ ở `~/Desktop/Workspace/knowledge-base/70_Van-hanh/kaggle-offline-rtx-quy-trinh.md` (mục 1–4 và 6). Tóm tắt: 3 tài khoản RTX và 3 tài khoản T4, mỗi tài khoản một version notebook một lúc, mỗi session một job, tối đa 12 giờ; gom job thành session khoảng 6 giờ; model chưa có trên Kaggle (PhoBERT-large, XLM-R-large, mT0, mT5, mmBERT, BamiBERT, GLiNER) phải upload thành Kaggle Model public; dữ liệu có license hạn chế đi qua dataset Kaggle riêng tư chia sẻ cho từng tài khoản (đường này chưa có, cần thiết kế); mọi dataset gắn vào notebook phải được chia sẻ cho tài khoản chạy; release tốn quota nên chỉ tạo khi người dùng cho phép.

Khi repo có `kaggle-run.yml` và plan queue, báo phiên Orca "Quy trình nghiên cứu research workflow fork" (dùng SendMessage; nếu trùng tên thì thêm ref `[bc5e43]`) để phiên đó kiểm khối offline, dataset, model cần chia sẻ và ước tính thời gian trước khi release.

## 6. Nguồn ngữ cảnh khác

- Phiên gốc và toàn bộ kho paper: `~/Desktop/Workspace/NghienCuu` (`corpus/` có metadata và reading card; `notes/vn-ie/` là bản gốc của `docs/plan/`). Nếu sửa kế hoạch, sửa ở `docs/plan/` trong repo này; bản trong NghienCuu là bản chụp ngày 2026-12-21.
- Trang đề xuất đã chia sẻ cho team: https://claude.ai/artifact/JnUcCo6vxZ1wAricV4S6Ss (bản HTML ở `docs/plan/de-xuat-ie-tieng-viet.html`; còn câu "chưa có kết quả LLM trên RelEx/BKEE" cần sửa sau khi đọc MASSIE).
- Workflow nghiên cứu của người dùng: skill `research-workflow` (frame trước khi chạy, chọn trên dev, một run set mỗi model, giữ raw prediction, chấm từ prediction).
