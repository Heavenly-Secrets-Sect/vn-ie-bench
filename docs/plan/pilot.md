# Pilot: thiết kế trước khi chốt thực nghiệm

Lập ngày 2026-12-22. Người yêu cầu: Kiet Nguyen ("cần pilot thật kĩ trước khi thiết kế thực nghiệm"). Theo skill `research-workflow`: chốt câu hỏi, run so sánh, quy tắc chọn và ngưỡng go/no-go **trước khi** có kết quả. Chưa có code và chưa có số đo nào. Các số thời gian bên dưới là ước lượng chưa đo.

Lưu ý tên: các knob trong `protocol.md` (K1 đến K12: matcher, gold, contamination, format, segmentation, Unicode...) **trùng ký hiệu** với K1 đến K3 (họ khẳng định) của `ke-hoach-thuc-nghiem.md`. Trong file này gọi knob của protocol là "knob N1 đến N12" (N1 = matcher, N4 = format, N5 = segmentation, N6 = Unicode, N7 = dấu thanh, N9 = output hỏng, N12 = aggregate). Cần đổi tên trong `protocol.md` khi chốt.

## 1. Pilot phải trả lời gì

Pilot không phải thực nghiệm chính. Nó trả lời những câu mà thiết kế thực nghiệm phụ thuộc vào. Mỗi câu hỏi có số đo, ngưỡng và hệ quả ghi trước.

| # | Câu hỏi | Quyết định phụ thuộc | Số đo | Chạy ở đâu |
|---|---|---|---|---|
| P0 | Pipeline có đúng không (parser, aligner, scorer, schema)? | Có được phép tốn GPU không | Round-trip gold = 100% F1; scorer khớp seqeval | CPU |
| P1 | Có tái lập được số đã công bố không? | Có tin được code train không | CR trên PhoNER so với 0,945 và 0,938 | T4 |
| P2 | Khoảng cách paradigm (K1: C6 so với G1) lớn cỡ nào, seed SD cỡ nào? | Số seed, cỡ test, có đủ công suất cho họ khẳng định | Hiệu F1 trên dev, SD giữa 3 seed, CI | T4 |
| P3 | Alignment contract có đổi F1 hoặc xếp hạng không (H1)? | **Luận điểm chính còn sống không** | Spread F1 qua contract; số cặp đảo | CPU, trên prediction đã lưu |
| P4 | Chi phí thật của hệ 7B (C7, G3, G9) trên RTX? | Ma trận có vừa quota không; có cần cắt seed hoặc dataset | Thời gian một bước, một epoch, peak memory | RTX |
| P5 | Dữ liệu sau khử trùng còn lại bao nhiêu, dev có đại diện cho test không? | Quy tắc chọn trên dev, cap PAP_NER, dùng cross-validation hay không | Số câu duy nhất, seen ratio dev/test | CPU |
| P6 | Output của LLM có parse được không, format nào tốt trên dev? | Format chính, cổng 5% | Tỉ lệ parse lỗi, span ngoài input, nhãn ngoài inventory; F1 dev theo format | RTX/API |
| P7 | Tokenizer chia tiếng Việt thế nào? | H3 có đáng đo không; độ dài sequence | Fertility (token/syllable) theo tokenizer và dataset | CPU |
| P8 | Nhãn gold có đủ tốt không? | Hạng dataset (audit đã làm phần tự động) | Lỗi trong mẫu 100 câu mỗi bộ, do người chấm | Người |
| P9 | Qwen2.5 hay Qwen3; API nào; Vistral/SeaLLMs dùng được không? | Chốt model id trước khi chạy ma trận | F1 dev trên 200 câu, license | RTX/API |

## 2. Dataset của pilot

- **PhoNER_COVID19** (chính): công khai, có syllable và word, có số công bố để tái lập.
- **VietMed-NER** (phụ): domain khác, dev khác test rõ rệt (93,3% so với 68,3% entity đã thấy), để kiểm hiệu ứng không chỉ nằm ở PhoNER và để quyết quy tắc chọn trên dev.
- VLSP, PAP_NER, VietBioNER, En-ViMedNER: **chưa vào pilot**; PAP_NER và VietBioNER chỉ cần P5 (khử trùng) vì chạy trên CPU.

**Kỷ luật test:** mọi quyết định thiết kế (P2, P3, P6, P9) dùng **dev**. Test của PhoNER chỉ chạm một lần cho P1 (so với số công bố). Prediction test chưa được dùng để chọn gì.

## 3. Hệ thống trong pilot

| Pilot | Hệ | Seed | Máy | Mục đích |
|---|---|---|---|---|
| T1 | CR: PhoBERT-large + softmax (input word-segmented gold) | 42, 123, 2024 | T4 | P1, P2 |
| T2 | CR: XLM-R-large + softmax (input syllable) | 42, 123, 2024 | T4 | P1, P2 |
| T3 | C6: ViT5-base encoder + token classification | 42, 123, 2024 | T4 | P2 (K1 phía classification) |
| T4 | G1: ViT5-base seq2seq, hai format (inline tag, JSON) | 42, 123, 2024 | T4 | P2 (K1 phía generation), P3, P6 |
| R1 | C7 và G3: Qwen 7B (đo một bước, peak memory) | 42 | RTX | P4 |
| R2 | G5: Qwen 7B ICL, 3 biến thể prompt | 42 | RTX | P3, P6, P9 |
| R3 | G7: API mạnh ICL (200 câu dev) | 1 | API | P6, P9 (cần bạn cho phép chi tiêu) |
| R4 | G9: một smoke job GRPO 1,5B | 42 | RTX | P4 |

Số lượng T-job: 4 hệ × 3 seed = 12 job trên T4. Ước lượng chưa đo: mỗi job khoảng 0,5 đến 1,5 giờ, tổng khoảng 10 đến 20 GPU-giờ T4, dưới 58 giờ quota còn lại. Hệ T4 (ViT5, PhoBERT-large, XLM-R-large) đủ cho K1 và neo reproduce; hệ 7B phải đợi RTX.

**Trần F1 của G1 do tokenizer ViT5 (đo ngày 2026-12-22, đẩy gold qua tokenize, decode, parse, chấm):** từ vựng ViT5 không có `<`, `{`, `}`, nên G1 dùng thẻ ngoặc vuông cho inline và cặp `["text","type"]` cho JSON. Không chuẩn hoá, trần chỉ 98,49% (inline, dev) và 99,32% (JSON, dev), vì bộ chuẩn hoá của tokenizer làm mất dấu thanh ở token PhoNER không ở dạng NFC ("tuổi" thành "tuôi") và đổi "…" thành "...". Chuẩn hoá nguồn và đích bằng chính bộ chuẩn hoá của tokenizer rồi chấm trên token đã chuẩn hoá: dev 99,58% (inline) và 99,77% (JSON), test 99,65% và 99,82%. Phần còn lại (khoảng 0,4% số câu) là ký tự ngoài từ vựng: gạch ngang dài, ngoặc kép cong, dấu độ, dấu thanh rời. Đây là một ví dụ đo được của knob Unicode: cùng một hệ, chỉ đổi cách chuẩn hoá, trần đổi 1 đến 1,5 điểm.

**Yêu cầu cho hệ có constrained decoding (G1c, G6), nếu chạy:** ràng buộc phải xử lý lệch tokenization ở mức byte (automaton trên chuỗi byte của input, cho phép mọi cách tokenize của mọi chuỗi con). Dấu tiếng Việt là ký tự nhiều byte, nên ràng buộc theo chuỗi token của chính input sẽ chặn nhầm output hợp lệ và làm baseline yếu giả; nguồn: Copying Verbatim Is Not Trivial (arXiv 2612.28536, arXiv-only), đo exact match SQuAD rơi từ 47,4 xuống 15,2 khi bỏ qua lệch tokenization. Cổng riêng cho hệ này: tỉ lệ entity nằm trong câu phải ở gần 100% và F1 có và không ràng buộc được báo cạnh nhau.

**Run của pilot không dùng làm run chính của bài** (quy tắc một run set mỗi model). Nếu cấu hình pilot trùng cấu hình cuối và bạn muốn tái dùng, phải quyết định bằng văn bản trước khi có test.

## 4. Quy tắc go/no-go (ghi trước)

| Cổng | Điều kiện đi tiếp | Nếu không đạt |
|---|---|---|
| G-pipeline (P0) | Parser round-trip gold = 100% F1 cho format có vị trí (inline); scorer khớp seqeval tới sai số 1e-9 ở contract tham chiếu. **Đã đạt trên PhoNER ngày 2026-12-22:** inline 100% ở train, dev, test; scorer khớp seqeval trên 400 câu ngẫu nhiên. Format chỉ có chuỗi (JSON) bị chặn trần bởi chuỗi lặp trong câu: 99,899% (train), 99,853% (dev), 99,915% (test), tức 10 trên 11.735 entity test không phân biệt được. Đây là một giới hạn của format, không phải lỗi parser, và nên báo cùng kết quả JSON | Sửa trước khi chạy GPU |
| G-reproduce (P1) | Trung bình 3 seed của CR trong vòng 0,5 F1 của số công bố (PhoBERT-large 0,945; XLM-R-large 0,938) | Kiểm hyperparameter, tách từ, scheme nhãn, trước khi làm gì khác |
| G-contract (P3) | Với ít nhất một hệ, spread F1 qua alignment contract ≥ 0,5, **hoặc** có ít nhất một cặp (classification, generation) đảo xếp hạng giữa hai contract | H1 yếu: chuyển trọng tâm sang trục seen/unseen, thang độ tự do, quy mô × dữ liệu và EE (luan-diem mục 7) |
| G-variance (P2) | Nửa độ rộng CI 95% của hiệu K1 trên 3 seed nhỏ hơn một nửa độ lớn của hiệu; nếu không thì nêu số seed hoặc cỡ test cần để đạt, và cân nhắc dataset có test lớn hơn | Tăng seed, hoặc đổi sang bootstrap có tính seed |
| G-parse (P6) | Format chính của hệ sinh có ≤ 5% output hỏng trên dev (cổng 5% của Lu et al., trích từ `protocol.md`) | Sửa prompt hoặc dùng constrained decoding; hệ vượt cổng chỉ báo mô tả |
| G-cost (P4) | Ước chi phí ma trận lõi (5 seed, các dataset lõi, hệ 7B) nằm trong quota và ngân sách | Cắt seed ở hệ 7B (kế hoạch mục 10 câu 2), cắt dataset, hoặc bỏ H4 khỏi lõi |

**Quy tắc chọn trên dev (ghi trước):** chọn format, prompt, learning rate bằng F1 dev trung bình; nếu hai lựa chọn chênh dưới một SD của seed thì chọn lựa chọn đơn giản hơn (như kế hoạch mục 5).

## 5. Phân tích sẽ làm trên prediction pilot (CPU)

Toàn bộ chạy từ `predictions.jsonl`, không train lại (quy tắc chấm lại từ prediction):

1. **P3, alignment contract:** chấm cùng bảng prediction dưới: đơn vị syllable; word theo gold segmentation (dùng file word của PhoNER); word theo segmenter tự động (RDRSegmenter qua VnCoreNLP, cần Java, kiểm cài được ở máy chạy); NFC; NFD; quy dấu thanh về một kiểu; bỏ khoảng trắng; xử lý output hỏng (tính rỗng so với bỏ câu). Báo spread F1 của từng hệ và số cặp đảo xếp hạng, kèm bootstrap theo câu.
2. **P2, khoảng cách và phương sai:** hiệu F1 dev giữa C6 và G1, SD giữa 3 seed, CI bootstrap theo câu; từ đó tính công suất và số seed cần.
3. **P5, dữ liệu:** khử trùng PAP_NER và VietBioNER, tính lại seen/unseen sau khử trùng; so seen ratio dev/test của PhoNER và VietMed.
4. **P7, tokenizer:** fertility (token trên âm tiết) của tokenizer Qwen2.5, Qwen3, ViT5, mT5, PhoBERT, XLM-R trên các dataset lõi.
5. **Phân tích lỗi trên dev:** phân loại lỗi (ranh giới, type, span bịa) cho C6 và G1 để chuẩn bị thang độ tự do.

## 6. Lịch trước hạn 26/12 07:00 (quota T4)

Hôm nay 22/12; còn khoảng 3,5 ngày. Không đủ để làm đủ mọi việc, nên thứ tự ưu tiên:

| Thứ tự | Việc | Phụ thuộc |
|---|---|---|
| 1 | Khung repo, loader PhoNER (syllable và word), aligner, scorer có contract YAML, schema `predictions.jsonl` | Bạn xác nhận file này |
| 2 | Parser cho format của G1 (inline tag, JSON) và smoke test CPU: round-trip, scorer so với seqeval | (1) |
| 3 | Script train CR, C6, G1 (một file mỗi hệ, đủ protocol, flag mặc định không đổi) | (1), (2) |
| 4 | Dataset Kaggle riêng tư cho PhoNER, chia sẻ cho tài khoản chạy; `kaggle-run.yml` và khối `offline:` | **Dataset đã xong 2026-12-22:** `kit2003/vn-ie-phoner-covid19` (private, 15 file, có manifest và điều khoản VinAI), READER cho 8 tài khoản của pool (danh sách `readers` trong `DataAugmentation/kaggle-run.yml`, không ghi tên ở đây). Còn thiếu: `kaggle-run.yml` và khối `offline:` (nhờ session research-workflow) |
| 5 | Release 12 job T4 | **Bạn cho phép release** |
| 6 | Chấm lại, P2 và P3 trên prediction | Kết quả T4 về |

Nếu (1) đến (3) không kịp trước 26/12 thì chỉ chạy CR (T1, T2) trước, vì cần ít code nhất (PhoBERT và XLM-R có thể dùng `AutoModelForTokenClassification` chuẩn) và cho neo reproduce, còn C6 và G1 để sau. Quota T4 mất nếu không dùng, nhưng không nên đẩy code chưa smoke test lên GPU.

## 7. Điều tôi cần bạn xác nhận

1. Danh sách câu hỏi P0 đến P9 và ba cổng chính (G-reproduce, G-contract, G-variance): đã đúng ý chưa, có câu nào cần thêm hoặc bỏ?
2. Dataset pilot: PhoNER (chính) và VietMed-NER (phụ).
3. Run pilot không dùng làm run chính của bài: đồng ý không?
4. Qwen2.5 hay Qwen3 cho pilot, và có dùng API (R3) không (chi phí chưa ước lượng bằng tokenizer thật).
5. Bạn tạo dataset Kaggle riêng tư cho PhoNER (theo điều khoản của VinAI: không phân phối lại, chỉ nghiên cứu), và cho tôi biết tài khoản nào được chạy.
