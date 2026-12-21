# Protocol thực nghiệm: measurement validity của evaluation IE tiếng Việt

Ngày: 2026-12-16. Người yêu cầu: Kiet Nguyen. Đầu vào: `notes/novelty/ie-measurement-validity.md` (biến thể a), các card trong `corpus/cards/text-ie/`, và full text của chín paper liệt kê ở mục 1 (PDF tải về scratchpad, đọc bằng pdftotext). Tài liệu này chỉ thiết kế; chưa chạy thí nghiệm nào. Số liệu duy nhất do phiên này tự tính là profile dữ liệu ở mục 2 (chạy trên CPU, không train).

Quy ước: đoạn nào ghi **[paper]** là lấy từ paper, có link; đoạn ghi **[đề xuất]** là thiết kế của người viết note này, chưa có ai kiểm. Venue theo quy ước của `CLAUDE.md`. Trong các PDF đã đọc không thấy câu nào kiểu chỉ dẫn cho AI.

## 1. Những gì rút được từ paper

### 1.1 Ranked by the Matcher (Hakim và Song)

Link: https://arxiv.org/abs/2609.01671 (v2, 05/09/2026, cs.CR). Venue: arXiv-only.

Knob [paper]: matching protocol M = (µ, σ), trong đó µ thay đổi theo ba trục (so tên entity: exact, containment, stemmed-token overlap ít nhất 50% của tập ngắn hơn, embedding trên ngưỡng, entailment; so relation: bằng nhau sau chuẩn hoá, thuộc tập tương thích, hoặc bỏ qua; thứ tự argument: cố định hoặc cho phép đảo), còn σ là phạm vi ghép (trong từng document hay gộp cả corpus). Tám protocol được dùng để xếp hạng hệ thống, mười protocol để so với người (exact, ba biến thể soft-lexical, embedding all-MiniLM-L12-v2 ở ba ngưỡng 0.60/0.75/0.85, NLI bart-large-mnli ở ba ngưỡng 0.50/0.75/0.90). Ghép one-to-one tham lam, mỗi gold chỉ dùng một lần.

Đo xếp hạng [paper]: đếm số cặp hệ thống đảo thứ tự giữa hai protocol bất kỳ: 11 trên 45 cặp (10 hệ thống, 50 document chung, prediction lấy từ cache của GRID nên cùng backbone). Không dùng Kendall tau, không có kiểm định cho từng lần đảo; tác giả tự nói số đảo là cận dưới. Cùng một bộ prediction cố định chạy qua bảy protocol cho F1 từ 0.1577 đến 0.6994. Gộp corpus trước khi ghép làm tăng true positive 6.4% (khoảng +0.03 F1).

Matcher so với người [paper]: dùng tập calibration 378 item của GRID (ba reviewer phân xử mỗi item có khớp reference graph hay không). Đồng thuận là tỉ lệ khớp đơn giản; mười protocol cơ học nằm trong khoảng 0.598 đến 0.706, LLM judge 0.860. Tác giả ghi độ phân giải ở n = 378 là khoảng ±0.05, nên các protocol cơ học phải đọc như một nhóm, không xếp hạng trong nhóm. Protocol strict bỏ sót 40.2% số match mà người công nhận.

Model, prompt [paper]: GPT-4o qua OpenRouter cho run chính 149 document; thêm MiniMax-M3, Claude Haiku 4.5, Sonnet 4.5 (hosted, temperature 0.1) và Mistral-7B-Instruct, Qwen2.5-7B-Instruct, Gemma-2-9B (offline, greedy, một RTX 3090). Một LLM call cho mỗi chunk, prompt có schema, giới hạn 8 đến 15 triple mỗi chunk.

Chi phí [paper]: chỉ báo thời gian (1,586.2 giây cho 149 document, 10.6 giây mỗi document), không báo USD.

Code [paper]: https://github.com/sbhakim/CTIForge (gồm protocol suite và per-triple audit record).

Khuyến nghị đáng lấy [paper]: R1 ghép trong từng document; R2 báo một khoảng (spread) theo protocol thay vì một điểm; R4 nêu matching rule đủ chi tiết để cài lại (encoder và ngưỡng).

### 1.2 When Model Rankings Move Without Model Change (Lu, Zhu, Li)

Link: https://arxiv.org/abs/2611.04099 (v2, 23/11/2026; header ghi "Preprint submitted to Elsevier"). Venue: arXiv-only.

Knob [paper]: evaluation contract c = (s, g, τ, f, ℓ): scoring function, phiên bản gold (chỉ tính bản gold được phát hành chính thức, không tính sửa tay), threshold policy, output format, prompt language. Parser được coi là trục thứ sáu gộp vào f. Ngoài ra có "fixed coordinates" (mức aggregate, quy tắc chia intra/inter) phải công bố cùng kết quả. Ba trục s, g, τ chấm lại prediction đã đóng băng; f và ℓ buộc sinh lại output.

Đo xếp hạng [paper]: mọi khoảng tin cậy là document-paired bootstrap (10,000 resample ở phần audit claim). Flip được định nghĩa là đổi dấu của hiệu giữa hai model giữa hai contract; báo ở mức point và mức CI. Registry có 57 phép kiểm trên 21 cặp, 13 flip, 10 trong đó nằm trên trục threshold (fixed 0.5 so với decoded threshold); Holm correction giữ 34 trên 57 và 10 trên 11 flip có CI không chứa 0. Kendall τ giữa các chiều contract dao động từ −0.333 đến +1.000. Lemma B: nếu margin giữa hai model lớn hơn tổng "arm" (độ dịch chuyển do contract) của hai model thì không thể flip, nên flip chỉ xảy ra giữa các cặp gần hoà. Đề xuất AER: chuẩn hoá z trong từng contract rồi lấy trung bình, khai báo hoà khi CI của hiệu chứa 0, kiểm equivalence bằng TOST (ε = 0.10 trên WMT19), số seed tối thiểu n* theo từng contrast (n* = 8 theo track bảo thủ trên HacRED), và cổng loại: setting có hơn 5% output vi phạm cấu trúc thì chỉ dùng làm bằng chứng mô tả. Có preregistration đóng băng ngày 2026-10-03 và 147 amendment.

Split, gold [paper]: không dựng split mới; đổi giữa DocRED và Re-DocRED trên 498 document dev. Đáng chú ý cho tiếng Việt: một phép kiểm ký tự so với từ (boundary B2) cho chênh lệch tỉ lệ vi phạm chỉ +0.0003, và tác giả nêu NER chỉ có "dual gold" tự nhiên là strict-span so với relaxed-span, mật độ bất đồng thấp hơn DocRED nhiều (B1), nên leverage khó đo khi chỉ có một gold.

Matcher so với người [paper]: không làm cho IE; phần judge làm trên WMT19 với ba judge mở (Qwen-2.5-7B, Llama-3.1-8B, Mistral-7B), mỗi judge chạy năm lần, đo độ lệch chuẩn theo segment.

Model [paper]: các model DocRE retrain (ATLOP, DREEAM, DocuNet, KD-DocRE, P3M); lưới LLM instruction-tuned (Qwen-7B, Mistral-7B, mở rộng 14B, 32B, Phi-4) với NF4 quantization, greedy, trên HacRED. Trên lưới LLM, bề mặt lỗi là tương tác model × ngôn ngữ prompt × format (Mistral-7B dao động 8.1 lần giữa các format; Qwen-7B gần như không đổi giữa ngôn ngữ prompt).

Chi phí [paper]: phần audit chạy CPU; 14 audit với bootstrap 10,000 lần hết 47 giây trên i7-10700. Chi phí sinh prediction không báo.

Code [paper]: https://github.com/lutttw/evallever (v1.0.2), snapshot DOI 10.5281/zenodo.24442304.

Nhận xét: paper rất nặng thống kê và văn phong khó đọc; phần dùng được ngay cho tiếng Việt là định nghĩa contract, quy tắc khai báo hoà, Lemma B và cổng 5%.

### 1.3 Random Splitting Negatively Impacts NER Evaluation

Link: https://aclanthology.org/2025.findings-acl.504/. Venue: Findings of ACL 2025 (verified, card `random-splitting-ner-evaluation.md`).

Knob [paper]: mức contamination của train so với test. Entity là cặp (chuỗi từ phân biệt hoa thường, type); entity test bị contaminated nếu cặp đó có trong tập entity của train. Mười một mức contamination, mỗi mức năm split ngẫu nhiên, tổng 55 split train cho mỗi dataset, test giữ nguyên.

Đo [paper]: F1_clean = F1 dùng P gốc và R trên test chỉ giữ entity sạch (xấp xỉ P_clean ≈ P_orig, có giải thích vì sao), ∆F1 là chênh giữa F1 gốc và F1_clean. Quan hệ contamination với ∆F1 đo bằng tương quan Pearson (0.57, p < 0.001). Không có Kendall tau hay đảo xếp hạng.

Split [paper]: mỗi document là một node, cạnh có trọng số bằng số entity chung, chia ba phần bằng constrained minimum cut của METIS giữ tỉ lệ train/dev/test gốc. Gần như hết contamination ở ACE05, ADE, CoNLL04, GENIA, SciERC; chỉ giảm ở CoNLL03, NYT. Min-cut không cân bằng phân bố nhãn.

Model [paper]: ITER (deberta-v3-small), ASP (flan-t5-base), DiffusionNER (bert-large-cased), không tối ưu hyperparameter, không có LLM.

Chi phí [paper]: khoảng 976.25 GPU-giờ (H100, RTX 4090, A100).

Code: paper nói split và code có trên GitHub nhưng bản PDF không in URL và không có hyperlink trích được; chưa xác định repo (cần tìm).

### 1.4 CANE is a Format

Link: https://aclanthology.org/2026.findings-emnlp.1398/. Venue: Findings of EMNLP 2026 (verified).

Knob [paper]: output format, 21 format chia bốn nhóm: per-token label (IOB2, chỉ chuỗi tag, CSV, Stanford token-label), inline markup (GPT-NER, PubAnnotation inline, symbolic tagging, XML), offset-based (BRAT, PubAnnotation JSON và các biến thể JSON/CSV), và liệt kê bằng ngôn ngữ tự nhiên, trong đó CANE là dạng "'X' is a TYPE found in '<ngữ cảnh một token hai bên>'". Parser được coi là một phần của format; output hỏng hoặc lệch độ dài cho danh sách rỗng, nhãn sai hoặc span không khớp chỉ bỏ entity đó.

Đo [paper]: phân rã phương sai strict macro F1 bằng xấp xỉ group means (format giải thích 49.1% trên dataset đơn giản, 74.9% trên dataset phức tạp; tác giả tự nói đây là độ lớn tương đối, không phải phân rã chính xác). Độ ổn định thứ hạng format giữa các model đo bằng Kendall τ trung bình 0.726 (0.587 đến 0.838). Không có kiểm định, một seed (42).

Model, prompt [paper]: chín model mở 1.7B đến 70B (Qwen3 1.7B, 8B, 30B-A3B; Llama 3.2-3B, 3.3-70B; Mistral-7B-v0.3, Mistral Small, Mixtral-8x7B; Gemma-3-4B), vLLM, temperature 0.7, top-p 0.9; Qwen3 có thêm chế độ reasoning. Prompt five-shot, năm ví dụ chọn ngẫu nhiên giữ cố định, có ràng buộc không sửa input. Mỗi dataset lấy mẫu 1,000 document từ test.

Chi phí [paper]: khoảng 250 GPU-giờ trên bốn GH200.

Code [paper]: https://github.com/IDSIA-NLP/cane.

### 1.5 Re2-DocRED

Link: https://aclanthology.org/2026.eacl-long.213/. Venue: EACL 2026 long (verified).

Knob [paper]: phiên bản gold (bổ sung false negative), chấm cùng model trên các test set ngày càng đầy đủ; recall của model train trên gold cũ giảm dần.

Người [paper]: năm annotator đại học, mỗi triplet năm người chấm đúng/sai, Krippendorff α = 0.88; chỉ giữ triplet được cả năm đồng ý; khoảng 80% triplet được ít nhất một người chấm đúng vẫn được giữ dưới tiêu chí nhất trí. Phần tiếng Trung dùng ba annotator thạo tiếng Quan Thoại.

Model [paper]: SiftingLogic dùng Llama3.1-8B (lọc) và Llama3.3-70B (kiểm), cả hai Q6_K qua llama-cpp-python trên A100; gpt-4o-mini để khử trùng entity.

Code [paper]: https://github.com/klassessg/re2-docred.

### 1.6 Δclosure (When Does Consistency Pay Off?)

Link: https://arxiv.org/abs/2607.24312 (v3, 13/10/2026). Venue: arXiv-only.

Knob [paper]: chấm cùng prediction dưới DocRED, Re-DocRED (và DWIE); Δclosure là tỉ lệ fact suy được bằng luật mà gold thiếu, tính trước khi chạy model.

Thống kê [paper]: document-level paired permutation test với 5,000 resample, họ kiểm định cố định trước khi xem kết quả, báo ngưỡng Bonferroni cùng p thô (bảy so sánh, ngưỡng 0.0071); ba seed cho một số cấu hình.

Model, chi phí [paper]: GPT-5.2 và Qwen3-8B; một ví dụ chi phí: $2.16 so với $7.85 mỗi run cho hai cấu hình trên DWIE với GPT-5.2; rerun đầy đủ các biến thể ước $95. Có sự cố mất log được tác giả ghi nhận.

Code: tác giả nói phát hành code, prompt, rule file (Appendix I) nhưng không in URL trong bản PDF đã đọc.

### 1.7 REGen

Link: https://aclanthology.org/2025.findings-emnlp.649/. Venue: Findings of EMNLP 2025 (verified).

Knob [paper]: matcher bốn tầng: exact, relaxed (SBERT cosine trên 0.85), complex (LLM judge cho phần còn lại), và JAM là F1 hiệu chỉnh theo tỉ lệ lệch với người ở từng tầng.

Chọn ngưỡng [paper]: thử 0.95, 0.85, 0.75 với tỉ lệ lệch so với người 0.0%, 1.78%, 8.33%; chọn 0.85 vì 0.95 lọc được quá ít.

Người [paper]: tập chọn judge 900 cặp argument (150 mỗi dataset, lấy từ các cặp không khớp exact hoặc relaxed, tức ca khó); một người gán match/non-match, người thứ hai kiểm, bất đồng giải quyết bằng thảo luận; không báo IAA. Tập alignment 2,700 argument (150 mỗi tầng mỗi dataset). GPT-4o zero-shot đạt 86.17 đồng thuận, chọn làm judge (ứng viên khác: Llama3.1-70B, GPT-4o-mini, GPT-3.5, zero-shot và CoT). Đồng thuận trung bình 87.67%; 111 ca lệch được phân loại (số học, coreference...).

Model [paper]: Phi-3.5, Gemma-1.1-7B, Mixtral-8x7B, Llama-3.1-70B, GPT-4o; baseline BERT và FLAN-T5 fine-tune trên SQuAD. Một lần chạy mỗi cấu hình, không kiểm định (tác giả tự nêu).

Chi phí [paper]: giảm 41.2% số inference so với chỉ dùng judge; không báo USD.

Code [paper]: https://github.com/Omar-Sharif/REGen.

### 1.8 Imperio Argentina no es un nombre de PER

Link: https://arxiv.org/abs/2612.09226 (v1, 05/12/2026). Venue: arXiv-only.

Knob [paper]: không chạy model; profile span test theo novelty (seen nếu chuỗi từ, phân biệt hoa thường, xuất hiện trong train như một span trọn vẹn hoặc như chuỗi token O; xuất hiện bên trong span dài hơn thì không tính), intrinsic (độ dài; prototypicality, label fit, surprisal tính bằng character-level LSTM LM huấn luyện trên train), contextual (casing, đầu câu, ngoặc kép, kề span khác).

Kết quả [paper]: CAPITEL, CoNLL-2002, PharmaCoNER chỉ có 31.8%, 37.7%, 31.4% span test là mới.

Code [paper]: https://github.com/lirondos/cascabel (đọc file BIO bất kỳ).

### 1.9 En-ViMedNER

Link: https://aclanthology.org/2026.findings-emnlp.2392/. Venue: Findings of EMNLP 2026 (verified). Paper gần nhất có tiếng Việt.

Knob ngầm [paper]: hai phiên bản gold có sẵn (test silver do GPT chiếu nhãn, mini-test 450 câu người kiểm), hai mức token của model (word và syllable cho ViHealthBERT), Exact-F1 so với Judge-F1.

Matcher và người [paper]: Exact-F1 bằng seqeval sau khi đổi inline tag sang BIO. Judge-F1 dùng gpt-5.4-mini zero-shot: với mỗi gold entity, judge ghép prediction tương ứng và gán correct/incorrect/miss, liệt kê thêm entity thừa; sai span hoặc type tính một FP và một FN; output không parse được không bị bỏ mà tính như dự đoán rỗng. Đồng thuận người với judge đo bằng Cohen's κ = 0.87 trên 100 output lấy ngẫu nhiên, nhưng chỉ cho task cross-lingual (input tiếng Anh, output tiếng Việt). Task NER tiếng Việt thuần chỉ dùng seqeval strict. IAA của bước kiểm chiếu nhãn: hai annotator, κ = 0.83 ở mức câu trên 450 câu.

Model, prompt [paper]: PhoBERT, ViHealthBERT (word/syllable), ViPubMedDeBERTa, XLM-R, NLLB-200, umT5; LLM mở Qwen2.5-3B/7B-Instruct, Qwen-SEA-LION-v4-8B-VL (temperature 0.1); LLM đóng gpt-5.4 và gemini-3.1-flash-lite-preview (temperature 1.0, top-p 0.95), 0/1/3-shot với ví dụ truy xuất theo embedding similarity. Prompt bắt LLM tự tách token rồi gán BIO, nên ranh giới token của LLM không bị ràng với gold. Có post-processing chỉ áp cho LLM (giữ "các", "những", bỏ "khác", "này", sửa chuyển tiếp BIO sai, dùng prompt chọn type khi xung đột), không áp cho encoder.

Chi phí [paper]: LLM đóng chỉ chạy trên mini-test "do API cost"; không báo USD.

Code, dữ liệu [paper]: https://huggingface.co/collections/nhuvo/en-vimedner.

Nhận xét: đây là ví dụ cụ thể của ba knob mà protocol dưới đây kiểm: format BIO bất lợi cho LLM (CANE), post-processing bất đối xứng giữa hai họ model, và test silver dùng chấm LLM.

### 1.10 Bảng tổng hợp

| Paper | Knob chính | Cách đo thay đổi | Người so với matcher | Code |
|---|---|---|---|---|
| Ranked by the Matcher | matcher (tên, relation, thứ tự), scope | số cặp đảo 11/45; spread F1 0.16 đến 0.70 | 378 item, 3 reviewer (của GRID), tỉ lệ đồng thuận, ±0.05 | github.com/sbhakim/CTIForge |
| Evaluation contracts | scorer, gold, threshold, format, ngôn ngữ prompt | paired bootstrap, flip ở mức CI, Holm, Kendall τ, TOST, Lemma B | không cho IE | github.com/lutttw/evallever |
| Random splitting | contamination train/test | F1_clean, ∆F1, Pearson | không | chưa tìm được URL |
| CANE | 21 output format, parser | phân rã phương sai group means, Kendall τ 0.726 | không | github.com/IDSIA-NLP/cane |
| Re2-DocRED | phiên bản gold | precision/recall trên các bản test | 5 annotator, α 0.88 | github.com/klassessg/re2-docred |
| Δclosure | phiên bản gold, luật closure | paired permutation 5,000, Bonferroni | không | có package, chưa thấy URL |
| REGen | exact, relaxed, LLM judge, JAM | chênh F1 EM với JAM | 900 cặp chọn judge, 2,700 alignment, không IAA | github.com/Omar-Sharif/REGen |
| Imperio Argentina | novelty, shape, context của span | tỉ lệ span mới | không | github.com/lirondos/cascabel |
| En-ViMedNER | silver so với gold, Exact so với Judge | không đo xếp hạng | κ 0.87 trên 100 output (cross-lingual) | HF nhuvo/en-vimedner |

Điểm chung rút ra: chỉ paper Lu et al. và Δclosure có kiểm định thống kê cho thay đổi do contract; không paper nào đo đồng thời matcher, gold, split, format trên cùng prediction; chưa paper nào xét word segmentation hay chuẩn hoá Unicode như một knob của evaluation.

## 2. Profile sơ bộ PhoNER_COVID19 (tự tính, bản tải về trong `corpus/downloads/vn-ie/`)

Đây là thống kê mô tả trên dữ liệu, chạy CPU, không phải thí nghiệm. Định nghĩa "seen" chặt hơn Imperio: chỉ tính chuỗi trùng với một span của train (không tính chuỗi token O), nên tỉ lệ seen dưới đây là cận dưới so với cách tính của cascabel.

Test có 3,000 câu và 11,735 entity mention. 78.0% mention (bản word) có cùng surface form với một entity trong train, 77.5% trùng cả surface lẫn type; tức chỉ khoảng 22% mention là mới, thấp hơn mọi dataset tiếng Tây Ban Nha trong Imperio (31.4% đến 71.2% mới). 91.4% câu test chứa ít nhất một entity đã thấy, nên một min-cut kiểu Random splitting gần như chắc chắn phải bỏ hoặc chuyển phần lớn test. Về Unicode, 770 trên 275,895 token (train cộng test, bản syllable) không ở dạng NFC, tức file trộn dạng chuẩn hoá. Về vị trí dấu thanh, sau NFC có 3,214 token kiểu dấu đặt trên nguyên âm sau (hoà, thuỷ) và chỉ 7 token kiểu dấu đặt trên nguyên âm trước (hòa, thủy); LLM nào sinh kiểu thứ hai sẽ bị exact match tính sai dù đúng nghĩa. Bản word dùng dấu gạch dưới nối âm tiết (ví dụ `Phước_Hoà`), nên mọi so khớp với output thô của LLM cần quy ước bỏ gạch dưới.

## 3. Protocol đề xuất cho tiếng Việt

Toàn bộ mục 3 là **[đề xuất]**, trừ chỗ ghi rõ nguồn.

### 3.1 Câu hỏi và giả thuyết đăng ký trước

Câu hỏi chính, giữ từ note novelty: trên benchmark NER tiếng Việt, kết luận so sánh LLM sinh tự do với encoder fine-tune, và so sánh giữa các model trong cùng họ, có bền khi đổi evaluation contract không; matcher nào đồng thuận với người tốt nhất khi có ranh giới từ tiếng Việt.

Đề xuất đóng băng trước khi chạy (theo cách làm của Lu et al. và Δclosure) một file preregistration ngắn ghi: danh sách knob và mức, họ kiểm định, ngưỡng, và ba giả thuyết. H1: knob đặc thù tiếng Việt (segmentation, Unicode, dấu thanh, gạch dưới) gây ít nhất một flip có CI loại 0 giữa hai hệ thống không cùng họ. H2: chênh lệch LLM so với encoder giảm ít nhất một nửa khi chuyển từ strict exact sang matcher được người hiệu chỉnh và từ test gốc sang test sạch. H3: matcher lexical có chuẩn hoá tiếng Việt đạt đồng thuận với người không thua embedding matcher quá 0.05. Kết quả trái giả thuyết vẫn báo.

Phạm vi: NER là lõi vì có dữ liệu công khai và hai phiên bản segmentation có sẵn. RE (VLSP 2020 RelEx) để giai đoạn 2 nếu xin được dữ liệu. Không dùng dataset nhãn sentiment hay ABSA.

### 3.2 Danh sách knob

Chia hai loại như Lu et al.: knob chấm lại (áp lên prediction đã đóng băng, chỉ tốn CPU) và knob sinh lại (phải chạy model lại).

| Mã | Knob | Các mức | Loại | Gốc |
|---|---|---|---|---|
| K1 | Matcher | strict exact (span + type, đơn vị syllable); exact sau chuẩn hoá tiếng Việt (K6, K7); relaxed overlap (syllable-F1 ≥ 0.5, cùng type); type-agnostic; embedding (ngưỡng chọn trên tập người, như REGen); LLM judge | chấm lại | Ranked, REGen, En-ViMedNER |
| K2 | Phiên bản gold | gold gốc; gold phân xử trên tập con (mục 3.8); với En-ViMedNER: test silver so với mini-test gold | chấm lại | Lu et al., Re2-DocRED |
| K3 | Tập test theo contamination | toàn bộ; chỉ entity mới (F1_clean, ∆F1); phụ: split min-cut | chấm lại (min-cut thì sinh lại) | Random splitting, Imperio |
| K4 | Output format của LLM | BIO per-token (như En-ViMedNER); inline markup; JSON danh sách entity; CANE-BASE | sinh lại | CANE |
| K5 | Word segmentation | gold dạng syllable; gold dạng word (gạch dưới); với PhoBERT: input segment bằng RDRSegmenter (VnCoreNLP) tự động so với segmentation gold có sẵn trong file word; đơn vị chấm điểm syllable so với word | chấm lại (đơn vị chấm) và sinh lại (input PhoBERT) | riêng tiếng Việt |
| K6 | Chuẩn hoá Unicode | thô; NFC cả hai phía; NFD cả hai phía | chấm lại | riêng tiếng Việt |
| K7 | Vị trí dấu thanh | giữ nguyên; quy về một kiểu (hoà/hòa) cả hai phía | chấm lại | riêng tiếng Việt |
| K8 | Ghép subword và căn token cho encoder | nhãn của subword đầu; subword cuối; đa số; với PhoBERT chiếu nhãn word về syllable | chấm lại nếu lưu logit mọi subword | riêng encoder, nặng ở tiếng Việt |
| K9 | Xử lý output hỏng | tính rỗng (mọi gold thành FN, như En-ViMedNER); bỏ câu (survivor set); cổng 5% của Lu et al. | chấm lại | Lu et al., CANE |
| K10 | Post-processing | không; áp cho LLM thôi (như En-ViMedNER); áp cho mọi hệ thống | chấm lại | En-ViMedNER |
| K11 | Ngôn ngữ prompt | tiếng Việt; tiếng Anh | sinh lại | Lu et al. |
| K12 | Aggregate và scope | micro so với macro F1; ghép trong câu so với gộp corpus | chấm lại | Ranked (R1), CANE (macro) |

Hai ghi chú thiết kế. Thứ nhất, K6 và K7 là nơi tiếng Việt khác tiếng Anh rõ nhất và rẻ nhất để đo, cần báo riêng chứ không gộp vào "normalization". Thứ hai, K5 có hai tầng: đơn vị chấm điểm (một entity word-level `Phước_Hoà` là hai syllable) và lỗi segmentation đầu vào của PhoBERT. Tầng thứ hai cần kiểm trước xem file word của PhoNER được tạo bằng segmenter tự động hay đã sửa tay (README và paper NAACL 2021 chưa được mở lại trong phiên này).

### 3.3 Dataset

| Dataset | Test | Truy cập | Vai trò |
|---|---|---|---|
| PhoNER_COVID19 | 3,000 câu, 11,735 entity | công khai, đã tải; license cấm phân phối lại dạng sửa đổi | lõi; có sẵn bản syllable và word |
| En-ViMedNER (task NER tiếng Việt) | test silver theo split MedMentions; mini-test 450 câu gold | công khai trên HF | knob K2 có sẵn (silver so với gold) |
| VLSP 2016 hoặc 2018 NER | theo bản phát hành (chưa kiểm số câu) | phải ký thoả thuận VLSP | newswire, nơi có bằng chứng leakage (PhoNLP) |

Tối thiểu là hai dataset đầu (không phụ thuộc thủ tục xin dữ liệu). VLSP thêm vào nếu có thoả thuận trước tuần 2.

### 3.4 Model

Encoder fine-tune (T4 16GB, fp16): PhoBERT-base và PhoBERT-large (input word-segmented bằng RDRSegmenter, theo README PhoBERT, chưa mở lại trong phiên này), XLM-R-base và XLM-R-large (syllable), ViDeBERTa nếu checkpoint trên HF dùng được (chưa kiểm). Với En-ViMedNER thêm ViPubMedDeBERTa vì đó là model tốt nhất trong paper. Năm seed mỗi model.

LLM mở (4-bit trên T4): Qwen2.5-7B-Instruct, Qwen3-8B (tắt thinking để so công bằng; một cấu hình phụ bật thinking), Llama-3.1-8B-Instruct, và một model khu vực (SeaLLMs-v3-7B-Chat hoặc Vistral-7B-Chat, chọn một sau khi kiểm license và chat template). Bản 4-bit nặng khoảng 5 đến 6 GB, vừa T4. Nên ưu tiên vLLM với checkpoint AWQ/GPTQ nếu bản vLLM trên Kaggle hỗ trợ T4 (compute capability 7.5, cần kiểm); nếu không thì transformers + bitsandbytes NF4, chậm hơn nhiều. Greedy cho run chính; ba seed sampling (temperature 0.7, như CANE) cho một cấu hình để ước phương sai decoding. Five-shot, ví dụ cố định chọn ngẫu nhiên một lần từ train (như CANE), cộng một cấu hình phụ truy xuất theo embedding (như En-ViMedNER) để thấy ảnh hưởng của chọn ví dụ.

Model API: một model mạnh và một model rẻ từ hai nhà cung cấp khác nhau, chọn ở ngày chạy. Judge (K1) nên khác họ với các hệ thống được chấm, để tránh self-preference mà Ranked và Lu et al. nhắc tới; thêm một judge mở chạy trên Kaggle (Qwen2.5-7B) làm phương án không tốn API.

### 3.5 Ma trận tối thiểu

Hệ thống (sinh prediction một lần, đóng băng, lưu theo câu):

| Họ | Cấu hình | Số hệ thống |
|---|---|---|
| Encoder | PhoBERT-base, PhoBERT-large, XLM-R-base, XLM-R-large; 5 seed (báo theo trung bình và theo seed) | 4 |
| LLM mở | 4 model × 2 format (BIO, CANE-BASE), five-shot, prompt tiếng Việt, greedy | 8 |
| LLM API | 2 model × 2 format | 4 |

Tổng 16 hệ thống, 120 cặp, trên hai dataset lõi. Knob chấm lại áp lên toàn bộ: K1 (6 mức) × K3 (2) × K6 gộp K7 (3 mức: thô, NFC, NFC + quy dấu) × K9 (2) × K12 (2), cộng K2 trên tập con có gold phân xử và trên En-ViMedNER. Đó là khoảng 144 contract mỗi dataset, nhưng chỉ tốn CPU.

Knob sinh lại, chạy trên tập con hệ thống để giữ chi phí: K4 mở rộng thêm inline và JSON trên 2 LLM mở; K11 (prompt tiếng Anh) trên 2 LLM mở và 1 API; K5 tầng đầu vào (PhoBERT với segmentation tự động so với gold) trên 2 PhoBERT; K8 trên 4 encoder bằng cách lưu logit mọi subword ngay từ run chính.

Phân tích chính so sánh từng knob với một contract tham chiếu (strict exact, NFC, toàn bộ test, output hỏng tính rỗng, micro, ghép trong câu), đổi đúng một trục mỗi lần như Lu et al. (axis-aligned), rồi mới xét tổ hợp.

### 3.6 Thống kê và kiểm định

Từ paper: sentence-paired bootstrap 10,000 resample cho hiệu F1 giữa hai hệ thống dưới mỗi contract (Lu et al. dùng document-paired; NER ở đây theo câu, nên resample theo câu, hoặc theo document nếu dataset có id document). Paired permutation test 5,000 resample cho các so sánh đã đăng ký (Δclosure). Holm trong mỗi họ kiểm định (Lu et al.), báo cả p thô.

Đề xuất cụ thể. Một flip được báo ở hai mức: point flip (đổi dấu ước lượng điểm) và CI flip (hiệu loại 0 ở cả hai contract với dấu ngược nhau). Cặp nào CI chứa 0 dưới contract tham chiếu thì khai báo hoà và không tính là flip. Báo số cặp flip trên tổng cặp (như Ranked), Kendall τ-b giữa xếp hạng tham chiếu và xếp hạng dưới mỗi contract kèm bootstrap CI cho τ, và kiểm Lemma B: với mỗi flip, so margin ban đầu với tổng arm của hai hệ thống, để phân biệt flip giữa cặp gần hoà với flip thật sự đáng chú ý. Với encoder, độ lệch chuẩn giữa 5 seed phải được so với nửa độ rộng bootstrap; nếu lớn hơn thì dùng interval có tính seed (lấy mẫu lại cả seed lẫn câu). Cổng 5% output hỏng (Lu et al.) áp cho mọi cấu hình LLM: vượt cổng thì chỉ báo mô tả. Báo spread F1 của mỗi hệ thống qua mọi contract (R2 của Ranked). Với K3, báo F1_clean và ∆F1 theo định nghĩa của Random splitting, và hồi quy hoặc tương quan giữa ∆F1 và họ model (encoder so với LLM), vì Random splitting chưa xét LLM.

Cỡ mẫu cho meta-evaluation (mục 3.7): nửa độ rộng CI 95% của một tỉ lệ đồng thuận quanh 0.8 là khoảng 0.039 ở n = 400, 0.032 ở n = 600, 0.025 ở n = 1,000. Ranked chỉ có ±0.05 với 378 item nên không xếp hạng được các matcher cơ học; muốn phân biệt chênh 0.05 giữa hai matcher trên cùng item thì dùng McNemar (paired) và cần khoảng 800 đến 1,000 item.

### 3.7 Meta-evaluation matcher: thiết kế annotation

Đơn vị annotate là một cặp (entity dự đoán, entity gold) trong cùng câu, hoặc một entity dự đoán không có cặp, kèm câu nguồn. Nhãn: khớp hoàn toàn; khớp nhưng ranh giới khác chấp nhận được; sai ranh giới; sai type; không phải entity theo guideline; entity đúng mà gold thiếu (gold false negative). Nhãn cuối cùng này nối sang K2 và là cách đo phần "matcher quá chặt" so với "gold thiếu" mà Ranked không tách được.

Lấy mẫu phân tầng 1,000 item: 200 từ các cặp exact match (để kiểm exact luôn khớp người, như REGen thấy), 300 từ cặp chỉ khớp sau chuẩn hoá hoặc relaxed, 300 từ cặp không khớp ở tầng nào nhưng có chồng lấn, 200 entity dự đoán không có cặp. Trong mỗi tầng, cân theo dataset và theo họ hệ thống (encoder, LLM mở, LLM API), và cố ý lấy đủ các ca đặc thù tiếng Việt: khác dấu thanh, khác dạng Unicode, khác gạch dưới, khác ranh giới do từ ghép, chứa "các/những" ở đầu span, và thuật ngữ y khoa để nguyên tiếng Anh.

Người: hai annotator độc lập là người Việt có nền NLP, được trả công; Kiet Nguyen phân xử bất đồng nhưng không annotate vòng đầu, để người thiết kế matcher không chấm chính matcher. Annotator không thấy hệ thống nào sinh ra item hay matcher nào đã nhận item. Guideline dựa trên guideline gốc của PhoNER_COVID19 (có bản tiếng Việt trong `corpus/downloads/vn-ie/PhoNER_COVID19/`) cộng một phụ lục về ranh giới chấp nhận được. Pilot 100 item, đo Cohen's κ, sửa guideline, lặp đến khi κ ≥ 0.8 (mốc tham chiếu: En-ViMedNER κ 0.83 và 0.87, Re2-DocRED α 0.88), rồi annotate 900 item còn lại. Báo κ giữa hai người, κ của mỗi matcher với nhãn phân xử, tỉ lệ đồng thuận kèm Wilson CI, và McNemar giữa từng cặp matcher. Ngưỡng embedding chọn trên 300 item tách riêng (dev), đánh giá trên phần còn lại, tránh chọn ngưỡng trên chính tập đánh giá. Với LLM judge, báo cả độ lệch giữa hai judge và giữa năm lần chạy cùng judge (như Lu et al. làm với WMT19).

Công sức: ước 30 đến 45 giây mỗi item có hiển thị ngữ cảnh, khoảng 8 đến 12 giờ cho mỗi annotator với 1,000 item, cộng 3 đến 5 giờ phân xử.

### 3.8 Audit gold (phiên bản gold thứ hai)

Lấy ngẫu nhiên 400 câu test PhoNER_COVID19 (phân tầng theo câu có entity mới và câu chỉ có entity đã thấy), hai annotator gán lại độc lập theo guideline gốc mà không xem nhãn cũ, phân xử, rồi so với gold gốc để đếm thiếu, thừa, sai ranh giới, sai type. Tập 400 câu này là gold v2 dùng cho K2. Theo định nghĩa của Lu et al., đây không phải gold "được phát hành chính thức", nên báo K2 tách khỏi các knob khác và gọi rõ là gold phân xử của nhóm. Với En-ViMedNER, so silver test với mini-test gold là K2 "chính thức" sẵn có. Không phát hành bản sửa của PhoNER khi chưa có phép của VinAI, vì license cấm phân phối dạng sửa đổi; có thể phát hành script và id câu.

### 3.9 Chi phí ước lượng

GPU Kaggle T4 (ước lượng thô, cần đo trong tuần 1):

| Hạng mục | Khối lượng | Ước GPU-giờ |
|---|---|---|
| Fine-tune encoder | 4 đến 5 model × 5 seed × 2 dataset, mỗi run khoảng 0.5 đến 1.5 giờ (PhoNER train 5,027 câu) | 25 đến 75 |
| LLM mở, run chính | 8 cấu hình × 2 dataset (khoảng 3,450 câu nếu chỉ dùng mini-test En-ViMedNER, nhiều hơn nếu dùng test silver đầy đủ) | 10 đến 20 với vLLM; 40 đến 100 với transformers + bitsandbytes |
| LLM mở, knob sinh lại | khoảng 8 cấu hình phụ | 5 đến 50 |
| Judge mở | vài chục nghìn cặp ngắn | 3 đến 10 |

Tổng khoảng 45 đến 235 GPU-giờ, phần lớn phụ thuộc vào việc vLLM chạy được trên T4. Với quota Kaggle khoảng 30 giờ mỗi tuần mỗi tài khoản (cần kiểm lại), pool vài tài khoản xong trong hai đến ba tuần.

API, tính theo công thức chi phí = số câu × (token vào × giá vào + token ra × giá ra). Giả định cần đo lại bằng tokenizer thật trong pilot: câu tiếng Việt trung bình khoảng 34 âm tiết (tính từ PhoNER), khoảng 1.5 đến 2 token mỗi âm tiết; prompt five-shot có guideline rút gọn khoảng 1,500 token vào; output khoảng 150 token cho BIO và 80 cho CANE. Một cấu hình trên 3,450 câu là khoảng 5.2 triệu token vào và 0.3 đến 0.5 triệu token ra. Bốn cấu hình API chính cộng ba cấu hình phụ (K11) là khoảng 36 triệu token vào và 3 triệu token ra. Phần prefix cố định (guideline và năm ví dụ, khoảng 1,300 trên 1,500 token) dùng được prompt caching nếu nhà cung cấp hỗ trợ, cắt phần lớn chi phí đầu vào. Judge: giả sử khoảng 20% entity cần judge (phần không khớp exact hay relaxed), 16 hệ thống × khoảng 15,000 gold entity × 20% ≈ 48,000 lần gọi × khoảng 400 token, tức khoảng 19 triệu token vào trên model rẻ. Với giá tham khảo phải kiểm lại ở trang giá vào ngày chạy (ví dụ model mạnh cỡ vài USD mỗi triệu token vào và khoảng 10 USD mỗi triệu token ra; model rẻ dưới 0.5 USD mỗi triệu token vào), tổng rơi vào khoảng 60 đến 200 USD, nằm trong ngân sách vài trăm USD. Nếu vượt, cắt trước tiên là test silver đầy đủ của En-ViMedNER (chỉ giữ mini-test, như chính paper đó đã làm) và judge API (thay bằng judge mở).

Công người: 1,000 item meta-eval và 400 câu audit gold, khoảng 20 đến 30 giờ mỗi annotator, cộng 8 đến 10 giờ phân xử.

### 3.10 Thời gian

| Tuần | Việc |
|---|---|
| 1 | Xin dữ liệu VLSP; viết preregistration; pipeline chấm điểm với mọi knob chấm lại (CPU); profile đầy đủ bằng cascabel; đo tokenizer và tốc độ trên T4 |
| 2 đến 3 | Fine-tune encoder; inference LLM mở và API; lưu prediction đóng băng theo câu; pilot guideline 100 item |
| 3 đến 4 | Annotation meta-eval 900 item; audit gold 400 câu; phân xử |
| 5 | Chạy toàn bộ lưới contract, bootstrap, permutation, Holm, Kendall τ, Lemma B; knob sinh lại |
| 6 đến 8 | Viết; một lượt novelty search bổ sung (VLSP 2025/2026, KSE, RIVF) trước khi nộp |

Tổng khoảng 8 tuần nếu có hai annotator từ tuần 2, khớp ước lượng 2 đến 3 tháng trong note novelty.

### 3.11 Rủi ro thiết kế

Khoảng cách giữa hai họ model có thể quá lớn để flip. En-ViMedNER thấy encoder tốt nhất hơn LLM tốt nhất 17.31 F1 dưới strict BIO; theo Lemma B, flip chỉ xảy ra khi margin nhỏ hơn tổng arm. Nếu matcher và format không bù được khoảng đó, finding chính là độ lớn (khoảng cách co lại bao nhiêu), không phải xếp hạng. Ma trận đã có nhiều cặp cùng họ (4 encoder, 8 cấu hình LLM mở) để vẫn đo được flip, nhưng flip giữa cặp gần hoà là kết quả dễ đoán; preregistration cần ghi trước điều gì được coi là finding thật.

Contamination có hai tầng. K3 chỉ đo trùng lặp train/test. PhoNER_COVID19 công khai trên GitHub từ 2021 nên có thể đã nằm trong dữ liệu pretraining của LLM; "test sạch" theo train vẫn có thể bẩn đối với LLM. Cần ghi rõ giới hạn này, hoặc thêm một probe memorization đơn giản nếu còn thời gian.

Bất đối xứng giữa hai họ model. Post-processing chỉ cho LLM (như En-ViMedNER), chọn ví dụ few-shot, và parser khác nhau đều có thể tự tạo ra kết luận. K9 và K10 được đưa vào ma trận để đo chính điều này, nhưng cũng làm số contract tăng và số kiểm định tăng theo.

Judge thiên vị. Judge cùng họ với hệ thống được chấm có thể ưu ái output của họ mình; judge cũng có thể chấm ổn trên tiếng Anh mà kém trên tiếng Việt có dấu. Cách giảm: judge khác họ, judge mở thứ hai, đo đồng thuận của judge theo từng tầng item đặc thù tiếng Việt.

Dữ liệu và license. PhoNER_COVID19 cấm phân phối lại dạng sửa đổi; VLSP cần thoả thuận và quyền công bố bản audit chưa rõ. Kế hoạch dựa trên hai dataset công khai để không bị chặn.

Novelty. Mọi thành phần phương pháp đã có ở tiếng Anh; phần mới là K5, K6, K7, K8 và việc đo đồng thời trên cùng prediction. Nếu các knob tiếng Việt cho arm gần 0 (ví dụ NFC chỉ đổi 770 token), paper còn lại là bản áp dụng lại. Nên đo arm của K5 đến K8 trong tuần 1 trên prediction của một encoder và một LLM trước khi đầu tư annotation; nếu cả bốn đều dưới 0.5 F1 thì cân nhắc thêm một ngôn ngữ cần word segmentation khác (tiếng Thái hoặc tiếng Trung), như note novelty đã gợi ý.

Số kiểm định. Khoảng 144 contract nhân 120 cặp là rất nhiều so sánh. Chỉ các so sánh axis-aligned so với contract tham chiếu đi vào họ kiểm định chính có Holm; phần tổ hợp còn lại là mô tả.

Công người. Phụ thuộc vào việc có hai annotator ổn định. Nếu chỉ có một, giảm meta-eval xuống 600 item (nửa độ rộng khoảng 0.032) và báo đồng thuận annotator với người phân xử thay cho IAA, nêu rõ là điểm yếu.

## 4. Việc cần kiểm trước khi chạy

Tìm URL repo của Random splitting (PDF không in) và của gói tái lập Δclosure. Mở README PhoBERT và paper PhoNER_COVID19 để xác nhận yêu cầu RDRSegmenter và cách tạo bản word. Kiểm ViDeBERTa, SeaLLMs-v3, Vistral trên HF (license, chat template). Kiểm vLLM trên T4 với AWQ. Lấy giá API thật vào ngày chạy. Xác nhận quota GPU Kaggle hiện hành.
