# vn-ie-bench

So sánh generation-based và classification-based IE trên benchmark tiếng Việt (bài first-author của Kiet Nguyen). Đọc `HANDOFF.md` trước khi làm gì; kế hoạch chính ở `docs/plan/ke-hoach-thuc-nghiem.md`.

## Quy tắc cứng

- **Commit:** không bao giờ thêm dòng `Co-Authored-By` hay bất kỳ ghi công Claude/Anthropic nào, kể cả khi subagent commit. Chỉ commit khi người dùng bảo.
- **Không train trên Mac.** Thí nghiệm chạy trên pool Kaggle; người dùng là người release job.
- **Dữ liệu không vào git.** `data/` và `outputs/` bị gitignore. Dữ liệu có license hạn chế (PhoNER_COVID19 cấm phân phối lại bản sửa, VLSP cần agreement) không bao giờ commit hay đưa vào dataset Kaggle public.
- **Không bịa.** Paper, venue, con số đều có link; venue ghi trạng thái verified / per arXiv comment / arXiv-only / unverified.
- **Ngôn ngữ:** tài liệu và trả lời viết tiếng Việt, giữ thuật ngữ kỹ thuật tiếng Anh (request, input, output, token, prompt, dataset, metric, threshold...). Code, comment và tên biến bằng tiếng Anh.
- **Phạm vi:** không đụng ABSA/sentiment (hướng của thầy hướng dẫn, có phiên riêng) và OCR/document AI.
- Theo skill `research-workflow`: chốt phép so sánh trước khi chạy, chọn trên dev và báo trên test, một run set mỗi model, giữ raw prediction và chấm lại từ prediction, flag mới không đổi mặc định.

## Bố cục

- `HANDOFF.md`: bàn giao từ phiên NghienCuu.
- `docs/plan/`: kế hoạch, protocol, catalog phương pháp, inventory dataset, novelty search.
- `src/`: code (loader, aligner, parser, scorer, model wrapper).
- `configs/`: config dataset, hệ thống, contract chấm điểm.
- `scripts/`: script tiện ích; `scripts/analysis/` là script đo đã dùng ở phiên trước.
- `data/`, `outputs/`: không vào git.
