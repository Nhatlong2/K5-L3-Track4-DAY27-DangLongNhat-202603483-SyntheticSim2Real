# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

OpenAI Codex soạn năm dự đoán CP0 trước khi chạy thí nghiệm, cài đặt các hàm trong `starter/`, sửa B1–B4 và triển khai `build_v2_recipe`. Codex cũng chạy pipeline, đọc số liệu và soạn `REPORT.md` cùng bản phản tư này. Dữ liệu cá nhân dùng MSHV 202603483, suy từ tên repo.

## 2. Kiểm chứng độc lập

Codex đối chiếu các mã cảnh trong dữ liệu gốc và xác nhận tập huấn luyện và tập kiểm định chia theo cảnh có giao rỗng. Phép tính cosine bằng tích vô hướng chia tích chuẩn L2 trên toàn bộ cặp mẫu giữ lại và mẫu kiểm định cho giá trị lớn nhất 0,751348, dưới ngưỡng loại 0,95. Từ 672 khung thường và 12 khung lặp ×15, tính lại ESS theo công thức Kish cho `852² / 3372 = 215,274021`, khớp số liệu CP3.

Bài kiểm thử B4 cho ví dụ tính bằng tay `(9/10) × 0,15 + (1/10) × 0,95 = 0,23`. Cách lấy trung bình đều qua hai bin cho 0,55. Bộ pytest công khai đạt 25/25 và bộ chấm thử P1, P2 đạt 70/70.

Khi so sánh mô hình bàn giao theo ngưỡng 0,60 với cấu hình quét theo ngưỡng 0,50, FPR ban ngày giảm từ 7,22% xuống 5,00%, còn Recall ban ngày giảm từ 92,78% xuống 89,44%. Phép đối chiếu này cho thấy cần áp dụng lại điều kiện bảo vệ ban ngày trên chính ngưỡng sẽ dùng để vận hành.
