# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV** 202603483
- **Họ và tên** Đặng Long Nhật
- **Lớp** L3

## 1. Dự đoán

Năm dự đoán dưới đây được ghi trước khi chạy thí nghiệm.

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Recall đêm mưa thay đổi thế nào khi chia theo từng khung hình thay vì theo `scene_id`? | Recall sẽ tăng và `optimism_gap` sẽ dương. Các khung gần nhau của cùng cảnh chia sẻ bối cảnh và tín hiệu, giúp mô hình làm tốt hơn trên những cảnh nó đã thấy trong huấn luyện. |
| 2 | Recall đêm mưa và ban ngày thay đổi thế nào khi trộn `gen_pool` thô? | Recall đêm mưa có thể tăng nhẹ so với `v1` nhờ được thấy thêm ca hiếm, nhưng sẽ thấp hơn pipeline đã làm sạch. Mình dự đoán Recall ban ngày giảm vì nhãn sai kéo lệch biên phân loại. |
| 3 | Lặp 24 khung đêm mưa thật 15 lần có cho lượng thông tin tương đương 360 mẫu độc lập? | Số lượt là 360 nhưng vẫn chỉ có 24 khung gốc. Với trọng số 15 như nhau, ESS của riêng nhóm lặp là 24. Trong tập ghép, trọng số tập trung vào nhóm lặp sẽ kéo ESS xuống so với tổng số lượt. |
| 4 | `wide_dr` hay `targeted_dr` sẽ tốt hơn trên dữ liệu thật? | `targeted_dr` sẽ cho Recall đêm mưa cao hơn. Căn chỉnh theo thống kê log thật sẽ giữ nhiều tín hiệu phân lớp hơn mức rớt tín hiệu 78% và nhiễu biên độ ±340% của `wide_dr`. |
| 5 | Chỉ số nào cảnh báo mô hình quên nhóm cũ khi `α = 0,85`? | Mình dự đoán F1 của `day_clear` sẽ giảm mạnh nhất vì các báo động giả làm giảm Precision, ngay cả khi Recall ban ngày còn cao. Cần đối chiếu cả F1 lẫn Recall với mốc `α = 0`. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

| Recall của `v1` | Chia theo cảnh | Chia theo khung |
|---|---:|---:|
| Toàn tập | 88,89% | 96,76% |
| `day_clear` | 95,56% | 97,22% |
| `night_rain` | 56,67% (34/60) | 86,36% (19/22) |
| `macro_recall` | 88,06% | 95,90% |

Chia theo khung làm Recall đêm mưa tăng 29,70 điểm phần trăm. Cả 432 khung kiểm định thuộc 216 cảnh đã xuất hiện trong tập huấn luyện. Các khung cùng cảnh chia sẻ nền và các điều kiện ghi hình, nên điểm đo phản ánh cả khả năng nhận lại cảnh quen. Chia theo cảnh có 0 cảnh trùng. Trong tập này, đêm mưa chỉ chiếm 60 trong 306 mẫu dương tính, nên Recall toàn tập 88,89% vẫn che khuất mức Recall 56,67% ở đêm mưa. [Số liệu CP1](../results/cp1_audit.json) · [Biểu đồ lát cắt](../results/fig_cp1_slices.png)

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại | Kết quả |
|---|---|---|
| `gen_pool` ban đầu | 640 | Đầu vào của cổng Label Trust |
| Qua Label Trust | 428 | Loại 70 thiếu vật, 70 lệch hộp và 72 vật ma. Tập kiểm tay có 36/36 mẫu được giữ là sạch và 24/24 mẫu bẩn bị loại. |
| Khử rò rỉ và trùng lặp | 309 | Loại 25 mẫu rò rỉ rồi 94 mẫu gần trùng. Cosine lớn nhất giữa mẫu còn lại và tập kiểm định là 0,75135, dưới ngưỡng 0,95. |
| Chọn mẫu theo độ bất định | 140 | Gồm 56 mẫu âm và 84 mẫu dương, đạt định mức 40% cho từng lớp. |

Trên tập huấn luyện của MSHV này, 672 khung có trọng số 1 và 12 khung đêm mưa có trọng số 15. Tổng danh nghĩa là 852 lượt, nhưng ESS Kish là `852² / (672 + 12 × 15²) = 215,27`. Với 852 mẫu độc lập có trọng số đều, ESS là 852. Việc lặp khung tập trung trọng số vào ca hiếm và làm mẫu số tăng theo bình phương trọng số. Tương quan giữa các khung cùng cảnh còn làm giảm lượng thông tin độc lập. [Số liệu CP2](../results/cp2_label_trust.json) · [Số liệu CP3](../results/cp3_curation.json) · [Biểu đồ phễu](../results/fig_cp3_funnel.png)

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

Trong 420 mẫu mô phỏng, 9 mẫu có NaN hoặc Inf và 4 mẫu có trị tuyệt đối vượt 20. Bước làm sạch giữ lại 407 mẫu. Log đêm mưa chưa gán nhãn cho `dropout_p` = 16,45%. Khoảng cách L2 giữa trung bình mô phỏng và trung bình tín hiệu thật còn hoạt động là 8,6961.

| Cấu hình | Recall đêm mưa | Recall ban ngày | F1 ban ngày |
|---|---:|---:|---:|
| `real_only` | 56,67% | 95,56% | 96,63% |
| `raw_sim` | 55,00% | 53,33% | 60,38% |
| `wide_dr` | 75,00% | 95,00% | 95,80% |
| `targeted_dr` | 98,33% | 92,22% | 91,21% |

`raw_sim` vẫn lệch tâm và thang đo sau khi loại lỗi render, đồng thời thiếu hiện tượng rớt tín hiệu. Head học ranh giới phù hợp với các đặc trưng mô phỏng đó nên Recall ban ngày giảm mạnh khi đưa sang tập thật. `wide_dr` đã căn chỉnh theo log thật nhưng xóa 78% phần tử và dùng biên độ biến đổi tới ±340%. Cường độ này làm mất hoặc đảo dấu nhiều tín hiệu phân lớp hữu ích. `targeted_dr` căn chỉnh từng kênh trên phần tín hiệu còn hoạt động rồi mới mô phỏng dropout theo tỷ lệ đo được. Recall đêm mưa tăng 43,33 điểm phần trăm so với `raw_sim` và 23,33 điểm so với `wide_dr`, trong khi F1 ban ngày giảm 5,42 điểm so với `real_only`. [Số liệu CP4](../results/cp4_sim_adapt.json) · [Biểu đồ Sim-to-Real](../results/fig_cp4_sim_dr.png)

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

Ở ngưỡng 0,50, ràng buộc giảm tối đa 4,0 điểm phần trăm đặt sàn F1 ban ngày ở 92,63% và sàn Recall ban ngày ở 91,56%. Các tỷ lệ 0,45, 0,65 và 0,85 vi phạm cả hai sàn. Trong các tỷ lệ đạt ràng buộc, `α* = 0,30` có Recall đêm mưa cao nhất. Pipeline CP5 dùng 309 mẫu AI sinh đã lọc và 407 mẫu Sim đã hiệu chỉnh.

| Cấu hình cùng ngân sách, ngưỡng 0,50 | Recall đêm mưa | F1 ban ngày |
|---|---:|---:|
| `v1` (`α = 0`) | 56,67% | 96,63% |
| Lặp khung đêm mưa thật ×15 | 76,67% | 95,53% |
| Trộn Gen chưa lọc và Sim chưa hiệu chỉnh (`α = 0,30`) | 53,33% | 73,45% |
| Trộn Gen đã lọc và Targeted DR (`α* = 0,30`) | 98,33% | 92,78% |

`candidate_v2.json` ghi ngưỡng hiệu chuẩn 0,60, ECE 0,032696 và FPR ban ngày 5,00% (9/180 mẫu âm bị báo nhầm). Ở ngưỡng này, Recall đêm mưa là 96,67% và F1 đêm mưa là 97,48%. Precision, Recall và F1 ban ngày lần lượt là 94,71%, 89,44% và 92,00%. Sau hiệu chuẩn, F1 và Recall ban ngày thấp hơn mốc `v1` lần lượt 4,63 và 6,11 điểm phần trăm, vượt mức 4,0 điểm dùng khi chọn tỷ lệ trộn. Trong phép quét bổ sung, `α = 0,20` và ngưỡng 0,55 đồng thời đạt FPR 5,00%, F1 ban ngày 94,12%, Recall ban ngày 93,33% và Recall đêm mưa 96,67%. Đây là cấu hình đối chứng để kiểm định tiếp. [Số liệu CP5](../results/cp5_mixing.json) · [Ứng viên bàn giao](../results/candidate_v2.json)

Chỉ số `corrupted_synth_test_recall` được đo trên 240 mẫu tổng hợp đã dùng trong huấn luyện khi `α > 0` và 60 mẫu thật. Ở `α = 0,85`, nó vẫn đạt 97,37% dù F1 ban ngày trên tập thật chỉ còn 81,62%. Điểm này ưu ái mẫu có phân phối quen thuộc với mô hình và chỉ đếm khả năng bắt mẫu dương. Cực đại của nó tình cờ cũng ở `α = 0,30` trong lượt chạy này. Để quyết định phát hành cần đo theo lát cắt trên cảnh thật tách riêng, gồm cả báo động giả. [Biểu đồ tỷ lệ trộn](../results/fig_cp5_mixing.png)

| Lỗi | Nguyên nhân và hậu quả |
|---|---|
| **B1** · `audit.optimism_gap` | Phép trừ bị đảo dấu. Chia theo khung cho điểm cao hơn lại bị báo thành độ thổi phồng âm. Công thức đúng là Recall chia theo khung trừ Recall chia theo cảnh. |
| **B2** · `label_trust.box_area` | Hai kích thước âm nhân nhau thành diện tích giao dương, có thể làm hộp rời nhau vượt cổng IoU. Chặn từng kích thước dưới ở 0 sửa trường hợp này. |
| **B3** · `sim_adapt.channel_mean_std` | Trung bình và độ lệch chuẩn bị gộp trên toàn ma trận rồi lặp cho mọi kênh. Căn chỉnh theo từng kênh cần thống kê dọc trục mẫu và sàn độ lệch chuẩn `1e-6`. |
| **B4** · `mixing.expected_calibration_error` | Tính trung bình đều khiến nhóm xác suất thưa có trọng số như nhóm đông. Trong ví dụ 9 mẫu ở 0,85 và 1 mẫu ở 0,05, ECE là 0,23 khi cân theo số mẫu, so với 0,55 của cách tính cũ. |

Thử thách mở `build_v2_recipe` dùng tập kiểm định thật để chọn nguồn tổng hợp, tỷ lệ trộn và ngưỡng, đồng thời làm trơn tỷ lệ lớp và giới hạn mức giảm F1 ban ngày ở 2,5 điểm phần trăm. Bản xem trước P1 và P2 đạt 15/15 điểm cho thử thách này và 70/70 điểm máy chấm công khai. Điểm E1–E5 chờ Release Pack của lớp.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

| # | Đối chiếu với số đo trên dữ liệu MSHV 202603483 |
|---|---|
| 1 | **Đúng.** Chia theo khung làm Recall đêm mưa tăng từ 56,67% lên 86,36%. Mọi khung kiểm định của phép chia này đều đến từ cảnh đã thấy trong huấn luyện. |
| 2 | **Đúng một phần.** Đối chứng chỉ thêm Gen thô ở `α = 0,30` có Recall ban ngày giảm từ 95,56% xuống 95,00%, đúng chiều dự đoán. Recall đêm mưa giảm xuống 36,67%, trái với dự đoán tăng nhẹ. Với đối chứng Gen thô cộng Sim thô của CP5, Recall đêm mưa là 53,33%. Việc gán nhãn dương cho cảnh thiếu hoặc lệch vật và gán nhãn âm cho cảnh có vật ma làm tín hiệu huấn luyện đêm mưa kém tin cậy. |
| 3 | **Đúng.** Ví dụ 24 khung lặp ×15 có 360 lượt với ESS 24. Trong thí nghiệm CP3 thực tế, 12 khung đêm mưa được lặp trong tập ghép, cho ESS 215,27 trên 852 lượt danh nghĩa. |
| 4 | **Đúng với ca hiếm.** `targeted_dr` đạt Recall đêm mưa 98,33% so với 75,00% của `wide_dr`. Mức dropout 16,45% đo từ log thật để lại nhiều tín hiệu hơn mức 78% của `wide_dr`. `wide_dr` đạt F1 ban ngày cao hơn, nên so sánh trên cả hai lát cắt vẫn cần thiết. |
| 5 | **Đúng về khả năng cảnh báo của F1.** Ở `α = 0,85`, F1 ban ngày giảm từ 96,63% xuống 81,62%, nhanh hơn Recall từ 95,56% xuống 83,89%. Trong ba chỉ số, Precision thực tế giảm nhiều nhất, từ 97,73% xuống 79,47%. Cả bỏ sót lẫn báo động giả đều góp phần làm F1 giảm. |

Buổi 13 nên phát lại log thật từ các cảnh chưa dùng để chọn tỷ lệ trộn hoặc hiệu chuẩn. So sánh `v1`, ứng viên bàn giao và cấu hình đối chứng `α = 0,20` với ngưỡng 0,55 trên cùng log. Áp dụng đồng thời giới hạn FPR 5% và sàn F1, Recall ban ngày **sau** hiệu chuẩn. Đo thêm số va chạm hoặc suýt va chạm và số lần dừng nhầm trong kiểm thử vòng kín, rồi ước lượng khoảng tin cậy theo cảnh cho các chỉ số lát cắt trước khi quyết định phát hành.
