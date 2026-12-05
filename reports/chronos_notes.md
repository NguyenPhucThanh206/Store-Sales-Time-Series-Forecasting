# Chronos-2: biến biết trước và cross-learning (ghi chú nghiên cứu)

Bảng điểm đầy đủ (toàn bộ 1.729 chuỗi): `reports/chronos_results.md`.

## Thêm biến lịch trên toàn bộ chuỗi

`c2_log_cal` = khuyến mãi + `is_payday`, `day_of_month`, `hol_national`, `hol_local_any`
(regional hoặc local), `is_workday`, `is_event`; so với `c2_log_promo` (chỉ khuyến mãi):

| | A | B | C | D | TB B/C/D |
| --- | ---: | ---: | ---: | ---: | ---: |
| `c2_log_promo` | 0.43473 | 0.39750 | 0.38121 | **0.45623** | **0.41165** |
| `c2_log_cal` | **0.41769** | **0.39512** | **0.38051** | 0.48871 | 0.42145 |

Tốt hơn ở 3 fold gần đây, tệ hơn hẳn ở D (2016). Mỗi fold mất ~17 phút trên CPU (so với ~5 phút).

## Kiểm soát bằng biến giả (300 chuỗi ngẫu nhiên, seed 0)

`zero` là một covariate hằng số 0, không mang thông tin. `_xl` = cross-learning (nhóm 100 chuỗi).

| Cấu hình | A | B | C | D | TB B/C/D |
| --- | ---: | ---: | ---: | ---: | ---: |
| promo | 0.50478 | 0.39484 | 0.38940 | **0.47607** | **0.42010** |
| promo + zero | 0.47744 | 0.39224 | 0.38704 | 0.49881 | 0.42603 |
| promo + is_payday + day_of_month | 0.46987 | 0.39569 | 0.38710 | 0.49975 | 0.42751 |
| promo + hol_national + hol_local_any + is_workday | 0.47787 | 0.39340 | — | 0.50233 | — |
| promo_xl | **0.46735** | 0.38993 | 0.38980 | 0.51058 | 0.43010 |
| promo + zero_xl | 0.48029 | **0.38939** | 0.38825 | 0.48531 | 0.42098 |
| Trung bình 5 cấu hình trên | 0.47594 | 0.39029 | **0.38646** | 0.48724 | 0.42133 |

Ở D, chỉ thêm `hol_national` cho 0.49599 và chỉ thêm `is_payday` cho 0.49847.

Kết luận:
- Thêm một biến hằng số 0 đã tạo ra gần hết mức "cải thiện" ở A/B/C và gần hết mức tụt ở D.
  Phần lớn khác biệt giữa `c2_log_promo` và `c2_log_cal` vì vậy đến từ việc Chronos-2 đổi cách dự báo
  khi số biến đầu vào thay đổi, không phải từ thông tin lịch. Thông tin lịch thật (so với `promo + zero`)
  chỉ chênh khoảng ±0,007.
- Cross-learning và trung bình nhiều cấu hình cũng không thắng đều các fold.
- Zero-shot Chronos-2 dừng ở khoảng 0,41–0,42 trung bình B/C/D. Muốn khá hơn rõ rệt cần fine-tune
  trên dữ liệu nhóm (nặng trên CPU).
- Theo tiêu chí chọn của nhóm (B/C/D), `c2_log_promo` vẫn là bản chính; `c2_log_cal` đã có dự báo
  test để Kaggle phân xử.

## Fine-tune Chronos-2 trên GPU (`src/models/chronos_ft.py`)

Biến thể `c2_log_promo` (sales_log1p + log1p(onpromotion) biết trước), full fine-tune, context 1024, batch 128,
AdamW, lr giảm tuyến tính, bf16 trên RX 9060 XT (~0,65 s/bước, ~11 phút mỗi fold cho 1.000 bước).
Mỗi fold fine-tune riêng trên các ngày TRƯỚC ngày bắt đầu fold; cấu hình chọn theo B/C/D, A chấm đúng một lần.
Điểm = RMSE log1p của `qmean`.

| Cấu hình | A | B | C | D | TB B/C/D |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zero-shot (`c2_log_promo`) | 0.43473 | 0.39750 | 0.38121 | 0.45623 | 0.41165 |
| 1000 bước, lr 1e-6 | — | 0.39367 | — | — | dừng sớm |
| 1000 bước, lr 1e-5 | — | 0.39128 | 0.37390 | 0.44769 | 0.40429 |
| **1000 bước, lr 3e-5 (chọn)** | **0.40761** | **0.39016** | **0.37362** | **0.44191** | **0.40190** |
| 2000 bước, lr 1e-5 | — | 0.39051 | — | — | dừng sớm |
| 1000 bước, lr 1e-4 | — | 0.39435 | — | — | dừng sớm |

Ba cấu hình "dừng sớm" bị dừng sau fold B vì đã thua cấu hình lr 3e-5 ở B (để tiết kiệm GPU), nên chỉ
coi là tham khảo.

### Fine-tune có biến lịch (`cal5_s1000_lr3e-5`)

Cùng cấu hình (1000 bước, lr 3e-5), thêm 4 biến biết trước: `is_payday`, `day_of_month`, `hol_national`,
`hol_local_any`. Mỗi chuỗi chiếm 6 hàng trong batch 128 thay vì 2, nên mỗi bước thấy ít chuỗi đích hơn (~21 so với 64).
Thời gian vẫn khoảng 12 phút cho mỗi fold.

| Cấu hình | A | B | C | D | TB B/C/D |
| --- | ---: | ---: | ---: | ---: | ---: |
| promo (`s1000_lr3e-5`) | 0.40761 | **0.39016** | 0.37362 | 0.44191 | 0.40190 |
| promo + lịch (`cal5_s1000_lr3e-5`) | 0.40691 | 0.39115 | 0.37375 | **0.44035** | **0.40175** |
| **Trung bình 2 bản trên (chọn)** | **0.40429** | **0.38924** | **0.37187** | **0.43695** | **0.39936** |

Tỷ trọng bản lịch trong trung bình, chấm trên B/C/D: 0 → 0,40189; 0,25 → 0,40001; **0,5 → 0,39936**;
0,75 → 0,39994; 1 → 0,40175. Chạy lại cả hai bản (`--rerun`) cho đúng điểm cũ đến 5 chữ số, nên huấn luyện là tất định.

- Từng bản riêng gần như hòa trên B/C/D (chênh 0,00015). Khác với zero-shot, fine-tune không còn bị tụt ở D khi thêm biến lịch.
- Trên A, biến lịch giúp rõ ở đúng các ngày lịch: 01/08 (đầu tháng, ngày lương) giảm 0,408 → 0,385,
  11/08 (lễ quốc gia dời ngày) giảm 0,463 → 0,420. Các ngày thường lại tệ hơn khoảng 0,005.
- Hai bản lỗi ở các ngày khác nhau (tương quan dự báo 0,999 nhưng phần sai lệch khác nhau), nên trung bình 50/50 thắng
  cả 4 fold. Tỷ trọng 50/50 được chọn theo B/C/D. Dự báo B/C/D lưu ở `predictions/experiments/chronos_ft/` (gitignore).
- Trộn với 5 mô hình cây theo tỷ lệ 0,8/0,2 trên A: promo 0,38685; lịch 0,38678; trung bình 2 bản 0,38669 (5 cây riêng: 0,38748).

File: `predictions/{val,test}/*_chronos_ft_cal5_s1000_lr3e-5.npy`. Nộp thử:
`submissions/chronos2_ft_cal5_s1000_lr3e-5.csv`, `submissions/chronos2_ft_avg_promo_cal5.csv` (trung bình 2 bản fine-tune),
`submissions/tree5_gru_chronosft2_equal.csv` (5 cây + GRU cũ + trung bình 2 bản fine-tune, chia đều 1/3).

Tham chiếu (điểm của các mô hình cây dừng sớm ngay trên fold, nên hơi lạc quan): LightGBM tinh chỉnh
0,394/0,379/0,441 (TB 0,4046); XGBoost tốt nhất T07 0,395/0,380/0,446 (TB 0,407); CatBoost T11 0,411/0,389/0,462.
Trên fold A, trung bình 5 mô hình cây là 0,3875; thêm Chronos fine-tune 20% còn 0,3869.

File: `predictions/{val,test}/*_chronos_ft_s1000_lr3e-5.npy`; nộp thử `submissions/chronos2_ft_s1000_lr3e-5.csv`
và `submissions/tree5_gru_chronosft_equal.csv` (5 cây + GRU cũ + Chronos fine-tune, chia đều).
