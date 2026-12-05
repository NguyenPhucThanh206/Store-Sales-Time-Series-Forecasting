# Chronos zero-shot

Sinh bởi `python -m src.models.chronos_zs`. RMSLE = RMSE trên `sales_log1p`, chỉ các ngày mở cửa; fold như T11 (A = Validation chính thức). Không huấn luyện trên dữ liệu nhóm nên A không bị dùng để chọn tham số nào ngoài việc so sánh biến thể.

Điểm chính dùng dự báo `qmean` (trung bình 9 phân vị, là điểm được lưu ra file); cột cuối là median ở fold A để so sánh.

| Biến thể | Mô hình | A | B | C | D | TB B/C/D | median A |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bolt_small_log` | amazon/chronos-bolt-small | 0.48292 | — | — | — | — | 0.48675 |
| `bolt_small_raw` | amazon/chronos-bolt-small | 0.47028 | — | — | — | — | 0.47202 |
| `c2_log` | amazon/chronos-2 | 0.45061 | — | — | — | — | 0.45703 |
| `c2_raw` | amazon/chronos-2 | 0.45063 | — | — | — | — | 0.45710 |
| `c2_log_promo` | amazon/chronos-2 | 0.43473 | 0.39750 | 0.38121 | 0.45623 | 0.41165 | 0.44231 |
| `bolt_base_raw` | amazon/chronos-bolt-base | 0.46523 | — | — | — | — | 0.46870 |
| `c2_log_cal` | amazon/chronos-2 | 0.41769 | 0.39512 | 0.38051 | 0.48871 | 0.42145 | 0.42241 |
