# T14 - Giải thích XGBoost guided bằng SHAP & phân tích sai số

*File sinh tự động bởi `python -m src.xai.shap_analysis`; chạy lại sẽ ghi đè.*

## Thiết lập

- Mô hình: XGBoost guided, trung bình booster seed [0, 1, 2] (1214 vòng, 54 feature), đúng mô hình sinh `submissions/submission_xgb_guided.csv`.
- SHAP: `shap.TreeExplainer` (shap 0.54.1, xgboost 3.4.1) trên 5,000 dòng test ngẫu nhiên (seed 42), bỏ 53 chuỗi all_zero vì dự báo của chúng bị ép về 0.
- Dự báo = base_margin + E[cây] + ΣSHAP. E[cây] = +0.0183; base_margin trung bình trên mẫu = 3.7293. Kiểm tra cộng tính lệch tối đa < 1e-3. Summary/Bar/Dependence giải thích phần cây điều chỉnh quanh rolling_mean_28.
- Phân tích sai số: `predictions/val/xgb_val.npy` trên fold A (31/07–15/08/2017), 27,664 dòng có nhãn, RMSLE = **0.3949**, độ lệch trung bình (dự báo − thực tế, log1p) = +0.0060.

## Mức quan trọng feature (mean |SHAP|, top 20)

![summary](figures/shap_summary.png)

![bar](figures/shap_bar.png)

| feature | group | mean_abs_shap | share |
| --- | --- | ---: | ---: |
| rolling_mean_28 | Lag & rolling doanh số (gốc) | 0.3151 | 25.4% |
| onpromotion_ma7 | Khuyến mãi (gốc) | 0.1139 | 9.2% |
| dayofweek | Lịch & ngày lương | 0.0855 | 6.9% |
| promo_ratio_ma28 | Khuyến mãi (guided) | 0.0646 | 5.2% |
| family | Định danh cửa hàng/nhóm hàng | 0.0629 | 5.1% |
| store_nbr | Định danh cửa hàng/nhóm hàng | 0.0450 | 3.6% |
| sales_lag_16 | Lag & rolling doanh số (gốc) | 0.0446 | 3.6% |
| promo_lead_mean_7 | Khuyến mãi (guided) | 0.0407 | 3.3% |
| ewm_sales_28 | Lịch sử dài & EWM (guided) | 0.0397 | 3.2% |
| sales_lag_28 | Lag & rolling doanh số (gốc) | 0.0353 | 2.8% |
| dow_mean_8 | Cùng thứ trong tuần (guided) | 0.0352 | 2.8% |
| dow_mean_4 | Cùng thứ trong tuần (guided) | 0.0325 | 2.6% |
| onpromotion | Khuyến mãi (gốc) | 0.0324 | 2.6% |
| rolling_mean_7 | Lag & rolling doanh số (gốc) | 0.0261 | 2.1% |
| day_of_month | Lịch & ngày lương | 0.0230 | 1.9% |
| sales_lag_364_mean_7 | Cùng kỳ năm trước (guided) | 0.0217 | 1.7% |
| family_mean_log_lag16 | Trung bình chéo store/family (guided) | 0.0201 | 1.6% |
| sales_lag_364 | Lag & rolling doanh số (gốc) | 0.0186 | 1.5% |
| dayofyear | Lịch & ngày lương | 0.0163 | 1.3% |
| days_since_payday | Lịch & ngày lương | 0.0150 | 1.2% |

## Mức quan trọng theo nhóm feature

![group](figures/shap_group_importance.png)

| group | mean_abs_shap | share |
| --- | ---: | ---: |
| Lag & rolling doanh số (gốc) | 0.4616 | 37.2% |
| Khuyến mãi (gốc) | 0.1484 | 12.0% |
| Lịch & ngày lương | 0.1450 | 11.7% |
| Khuyến mãi (guided) | 0.1277 | 10.3% |
| Định danh cửa hàng/nhóm hàng | 0.1176 | 9.5% |
| Lịch sử dài & EWM (guided) | 0.0841 | 6.8% |
| Cùng thứ trong tuần (guided) | 0.0677 | 5.5% |
| Trung bình chéo store/family (guided) | 0.0275 | 2.2% |
| Giá dầu | 0.0232 | 1.9% |
| Cùng kỳ năm trước (guided) | 0.0217 | 1.7% |
| Ngày lễ/sự kiện | 0.0163 | 1.3% |

## Dependence plot

![dep](figures/shap_dependence_rolling_mean_28.png)
![dep](figures/shap_dependence_onpromotion_ma7.png)
![dep](figures/shap_dependence_dayofweek.png)
![dep](figures/shap_dependence_promo_ratio_ma28.png)

## Waterfall (giải thích từng dự báo)

**high_volume** — store 45, GROCERY I, 2017-08-21: base_margin 9.317 → dự báo log1p 9.281 (≈ 10,728.3 đơn vị doanh số).

![waterfall](figures/shap_waterfall_high_volume.png)

**largest_adjustment** — store 50, SCHOOL AND OFFICE SUPPLIES, 2017-08-16: base_margin 0.890 → dự báo log1p 5.504 (≈ 244.8 đơn vị doanh số).

![waterfall](figures/shap_waterfall_largest_adjustment.png)

## Sai số dư theo nhóm (fold A)

`sse_share` = tỷ trọng của nhóm trong tổng bình phương sai số, tức mức nhóm đó kéo RMSLE tổng; `bias` > 0 là dự báo cao hơn thực tế.

![family](figures/residual_by_family.png)

![horizon](figures/residual_by_horizon.png)

### Nhóm hàng (top 15 theo sse_share)

| family | n | bias | rmsle | sse_share |
| --- | ---: | ---: | ---: | ---: |
| SCHOOL AND OFFICE SUPPLIES | 864 | -0.1213 | 0.6941 | 9.6% |
| LINGERIE | 864 | +0.0036 | 0.6163 | 7.6% |
| GROCERY II | 864 | +0.0436 | 0.5580 | 6.2% |
| CELEBRATION | 864 | +0.0171 | 0.5346 | 5.7% |
| HARDWARE | 864 | +0.0090 | 0.5224 | 5.5% |
| MAGAZINES | 864 | -0.1252 | 0.5147 | 5.3% |
| LADIESWEAR | 704 | +0.1697 | 0.5700 | 5.3% |
| AUTOMOTIVE | 864 | -0.0102 | 0.4999 | 5.0% |
| SEAFOOD | 864 | -0.0110 | 0.4859 | 4.7% |
| HOME AND KITCHEN I | 864 | -0.0943 | 0.4702 | 4.4% |
| BEAUTY | 864 | +0.0304 | 0.4682 | 4.4% |
| PLAYERS AND ELECTRONICS | 864 | -0.0010 | 0.4595 | 4.2% |
| PET SUPPLIES | 864 | +0.0340 | 0.4586 | 4.2% |
| HOME AND KITCHEN II | 864 | +0.0135 | 0.4469 | 4.0% |
| LIQUOR,WINE,BEER | 864 | +0.0257 | 0.4190 | 3.5% |

### Loại cửa hàng

| store_type | n | bias | rmsle | sse_share |
| --- | ---: | ---: | ---: | ---: |
| C | 7520 | +0.0034 | 0.4270 | 31.8% |
| D | 9456 | +0.0188 | 0.3640 | 29.0% |
| B | 4096 | +0.0246 | 0.4192 | 16.7% |
| A | 4592 | -0.0248 | 0.3710 | 14.6% |
| E | 2000 | -0.0117 | 0.4116 | 7.9% |

### Cluster (top 10)

| cluster | n | bias | rmsle | sse_share |
| --- | ---: | ---: | ---: | ---: |
| 3 | 3456 | -0.0112 | 0.4189 | 14.1% |
| 6 | 3072 | +0.0386 | 0.4165 | 12.4% |
| 10 | 3040 | +0.0176 | 0.4137 | 12.1% |
| 15 | 2544 | +0.0077 | 0.4215 | 10.5% |
| 14 | 2048 | -0.0302 | 0.3882 | 7.2% |
| 13 | 2096 | +0.0305 | 0.3486 | 5.9% |
| 1 | 1568 | -0.0438 | 0.3953 | 5.7% |
| 4 | 1584 | +0.0013 | 0.3796 | 5.3% |
| 7 | 1008 | +0.0291 | 0.4722 | 5.2% |
| 11 | 1520 | -0.0318 | 0.3491 | 4.3% |

### Cửa hàng (top 10)

| store_nbr | n | bias | rmsle | sse_share |
| --- | ---: | ---: | ---: | ---: |
| 25 | 512 | -0.1427 | 0.4943 | 2.9% |
| 19 | 512 | +0.0201 | 0.4862 | 2.8% |
| 14 | 496 | +0.0072 | 0.4767 | 2.6% |
| 22 | 512 | +0.0503 | 0.4679 | 2.6% |
| 18 | 512 | -0.0962 | 0.4605 | 2.5% |
| 20 | 512 | +0.0331 | 0.4544 | 2.5% |
| 26 | 528 | +0.0864 | 0.4416 | 2.4% |
| 36 | 512 | -0.0273 | 0.4353 | 2.2% |
| 34 | 512 | +0.0598 | 0.4346 | 2.2% |
| 38 | 528 | -0.0138 | 0.4276 | 2.2% |

### Ngày thứ h của cửa sổ 16 ngày

| horizon_day | n | bias | rmsle | sse_share |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1729 | +0.0085 | 0.3954 | 6.3% |
| 2 | 1729 | -0.0072 | 0.3858 | 6.0% |
| 3 | 1729 | -0.0108 | 0.3851 | 5.9% |
| 4 | 1729 | +0.0310 | 0.3787 | 5.7% |
| 5 | 1729 | +0.0140 | 0.3978 | 6.3% |
| 6 | 1729 | +0.0259 | 0.3684 | 5.4% |
| 7 | 1729 | +0.0023 | 0.3876 | 6.0% |
| 8 | 1729 | -0.0040 | 0.3986 | 6.4% |
| 9 | 1729 | -0.0092 | 0.4041 | 6.5% |
| 10 | 1729 | +0.0154 | 0.3790 | 5.8% |
| 11 | 1729 | -0.0053 | 0.3808 | 5.8% |
| 12 | 1729 | +0.0331 | 0.3955 | 6.3% |
| 13 | 1729 | +0.0148 | 0.4084 | 6.7% |
| 14 | 1729 | +0.0247 | 0.4084 | 6.7% |
| 15 | 1729 | -0.0231 | 0.4225 | 7.2% |
| 16 | 1729 | -0.0137 | 0.4184 | 7.0% |

### Thứ trong tuần (0 = thứ Hai)

| dayofweek | n | bias | rmsle | sse_share |
| --- | ---: | ---: | ---: | ---: |
| 0 | 5187 | -0.0062 | 0.4057 | 19.8% |
| 1 | 5187 | -0.0100 | 0.4030 | 19.5% |
| 2 | 3458 | +0.0023 | 0.3821 | 11.7% |
| 3 | 3458 | +0.0128 | 0.3797 | 11.6% |
| 4 | 3458 | +0.0236 | 0.3966 | 12.6% |
| 5 | 3458 | +0.0203 | 0.3889 | 12.1% |
| 6 | 3458 | +0.0135 | 0.3981 | 12.7% |

### Khuyến mãi

| has_promo | n | bias | rmsle | sse_share |
| --- | ---: | ---: | ---: | ---: |
| không khuyến mãi | 15183 | +0.0108 | 0.4537 | 72.4% |
| có khuyến mãi | 12481 | +0.0002 | 0.3086 | 27.6% |

### Ngày lễ

| holiday | n | bias | rmsle | sse_share |
| --- | ---: | ---: | ---: | ---: |
| ngày thường | 25873 | +0.0040 | 0.3947 | 93.4% |
| ngày lễ | 1791 | +0.0348 | 0.3987 | 6.6% |

### Mức doanh số gần đây (rolling_mean_28, log1p)

| sales_level | n | bias | rmsle | sse_share |
| --- | ---: | ---: | ---: | ---: |
| ≈0 (<0.5) | 3190 | +0.0308 | 0.3426 | 8.7% |
| 0.5–2 | 5200 | -0.0076 | 0.6175 | 46.0% |
| 2–4 | 6945 | +0.0040 | 0.4467 | 32.1% |
| 4–6 | 6647 | -0.0006 | 0.2448 | 9.2% |
| >6 | 5682 | +0.0148 | 0.1742 | 4.0% |
