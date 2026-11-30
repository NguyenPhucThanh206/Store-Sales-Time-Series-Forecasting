# Tinh chỉnh CatBoost (T11)

Sinh tự động bởi `python -m src.models.catboost_tune`. Cùng fold với T07: A = 2017-07-31
(Validation chính thức), B = 2017-07-15, C = 2017-06-29, D = 2016-07-31 (mỗi fold 16 ngày).
Cấu hình được chọn CHỈ theo B/C/D; A được chấm đúng một lần với số cây cố định (không early
stopping trên A), nên điểm A ở đây khách quan hơn điểm 0,39772 của T08 (vốn early stop trên A).

## Kết quả chốt

| Chỉ số | Giá trị |
| --- | --- |
| Cấu hình chọn | `drop_oil` → `{"features": "base", "drop": ["oil", "oil_ma7", "oil_ma14"], "window_days": 577, "params": {}}` |
| RMSE trung bình B/C/D tại số cây chọn (lr 0.1) | **0.42157** (baseline T08: 0.42207) |
| **Fold A (Validation chính thức), số cây cố định** | **0.40223** (tính cả chuỗi toàn 0: 0.39620) |
| Số cây (đáy đường RMSE trung bình B/C/D) / huấn luyện lại (×1.05) | 865 / 908 |
| Đặc trưng / dòng train (A / toàn bộ) | 35 / 965,000 / 967,929 |
| Thời gian lần chạy này | 53.0 phút |

Lần chốt trước (trung vị best_iteration × 1.05, patience 100): `drop_oil`, 606 cây → fold A **0.40621**, kém T08 (0.39772) vì dừng quá sớm; đã thay bằng cách chọn theo đường RMSE ở trên.

### Đường RMSE theo số cây (lr 0.1, 2000 cây, không early stopping)

| Thí nghiệm | B (min @ cây) | C | D | Trung bình B/C/D (min @ cây) | Trung bình tại 606 cây |
| --- | --- | --- | --- | --- | ---: |
| `curve_drop_oil` | 0.41111 @ 427 | 0.38806 @ 1348 | 0.46233 @ 577 | **0.42157** @ 865 | 0.42168 |
| `curve_baseline` | 0.41242 @ 469 | 0.38850 @ 981 | 0.46341 @ 1932 | **0.42207** @ 1100 | 0.42288 |

## Toàn bộ thí nghiệm (RMSLE từng fold, early stopping trên chính fold)

Baseline = cấu hình T08: 38 đặc trưng T05, cửa sổ 577 ngày trước fold, depth 8, l2 3,
subsample 0.8, `max_ctr_complexity=2`.

| Thí nghiệm | lr | B | C | D | Trung bình | Số cây B/C/D | Thay đổi so với baseline |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `screen_drop_oil` | 0.2 | 0.41406 | 0.38932 | 0.46095 | **0.42144** | 249/529/492 | `{"drop": ["oil", "oil_ma7", "oil_ma14"]}` |
| `screen_features_all` | 0.2 | 0.41023 | 0.38710 | 0.47207 | **0.42313** | 380/399/102 | `{"features": "all"}` |
| `screen_window365` | 0.2 | 0.41356 | 0.39353 | 0.46501 | **0.42403** | 473/225/233 | `{"window_days": 365}` |
| `screen_l2_30` | 0.2 | 0.41328 | 0.39045 | 0.47062 | **0.42478** | 652/815/217 | `{"params": {"l2_leaf_reg": 30.0}}` |
| `screen_baseline` | 0.2 | 0.41243 | 0.39078 | 0.47117 | **0.42480** | 631/320/136 | `—` |
| `screen_drop_weak_holiday` | 0.2 | 0.41206 | 0.39026 | 0.47354 | **0.42529** | 371/731/93 | `{"drop": ["hol_national", "hol_regional", "hol_local", "is_holiday", "is_bridge", "is_additional", "is_workday", "is_event", "is_shopping_event", "is_sport_event", "is_payday"]}` |
| `screen_subsample07_rsm07` | 0.2 | 0.41292 | 0.39230 | 0.47141 | **0.42555** | 380/253/219 | `{"params": {"subsample": 0.7, "rsm": 0.7}}` |
| `screen_depth6` | 0.2 | 0.41719 | 0.39067 | 0.46886 | **0.42557** | 336/688/373 | `{"params": {"depth": 6}}` |
| `screen_random_strength5` | 0.2 | 0.41508 | 0.39225 | 0.47069 | **0.42601** | 322/406/238 | `{"params": {"random_strength": 5.0}}` |
| `screen_l2_10` | 0.2 | 0.41534 | 0.38877 | 0.47417 | **0.42609** | 206/906/217 | `{"params": {"l2_leaf_reg": 10.0}}` |
| `screen_combined` | 0.2 | 0.42970 | 0.39208 | 0.46014 | **0.42731** | 978/185/34 | `{"features": "all", "drop": ["oil", "oil_ma14", "oil_ma7"], "window_days": 365, "params": {"l2_leaf_reg": 30.0}}` |
| `screen_depthwise_minleaf100` | 0.2 | 0.42200 | 0.39423 | 0.46724 | **0.42782** | 84/172/142 | `{"params": {"grow_policy": "Depthwise", "min_data_in_leaf": 100}}` |
| `final_dev` | 0.1 | 0.41108 | 0.38857 | 0.46233 | **0.42066** | 427/821/577 | `{"drop": ["oil", "oil_ma7", "oil_ma14"]}` |
| `final_dev_baseline` | 0.1 | 0.41237 | 0.38850 | 0.46387 | **0.42158** | 469/848/452 | `—` |
