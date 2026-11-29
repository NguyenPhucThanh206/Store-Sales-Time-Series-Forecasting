# Tinh chỉnh CatBoost (T11)

Sinh tự động bởi `python -m src.models.catboost_tune`. Cùng fold với T07: A = 2017-07-31
(Validation chính thức), B = 2017-07-15, C = 2017-06-29, D = 2016-07-31 (mỗi fold 16 ngày).
Cấu hình được chọn CHỈ theo B/C/D; A được chấm đúng một lần với số cây cố định (không early
stopping trên A), nên điểm A ở đây khách quan hơn điểm 0,39772 của T08 (vốn early stop trên A).

## Kết quả chốt

Chưa chạy xong bước chốt.
## Toàn bộ thí nghiệm (RMSLE từng fold, early stopping trên chính fold)

Baseline = cấu hình T08: 38 đặc trưng T05, cửa sổ 577 ngày trước fold, depth 8, l2 3,
subsample 0.8, `max_ctr_complexity=2`.

| Thí nghiệm | lr | B | C | D | Trung bình | Số cây B/C/D | Thay đổi so với baseline |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `screen_baseline` | 0.2 | 0.41243 | 0.39078 | 0.47117 | **0.42480** | 631/320/136 | `—` |
| `screen_depth6` | 0.2 | 0.41719 | 0.39067 | 0.46886 | **0.42557** | 336/688/373 | `{"params": {"depth": 6}}` |
| `screen_l2_10` | 0.2 | 0.41534 | 0.38877 | 0.47417 | **0.42609** | 206/906/217 | `{"params": {"l2_leaf_reg": 10.0}}` |
| `screen_l2_30` | 0.2 | 0.41328 | — | — | **nan** | 652 | `{"params": {"l2_leaf_reg": 30.0}}` |
