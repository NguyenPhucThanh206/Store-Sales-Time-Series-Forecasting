"""Reproducible LightGBM-only tuning on B/C, verification on D, reporting on A.

    python -m src.models.lgbm_tune

Outputs are isolated by run directory. Existing team predictions are preserved.
"""
import argparse
from datetime import datetime
import gc
import json
from pathlib import Path
import platform
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features.build_features import PROC_DIR, ROOT, TARGET
from src.models.lgbm_folds import FOLDS, load_fold_data, rmsle, split_fold


TRIALS = {
    "baseline": {},
    "reg63": {"num_leaves": 63, "min_data_in_leaf": 200, "lambda_l2": 10.0},
    "reg127": {"min_data_in_leaf": 300, "lambda_l2": 15.0},
    "decay365": {"half_life_days": 365},
    "residual28": {"residual": True},
    # Follow-up search: vary one source of capacity/regularization at a time.
    "decay180": {"half_life_days": 180},
    "decay730": {"half_life_days": 730},
    "leaf31": {"num_leaves": 31},
    "leaf63": {"num_leaves": 63},
    "depth8": {"max_depth": 8},
    "reg_l1_l2": {"lambda_l1": 1.0, "lambda_l2": 5.0},
    "lr03": {"learning_rate": 0.03},
    "feature50": {"feature_fraction": 0.5},
    "feature90": {"feature_fraction": 0.9},
    "bagging60": {"bagging_fraction": 0.6},
    "bagging95": {"bagging_fraction": 0.95},
}
BASE_PARAMS = dict(
    objective="regression", metric="rmse", learning_rate=0.05,
    num_leaves=127, min_data_in_leaf=100, feature_fraction=0.7,
    bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
    max_bin=255, seed=42, n_jobs=-1, verbose=-1,
)


def baseline_margin(frame):
    return (frame["roll_mean_28"].fillna(frame["roll_mean_7"])
            .fillna(frame["lag_16"]).fillna(0).to_numpy(dtype="float64"))


def actual_params(config):
    return {**BASE_PARAMS, **{k: v for k, v in config.items()
                             if k not in {"residual", "half_life_days"}}}


def labels_and_offset(frame, config):
    offset = baseline_margin(frame) if config.get("residual") else np.zeros(len(frame))
    return frame[TARGET].to_numpy(dtype="float64") - offset, offset


def train_weights(frame, config, cutoff):
    if not config.get("half_life_days"):
        return None
    age = (pd.Timestamp(cutoff) - frame["date"]).dt.days.to_numpy()
    return np.power(0.5, age / config["half_life_days"]).astype("float32")


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def fit_fold(train, feats, cats, config, fold, rounds, directory, name):
    started = time.monotonic()
    tr, va = split_fold(train, FOLDS[fold], "2015-01-01")
    va = va.sort_values(["series_id", "date"])
    labels_tr, _ = labels_and_offset(tr, config)
    labels_va, offset_va = labels_and_offset(va, config)
    dtr = lgb.Dataset(tr[feats], label=labels_tr,
                      weight=train_weights(tr, config, FOLDS[fold]), categorical_feature=cats)
    dva = lgb.Dataset(va[feats], label=labels_va, reference=dtr)
    print(f"{name} fold {fold}: training {len(tr):,} rows", flush=True)
    model = lgb.train(actual_params(config), dtr, num_boost_round=rounds,
                      valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
    pred = np.maximum(model.predict(va[feats], num_iteration=model.best_iteration) + offset_va, 0)
    keys = va[["series_id", "date"]].reset_index(drop=True)
    key_path = directory / f"keys_{fold}.parquet"
    if key_path.exists():
        pd.testing.assert_frame_equal(pd.read_parquet(key_path), keys)
    else:
        keys.to_parquet(key_path, index=False)
        np.save(directory / f"y_{fold}.npy", va[TARGET].to_numpy(dtype="float64"))
    np.save(directory / f"{name}_{fold}.npy", pred.astype("float32"))
    result = dict(rmsle=rmsle(va[TARGET], pred), trees=int(model.best_iteration),
                  n_train=len(tr), n_val=len(va), seconds=round(time.monotonic()-started, 2),
                  hit_round_limit=bool(model.best_iteration == rounds))
    print(f"{name} fold {fold}: RMSLE={result['rmsle']:.6f}, trees={result['trees']}", flush=True)
    model.free_dataset()
    del tr, va, dtr, dva
    gc.collect()
    return result, model


def make_report(state, directory):
    winner = state["selected"]
    experiments = state["experiments"]
    lines = ["# Báo cáo tối ưu LightGBM của Thành", "",
             "Chỉ sử dụng LightGBM, bộ 57 đặc trưng hiện có; không trộn CatBoost/XGBoost/GRU.", "",
             "Chỉ số: RMSLE = RMSE trên log1p. Dữ liệu huấn luyện từ 2015-01-01.",
             "Sàng lọc trên B/C; kiểm chứng ứng viên tốt nhất trên D; đánh giá A sau khi chọn.",
             "A đã được xem trong các thử nghiệm trước, không phải holdout hoàn toàn độc lập.",
             "Early stopping sử dụng chính cửa sổ chấm điểm, nên các điểm vẫn có độ lạc quan.", "",
             "| Cấu hình | B | C | D | Trung bình B/C | Trung bình B/C/D | A |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, folds in experiments.items():
        vals = [f"{folds[f]['rmsle']:.6f}" if f in folds else "—" for f in "BCD"]
        bc = np.mean([folds[f]["rmsle"] for f in "BC"])
        bcd = f"{np.mean([folds[f]['rmsle'] for f in 'BCD']):.6f}" if "D" in folds else "—"
        a = f"{folds['A']['rmsle']:.6f}" if "A" in folds else "—"
        lines.append(f"| {name} | {' | '.join(vals)} | {bc:.6f} | {bcd} | {a} |")
    lines.extend(["", f"Cấu hình được chọn: **{winner}**.", "",
                  "Tham số và kết quả đầy đủ: `results.json`. Mô hình: `model.txt.model`.",
                  "Dự đoán để bàn giao: `val_pred_lgbm_tuned.npy`, `test_pred_lgbm_tuned.npy`.",
                  "Các dự đoán ở thang log1p; khóa series_id/date có trong các file keys.", "",
                  "## File cần giữ", "",
                  "- src/models/lgbm.py: huấn luyện và xuất dự đoán baseline/direct.",
                  "- src/models/lgbm_folds.py: đọc schema, chia fold, xuất bản f38.",
                  "- src/models/lgbm_tune.py: tái lập đợt tối ưu này.",
                  "- src/features/build_features.py và guided_features.py: định nghĩa bộ f38/guided.",
                  "- src/features/build_features_direct.py: dựng dữ liệu direct, giữ để thử nghiệm tiếp.",
                  "- data/processed/train_fe.parquet và test_fe.parquet: đầu vào 57 đặc trưng của đợt này.",
                  "- data/processed/train_clean.parquet và test_clean.parquet: đối chiếu khóa, nhãn, thứ tự.",
                  "- data/processed/zero_series.csv: quy tắc xử lý chuỗi toàn 0.",
                  "- data/processed_f38/* và *_fe_direct.parquet: cần cho các thử nghiệm f38/direct, không cần cho riêng lượt tune57.",
                  "- predictions/val và predictions/test: giữ dự đoán các thành viên để đội ensemble dùng.",
                  "", "## Có thể lưu trữ sau khi nghiệm thu, chưa xóa", "",
                  "- reports/folds_preds/: dự đoán quick cũ; không cần cho đợt tune mới, vẫn hữu ích để đối chiếu.",
                  "- reports/lgbm_folds_thu.json: thử nghiệm quick, không phải kết quả cuối.",
                  "- *_lgbm_reg63.npy: ứng viên cũ; không ghi đè hoặc xóa trước khi nhóm nghiệm thu.",
                  "- reports/backup_before_quick_*/: bản sao kết quả full trước khi chạy quick.",
                  "- src/models/folds_blend.py: chỉ cần khi trộn các biến thể; không bắt buộc cho một LGBM đơn.",
                  "", "Không xóa file của CatBoost/XGBoost/GRU/ensemble. Không thay đổi dữ liệu gốc.",
                  "Nguồn code sinh bộ 57 đặc trưng chưa được xác nhận trong đợt này; cần giữ Parquet hiện tại để tái lập.",
                  "", "## Giới hạn", "",
                  "Đây là một đợt sàng lọc hữu hạn 5 cấu hình, không phải chứng minh tối ưu toàn cục.",
                  "Điểm validation không bảo đảm điểm Kaggle. Không so điểm single-model với blend nhiều thuật toán."])
    (directory / "REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def run(proc_dir=PROC_DIR, out_dir=None, rounds=3000, trial_names=None):
    directory = Path(out_dir) if out_dir else ROOT / "reports" / "lgbm_optimization" / datetime.now().strftime("%Y%m%d_%H%M%S")
    directory.mkdir(parents=True, exist_ok=False)
    trial_names = list(trial_names or ("baseline", "decay365", "decay180", "decay730", "leaf31", "leaf63", "depth8", "reg_l1_l2", "lr03", "feature50", "feature90", "bagging60", "bagging95"))
    if "baseline" not in trial_names:
        raise ValueError("Include 'baseline' so the search has a same-run control")
    if len(trial_names) != len(set(trial_names)):
        raise ValueError("Trial names must be unique")
    unknown = sorted(set(trial_names) - set(TRIALS))
    if unknown:
        raise ValueError(f"Unknown trial(s): {unknown}")
    train, feats, cats = load_fold_data(proc_dir)
    if not {"roll_mean_28", "roll_mean_7", "lag_16"}.issubset(feats):
        raise ValueError("This experiment requires the current 57-feature schema")
    state = dict(status="running", proc_dir=str(Path(proc_dir).resolve()), features=feats,
                 categorical_features=cats, rounds=rounds, train_start="2015-01-01",
                 base_params=BASE_PARAMS, trials={name: TRIALS[name] for name in trial_names}, experiments={},
                 versions=dict(python=platform.python_version(), lightgbm=lgb.__version__,
                               numpy=np.__version__, pandas=pd.__version__))
    print(f"Results directory: {directory}", flush=True)
    for name in trial_names:
        config = TRIALS[name]
        state["experiments"][name] = {}
        for fold in "BC":
            result, model = fit_fold(train, feats, cats, config, fold, rounds, directory, name)
            state["experiments"][name][fold] = result
            del model
            save_json(directory / "results.json", state)
    score_bc = lambda name: np.mean([state["experiments"][name][f]["rmsle"] for f in "BC"])
    candidate = min(trial_names, key=score_bc)
    state["candidate_on_bc"] = candidate
    for name in dict.fromkeys(["baseline", candidate]):
        result, model = fit_fold(train, feats, cats, TRIALS[name], "D", rounds, directory, name)
        state["experiments"][name]["D"] = result
        del model
        save_json(directory / "results.json", state)
    score_bcd = lambda name: np.mean([state["experiments"][name][f]["rmsle"] for f in "BCD"])
    selected = min(dict.fromkeys(["baseline", candidate]), key=score_bcd)
    state["selected"] = selected
    for name in dict.fromkeys(["baseline", selected]):
        result, model = fit_fold(train, feats, cats, TRIALS[name], "A", rounds, directory, name)
        state["experiments"][name]["A"] = result
        del model
        save_json(directory / "results.json", state)

    config = TRIALS[selected]
    ok = train[TARGET].notna() & train["date"].ge(pd.Timestamp("2015-01-01"))
    if "is_closed" in train:
        ok &= train["is_closed"].eq(0)
    full = train.loc[ok]
    labels, _ = labels_and_offset(full, config)
    final_rounds = max(50, round(state["experiments"][selected]["A"]["trees"] * 1.05))
    final_data = lgb.Dataset(full[feats], label=labels, categorical_feature=cats,
                             weight=train_weights(full, config, full["date"].max()+pd.Timedelta(days=1)))
    print(f"Refitting selected={selected}, rounds={final_rounds}", flush=True)
    model = lgb.train(actual_params(config), final_data, num_boost_round=final_rounds)
    model.save_model(str(directory / "model.txt.model"))
    test = pd.read_parquet(Path(proc_dir) / "test_fe.parquet")
    for c in cats:
        if test[c].isna().any():
            raise ValueError(f"Missing test categories: {c}")
        test[c] = pd.Categorical(test[c], categories=train[c].cat.categories)
        if test[c].isna().any():
            raise ValueError(f"Unseen test categories: {c}")
    clean_test = pd.read_parquet(PROC_DIR / "test_clean.parquet", columns=["id", "series_id", "date"])
    pd.testing.assert_frame_equal(test[["id", "series_id", "date"]].reset_index(drop=True),
                                  clean_test.reset_index(drop=True), check_dtype=False)
    _, offset = labels_and_offset(test.assign(**{TARGET: 0.0}), config)
    pred_test = np.maximum(model.predict(test[feats]) + offset, 0)
    zero_file = PROC_DIR / "zero_series.csv"
    if zero_file.exists():
        zero = pd.read_csv(zero_file)
        zero_ids = set(zero.loc[zero["kind"].eq("all_zero"), "series_id"])
        pred_test[test["series_id"].isin(zero_ids).to_numpy()] = 0
    pred_val = np.load(directory / f"{selected}_A.npy")
    clean_train = pd.read_parquet(PROC_DIR / "train_clean.parquet", columns=["series_id", "date", "is_val"])
    clean_val = clean_train.loc[clean_train.is_val.eq(1)].sort_values(["series_id", "date"])
    pd.testing.assert_frame_equal(pd.read_parquet(directory / "keys_A.parquet"),
                                  clean_val[["series_id", "date"]].reset_index(drop=True), check_dtype=False)
    assert len(pred_test) == len(clean_test) and np.isfinite(pred_test).all()
    assert len(pred_val) == len(clean_val) and np.isfinite(pred_val).all()
    np.save(directory / "val_pred_lgbm_tuned.npy", pred_val)
    np.save(directory / "test_pred_lgbm_tuned.npy", pred_test.astype("float32"))
    test[["id", "series_id", "date"]].to_parquet(directory / "keys_test.parquet", index=False)
    state.update(status="complete", refit_rounds=final_rounds,
                 export=dict(val_rows=len(pred_val), test_rows=len(pred_test), scale="log1p",
                             postprocess="all_zero series only"))
    save_json(directory / "results.json", state)
    make_report(state, directory)
    print(f"COMPLETE {directory}", flush=True)
    print(json.dumps({"selected": selected, "dev_mean": float(score_bcd(selected)),
                      "baseline_dev_mean": float(score_bcd('baseline')),
                      "val_a": state['experiments'][selected]['A']['rmsle']}, indent=2), flush=True)
    return directory


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proc-dir", type=Path, default=PROC_DIR)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--rounds", type=int, default=3000)
    parser.add_argument("--trials", nargs="+", choices=sorted(TRIALS),
                        default=["baseline", "decay365", "decay180", "decay730", "leaf31", "leaf63", "depth8", "reg_l1_l2", "lr03", "feature50", "feature90", "bagging60", "bagging95"],
                        help="Trial set; baseline is required as a control")
    args = parser.parse_args()
    run(args.proc_dir, args.out_dir, args.rounds, args.trials)
