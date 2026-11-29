"""Đánh giá LightGBM trên 4 cửa sổ 16 ngày (giống xgboost_guided.py) để so sánh cấu hình công bằng hơn.

Một cửa sổ 16 ngày rất nhiễu (±0.01), nên mọi thay đổi đều nên được đo trên nhiều cửa sổ:
    A: 2017-07-31 .. 08-15 (Validation hiện tại)
    B: 2017-07-15 .. 07-30
    C: 2017-06-29 .. 07-14
    D: 2016-07-31 .. 08-15 (cùng mùa năm ngoái)

Chạy từ thư mục gốc repo:
    python -m src.models.lgbm_folds --tag base                       # cấu hình mặc định
    python -m src.models.lgbm_folds --feature-set base --tag f38     # chỉ 38 đặc trưng gốc
    python -m src.models.lgbm_folds --drop oil oil_roll7 oil_ma7 oil_ma14 --tag no_oil
    python -m src.models.lgbm_folds --train-start 2016-01-01 --tag from2016
    python -m src.models.lgbm_folds --quick --tag thu                # lr 0.1, chạy nhanh
    python -m src.models.lgbm_folds --export --proc-dir data/processed_f38 --feature-set base --tag f38   # xuất val/test cho bước gộp

Mỗi cửa sổ: huấn luyện trên các dòng có ngày < ngày bắt đầu cửa sổ, early stopping + chấm trên chính cửa sổ đó
(giống xgboost_guided, nên điểm hơi lạc quan nhưng công bằng giữa các cấu hình). In bảng điểm từng cửa sổ và trung bình,
lưu reports/lgbm_folds_<tag>.json. So sánh các cấu hình bằng TRUNG BÌNH 4 cửa sổ, và coi chênh lệch dưới ~0.003 là hoà.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features.build_features import (
    BASE_FEATURES, CAT_FEATURES, PROC_DIR, ROOT, TARGET,
)

FOLDS = {"A": "2017-07-31", "B": "2017-07-15", "C": "2017-06-29", "D": "2016-07-31"}
HORIZON = 16
REPORT_DIR = ROOT / "reports"


def load_fold_data(proc_dir=PROC_DIR, feature_set="all", drop=()):
    """Read the feature schema on disk; keep original base features explicit."""
    import pyarrow.parquet as pq
    meta = {"id", "series_id", "date", "origin", "sales", "sales_log1p", "is_val", "is_closed", "is_zero_series"}
    proc_dir = Path(proc_dir)
    train = pd.read_parquet(proc_dir / "train_fe.parquet")
    available = [c for c in train.columns if c not in meta]
    test_features = set(pq.read_schema(proc_dir / "test_fe.parquet").names) - meta
    if set(available) != test_features:
        raise ValueError("train_fe and test_fe have different feature columns")
    feats = available if feature_set == "all" else list(BASE_FEATURES)
    missing = sorted(set(feats) - set(available))
    if missing:
        raise ValueError(f"Missing base features: {missing}. Use --proc-dir data/processed_f38 for the original 38 features, or --feature-set all for the current schema.")
    unknown = sorted(set(drop) - set(feats))
    if unknown:
        print(f"[drop] Columns absent from this schema, skipped: {unknown}")
    feats = [c for c in feats if c not in set(drop)]
    if not feats:
        raise ValueError("No features remain after --drop")
    cats = [c for c in feats if c in {*CAT_FEATURES, "type"} or isinstance(train[c].dtype, pd.CategoricalDtype)]
    for c in cats:
        train[c] = train[c].astype("category")
    return train, feats, cats


def split_fold(train: pd.DataFrame, start, train_start=None, horizon: int = HORIZON):
    """Trả về (dòng huấn luyện, dòng chấm điểm) cho cửa sổ bắt đầu ở `start`."""
    start = pd.Timestamp(start)
    end = start + pd.Timedelta(days=horizon)
    ok = train[TARGET].notna()
    if "is_closed" in train.columns:
        ok &= train["is_closed"] == 0
    tr_mask = ok & (train["date"] < start)
    if train_start is not None:
        tr_mask &= train["date"] >= pd.Timestamp(train_start)
    va = train[ok & (train["date"] >= start) & (train["date"] < end)]
    tr = train[tr_mask]
    if tr.empty or va["date"].nunique() != horizon:
        raise ValueError(f"Cửa sổ {start.date()} không đủ dữ liệu ({va['date'].nunique()} ngày chấm điểm)")
    return tr, va


def rmsle(y_log, p_log) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_log, "float64") - np.asarray(p_log, "float64")) ** 2)))


def export_preds(train, test, feats, cats, params, tag, train_start="2015-01-01", n_estimators=3000, pred_dir=None):
    """Xuất dự đoán val và test (thang log1p) của một cấu hình, theo quy ước của nhóm:
      - Cửa sổ A (2017-07-31..08-15): huấn luyện trên dữ liệu trước đó, early stopping -> val_pred_lgbm_<tag>.npy
      - Huấn luyện lại trên TOÀN BỘ dữ liệu (cả cửa sổ A) với số cây = best * 1.05 -> test_pred_lgbm_<tag>.npy
    Tên file luôn có hậu tố _<tag> nên không bao giờ ghi đè val_pred_lgbm.npy / test_pred_lgbm.npy hiện có."""
    pred_dir = Path(pred_dir) if pred_dir is not None else ROOT / "predictions"
    (pred_dir / "val").mkdir(parents=True, exist_ok=True)
    (pred_dir / "test").mkdir(parents=True, exist_ok=True)

    tr, va = split_fold(train, FOLDS["A"], train_start)
    va = va.sort_values(["series_id", "date"])
    if "is_val" in train.columns and len(va) != int((train["is_val"] == 1).sum()):
        raise ValueError("Cửa sổ A không khớp với các dòng is_val == 1 của train_fe")
    missing = sorted(set(feats) - set(test.columns))
    if missing:
        raise ValueError(f"test_fe thiếu cột {missing}")
    test = test.copy()
    for c in cats:    # cùng bảng mã danh mục với train
        test[c] = pd.Categorical(test[c], categories=train[c].cat.categories)
        if test[c].isna().any():
            raise ValueError(f"test_fe có giá trị của {c} không xuất hiện trong train_fe")
    order = np.lexsort((test["date"].to_numpy(), test["series_id"].to_numpy()))
    if not (order == np.arange(len(test))).all():
        raise ValueError("test_fe chưa sắp theo (series_id, date)")

    d_tr = lgb.Dataset(tr[feats], tr[TARGET], categorical_feature=cats, free_raw_data=False)
    d_va = lgb.Dataset(va[feats], va[TARGET], reference=d_tr)
    model = lgb.train(params, d_tr, num_boost_round=n_estimators, valid_sets=[d_va],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
    best = int(model.best_iteration)
    val_pred = np.clip(model.predict(va[feats], num_iteration=best), 0, None).astype("float32")
    print(f">>> '{tag}': Validation RMSLE (cửa sổ A) = {rmsle(va[TARGET], val_pred):.5f}, {best} cây", flush=True)

    ok = train[TARGET].notna()
    if "is_closed" in train.columns:
        ok &= train["is_closed"] == 0
    if train_start is not None:
        ok &= train["date"] >= pd.Timestamp(train_start)
    full = train[ok]
    final = lgb.train(params, lgb.Dataset(full[feats], full[TARGET], categorical_feature=cats),
                      num_boost_round=max(50, int(round(best * 1.05))))
    test_pred = np.clip(final.predict(test[feats]), 0, None).astype("float32")
    if "is_zero_series" in test.columns:   # chuỗi toàn 0 luôn dự báo 0
        test_pred[test["is_zero_series"].astype(bool).to_numpy()] = 0.0
    if not (np.isfinite(val_pred).all() and np.isfinite(test_pred).all()):
        raise ValueError("Dự đoán có NaN/inf")

    vp, tp = pred_dir / "val" / f"val_pred_lgbm_{tag}.npy", pred_dir / "test" / f"test_pred_lgbm_{tag}.npy"
    np.save(vp, val_pred)
    np.save(tp, test_pred)
    print(f"Đã lưu {vp.name} {val_pred.shape} và {tp.name} {test_pred.shape}")
    return val_pred, test_pred


def run(feature_set="all", drop=(), train_start="2015-01-01", learning_rate=0.05, n_estimators=3000,
        num_leaves=127, seed=42, restrict_leads=False, tag="base", folds=tuple(FOLDS), save_preds=False, proc_dir=PROC_DIR):
    train, feats, cats = load_fold_data(proc_dir, feature_set, drop)
    leads = None
    if restrict_leads:
        from src.features.guided_features import restrict_promo_leads as leads

    params = dict(objective="regression", metric="rmse", learning_rate=learning_rate, num_leaves=num_leaves,
                  min_data_in_leaf=100, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
                  lambda_l2=1.0, max_bin=255, seed=seed, n_jobs=-1, verbose=-1)
    print(f"cấu hình '{tag}': {len(feats)} đặc trưng ({feature_set}, bỏ {list(drop)}), huấn luyện từ {train_start}")

    results = {}
    for name in folds:
        t0 = time.time()
        tr, va = split_fold(train, FOLDS[name], train_start)
        print(f"Fold {name}: training on {len(tr):,} rows", flush=True)
        if leads is not None:
            va = leads(va)
        d_tr = lgb.Dataset(tr[feats], tr[TARGET], categorical_feature=cats, free_raw_data=False)
        d_va = lgb.Dataset(va[feats], va[TARGET], reference=d_tr)
        model = lgb.train(params, d_tr, num_boost_round=n_estimators, valid_sets=[d_va],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
        best = int(model.best_iteration)
        pred = np.clip(model.predict(va[feats], num_iteration=best), 0, None)
        if save_preds:   # lưu dự đoán từng cửa sổ để thử trộn các cấu hình bằng folds_blend.py
            pdir = REPORT_DIR / "folds_preds"
            pdir.mkdir(parents=True, exist_ok=True)
            va[["series_id", "date"]].reset_index(drop=True).to_parquet(pdir / f"{tag}_{name}_keys.parquet", index=False)
            np.save(pdir / f"{tag}_{name}_y.npy", va[TARGET].to_numpy("float32"))
            np.save(pdir / f"{tag}_{name}.npy", pred.astype("float32"))
            np.save(pdir / f"y_{name}.npy", va[TARGET].to_numpy("float32"))
        results[name] = {"rmsle": rmsle(va[TARGET], pred), "trees": best, "n_train": len(tr),
                         "minutes": round((time.time() - t0) / 60, 1)}
        print(f"  cửa sổ {name} ({FOLDS[name]}): RMSLE {results[name]['rmsle']:.5f} | {best} cây | "
              f"{len(tr):,} dòng | {results[name]['minutes']} phút", flush=True)
        del d_tr, d_va, model, tr, va

    mean = float(np.mean([r["rmsle"] for r in results.values()]))
    print(f"\n>>> '{tag}': TRUNG BÌNH {len(results)} cửa sổ = {mean:.5f}")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORT_DIR / f"lgbm_folds_{tag}.json"
    out.write_text(json.dumps({"tag": tag, "mean_rmsle": mean, "folds": results, "n_features": len(feats),
                               "features": feats, "proc_dir": str(Path(proc_dir).resolve()), "feature_set": feature_set,
                               "drop": list(drop), "train_start": train_start, "params": params},
                              indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Đã lưu {out}")
    return mean


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--feature-set", choices=("all", "base"), default="all")
    p.add_argument("--drop", nargs="*", default=[], help="Các đặc trưng cần bỏ, vd oil oil_roll7")
    p.add_argument("--train-start", default="2015-01-01")
    p.add_argument("--learning-rate", type=float, default=0.05)
    p.add_argument("--n-estimators", type=int, default=3000)
    p.add_argument("--num-leaves", type=int, default=127)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--restrict-leads", action="store_true",
                   help="Áp restrict_promo_leads cho cửa sổ chấm điểm (nếu dùng nhóm đặc trưng guided)")
    p.add_argument("--folds", nargs="+", default=list(FOLDS), choices=list(FOLDS))
    p.add_argument("--tag", default="base")
    p.add_argument("--proc-dir", type=Path, default=PROC_DIR)
    p.add_argument("--save-preds", action="store_true", help="Lưu dự đoán từng cửa sổ vào reports/folds_preds/")
    p.add_argument("--export", action="store_true",
                   help="Xuất val_pred_lgbm_<tag>.npy và test_pred_lgbm_<tag>.npy (thay vì chấm 4 cửa sổ)")
    p.add_argument("--quick", action="store_true", help="lr 0.1, tối đa 400 cây, 63 lá")
    a = p.parse_args()
    if a.quick:
        a.learning_rate, a.n_estimators, a.num_leaves = 0.1, 400, 63
    if a.export:
        train, feats, cats = load_fold_data(a.proc_dir, a.feature_set, a.drop)
        test = pd.read_parquet(Path(a.proc_dir) / "test_fe.parquet")
        params = dict(objective="regression", metric="rmse", learning_rate=a.learning_rate, num_leaves=a.num_leaves,
                      min_data_in_leaf=100, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
                      lambda_l2=1.0, max_bin=255, seed=a.seed, n_jobs=-1, verbose=-1)
        print(f"xuất dự đoán '{a.tag}': {len(feats)} đặc trưng, từ {a.train_start}")
        export_preds(train, test, feats, cats, params, a.tag, a.train_start, a.n_estimators)
    else:
        run(a.feature_set, a.drop, a.train_start, a.learning_rate, a.n_estimators, a.num_leaves, a.seed,
            a.restrict_leads, a.tag, tuple(a.folds), a.save_preds, a.proc_dir)