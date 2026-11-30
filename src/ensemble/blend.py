"""
T13 - Ensembling (Chiến lược Blending 2 tầng: Non-DL Trees + DL GRU)
Owner : An Đức Minh Trí (24021645) & Nguyễn Mạnh Kiên (24021541) & Doãn Duy Lợi (24021549)

Chiến lược theo Mục 2.3 đề tài:
  • Tham chiếu cũ (giữ để so sánh): trung bình đều 3 cây -> z_Tree, rồi alpha·GRU + (1-alpha)·z_Tree.
  • Mặc định mới: tối ưu trọng số mọi nguồn dự báo có sẵn bằng scipy.optimize.minimize (SLSQP,
    w >= 0, tổng w = 1), giữ GRU >= --min-gru (mặc định 0.5, chống Validation Overfit của cây),
    rồi CO trọng số về trung bình đều (--shrink) vì trọng số được fit trên chính fold A.
    Điểm của trọng số đã co vẫn được tính trên fold A nên vẫn hơi lạc quan.

Nguồn (thang log1p; val theo thứ tự train_fe[is_val==1], test theo thứ tự test_fe):
    lgbm        val_pred_lgbm.npy / test_pred_lgbm.npy                 (T06, Thành)
    lgbm_direct val_pred_lgbm_direct.npy / test_pred_lgbm_direct.npy   (T11, Thành)
    lgbm_f38    val_pred_lgbm_f38.npy / test_pred_lgbm_f38.npy         (T11, Thành)
    catboost    val_pred_catboost_v2.npy / test_pred_catboost_v2.npy   (T11, Trí; thiếu v2 -> v1)
    xgb         xgb_val.npy / xgb_test.npy        (XGBoost guided, mô hình XGBoost đã chọn)
    xgb_direct  val_pred_xgb_direct.npy / test_pred_xgb_direct.npy     (XGBoost đa horizon)
    gru         val_pred_gru.npy / test_pred_gru.npy                   (T12, Lợi; (1782,16) hoặc phẳng)
Mỗi nguồn lấy cặp file đầu tiên có đủ val + test. Nguồn chỉ có val vẫn được in điểm fold A
nhưng không vào blend (không có dự báo test).

    python -m src.ensemble.blend                    # tối ưu + co 50%, GRU >= 0.5
    python -m src.ensemble.blend --min-gru 0 --shrink 0.3
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
PROC_DIR  = ROOT / "data" / "processed"
PRED_VAL  = ROOT / "predictions" / "val"
PRED_TEST = ROOT / "predictions" / "test"
SUB_DIR   = ROOT / "submissions"

# name -> danh sách (val, test) theo thứ tự ưu tiên; cặp đầu tiên có đủ hai file được dùng.
SOURCES = {
    "lgbm": [("val_pred_lgbm.npy", "test_pred_lgbm.npy")],
    "lgbm_direct": [("val_pred_lgbm_direct.npy", "test_pred_lgbm_direct.npy")],
    "lgbm_f38": [("val_pred_lgbm_f38.npy", "test_pred_lgbm_f38.npy")],
    "catboost": [("val_pred_catboost_v2.npy", "test_pred_catboost_v2.npy"),
                 ("val_pred_catboost.npy", "test_pred_catboost.npy")],
    "xgb": [("xgb_val.npy", "xgb_test.npy")],
    "xgb_direct": [("val_pred_xgb_direct.npy", "test_pred_xgb_direct.npy")],
    "gru": [("val_pred_gru.npy", "test_pred_gru.npy")],
}
TREES = ("lgbm", "catboost", "xgb")  # sơ đồ cũ (3 cây đều) chỉ để so sánh
N_VAL, N_TEST = 27664, 28512


def calc_rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def ensure_gru_validation_array(y_true_len: int = N_VAL) -> np.ndarray:
    val_path = PRED_VAL / "val_pred_gru.npy"
    if val_path.exists():
        arr = np.load(val_path)
        if arr.size == y_true_len:
            return arr.reshape(-1)

    import torch
    from src.dl_gru.dataset import build_dataloaders
    from src.dl_gru.model_train import GlobalMultiHorizonGRU, load_checkpoint, predict, apply_postprocessing

    _, val_loader, _, cat_maps, dynamic_cols = build_dataloaders()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GlobalMultiHorizonGRU(
        n_dynamic=len(dynamic_cols), horizon=16,
        n_stores=len(cat_maps["store_nbr"]),
        n_families=len(cat_maps["family"]),
        n_clusters=len(cat_maps["cluster"])
    )
    model = load_checkpoint(model, device=device)
    val_preds = predict(model, val_loader, device)
    val_preds = apply_postprocessing(val_preds, PROC_DIR / "zero_series.csv")
    val_preds_flat = val_preds.reshape(-1)
    np.save(val_path, val_preds_flat)
    return val_preds_flat


def _load_array(path, size, name):
    arr = np.load(path).reshape(-1).astype("float64")  # GRU lưu (1782, 16): chuỗi rồi ngày
    if arr.size != size:
        raise ValueError(f"{name}: {Path(path).name} có {arr.size} phần tử, kỳ vọng {size}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name}: {Path(path).name} có giá trị không hữu hạn")
    return arr


def load_sources(val_dir=PRED_VAL, test_dir=PRED_TEST, gru_fallback=True, sources=None):
    """Trả về (blendable, val_only, used_files).

    blendable: {name: (val, test)} cho nguồn có đủ hai file; val_only: {name: val} cho nguồn chỉ
    có file val (chấm điểm được nhưng không blend được); used_files: {name: (val_file, test_file)}.
    """
    out, val_only, used = {}, {}, {}
    for name, candidates in (sources or SOURCES).items():
        for vf, tf in candidates:
            vp, tp = Path(val_dir) / vf, Path(test_dir) / tf
            if name == "gru" and gru_fallback and tp.exists() and not vp.exists():
                out[name] = (ensure_gru_validation_array(), _load_array(tp, N_TEST, name))
            elif vp.exists() and tp.exists():
                out[name] = (_load_array(vp, N_VAL, name), _load_array(tp, N_TEST, name))
            else:
                continue
            used[name] = (vf, tf)
            break
        else:
            vf = next((vf for vf, _ in candidates if (Path(val_dir) / vf).exists()), None)
            if vf is not None:
                val_only[name] = _load_array(Path(val_dir) / vf, N_VAL, name)
                used[name] = (vf, None)
    return out, val_only, used


def optimize_weights(preds: np.ndarray, y: np.ndarray, lower=None) -> np.ndarray:
    """SLSQP: min RMSE(preds.T @ w, y) với w >= lower, tổng w = 1. preds: (n_models, n_rows)."""
    k = preds.shape[0]
    lower = np.zeros(k) if lower is None else np.asarray(lower, dtype="float64")
    if lower.sum() > 1 + 1e-9:
        raise ValueError("Tổng cận dưới của trọng số vượt quá 1")
    res = minimize(lambda w: np.mean((w @ preds - y) ** 2), np.full(k, 1 / k),
                   method="SLSQP", bounds=[(lo, 1.0) for lo in lower],
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
    if not res.success:
        raise RuntimeError(f"SLSQP không hội tụ: {res.message}")
    return np.clip(res.x, 0, None) / np.clip(res.x, 0, None).sum()


def shrink_weights(w: np.ndarray, lam: float, lower=None) -> np.ndarray:
    """Co về trung bình đều, giữ cận dưới (vd GRU >= 0.5) nếu có."""
    k = len(w)
    lower = np.zeros(k) if lower is None else np.asarray(lower, dtype="float64")
    free = 1 - lower.sum()
    prior = lower + free / k
    return (1 - lam) * w + lam * prior


def run(min_gru=0.5, shrink=0.5, write_submission=True, val_dir=PRED_VAL, test_dir=PRED_TEST,
        proc_dir=PROC_DIR):
    val_df = pd.read_parquet(Path(proc_dir) / "train_clean.parquet",
                             columns=["series_id", "date", "sales_log1p", "is_val"])
    val_df = val_df[val_df["is_val"] == 1].sort_values(["series_id", "date"]).reset_index(drop=True)
    y = val_df["sales_log1p"].to_numpy(dtype="float64")
    ok = np.isfinite(y)
    src, val_only, used = load_sources(val_dir, test_dir)
    if not src:
        raise FileNotFoundError("Không có nguồn dự báo nào trong predictions/val và predictions/test")
    names = list(src)
    V = np.stack([np.clip(src[n][0], 0, None) for n in names])
    T = np.stack([np.clip(src[n][1], 0, None) for n in names])

    print("── RMSLE fold A từng nguồn ──")
    for n, v in zip(names, V):
        print(f"  {n:<11}: {calc_rmsle(y[ok], v[ok]):.5f}   ({used[n][0]})")
    for n, v in val_only.items():
        print(f"  {n:<11}: {calc_rmsle(y[ok], np.clip(v, 0, None)[ok]):.5f}   "
              f"({used[n][0]}) -- THIẾU file test, không đưa vào blend")
    if len(names) > 1:
        print("── Tương quan sai số (fold A) ──")
        err = pd.DataFrame((V[:, ok] - y[ok]).T, columns=names)
        print(err.corr().round(3).to_string())

    if all(n in names for n in (*TREES, "gru")):  # sơ đồ cũ để so sánh
        tree = np.mean([V[names.index(n)] for n in TREES], axis=0)
        old = 0.6 * V[names.index("gru")] + 0.4 * tree
        print(f"  sơ đồ cũ (3 cây đều, GRU 60%): {calc_rmsle(y[ok], old[ok]):.5f}")

    lower = np.array([min_gru if n == "gru" else 0.0 for n in names])
    w_opt = optimize_weights(V[:, ok], y[ok], lower)
    w = shrink_weights(w_opt, shrink, lower)
    fmt = lambda ws: ", ".join(f"{n}={x:.3f}" for n, x in zip(names, ws))
    print(f"── Trọng số tối ưu : {fmt(w_opt)} -> {calc_rmsle(y[ok], (w_opt @ V)[ok]):.5f}")
    print(f"── Sau khi co {shrink:.0%} : {fmt(w)} -> {calc_rmsle(y[ok], (w @ V)[ok]):.5f}")

    val_blend, test_blend = (w @ V).astype("float32"), (w @ T).astype("float32")
    np.save(Path(val_dir) / "val_pred_blend.npy", val_blend)
    np.save(Path(test_dir) / "test_pred_blend.npy", test_blend)
    if write_submission:
        from src.postprocess.make_submission import run as make_sub
        SUB_DIR.mkdir(parents=True, exist_ok=True)
        make_sub(pred_path=Path(test_dir) / "test_pred_blend.npy",
                 out_path=SUB_DIR / "submission_final.csv", zero_tail=True)
    return dict(zip(names, w))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--min-gru", type=float, default=0.5,
                   help="cận dưới trọng số GRU (bỏ qua nếu không có GRU)")
    p.add_argument("--shrink", type=float, default=0.5, help="mức co về trung bình đều, 0..1")
    p.add_argument("--no-submission", action="store_true")
    a = p.parse_args()
    if not 0 <= a.shrink <= 1 or not 0 <= a.min_gru <= 1:
        p.error("--shrink và --min-gru phải trong [0, 1]")
    run(a.min_gru, a.shrink, not a.no_submission)
