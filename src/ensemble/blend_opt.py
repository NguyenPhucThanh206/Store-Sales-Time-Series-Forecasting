"""Blending 2 tầng: (LightGBM, CatBoost, XGBoost) -> GBDT; rồi (GBDT, GRU) -> kết quả cuối.

Chạy từ thư mục gốc repo:
    python -m src.ensemble.blend_opt
    python -m src.ensemble.blend_opt --equal          # không dùng Validation, chia đều trọng số

Đọc    : predictions/val/val_pred_<model>.npy, predictions/test/test_pred_<model>.npy  (thang log1p)
Ghi    : predictions/val/val_pred_blend.npy, predictions/test/test_pred_blend.npy
Sau đó : python -m src.postprocess.make_submission --pred predictions/test/test_pred_blend.npy
                                                    --out submissions/submission_final.csv

Trọng số tìm bằng lưới trên 16 ngày Validation. Vì Validation ngắn và nhiễu nên trọng số tối ưu
được kéo (shrink) một phần về trọng số đều để tránh quá khớp (--shrink, mặc định 0.5).

Quy ước thứ tự dòng:
  val  : các dòng is_val == 1 của train_clean, sắp theo (series_id, date)  -> 27.664 phần tử
  test : các dòng của test_clean, sắp theo (series_id, date)               -> 28.512 phần tử
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROC_DIR = ROOT / "data" / "processed"
PRED_DIR = ROOT / "predictions"

GBDT = ["lgbm", "catboost", "xgboost"]
ALL = GBDT + ["gru"]
ALIASES = {"xgboost": ["xgboost", "xgb"], "lgbm": ["lgbm", "lightgbm"], "catboost": ["catboost", "cat"],
           "gru": ["gru", "dl_gru"]}


def rmsle(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, "float64") - np.asarray(p, "float64")) ** 2)))


def _find(pred_dir: Path, split: str, name: str):
    for a in ALIASES[name]:
        for fn in (f"{split}_pred_{a}.npy", f"{a}_{split}.npy", f"{split}_{a}.npy"):
            p = pred_dir / split / fn
            if p.exists():
                return p
    return None


def _weight_grid(k: int, step: float = 0.05):
    n = int(round(1 / step))
    for c in itertools.product(range(n + 1), repeat=k - 1):
        if sum(c) <= n:
            yield np.array(list(c) + [n - sum(c)], dtype="float64") / n


def best_weights(preds, y, step=0.05, shrink=0.5):
    """Lưới trọng số không âm, tổng = 1, tối thiểu RMSLE; kéo `shrink` phần về trọng số đều."""
    k = len(preds)
    if k == 1:
        return np.array([1.0])
    P = np.stack([np.asarray(p, "float64") for p in preds])
    best, best_w = np.inf, None
    for w in _weight_grid(k, step):
        s = rmsle(y, w @ P)
        if s < best:
            best, best_w = s, w
    return (1 - shrink) * best_w + shrink * np.full(k, 1.0 / k)


def blend(val, test, y_val, shrink=0.5, equal=False):
    """val/test: dict tên -> mảng dự đoán (log1p). Trả về (val_blend, test_blend, báo cáo)."""
    gb = [m for m in GBDT if m in test]
    if not gb:
        raise ValueError("Không có mô hình GBDT nào")
    use_gru = "gru" in test
    info = {}

    def mix(group, d, w):
        return sum(wi * d[m] for wi, m in zip(w, group))

    if equal:
        w1 = np.full(len(gb), 1 / len(gb))
    else:
        w1 = best_weights([val[m] for m in gb], y_val, shrink=shrink)
    info["tầng 1"] = dict(zip(gb, w1.round(3)))
    v_gb, t_gb = mix(gb, val, w1) if not equal else None, mix(gb, test, w1)

    if use_gru:
        if equal:
            w2 = np.array([0.5, 0.5])
        else:
            w2 = best_weights([v_gb, val["gru"]], y_val, shrink=shrink)
        info["tầng 2 (GBDT, GRU)"] = w2.round(3).tolist()
        v_fin = None if equal else w2[0] * v_gb + w2[1] * val["gru"]
        t_fin = w2[0] * t_gb + w2[1] * test["gru"]
    else:
        v_fin, t_fin = v_gb, t_gb
    return v_fin, np.clip(t_fin, 0, None), info


def _align_val(arr, n_val, kept_series, n_series_all, horizon=16, hole_sid=None):
    """Đưa file val về đúng n_val phần tử theo (series_id, date).

    Chấp nhận: (1) đủ n_val; (2) đủ 1.782 chuỗi; (3) thiếu đúng MỘT chuỗi (n_val - 16 phần tử), thường là
    chuỗi quá ngắn mà mô hình dùng cửa sổ lùi (như GRU) bỏ đi. Trường hợp (3) chèn NaN vào chỗ thiếu,
    run() sẽ điền bằng trung bình các mô hình khác.
    """
    arr = np.asarray(arr)
    if arr.shape == (n_val,):
        return arr
    if arr.shape == (n_series_all * horizon,):
        return arr.reshape(n_series_all, horizon)[kept_series].ravel()
    if arr.shape == (n_val - horizon,) and hole_sid is not None:
        pos = int(np.searchsorted(kept_series, hole_sid))
        keep = np.ones(n_val, dtype=bool)
        keep[pos * horizon:(pos + 1) * horizon] = False
        out = np.full(n_val, np.nan)
        out[keep] = arr
        return out
    raise ValueError(f"val có {arr.shape}, kỳ vọng ({n_val},) hoặc ({n_series_all * horizon},)")


def run(pred_dir=PRED_DIR, proc_dir=PROC_DIR, shrink=0.5, equal=False, models=ALL):
    pred_dir, proc_dir = Path(pred_dir), Path(proc_dir)
    train = pd.read_parquet(proc_dir / "train_clean.parquet", columns=["series_id", "date", "is_val", "sales_log1p"])
    va = train[train["is_val"] == 1].sort_values(["series_id", "date"])
    y_val = va["sales_log1p"].to_numpy()
    kept = np.sort(va["series_id"].unique())
    test_clean = pd.read_parquet(proc_dir / "test_clean.parquet", columns=["series_id"])
    n_test, n_all = len(test_clean), test_clean["series_id"].nunique()
    cnt = train.groupby("series_id").size()
    hole_sid = int(cnt.loc[kept].idxmin())   # chuỗi có ít lịch sử nhất, hay bị mô hình dùng cửa sổ lùi bỏ

    val, test = {}, {}
    for m in models:
        tp, vp = _find(pred_dir, "test", m), _find(pred_dir, "val", m)
        if tp is None:
            print(f"[bỏ qua] {m}: không thấy file test")
            continue
        t = np.load(tp).astype("float64").ravel()
        if t.shape != (n_test,):
            raise ValueError(f"{tp.name}: có {t.shape}, kỳ vọng ({n_test},), thứ tự theo test_clean")
        if t.max() > 15:
            print(f"[cảnh báo] {m}: giá trị lớn nhất {t.max():.1f}, có thể chưa ở thang log1p?")
        test[m] = t
        if vp is not None:
            raw = np.load(vp).astype("float64").ravel()
            val[m] = _align_val(raw, len(y_val), kept, n_all, hole_sid=hole_sid)
            if np.isnan(val[m]).any():
                print(f"[lưu ý] val của {m} thiếu chuỗi series_id={hole_sid} (16 dòng): sẽ điền bằng trung bình mô hình khác")
        elif not equal:
            raise FileNotFoundError(f"Thiếu val_pred của {m}. Thêm file, hoặc chạy với --equal.")

    for m in list(val):                              # điền chỗ thiếu bằng trung bình các mô hình còn lại
        hole = np.isnan(val[m])
        if hole.any():
            others = [val[o] for o in val if o != m and not np.isnan(val[o][hole]).any()]
            val[m] = np.where(hole, np.mean([o for o in others], axis=0) if others else np.nanmean(val[m]), val[m])

    print(f"\nMô hình dùng: {list(test)}")
    if val:
        print("RMSLE Validation từng mô hình:")
        for m, v in val.items():
            s = rmsle(y_val, np.clip(v, 0, None))
            flag = "   <-- bất thường, kiểm tra thứ tự dòng/thang log1p" if s > 0.6 else ""
            print(f"  {m:9s} {s:.5f}{flag}")
        print("Tương quan giữa các dự đoán val:\n", pd.DataFrame(val).corr().round(3).to_string())

    v_fin, t_fin, info = blend(val, test, y_val, shrink, equal)
    print("\nTrọng số:", info)
    if v_fin is not None:
        print(f">>> BLEND RMSLE Validation = {rmsle(y_val, np.clip(v_fin, 0, None)):.5f}")
        (pred_dir / "val").mkdir(parents=True, exist_ok=True)
        np.save(pred_dir / "val" / "val_pred_blend.npy", np.clip(v_fin, 0, None).astype("float32"))
    (pred_dir / "test").mkdir(parents=True, exist_ok=True)
    np.save(pred_dir / "test" / "test_pred_blend.npy", t_fin.astype("float32"))
    print(f"Đã lưu test_pred_blend.npy {t_fin.shape}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--shrink", type=float, default=0.5, help="0 = trọng số tối ưu thuần, 1 = chia đều")
    p.add_argument("--equal", action="store_true", help="Chia đều, không dùng Validation")
    p.add_argument("--models", nargs="+", default=ALL, choices=ALL,
                   help="Mô hình đưa vào blend, vd --models lgbm catboost gru (bỏ xgboost khi chưa có val)")
    a = p.parse_args()
    run(shrink=a.shrink, equal=a.equal, models=a.models)
