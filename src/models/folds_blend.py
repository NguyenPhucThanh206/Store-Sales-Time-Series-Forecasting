"""So sánh từng cấu hình với việc TRUNG BÌNH nhiều cấu hình, trên cả 4 cửa sổ.

Bước 1 - chạy từng cấu hình với --save-preds (nên dùng --quick cho nhanh, chỉ cần so sánh tương đối):
    python -m src.models.lgbm_folds --quick --save-preds --tag base
    python -m src.models.lgbm_folds --quick --save-preds --feature-set base --tag f38
    python -m src.models.lgbm_folds --quick --save-preds --drop oil oil_roll7 oil_ma7 oil_ma14 --tag no_oil
Bước 2 - xem trộn có tốt hơn mô hình tốt nhất không:
    python -m src.models.folds_blend --tags base f38 no_oil

Chỉ nên tin kết quả nếu việc trộn tốt hơn mô hình đơn tốt nhất ở TRUNG BÌNH và ở đa số cửa sổ (chênh dưới ~0.002 là hoà).
"""
import argparse
import sys
import pandas as pd
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PRED_DIR = ROOT / "reports" / "folds_preds"


def rmsle(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, "float64") - np.asarray(p, "float64")) ** 2)))


def evaluate(tags, folds, pred_dir=PRED_DIR):
    """Trả về {cửa sổ: {tên: RMSLE}}, gồm từng cấu hình và dòng 'TRUNG BÌNH CÁC CẤU HÌNH'."""
    pred_dir = Path(pred_dir)
    out = {}
    for f in folds:
        yp = pred_dir / f"y_{f}.npy"
        if not yp.exists():
            continue
        y = np.load(yp)
        preds = {}
        reference_keys = None
        for t in tags:
            p = pred_dir / f"{t}_{f}.npy"
            if p.exists():
                keys_path = pred_dir / f"{t}_{f}_keys.parquet"
                labels_path = pred_dir / f"{t}_{f}_y.npy"
                if not keys_path.exists() or not labels_path.exists():
                    raise ValueError(f"Missing alignment metadata for {t}/{f}; rerun with --save-preds")
                keys = pd.read_parquet(keys_path)
                if reference_keys is None:
                    reference_keys = keys
                elif not reference_keys.equals(keys):
                    raise ValueError(f"Fold {f}: row keys differ for {t}; cannot safely blend")
                if not np.array_equal(y, np.load(labels_path)):
                    raise ValueError(f"Fold {f}: target labels differ for {t}")
                preds[t] = np.load(p).astype("float64")
        if len(preds) < len(tags):
            print(f"[bỏ qua cửa sổ {f}] thiếu dự đoán của {sorted(set(tags) - set(preds))}")
            continue
        if any(len(v) != len(y) for v in preds.values()):
            raise ValueError(f"Cửa sổ {f}: số dòng dự đoán khác nhãn")
        res = {t: rmsle(y, np.clip(v, 0, None)) for t, v in preds.items()}
        res["TRUNG BÌNH CÁC CẤU HÌNH"] = rmsle(y, np.clip(np.mean(list(preds.values()), axis=0), 0, None))
        out[f] = res
    return out


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--folds", nargs="+", default=["A", "B", "C", "D"])
    ap.add_argument("--dir", default=PRED_DIR)
    a = ap.parse_args()
    res = evaluate(a.tags, a.folds, a.dir)
    if not res:
        raise SystemExit("Không có cửa sổ nào đủ dữ liệu; chạy lgbm_folds.py với --save-preds trước")
    names = list(next(iter(res.values())))
    print(f"{'':26s}" + "".join(f"{f:>9s}" for f in res) + f"{'TB':>9s}")
    best_single = None
    for n in names:
        vals = [res[f][n] for f in res]
        print(f"{n:26s}" + "".join(f"{v:9.4f}" for v in vals) + f"{np.mean(vals):9.4f}")
        if n != "TRUNG BÌNH CÁC CẤU HÌNH":
            m = float(np.mean(vals)); best_single = m if best_single is None else min(best_single, m)
    mix = float(np.mean([res[f]["TRUNG BÌNH CÁC CẤU HÌNH"] for f in res]))
    print(f"\nTrộn so với cấu hình đơn tốt nhất: {mix - best_single:+.4f} (âm = trộn tốt hơn)")
