"""
Owner: An Đức Minh Trí (24021645) - Nghiên cứu Chronos (zero-shot)
Dự báo 16 ngày bằng mô hình nền tảng Chronos (Amazon) KHÔNG huấn luyện trên dữ liệu nhóm.

    python -m src.models.chronos_zs --variants bolt_small_log,c2_log --folds A
    python -m src.models.chronos_zs --variants c2_log_promo --folds A,B,C,D --test

Biến thể (VARIANTS):
    bolt_{small,base}_{raw,log}  Chronos-Bolt, đơn biến
    c2_{raw,log}                 Chronos-2, đơn biến
    c2_log_promo                 Chronos-2 + onpromotion (log1p) làm biến đã biết trước
    c2_log_cal                   Chronos-2 + khuyến mãi, ngày lương, ngày trong tháng, ngày lễ (CAL_COVS)
    c2_log_cal_xl                như trên + cross-learning (dự báo chung theo nhóm 100 chuỗi)
  `raw`: đưa doanh số gốc, lấy log1p của dự báo; `log`: đưa thẳng chuỗi sales_log1p.
Fold giống T07/T11 (catboost_tune.FOLDS); ngữ cảnh = mọi ngày trước ngày bắt đầu fold.

Điểm dự báo lưu ra file = trung bình 9 phân vị (`qmean`, xấp xỉ kỳ vọng trên
thang log1p, hợp với RMSE); median chỉ để so sánh.
Đầu ra (thang log1p, cắt >= 0, cùng quy ước thứ tự với các mô hình khác):
    fold A -> predictions/val/val_pred_chronos_<variant>.npy   (= train_fe[is_val == 1], 27.664)
    --test -> predictions/test/test_pred_chronos_<variant>.npy (= test_fe, 28.512; chuỗi toàn 0 = 0)
    điểm   -> reports/chronos_results.json (resume được), reports/chronos_results.md
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.features.build_features import PROC_DIR, ROOT
# Cùng fold với T07/T11 (catboost_tune.FOLDS); chép lại để venv GPU không cần cài catboost
FOLDS = {"A": "2017-07-31", "B": "2017-07-15", "C": "2017-06-29", "D": "2016-07-31"}
HORIZON = 16

PRED_DIR = ROOT / "predictions"
REPORT_DIR = ROOT / "reports"
STATE_PATH = REPORT_DIR / "chronos_results.json"
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
TEST_START = pd.Timestamp("2017-08-16")

VARIANTS = {
    "bolt_small_raw": {"model": "amazon/chronos-bolt-small", "scale": "raw"},
    "bolt_small_log": {"model": "amazon/chronos-bolt-small", "scale": "log"},
    "bolt_base_raw": {"model": "amazon/chronos-bolt-base", "scale": "raw"},
    "bolt_base_log": {"model": "amazon/chronos-bolt-base", "scale": "log"},
    "c2_raw": {"model": "amazon/chronos-2", "scale": "raw"},
    "c2_log": {"model": "amazon/chronos-2", "scale": "log"},
    "c2_log_promo": {"model": "amazon/chronos-2", "scale": "log", "covs": ["promo"]},
    "c2_log_cal": {"model": "amazon/chronos-2", "scale": "log", "covs": "CAL"},
    "c2_log_cal_xl": {"model": "amazon/chronos-2", "scale": "log", "covs": "CAL", "cross_learning": True},
}
# Biến biết trước cho cả lịch sử và 16 ngày dự báo (từ train_fe / test_fe của T05)
CAL_COVS = ["promo", "is_payday", "day_of_month", "hol_national", "hol_local_any", "is_workday", "is_event"]
_FE_COLS = ["series_id", "date", "onpromotion", "is_payday", "day_of_month", "hol_national", "hol_regional",
            "hol_local", "is_workday", "is_event"]
_COV = None


def covariate_table() -> pd.DataFrame:
    """(series_id, date) -> các biến biết trước, phủ cả train lẫn test."""
    global _COV
    if _COV is None:
        from src.features.build_features import load_fe
        tr, te = load_fe(PROC_DIR, columns=_FE_COLS)
        d = pd.concat([tr[_FE_COLS], te[_FE_COLS]], ignore_index=True)
        d["promo"] = np.log1p(d["onpromotion"].astype("float32"))
        d["hol_local_any"] = d[["hol_regional", "hol_local"]].max(axis=1)
        d["series_id"] = d["series_id"].astype("int64")
        cols = ["series_id", "date"] + CAL_COVS
        _COV = d[cols].astype({c: "float32" for c in CAL_COVS}).sort_values(["series_id", "date"])
    return _COV

_PIPES = {}
# "cuda" cũng là GPU AMD khi dùng PyTorch ROCm (venv riêng, xem docs/chronos_gpu_amd.md)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_pipeline(name: str):
    if name not in _PIPES:
        from chronos import BaseChronosPipeline
        _PIPES[name] = BaseChronosPipeline.from_pretrained(name, device_map=DEVICE, torch_dtype=torch.float32)
    return _PIPES[name]


def series_inputs(clean: pd.DataFrame, start: pd.Timestamp, scale: str, covs=None):
    """Mỗi chuỗi: mảng lịch sử trước `start` (NaN ở ngày đóng cửa), cùng covariate nếu có."""
    hist = clean.loc[clean["date"] < start, ["series_id", "date", "sales", "sales_log1p"]]
    col = "sales" if scale == "raw" else "sales_log1p"
    fut_by_sid = {}
    if covs:
        cov = covariate_table()
        hist = hist.astype({"series_id": "int64"}).merge(cov, on=["series_id", "date"], how="left")
        if hist[covs].isna().any().any():
            raise ValueError("Thiếu covariate cho một số ngày lịch sử")
        fut = cov.loc[cov["date"].ge(start) & cov["date"].lt(start + pd.Timedelta(days=HORIZON))]
        fut_by_sid = {sid: g for sid, g in fut.groupby("series_id")}
    ids, inputs = [], []
    for sid, g in hist.groupby("series_id", sort=True):
        target = g[col].to_numpy("float32")
        if not covs:
            inputs.append(torch.tensor(target))
        else:
            f = fut_by_sid.get(sid)
            if f is None or len(f) != HORIZON:
                raise ValueError(f"Chuỗi {sid} thiếu covariate tương lai")
            inputs.append({"target": target,
                           "past_covariates": {c: g[c].to_numpy("float32") for c in covs},
                           "future_covariates": {c: f[c].to_numpy("float32") for c in covs}})
        ids.append(sid)
    return ids, inputs


def forecast(clean, start, variant, batch_size=256, pipe=None):
    """-> DataFrame (series_id, h, q0.1..q0.9, qmean) trên thang log1p. `pipe`: pipeline đã fine-tune (nếu có)."""
    spec = VARIANTS[variant]
    pipe = pipe or load_pipeline(spec["model"])
    covs = CAL_COVS if spec.get("covs") == "CAL" else spec.get("covs")
    ids, inputs = series_inputs(clean, start, spec["scale"], covs)
    if "chronos-2" in spec["model"]:               # Chronos-2: list (n_variates, h, q), tự chia batch
        xl = bool(spec.get("cross_learning"))      # báo cáo kỹ thuật Chronos-2 khuyên nhóm ~100 chuỗi
        q, mean = pipe.predict_quantiles(inputs, prediction_length=HORIZON, quantile_levels=QUANTILES,
                                         batch_size=100 if xl else batch_size, cross_learning=xl)
        q = torch.stack([x[0] for x in q])
        mean = torch.stack([x[0] for x in mean])
    else:                                          # Chronos-Bolt: không có batch_size -> tự chia
        parts = [pipe.predict_quantiles(inputs[i:i + batch_size], prediction_length=HORIZON,
                                        quantile_levels=QUANTILES)
                 for i in range(0, len(inputs), batch_size)]
        q = torch.cat([p[0] for p in parts])
        mean = torch.cat([p[1] for p in parts])
    q, mean = q.float().cpu().numpy(), mean.float().cpu().numpy()          # (n, h, q), (n, h)
    if spec["scale"] == "raw":
        q, mean = np.log1p(np.clip(q, 0, None)), np.log1p(np.clip(mean, 0, None))
    out = pd.DataFrame({"series_id": np.repeat(ids, HORIZON), "h": np.tile(np.arange(HORIZON), len(ids))})
    for i, lv in enumerate(QUANTILES):
        out[f"q{lv}"] = q[:, :, i].ravel()
    out["qmean"] = q.mean(axis=2).ravel()          # trung bình các phân vị ~ kỳ vọng trên thang log
    return out


def point(fc: pd.DataFrame, how: str = "qmean") -> pd.DataFrame:
    return fc[["series_id", "h"]].assign(pred=np.clip(fc[how].to_numpy(), 0, None))


def align(rows: pd.DataFrame, start: pd.Timestamp, pts: pd.DataFrame) -> np.ndarray:
    """Đưa dự báo (series_id, h) về đúng thứ tự `rows`; chuỗi không có lịch sử -> 0."""
    key = rows[["series_id"]].assign(h=(rows["date"] - start).dt.days.to_numpy())
    m = key.merge(pts, on=["series_id", "h"], how="left", validate="one_to_one")
    return m["pred"].fillna(0.0).to_numpy("float32")


def rmsle(y, p):
    return float(np.sqrt(np.mean((np.asarray(y, "float64") - np.asarray(p, "float64")) ** 2)))


def load_state():
    return json.loads(STATE_PATH.read_text(encoding="utf-8")) if STATE_PATH.exists() else {}


def save_state(state):
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def run_fold(clean, variant, fold, state):
    start = pd.Timestamp(FOLDS[fold])
    rows = clean.loc[clean["date"].ge(start) & clean["date"].lt(start + pd.Timedelta(days=HORIZON))]
    rows = rows.sort_values(["series_id", "date"])
    t0 = time.time()
    fc = forecast(clean, start, variant)
    secs = time.time() - t0
    ok = rows["sales_log1p"].notna().to_numpy()
    y = rows["sales_log1p"].to_numpy()[ok]
    scores = {how: rmsle(y, align(rows, start, point(fc, how))[ok]) for how in ("q0.5", "qmean")}
    if fold == "A":
        val_pred = align(rows, start, point(fc))
        if len(val_pred) != 27664:
            raise AssertionError(f"Validation có {len(val_pred)} dòng, cần 27.664")
        (PRED_DIR / "val").mkdir(parents=True, exist_ok=True)
        np.save(PRED_DIR / "val" / f"val_pred_chronos_{variant}.npy", val_pred)
    state.setdefault(variant, {})[fold] = {**{f"rmsle_{k}": v for k, v in scores.items()},
                                            "rows": int(ok.sum()), "seconds": round(secs, 1)}
    save_state(state)
    print(f"  {variant:16s} fold {fold}: median {scores['q0.5']:.5f} | qmean {scores['qmean']:.5f} "
          f"({secs:.0f}s)", flush=True)


def run_test(clean, variant):
    test = pd.read_parquet(PROC_DIR / "test_clean.parquet").sort_values(["series_id", "date"])
    fc = forecast(clean, TEST_START, variant)
    pred = align(test, TEST_START, point(fc))        # 53 chuỗi toàn 0 không có lịch sử -> 0
    if len(pred) != 28512 or not np.isfinite(pred).all():
        raise AssertionError("Dự báo test sai kích thước hoặc có NaN")
    (PRED_DIR / "test").mkdir(parents=True, exist_ok=True)
    np.save(PRED_DIR / "test" / f"test_pred_chronos_{variant}.npy", pred)
    print(f"  {variant}: đã lưu test_pred_chronos_{variant}.npy {pred.shape}", flush=True)


def write_report(state):
    lines = ["# Chronos zero-shot", "",
             "Sinh bởi `python -m src.models.chronos_zs`. RMSLE = RMSE trên `sales_log1p`, chỉ các ngày mở cửa; "
             "fold như T11 (A = Validation chính thức). Không huấn luyện trên dữ liệu nhóm nên A không bị "
             "dùng để chọn tham số nào ngoài việc so sánh biến thể.", "",
             "Điểm chính dùng dự báo `qmean` (trung bình 9 phân vị, là điểm được lưu ra file); cột cuối là "
             "median ở fold A để so sánh.", "",
             "| Biến thể | Mô hình | A | B | C | D | TB B/C/D | median A |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for v, folds in state.items():
        cell = lambda f: f"{folds[f]['rmsle_qmean']:.5f}" if f in folds else "—"
        dev = [folds[f]["rmsle_qmean"] for f in ("B", "C", "D") if f in folds]
        dev_txt = f"{np.mean(dev):.5f}" if len(dev) == 3 else "—"
        med_a = f"{folds['A']['rmsle_q0.5']:.5f}" if "A" in folds else "—"
        lines.append(f"| `{v}` | {VARIANTS[v]['model']} | {cell('A')} | {cell('B')} | {cell('C')} | {cell('D')} | "
                     f"{dev_txt} | {med_a} |")
    (REPORT_DIR / "chronos_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Chronos zero-shot trên các fold")
    p.add_argument("--variants", default="bolt_small_log")
    p.add_argument("--folds", default="A")
    p.add_argument("--test", action="store_true", help="dự báo thêm 16 ngày test")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--device", default=None, help="cpu / cuda (mặc định: cuda nếu có)")
    a = p.parse_args()
    if a.device:
        DEVICE = a.device
    if a.threads:
        torch.set_num_threads(a.threads)
    clean = pd.read_parquet(PROC_DIR / "train_clean.parquet").sort_values(["series_id", "date"])
    state = load_state()
    for v in a.variants.split(","):
        for f in a.folds.split(","):
            if f and f not in state.get(v, {}):
                run_fold(clean, v, f, state)
        if a.test:
            run_test(clean, v)
    write_report(state)
