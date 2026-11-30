"""Direct multi-horizon XGBoost anchored at the forecast origin.

The shared T05 table builds every sales feature from ``t-16`` so that one model
can serve all 16 days; day 1 of the horizon therefore ignores the 15 most recent
days. Here each training row is ``(series, origin t0, horizon h)``: sales
features use only data up to ``t0`` and the label is ``sales_log1p(t0 + h)``.
Calendar, holiday, oil and promotion columns of the target day are taken from
``train_fe`` / ``test_fe`` (they are known in advance, as in T05).

Run from the repository root::

    python -m src.models.xgboost_direct --folds B,C,D           # development folds
    python -m src.models.xgboost_direct --folds B,C,D --export  # + fold A and test

Outputs (log1p scale, clipped at 0):
    predictions/val/val_pred_xgb_direct.npy    order of train_fe[is_val == 1]
    predictions/test/test_pred_xgb_direct.npy  order of test_fe (series_id, date)
    predictions/experiments/xgb_direct_oof_<fold>.npy
    predictions/experiments/xgb_direct_results.json   (checkpoint, resumable)
"""

import argparse
import gc
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from src.features.build_features import (CAT_FEATURES, HOLIDAY_FEATURES, PROC_DIR, ROOT, TARGET,
                                         apply_zero_series, load_fe)
from src.models.xgboost import _normalize_numeric_categories
from src.models.xgboost_guided import FOLDS

HORIZON = 16
MEAN_WINDOWS = (3, 7, 14, 28, 56, 112)
EWM_ALPHAS = (0.1, 0.3)
DOW_WEEKS = (4, 8, 20)
KNOWN_FEATURES = [
    *CAT_FEATURES,
    "dayofweek", "day_of_month", "month", "dayofyear", "is_payday", "days_since_payday",
    *HOLIDAY_FEATURES, "days_to_holiday", "days_since_holiday",
    "oil", "oil_ma7", "oil_ma14", "onpromotion", "onpromotion_ma7",
]
ORIGIN_FEATURES = [
    "o_last", *(f"o_mean_{w}" for w in MEAN_WINDOWS), "o_std_28",
    *(f"o_ewm_{a}" for a in EWM_ALPHAS), "o_zero_7", "o_zero_28", "o_count_28",
    "o_days_since_pos", "o_history", "o_promo_mean_28", "o_promo_window",
    "st_mean_7", "st_mean_28", "fam_mean_7", "fam_mean_28",
]
HORIZON_FEATURES = ["h", *(f"dw_mean_{k}" for k in DOW_WEEKS), "yr_lag_364", "yr_mean_7"]
FEATURES = [*KNOWN_FEATURES, *ORIGIN_FEATURES, *HORIZON_FEATURES]
PARAMS = {"objective": "reg:squarederror", "eval_metric": "rmse", "tree_method": "hist",
          "grow_policy": "lossguide", "max_depth": 0, "max_bin": 256, "subsample": 0.8,
          # guided tune_17, with a faster eta for development
          "eta": 0.05, "max_leaves": 255, "min_child_weight": 20,
          "colsample_bytree": 0.736, "reg_lambda": 13.632, "seed": 0}
DEFAULT_CONFIG = {"margin": "mean28", "buckets": 1, "stride": 5, "history_days": 420,
                  "decay": True}
BUCKETS = {1: [range(1, 17)], 4: [range(1, 5), range(5, 9), range(9, 13), range(13, 17)]}


# ------------------------------------------------------------------------- panel
class Panel:
    """Wide (series x date) arrays plus the long table of target-day features."""

    def __init__(self, train: pd.DataFrame, test: pd.DataFrame):
        cols = ["series_id", "date", *KNOWN_FEATURES]
        tr = train[[*cols, TARGET, "is_val"]].copy()
        te = test[[*cols, "id", "is_zero_series"]].copy()
        tr["is_test"] = np.int8(0)
        te["is_test"] = np.int8(1)
        self.known = pd.concat([tr, te], ignore_index=True)
        for c in CAT_FEATURES:  # concat keeps category only if both sides share categories
            assert isinstance(self.known[c].dtype, pd.CategoricalDtype), c
        self.dates = pd.date_range(self.known["date"].min(), self.known["date"].max())
        self.n_series = int(self.known["series_id"].max()) + 1
        sid = self.known["series_id"].to_numpy(dtype="int64")
        dix = (self.known["date"] - self.dates[0]).dt.days.to_numpy()
        shape = (self.n_series, len(self.dates))
        self.pos = np.full(shape, -1, dtype="int64")
        self.pos[sid, dix] = np.arange(len(self.known))
        self.Y = np.full(shape, np.nan, dtype="float32")
        is_tr = self.known["is_test"].to_numpy() == 0
        self.Y[sid[is_tr], dix[is_tr]] = self.known[TARGET].to_numpy(dtype="float32")[is_tr]
        self.P = np.zeros(shape, dtype="float32")
        self.P[sid, dix] = self.known["onpromotion"].to_numpy(dtype="float32")
        first = self.known.groupby("series_id", observed=True)[["store_nbr", "family"]].first()
        self.store = np.full(self.n_series, -1, dtype="int64")
        self.family = np.full(self.n_series, -1, dtype="int64")
        self.store[first.index] = first["store_nbr"].cat.codes.to_numpy()
        self.family[first.index] = first["family"].cat.codes.to_numpy()

    def index(self, date) -> int:
        return int((pd.Timestamp(date) - self.dates[0]).days)


def _nanmean(a: np.ndarray, axis=1) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=axis)


def _window(Y: np.ndarray, j: int, w: int) -> np.ndarray:
    return Y[:, max(0, j - w + 1): j + 1]


def _group_mean(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Mean of ``values`` over series sharing a group id (NaN ignored), broadcast back."""
    ok = np.isfinite(values) & (groups >= 0)
    n = int(groups.max()) + 1
    s = np.bincount(groups[ok], values[ok], minlength=n)
    c = np.bincount(groups[ok], minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        g = (s / c).astype("float32")
    out = np.full(len(values), np.nan, dtype="float32")
    out[groups >= 0] = g[groups[groups >= 0]]
    return out


def origin_features(Y, P, j, store, family, horizon=HORIZON) -> dict:
    """Per-series features at origin index ``j`` using sales up to ``j`` only.

    ``P`` (promotions) is read up to ``j + horizon``: promotions are known in advance for the
    forecast window, as in T05.
    """
    f = {"o_last": Y[:, j].copy()}
    for w in MEAN_WINDOWS:
        f[f"o_mean_{w}"] = _nanmean(_window(Y, j, w))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        f["o_std_28"] = np.nanstd(_window(Y, j, 28), axis=1)
    hist = _window(Y, j, 56)
    for a in EWM_ALPHAS:
        wts = (1 - a) ** np.arange(hist.shape[1])[::-1]
        known = np.isfinite(hist)
        num = np.where(known, hist, 0) @ wts
        den = known @ wts
        with np.errstate(invalid="ignore", divide="ignore"):
            f[f"o_ewm_{a}"] = num / den
    for w in (7, 28):
        win = _window(Y, j, w)
        f[f"o_zero_{w}"] = _nanmean(np.where(np.isfinite(win), win == 0, np.nan))
    f["o_count_28"] = np.isfinite(_window(Y, j, 28)).sum(axis=1)
    past = Y[:, : j + 1]
    pos_idx = np.where(past > 0, np.arange(j + 1), -1).max(axis=1)
    f["o_days_since_pos"] = np.where(pos_idx >= 0, j - pos_idx, 9999).clip(max=400)
    first = np.where(np.isfinite(past), np.arange(j + 1), j + 1).min(axis=1)
    f["o_history"] = np.clip(j - first + 1, 0, 1000)
    f["o_promo_mean_28"] = _window(P, j, 28).mean(axis=1)
    f["o_promo_window"] = P[:, j + 1: j + 1 + horizon].sum(axis=1)
    f["st_mean_7"] = _group_mean(f["o_mean_7"], store)
    f["st_mean_28"] = _group_mean(f["o_mean_28"], store)
    f["fam_mean_7"] = _group_mean(f["o_mean_7"], family)
    f["fam_mean_28"] = _group_mean(f["o_mean_28"], family)
    return {k: np.asarray(v, dtype="float32") for k, v in f.items()}


def horizon_features(Y, j, h) -> dict:
    """Features of target day ``j + h`` that still read sales only up to ``j``."""
    d = j + h
    m0 = -(-h // 7)  # first week offset whose day is <= j
    f = {"h": np.full(Y.shape[0], h, dtype="float32")}
    for k in DOW_WEEKS:
        idx = d - 7 * np.arange(m0, m0 + k)
        idx = idx[idx >= 0]
        f[f"dw_mean_{k}"] = _nanmean(Y[:, idx]) if len(idx) else np.full(Y.shape[0], np.nan)
    f["yr_lag_364"] = Y[:, d - 364].copy() if d - 364 >= 0 else np.full(Y.shape[0], np.nan)
    lo, hi = max(0, d - 367), max(0, d - 360)
    f["yr_mean_7"] = _nanmean(Y[:, lo:hi]) if hi > lo else np.full(Y.shape[0], np.nan)
    assert d - 360 <= j, "yearly window reaches past the origin"
    return {k: np.asarray(v, dtype="float32") for k, v in f.items()}


def build_rows(panel: Panel, origins, horizons, *, last_target=None, need_label=True):
    """Stack rows for every origin index and horizon; returns a frame sorted by (series, date)."""
    blocks, rows = [], []
    for j in origins:
        of = origin_features(panel.Y, panel.P, j, panel.store, panel.family)
        for h in horizons:
            d = j + h
            if d >= len(panel.dates) or (last_target is not None and d > last_target):
                continue
            r = panel.pos[:, d]
            keep = r >= 0
            if need_label:
                keep &= np.isfinite(panel.Y[:, d])
            if not keep.any():
                continue
            hf = horizon_features(panel.Y, j, h)
            block = {k: v[keep] for k, v in of.items()}
            block.update({k: v[keep] for k, v in hf.items()})
            block["origin"] = np.full(keep.sum(), j, dtype="int32")
            blocks.append(block)
            rows.append(r[keep])
    if not rows:
        raise ValueError("No rows for the requested origins")
    rows = np.concatenate(rows)
    frame = panel.known.iloc[rows].reset_index(drop=True)
    extra = pd.DataFrame({k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]})
    frame = pd.concat([frame, extra], axis=1)
    return frame.sort_values(["series_id", "date", "origin"]).reset_index(drop=True)


# ------------------------------------------------------------------------- model
def margin(frame, kind):
    base = frame["o_mean_28"]
    if kind == "dow":
        base = frame["dw_mean_8"].fillna(base)
    return base.fillna(frame["o_mean_7"]).fillna(frame["o_last"]).fillna(0).to_numpy("float32")


def dmatrix(frame, config, *, label=True, ref=None, cutoff=None):
    kw = {"data": frame[FEATURES], "enable_categorical": True, "max_bin": 256, "ref": ref,
          "base_margin": margin(frame, config["margin"])}
    if label:
        kw["label"] = frame[TARGET].to_numpy("float32")
    if config.get("decay") and cutoff is not None:
        age = (pd.Timestamp(cutoff) - frame["date"]).dt.days.to_numpy()
        kw["weight"] = np.power(0.5, age / 365).astype("float32")
    return xgb.QuantileDMatrix(**kw)


def train_origins(panel, start_ix, config):
    """Origins ending before ``start_ix`` (exclusive), every ``stride`` days, newest first."""
    last = start_ix - 2  # needs at least one target day < start_ix
    first = start_ix - 1 - config["history_days"]
    return list(range(last, max(first, 400), -config["stride"]))


def rmse(p, y):
    return float(np.sqrt(np.mean((p - y) ** 2)))


def fit_predict(panel, start, config, params, device, *, rounds=3000, patience=None,
                seeds=(0,), evaluate=True):
    """Train on rows with target date < start, predict origin start-1 for h=1..16.

    With ``patience`` the evaluation window is used for early stopping (development folds).
    Returns (eval_frame sorted by (series_id, date), predictions, best rounds per bucket).
    """
    s = panel.index(start)
    ev = build_rows(panel, [s - 1], range(1, HORIZON + 1), need_label=False)
    preds = np.zeros(len(ev), dtype="float64")
    best_rounds = []
    for bucket in BUCKETS[config["buckets"]]:
        tr = build_rows(panel, train_origins(panel, s, config), bucket, last_target=s - 1)
        mask = ev["h"].isin(list(bucket)).to_numpy()
        dtr = dmatrix(tr, config, cutoff=start)
        part = ev.loc[mask]
        scored = part[TARGET].notna().to_numpy() if TARGET in part else np.zeros(len(part), bool)
        dev = dmatrix(part, config, label=False, ref=dtr)
        p = np.zeros(len(part))
        for seed in seeds:
            kwargs = {}
            if patience:
                dva = dmatrix(part.loc[scored], config, ref=dtr)
                kwargs = {"evals": [(dva, "val")], "early_stopping_rounds": patience}
            bst = xgb.train({**PARAMS, **params, "device": device, "seed": seed}, dtr,
                            num_boost_round=rounds, verbose_eval=False, **kwargs)
            if device == "cuda" and '"device":"cuda' not in bst.save_config():
                raise RuntimeError("XGBoost fell back to CPU; pass --device cpu explicitly")
            it = (0, bst.best_iteration + 1) if patience else (0, 0)
            best_rounds.append(int(bst.best_iteration + 1) if patience else rounds)
            p += bst.predict(dev, iteration_range=it) / len(seeds)
        preds[mask] = p
        print(f"  bucket h={bucket.start}-{bucket.stop - 1}: {len(tr):,} train rows, "
              f"rounds {best_rounds[-len(seeds):]}", flush=True)
        del tr, dtr, dev
        gc.collect()
    return ev, np.clip(preds, 0, None).astype("float32"), best_rounds


def by_horizon(ev, pred):
    ok = ev[TARGET].notna().to_numpy()
    y, p, h = ev[TARGET].to_numpy()[ok], pred[ok], ev["h"].to_numpy()[ok]
    return {int(k): rmse(p[h == k], y[h == k]) for k in range(1, HORIZON + 1)}


# --------------------------------------------------------------------------- run
def config_key(config, params):
    return json.dumps({"config": config, "params": params}, sort_keys=True)


def run(proc_dir, out_dir, device, folds, config, params, export, patience, sample_path):
    out_dir = Path(out_dir)
    exp_dir = out_dir / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)
    state_path = exp_dir / "xgb_direct_results.json"
    state = json.loads(state_path.read_text("utf-8")) if state_path.exists() else {"runs": {}}
    entry = state["runs"].setdefault(config_key(config, params),
                                     {"config": config, "params": params, "folds": {}})

    train, test = load_fe(proc_dir, columns=["series_id", "date", TARGET, "is_val", "id",
                                             "is_zero_series", *KNOWN_FEATURES])
    _normalize_numeric_categories(train, test)
    panel = Panel(train, test)

    for fold in folds:
        if fold in entry["folds"]:
            print(f"fold {fold}: {entry['folds'][fold]['rmsle']:.6f} (checkpoint)")
            continue
        t = time.monotonic()
        print(f"fold {fold} ({FOLDS[fold]}): training", flush=True)
        ev, pred, rounds = fit_predict(panel, FOLDS[fold], config, params, device,
                                       patience=patience)
        ok = ev[TARGET].notna().to_numpy()
        np.save(exp_dir / f"xgb_direct_oof_{fold}.npy", pred)
        entry["folds"][fold] = {"rmsle": rmse(pred[ok], ev[TARGET].to_numpy()[ok]),
                                "n_scored": int(ok.sum()), "rounds": rounds,
                                "by_h": by_horizon(ev, pred),
                                "seconds": round(time.monotonic() - t, 1)}
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        print(f"fold {fold}: {entry['folds'][fold]['rmsle']:.6f} "
              f"({entry['folds'][fold]['seconds']}s)", flush=True)
    scores = [entry["folds"][f]["rmsle"] for f in folds if f in entry["folds"]]
    if scores:
        print(f"mean over {','.join(folds)}: {np.mean(scores):.6f}")
    if not export:
        return entry

    dev = [f for f in entry["folds"] if f != "A"]
    if not dev:
        raise ValueError("Run development folds before --export to choose the number of rounds")
    n_buckets = len(BUCKETS[config["buckets"]])
    rounds = [int(np.ceil(np.median([entry["folds"][f]["rounds"][b] for f in dev]) * 1.05))
              for b in range(n_buckets)]
    rounds = int(max(rounds))  # one value keeps fit_predict simple; buckets differ little
    print(f"export: fold A then test, {rounds} rounds", flush=True)

    ev, vp, _ = fit_predict(panel, FOLDS["A"], config, params, device, rounds=rounds)
    val_rows = train.loc[train["is_val"].eq(1), ["series_id", "date"]].reset_index(drop=True)
    if not ev[["series_id", "date"]].reset_index(drop=True).equals(val_rows):
        raise ValueError("Validation predictions are not in train_fe[is_val == 1] order")
    ok = ev[TARGET].notna().to_numpy()
    entry["fold_a"] = {"rmsle": rmse(vp[ok], ev[TARGET].to_numpy()[ok]), "rounds": rounds,
                       "by_h": by_horizon(ev, vp)}
    print(f"fold A: {entry['fold_a']['rmsle']:.6f}", flush=True)

    test_start = test["date"].min()
    et, tp, _ = fit_predict(panel, test_start, config, params, device, rounds=rounds,
                            seeds=(0, 1, 2))
    if not et[["series_id", "date"]].reset_index(drop=True).equals(
            test[["series_id", "date"]].reset_index(drop=True)):
        raise ValueError("Test predictions are not in test_fe order")
    tp = apply_zero_series(tp, test).astype("float32")
    if len(vp) != 27664 or len(tp) != 28512 or not (np.isfinite(vp).all() and np.isfinite(tp).all()):
        raise ValueError("Prediction shape or values invalid")
    for sub in ("val", "test"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "val" / "val_pred_xgb_direct.npy", vp)
    np.save(out_dir / "test" / "test_pred_xgb_direct.npy", tp)

    sample = pd.read_csv(sample_path)
    if set(test["id"]) != set(sample["id"]):
        raise ValueError("Test ids do not match sample_submission")
    by_id = pd.Series(np.expm1(tp.astype("float64")), index=test["id"].to_numpy())
    sub_path = ROOT / "submissions" / "submission_xgb_direct.csv"
    sub_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": sample["id"], "sales": by_id.reindex(sample["id"]).to_numpy()}
                 ).to_csv(sub_path, index=False)
    entry["submission"] = str(sub_path)
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    print(f"saved predictions and {sub_path}")
    return entry


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--proc-dir", type=Path, default=PROC_DIR)
    p.add_argument("--out-dir", type=Path, default=ROOT / "predictions")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--folds", default="B,C,D", help="comma-separated development folds")
    p.add_argument("--export", action="store_true", help="also score fold A and predict test")
    p.add_argument("--margin", choices=("mean28", "dow"), default=DEFAULT_CONFIG["margin"])
    p.add_argument("--horizon-buckets", type=int, choices=sorted(BUCKETS),
                   default=DEFAULT_CONFIG["buckets"])
    p.add_argument("--stride", type=int, default=DEFAULT_CONFIG["stride"])
    p.add_argument("--history-days", type=int, default=DEFAULT_CONFIG["history_days"])
    p.add_argument("--no-decay", action="store_true")
    p.add_argument("--eta", type=float, default=PARAMS["eta"])
    p.add_argument("--patience", type=int, default=100)
    p.add_argument("--sample-path", type=Path,
                   default=ROOT / "data" / "raw" / "sample_submission.csv")
    a = p.parse_args()
    folds = [f.strip() for f in a.folds.split(",") if f.strip()]
    if any(f not in FOLDS or f == "A" for f in folds):
        p.error("development folds must be among B, C, D (A is scored only by --export)")
    cfg = {"margin": a.margin, "buckets": a.horizon_buckets, "stride": a.stride,
           "history_days": a.history_days, "decay": not a.no_decay}
    run(a.proc_dir, a.out_dir, a.device, folds, cfg, {"eta": a.eta}, a.export, a.patience,
        a.sample_path)
