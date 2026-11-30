"""
Owner: An Đức Minh Trí (24021645) - Task T11 (phần CatBoost)
Tinh chỉnh CatBoost trên nhiều fold backtest để tránh "học vẹt" 16 ngày Validation.

    python -m src.models.catboost_tune              # chạy toàn bộ (resume được từ checkpoint)
    python -m src.models.catboost_tune --report     # chỉ sinh lại reports/catboost_tuning.md

Thiết kế (cùng fold với T07 - xgboost_guided.FOLDS, mỗi fold 16 ngày):
    A = 2017-07-31 (Validation chính thức), B = 2017-07-15, C = 2017-06-29, D = 2016-07-31
  1) Sàng lọc: mỗi cấu hình trong CANDIDATES huấn luyện trên dữ liệu trước ngày bắt đầu fold
     (cửa sổ `window_days` ngày), early stopping trên chính fold đó, lr 0.2 cho nhanh; chọn
     theo RMSLE TRUNG BÌNH trên B/C/D. A KHÔNG được dùng để chọn.
  2) Ghép: thử thêm cấu hình gộp các thay đổi đã thắng baseline ở bước 1.
  3) Chốt: cấu hình tốt nhất VÀ baseline chạy trên B/C/D với lr 0.1, KHÔNG early stopping,
     tới CURVE_TREES cây, ghi đường RMSE theo số cây. Chọn cấu hình + số cây làm thấp nhất
     đường RMSE TRUNG BÌNH của B/C/D. (Lần chạy đầu dùng trung vị best_iteration x 1.05 với
     patience 100 -> chỉ 606 cây, fold A 0.40621 kém T08; xem `selection_median` trong checkpoint.)
  4) Chấm A đúng MỘT lần với số cây cố định (không early stopping trên A)
     -> predictions/val/val_pred_catboost_v2.npy (điểm A khách quan, khác T08 vốn early stop trên A)
  5) Huấn luyện lại trên toàn bộ dữ liệu (cửa sổ tính lùi từ 2017-08-15) -> test_pred_catboost_v2.npy,
     predictions/models/catboost_v2.cbm
Checkpoint: reports/catboost_tuning.json (resume được); báo cáo: reports/catboost_tuning.md.
Thứ tự dòng / thang giống T08: val = train_fe[is_val == 1], test = test_fe; log1p, cắt >= 0.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from src.features.build_features import (
    BASE_FEATURES, FEATURES, PROC_DIR, ROOT, TARGET, apply_zero_series, load_fe,
)
from src.features.guided_features import restrict_promo_leads
from src.models.catboost import PARAMS, check_inputs, kaggle_like_rmsle, rmsle, to_pool

FOLDS = {"A": "2017-07-31", "B": "2017-07-15", "C": "2017-06-29", "D": "2016-07-31"}
DEV = ("B", "C", "D")
HORIZON = 16
REPORT_DIR = ROOT / "reports"
PRED_DIR = ROOT / "predictions"
STATE_PATH = REPORT_DIR / "catboost_tuning.json"

# Cờ ngày lễ có độ quan trọng < 0.1% ở T08 (reports/catboost_feature_importance.csv)
WEAK_FEATURES = ["hol_national", "hol_regional", "hol_local", "is_holiday", "is_bridge",
                 "is_additional", "is_workday", "is_event", "is_shopping_event",
                 "is_sport_event", "is_payday"]
OIL_FEATURES = ["oil", "oil_ma7", "oil_ma14"]

# T08: 2016-01-01 -> 2017-07-31 = 577 ngày; dùng cửa sổ tương đối để fold D cũng có đủ lịch sử
BASE_CONFIG = {"features": "base", "drop": [], "window_days": 577, "params": {}}
CANDIDATES = {
    "baseline": {},
    "depth6": {"params": {"depth": 6}},
    "l2_10": {"params": {"l2_leaf_reg": 10.0}},
    "l2_30": {"params": {"l2_leaf_reg": 30.0}},
    "subsample07_rsm07": {"params": {"subsample": 0.7, "rsm": 0.7}},
    "random_strength5": {"params": {"random_strength": 5.0}},
    "depthwise_minleaf100": {"params": {"grow_policy": "Depthwise", "min_data_in_leaf": 100}},
    "window365": {"window_days": 365},
    "drop_weak_holiday": {"drop": WEAK_FEATURES},
    "drop_oil": {"drop": OIL_FEATURES},
    "features_all": {"features": "all"},
}
SCREEN_LR, FINAL_LR = 0.2, 0.1
CURVE_TREES = 2000          # T08 early stop (patience 300) trên A ở 1869 cây với lr 0.1
CURVE_STEP = 5              # lưu đường RMSE mỗi 5 cây cho checkpoint gọn
# Đã loại khỏi lưới vì tốn thời gian và đã thấy kém ở T08/T07: depth 10 (chậm ~4x),
# toàn bộ lịch sử từ 2013 (T08: 0.414 so với ~0.403; T07 from_2014/2015 không hơn).


def make_config(delta: dict) -> dict:
    cfg = {**BASE_CONFIG, **{k: v for k, v in delta.items() if k != "params"}}
    cfg["params"] = {**BASE_CONFIG["params"], **delta.get("params", {})}
    return cfg


def combine(deltas: list) -> dict:
    """Gộp nhiều thay đổi (params gộp theo khoá, drop nối lại, còn lại lấy giá trị sau cùng)."""
    out = {"params": {}, "drop": []}
    for d in deltas:
        for k, v in d.items():
            if k == "params":
                out["params"].update(v)
            elif k == "drop":
                out["drop"] = sorted(set(out["drop"]) | set(v))
            else:
                out[k] = v
    return out


def feature_list(cfg: dict) -> list:
    base = FEATURES if cfg["features"] == "all" else BASE_FEATURES
    return [c for c in base if c not in set(cfg["drop"])]


def window_mask(train: pd.DataFrame, end_exclusive: pd.Timestamp, window_days):
    m = train["date"].lt(end_exclusive) & train[TARGET].notna() & train["is_closed"].eq(0)
    if window_days is not None:
        m &= train["date"].ge(end_exclusive - pd.Timedelta(days=window_days))
    return m


def fold_frames(train: pd.DataFrame, fold: str, window_days):
    start = pd.Timestamp(FOLDS[fold])
    end = start + pd.Timedelta(days=HORIZON)
    tr = train.loc[window_mask(train, start, window_days)]
    va = train.loc[train["date"].ge(start) & train["date"].lt(end)]
    va = restrict_promo_leads(va)          # khuyến mãi sau ngày cuối fold coi như chưa biết
    va = va.loc[va[TARGET].notna()]
    if va["date"].nunique() != HORIZON or tr.empty:
        raise ValueError(f"Fold {fold} thiếu ngày train/validation")
    return tr, va


def fit_fold(train, fold, cfg, lr, iterations=3000, patience=100) -> dict:
    tr, va = fold_frames(train, fold, cfg["window_days"])
    feats = feature_list(cfg)
    t0 = time.time()
    model = CatBoostRegressor(iterations=iterations, od_type="Iter", od_wait=patience,
                              use_best_model=True, **{**PARAMS, **cfg["params"],
                                                      "learning_rate": lr})
    model.fit(to_pool(tr, feats, tr[TARGET]), eval_set=to_pool(va, feats, va[TARGET]), verbose=0)
    pred = np.clip(model.predict(to_pool(va, feats)), 0, None)
    return {"rmsle": rmsle(va[TARGET], pred), "rounds": int(model.get_best_iteration()) + 1,
            "n_train": len(tr), "seconds": round(time.time() - t0, 1)}


def fit_curve(train, fold, cfg, lr, iterations=CURVE_TREES, step=CURVE_STEP) -> dict:
    """Huấn luyện đủ `iterations` cây (không early stopping), trả đường RMSE trên fold.

    `curve[i]` = RMSE (thang log1p, dự báo chưa cắt >= 0) sau (i + 1) * step cây.
    """
    tr, va = fold_frames(train, fold, cfg["window_days"])
    feats = feature_list(cfg)
    t0 = time.time()
    model = CatBoostRegressor(iterations=iterations, use_best_model=False,
                              **{**PARAMS, **cfg["params"], "learning_rate": lr})
    model.fit(to_pool(tr, feats, tr[TARGET]), eval_set=to_pool(va, feats, va[TARGET]), verbose=0)
    full = np.asarray(model.get_evals_result()["validation"]["RMSE"])
    curve = full[step - 1::step]
    return {"curve": [round(float(x), 6) for x in curve], "step": step,
            "best_rounds": int(np.argmin(full)) + 1, "best_rmse": float(full.min()),
            "n_train": len(tr), "seconds": round(time.time() - t0, 1)}


def best_rounds_from_curves(curves: list, step: int) -> tuple:
    """Số cây làm thấp nhất đường RMSE trung bình các fold -> (số cây, RMSE trung bình)."""
    mean = np.mean(np.asarray(curves, dtype=float), axis=0)
    i = int(np.argmin(mean))
    return (i + 1) * step, float(mean[i])


# ---------------------------------------------------------------- checkpointed runs
def load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {"experiments": {}}


def save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def experiment(train, state, key, cfg, lr, folds=DEV) -> float:
    entry = state["experiments"].setdefault(key, {"config": cfg, "lr": lr, "folds": {}})
    if entry["config"] != cfg or entry["lr"] != lr:
        raise ValueError(f"Checkpoint của {key} khác cấu hình hiện tại: xoá {STATE_PATH} để chạy lại")
    for f in folds:
        if f not in entry["folds"]:
            r = fit_fold(train, f, cfg, lr)
            entry["folds"][f] = r
            save_state(state)
            print(f"  {key:24s} fold {f}: {r['rmsle']:.5f} ({r['rounds']} cây, {r['seconds']:.0f}s)",
                  flush=True)
    score = float(np.mean([entry["folds"][f]["rmsle"] for f in folds]))
    entry["mean"] = score
    save_state(state)
    return score


def curve_experiment(train, state, key, cfg, lr, folds=DEV) -> tuple:
    """Như `experiment` nhưng lưu đường RMSE đầy đủ -> (số cây tốt nhất, RMSE trung bình)."""
    curves = state.setdefault("curves", {})
    entry = curves.setdefault(key, {"config": cfg, "lr": lr, "trees": CURVE_TREES, "folds": {}})
    if entry["config"] != cfg or entry["lr"] != lr or entry["trees"] != CURVE_TREES:
        raise ValueError(f"Checkpoint đường lỗi {key} khác cấu hình hiện tại: xoá state['curves']['{key}']")
    for f in folds:
        if f not in entry["folds"]:
            r = fit_curve(train, f, cfg, lr)
            entry["folds"][f] = r
            save_state(state)
            print(f"  {key:24s} fold {f}: min {r['best_rmse']:.5f} ở {r['best_rounds']} cây "
                  f"({r['seconds']:.0f}s)", flush=True)
    step = entry["folds"][folds[0]]["step"]
    rounds, score = best_rounds_from_curves([entry["folds"][f]["curve"] for f in folds], step)
    entry["best_rounds"], entry["best_mean"] = rounds, score
    save_state(state)
    return rounds, score


# ---------------------------------------------------------------------- final export
def export(train, test, cfg, rounds, seed=42) -> dict:
    feats = feature_list(cfg)
    params = {**PARAMS, **cfg["params"], "learning_rate": FINAL_LR, "random_seed": seed}

    # (4) chấm fold A một lần, số cây cố định
    start_a = pd.Timestamp(FOLDS["A"])
    tr = train.loc[window_mask(train, start_a, cfg["window_days"])]
    va = train.loc[train["is_val"].eq(1)]
    m = CatBoostRegressor(iterations=rounds, **params)
    m.fit(to_pool(tr, feats, tr[TARGET]), verbose=0)
    val_pred = np.clip(m.predict(to_pool(restrict_promo_leads(va), feats)), 0, None).astype("float32")
    score_a = rmsle(va[TARGET], val_pred)

    # (5) huấn luyện lại trên toàn bộ dữ liệu, cửa sổ tính lùi từ ngày cuối train
    end = train["date"].max() + pd.Timedelta(days=1)
    full = train.loc[window_mask(train, end, cfg["window_days"])]
    n_refit = int(round(rounds * 1.05))
    final = CatBoostRegressor(iterations=n_refit, **params)
    final.fit(to_pool(full, feats, full[TARGET]), verbose=0)
    test_pred = np.clip(final.predict(to_pool(test, feats)), 0, None)
    test_pred = apply_zero_series(test_pred, test).astype("float32")

    if len(val_pred) != len(va) or len(test_pred) != len(test):
        raise AssertionError("Số phần tử dự báo không khớp bảng đặc trưng")
    if not (np.isfinite(val_pred).all() and np.isfinite(test_pred).all()):
        raise ValueError("Dự báo có NaN/inf")
    for sub in ("val", "test", "models"):
        (PRED_DIR / sub).mkdir(parents=True, exist_ok=True)
    np.save(PRED_DIR / "val" / "val_pred_catboost_v2.npy", val_pred)
    np.save(PRED_DIR / "test" / "test_pred_catboost_v2.npy", test_pred)
    final.save_model(str(PRED_DIR / "models" / "catboost_v2.cbm"))
    imp = pd.Series(final.get_feature_importance(), index=feats).sort_values(ascending=False)
    return {"fold_a_rmsle": score_a, "fold_a_rmsle_with_zero_series": kaggle_like_rmsle(va[TARGET], val_pred),
            "rounds": rounds, "refit_rounds": n_refit, "n_features": len(feats),
            "train_rows_a": len(tr), "train_rows_full": len(full),
            "top_features": imp.head(10).round(3).to_dict()}


def run() -> dict:
    t0 = time.time()
    state = load_state()
    train, test = load_fe(PROC_DIR)
    check_inputs(train, test, list(FEATURES))

    print(f"[1] Sàng lọc {len(CANDIDATES)} cấu hình trên {'/'.join(DEV)} (lr {SCREEN_LR})", flush=True)
    screen = {name: experiment(train, state, f"screen_{name}", make_config(d), SCREEN_LR)
              for name, d in CANDIDATES.items()}
    base_score = screen["baseline"]
    winners = sorted((n for n in screen if n != "baseline" and screen[n] < base_score), key=screen.get)
    print("    xếp hạng:", ", ".join(f"{n}={s:.5f}" for n, s in sorted(screen.items(), key=lambda x: x[1])))

    # [2] ghép các thay đổi thắng baseline (bỏ những thay đổi xung đột cùng khoá: lấy cái tốt hơn)
    chosen_name, chosen_delta, chosen_score = "baseline", {}, base_score
    if winners:
        best = winners[0]
        chosen_name, chosen_delta, chosen_score = best, CANDIDATES[best], screen[best]
        used_keys = set(CANDIDATES[best].get("params", {})) | (set(CANDIDATES[best]) - {"params"})
        combo = [CANDIDATES[best]]
        for n in winners[1:]:
            keys = set(CANDIDATES[n].get("params", {})) | (set(CANDIDATES[n]) - {"params"})
            if keys & used_keys - {"drop"}:
                continue
            combo.append(CANDIDATES[n])
            used_keys |= keys
        if len(combo) > 1:
            delta = combine(combo)
            print(f"[2] Ghép {len(combo)} thay đổi: {delta}", flush=True)
            s = experiment(train, state, "screen_combined", make_config(delta), SCREEN_LR)
            if s < chosen_score:
                chosen_name, chosen_delta, chosen_score = "combined", delta, s
    cfg = make_config(chosen_delta)
    print(f"    chọn: {chosen_name} ({chosen_score:.5f}) -> {cfg}", flush=True)

    # Lần chạy đầu chốt theo trung vị best_iteration (patience 100) -> giữ lại để so sánh
    if "selection" in state and "curve_rounds" not in state["selection"]:
        state["selection_median"] = state.pop("selection")
        save_state(state)

    print(f"[3] Đường RMSE {CURVE_TREES} cây ở lr {FINAL_LR} trên {'/'.join(DEV)} "
          f"({chosen_name} và baseline)", flush=True)
    cand = {chosen_name: cfg}
    if chosen_name != "baseline":
        cand["baseline"] = make_config({})
    res = {n: curve_experiment(train, state, f"curve_{n}", c, FINAL_LR) for n, c in cand.items()}
    for n, (r, s) in res.items():
        print(f"    {n}: RMSE trung bình thấp nhất {s:.5f} ở {r} cây", flush=True)
    pick = min(res, key=lambda n: res[n][1])
    rounds, dev_mean = res[pick]
    if rounds > CURVE_TREES - 100:
        print(f"    CẢNH BÁO: số cây tốt nhất ({rounds}) sát giới hạn {CURVE_TREES}", flush=True)
    chosen_name, cfg = pick, cand[pick]
    print(f"    chọn: {chosen_name}, {rounds} cây", flush=True)

    print("[4-5] Chấm fold A một lần + huấn luyện lại toàn bộ", flush=True)
    result = export(train, test, cfg, rounds)
    state["selection"] = {"name": chosen_name, "config": cfg, "screen_score": screen.get(chosen_name),
                          "curve_rounds": rounds, "dev_mean": dev_mean,
                          "dev_mean_baseline": res.get("baseline", res[pick])[1], **result,
                          "minutes": round((time.time() - t0) / 60, 1)}
    save_state(state)
    write_report(state)
    print(f"    fold A RMSLE = {result['fold_a_rmsle']:.5f} "
          f"(tính cả chuỗi toàn 0: {result['fold_a_rmsle_with_zero_series']:.5f})", flush=True)
    return state["selection"]


def write_report(state: dict) -> None:
    ex = state["experiments"]
    rows = []
    for key, e in sorted(ex.items(), key=lambda kv: (not kv[0].startswith("screen"), kv[1].get("mean", 9))):
        f = e["folds"]
        cells = " | ".join(f"{f[k]['rmsle']:.5f}" if k in f else "—" for k in DEV)
        rds = "/".join(str(f[k]["rounds"]) for k in DEV if k in f)
        delta = {k: v for k, v in e["config"].items() if v != BASE_CONFIG.get(k)}
        rows.append(f"| `{key}` | {e['lr']} | {cells} | **{e.get('mean', float('nan')):.5f}** | {rds} | "
                    f"`{json.dumps(delta, ensure_ascii=False) if delta else '—'}` |")
    sel = state.get("selection")
    sel_txt = "Chưa chạy xong bước chốt." if not sel or "curve_rounds" not in sel else f"""| Chỉ số | Giá trị |
| --- | --- |
| Cấu hình chọn | `{sel['name']}` → `{json.dumps(sel['config'], ensure_ascii=False)}` |
| RMSE trung bình B/C/D tại số cây chọn (lr {FINAL_LR}) | **{sel['dev_mean']:.5f}** (baseline T08: {sel['dev_mean_baseline']:.5f}) |
| **Fold A (Validation chính thức), số cây cố định** | **{sel['fold_a_rmsle']:.5f}** (tính cả chuỗi toàn 0: {sel['fold_a_rmsle_with_zero_series']:.5f}) |
| Số cây (đáy đường RMSE trung bình B/C/D) / huấn luyện lại (×1.05) | {sel['rounds']} / {sel['refit_rounds']} |
| Đặc trưng / dòng train (A / toàn bộ) | {sel['n_features']} / {sel['train_rows_a']:,} / {sel['train_rows_full']:,} |
| Thời gian lần chạy này | {sel['minutes']} phút |
"""
    old = state.get("selection_median")
    if old:
        sel_txt += (f"\nLần chốt trước (trung vị best_iteration × 1.05, patience 100): `{old['name']}`, "
                    f"{old['rounds']} cây → fold A **{old['fold_a_rmsle']:.5f}**, kém T08 (0.39772) "
                    f"vì dừng quá sớm; đã thay bằng cách chọn theo đường RMSE ở trên.\n")
    curves = state.get("curves", {})
    if curves:
        crow = []
        for key, e in curves.items():
            f = e["folds"]
            step = next(iter(f.values()))["step"] if f else CURVE_STEP
            at = lambda k, n: f[k]["curve"][n // step - 1] if k in f and n // step <= len(f[k]["curve"]) else None
            cells = " | ".join(f"{f[k]['best_rmse']:.5f} @ {f[k]['best_rounds']}" if k in f else "—" for k in DEV)
            ref = [at(k, 606) for k in DEV]
            ref_txt = f"{np.mean(ref):.5f}" if all(v is not None for v in ref) else "—"
            best = f"**{e['best_mean']:.5f}** @ {e['best_rounds']}" if "best_mean" in e else "—"
            crow.append(f"| `{key}` | {cells} | {best} | {ref_txt} |")
        sel_txt += f"""
### Đường RMSE theo số cây (lr {FINAL_LR}, {CURVE_TREES} cây, không early stopping)

| Thí nghiệm | B (min @ cây) | C | D | Trung bình B/C/D (min @ cây) | Trung bình tại 606 cây |
| --- | --- | --- | --- | --- | ---: |
{chr(10).join(crow)}
"""
    (REPORT_DIR / "catboost_tuning.md").write_text(f"""# Tinh chỉnh CatBoost (T11)

Sinh tự động bởi `python -m src.models.catboost_tune`. Cùng fold với T07: A = 2017-07-31
(Validation chính thức), B = 2017-07-15, C = 2017-06-29, D = 2016-07-31 (mỗi fold 16 ngày).
Cấu hình được chọn CHỈ theo B/C/D; A được chấm đúng một lần với số cây cố định (không early
stopping trên A), nên điểm A ở đây khách quan hơn điểm 0,39772 của T08 (vốn early stop trên A).

## Kết quả chốt

{sel_txt}
## Toàn bộ thí nghiệm (RMSLE từng fold, early stopping trên chính fold)

Baseline = cấu hình T08: 38 đặc trưng T05, cửa sổ 577 ngày trước fold, depth 8, l2 3,
subsample 0.8, `max_ctr_complexity=2`.

| Thí nghiệm | lr | B | C | D | Trung bình | Số cây B/C/D | Thay đổi so với baseline |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
{chr(10).join(rows)}
""", encoding="utf-8")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="T11 - tinh chỉnh CatBoost trên fold B/C/D")
    p.add_argument("--report", action="store_true", help="chỉ sinh lại báo cáo từ checkpoint")
    a = p.parse_args()
    if a.report:
        write_report(load_state())
    else:
        run()
