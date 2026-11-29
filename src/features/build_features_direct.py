"""Đặc trưng cho dự báo TRỰC TIẾP nhiều horizon (direct multi-horizon) - bản của Nhóm trưởng.

Chạy từ thư mục gốc repo:
    python -m src.features.build_features_direct
    python -m src.features.build_features_direct --start-date 2016-06-01 --origin-step 7

Ý tưởng
-------
Mỗi mẫu huấn luyện là bộ ba (chuỗi, mốc dự báo T, horizon h):  dự đoán doanh số ngày d = T + h
(h = 1..16) chỉ dùng thông tin đã biết đến hết ngày T.  Nhờ vậy mô hình thấy rõ doanh số
của những ngày sát T (lag 0, 1, 2, ...), thứ mà phiên bản "lag >= 16" không có.
  - Đặc trưng "neo ở mốc T": lag 0..13, 14, 21, 28, trung bình/độ lệch trượt, ewm, tỉ lệ ngày 0,
    số ngày kể từ lần bán gần nhất, mức trung bình theo cửa hàng / nhóm hàng, transactions...
  - Đặc trưng "theo ngày đích d": lịch, lễ theo cửa hàng, dầu, khuyến mãi (biết trước), doanh số
    cùng thứ trong tuần gần nhất đã biết (d-7k với d-7k <= T), cùng thứ năm trước (d-364) ...
  - Cột `horizon` cho mô hình biết đang dự báo xa bao nhiêu ngày.

Các mốc T lấy cách nhau `--origin-step` ngày (mặc định 7) để dữ liệu không quá lớn.
  - Validation: mốc T_val = ngày cuối của train - 16 (2017-07-30), h = 1..16  -> is_val = 1
  - Test      : mốc T = ngày cuối của train (2017-08-15), h = 1..16

Đầu ra (data/processed/), có hậu tố _direct để không đè bản lag>=16:
  train_fe_direct.parquet: series_id, date (ngày đích), origin (mốc T), is_val, sales_log1p (mục tiêu), đặc trưng...
  test_fe_direct.parquet : id, series_id, date, đặc trưng...   (cùng thứ tự với test_clean)
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "processed"

HORIZON = 16
NEAR_LAGS = list(range(0, 14)) + [14, 21, 28]       # y[T - j]
ROLL_WINDOWS = [3, 7, 14, 28, 56, 112]
STD_WINDOWS = [7, 14, 28]
EWM_SPANS = [7, 28]
QUAKE = pd.Timestamp("2016-04-16")
CAT_COLS = ["store_nbr", "family", "city", "state", "type"]


# ----------------------------------------------------------------------------- helpers
def _nanmean_np(arrs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.stack(arrs), axis=0).astype("float32")


def _f32(df) -> np.ndarray:
    return df.to_numpy(dtype="float32")


def _holiday_arrays(holidays, stores, dates):
    """Ma trận (ngày x cửa hàng): lễ quốc gia / vùng / địa phương, sự kiện, khoảng cách tới lễ."""
    store_nbrs = np.sort(stores["store_nbr"].unique())
    st = stores.set_index("store_nbr").loc[store_nbrs]
    state, city = st["state"].to_numpy(), st["city"].to_numpy()
    n_d, n_s = len(dates), len(store_nbrs)
    hol = {k: np.zeros((n_d, n_s), "int8") for k in ("National", "Regional", "Local")}
    event = np.zeros((n_d, n_s), "int8")

    h = holidays.copy()
    transferred = h["transferred"].astype(str).str.lower().eq("true")
    h = h[~((h["type"] == "Holiday") & transferred)]   # lễ bị dời: ngày gốc không còn là lễ
    h = h[h["type"] != "Work Day"]
    pos = dates.get_indexer(h["date"])
    for p, typ, locale, name in zip(pos, h["type"], h["locale"], h["locale_name"]):
        if p < 0:
            continue
        if locale == "National":
            cols = slice(None)
        elif locale == "Regional":
            cols = state == name
        elif locale == "Local":
            cols = city == name
        else:
            continue
        if typ == "Event":
            event[p, cols] = 1
        else:
            hol[locale][p, cols] = 1

    anyh = np.maximum(np.maximum(hol["National"], hol["Regional"]), hol["Local"])
    d_next = np.full((n_d, n_s), 8, "int8")
    d_prev = np.full((n_d, n_s), 8, "int8")
    idx = np.arange(n_d)
    for j in range(n_s):
        hp = np.flatnonzero(anyh[:, j])
        if len(hp) == 0:
            continue
        k = np.searchsorted(hp, idx, side="left")
        nxt = np.where(k < len(hp), hp[np.minimum(k, len(hp) - 1)] - idx, 8)
        d_next[:, j] = np.minimum(nxt, 8)
        k2 = np.searchsorted(hp, idx, side="right") - 1
        prv = np.where(k2 >= 0, idx - hp[np.maximum(k2, 0)], 8)
        d_prev[:, j] = np.minimum(prv, 8)

    return store_nbrs, {
        "hol_national": hol["National"], "hol_regional": hol["Regional"], "hol_local": hol["Local"],
        "hol_any": anyh, "event": event, "days_to_hol": d_next, "days_since_hol": d_prev,
    }


# ----------------------------------------------------------------------------- main builder
def build_features(train, test, stores, oil, holidays, trans,
                   start_date="2016-01-01", origin_step=7):
    series_map = (test[["series_id", "store_nbr", "family"]].drop_duplicates()
                  .sort_values("series_id").reset_index(drop=True))
    n_s = len(series_map)
    assert series_map["series_id"].tolist() == list(range(n_s)), "series_id phải chạy 0..N-1"
    sto = series_map["store_nbr"].to_numpy()
    fam = series_map["family"].astype(str).to_numpy()

    dates = pd.date_range(train["date"].min(), test["date"].max(), freq="D")
    n_d = len(dates)
    train_end = train["date"].max()
    t_origin = int(dates.get_loc(train_end))            # mốc dự báo cho Test
    v_origin = t_origin - HORIZON                       # mốc dự báo cho Validation
    start_idx = int(dates.searchsorted(pd.Timestamp(start_date)))
    m_lo = -((v_origin - start_idx) // origin_step)
    m_hi = (t_origin - 1 - v_origin) // origin_step
    origins = v_origin + origin_step * np.arange(m_lo, m_hi + 1)   # luôn chứa v_origin
    assert v_origin in origins and origins.max() < t_origin
    print(f"{len(origins)} mốc dự báo, từ {dates[origins.min()].date()} đến {dates[origins.max()].date()}")

    cols = np.arange(n_s)
    Y = (train.pivot(index="date", columns="series_id", values="sales_log1p")
         .reindex(index=dates, columns=cols).astype("float32"))
    Ynp = Y.to_numpy()

    # ---------------- đặc trưng neo ở mốc T:  A[name][t, s]  (dùng với chỉ số của T)
    A = {}
    for j in NEAR_LAGS:
        A[f"lag_{j}"] = _f32(Y.shift(j) if j else Y)
    roll = {}
    for w in ROLL_WINDOWS:
        roll[w] = Y.rolling(w, min_periods=max(1, w // 4)).mean()
        A[f"roll_mean_{w}"] = _f32(roll[w])
    for w in STD_WINDOWS:
        A[f"roll_std_{w}"] = _f32(Y.rolling(w, min_periods=3).std())
    for sp in EWM_SPANS:
        A[f"ewm_{sp}"] = _f32(Y.ewm(span=sp, adjust=False, ignore_na=True).mean())
    Z = (Y == 0).astype("float32").where(Y.notna())
    A["zero_frac_7"] = _f32(Z.rolling(7, min_periods=3).mean())
    A["zero_frac_28"] = _f32(Z.rolling(28, min_periods=7).mean())
    A["trend_7_28"] = _f32(roll[7] - roll[28])
    A["trend_28_112"] = _f32(roll[28] - roll[112])
    A["store_mean_28"] = _f32(roll[28].T.groupby(sto).transform("mean").T)
    A["family_mean_28"] = _f32(roll[28].T.groupby(fam).transform("mean").T)
    A["store_mean_7"] = _f32(roll[7].T.groupby(sto).transform("mean").T)
    A["family_mean_7"] = _f32(roll[7].T.groupby(fam).transform("mean").T)
    del roll, Z

    tt = np.arange(n_d)[:, None]
    last_pos = pd.DataFrame(np.where(Ynp > 0, tt.astype("float32"), np.nan)).ffill().to_numpy("float32")
    A["days_since_sale"] = (tt - last_pos).astype("float32")      # số ngày kể từ lần bán > 0 gần nhất
    del last_pos
    notna = ~np.isnan(Ynp)
    firstobs = notna.argmax(axis=0)
    age = tt - firstobs[None, :]
    A["series_age"] = np.where(notna.any(axis=0)[None, :] & (age >= 0), age, np.nan).astype("float32")
    del notna, age

    # ---------------- khuyến mãi (biết trước kể cả tập test)
    P = (pd.concat([train[["date", "series_id", "onpromotion"]], test[["date", "series_id", "onpromotion"]]])
         .pivot(index="date", columns="series_id", values="onpromotion")
         .reindex(index=dates, columns=cols).fillna(0).astype("float32"))
    pr7 = P.rolling(7, min_periods=1).mean()
    A["promo_roll7_T"] = _f32(pr7)

    # ---------------- transactions (chỉ có đến hết train) - neo ở mốc T
    store_nbrs, harr = _holiday_arrays(holidays, stores, dates)
    store_col = np.searchsorted(store_nbrs, sto)
    Tl = np.log1p(trans.pivot(index="date", columns="store_nbr", values="transactions")
                  .reindex(index=dates, columns=store_nbrs))
    A["tx_roll7_T"] = _f32(Tl.rolling(7, min_periods=1).mean())[:, store_col]
    A["tx_roll28_T"] = _f32(Tl.rolling(28, min_periods=3).mean())[:, store_col]
    del Tl

    # ---------------- đặc trưng theo NGÀY ĐÍCH d:  B[name][d, s]
    # khuyến mãi 7 ngày tới: dùng các ngày hiện có (cuối tập test có ít ngày hơn) để không sinh NaN
    fwd7 = P.iloc[::-1].rolling(7, min_periods=1).mean().iloc[::-1]
    B = {
        "promo_d": _f32(P), "promo_dm1": _f32(P.shift(1)), "promo_dp1": _f32(P.shift(-1).fillna(P)),
        "promo_roll7": _f32(pr7), "promo_fwd7": _f32(fwd7),
    }
    del fwd7
    del P, pr7
    Ysh = {L: _f32(Y.shift(L)) for L in [7, 14, 21, 28, 35, 42, 357, 364, 371]}
    B["lag_364_d"] = Ysh[364]
    B["yearly_mean3"] = _nanmean_np([Ysh[357], Ysh[364], Ysh[371]])
    for name, arr in harr.items():
        B[name] = arr[:, store_col]

    # ---------------- vector theo ngày D[name][d]  (lịch, dầu)
    D = {
        "dow": dates.dayofweek.to_numpy("int8"), "dom": dates.day.to_numpy("int8"),
        "month": dates.month.to_numpy("int8"), "doy": dates.dayofyear.to_numpy("int16"),
        "is_payday": ((dates.day == 15) | dates.is_month_end).astype("int8"),
        "quake": (((dates - QUAKE).days >= 0) & ((dates - QUAKE).days <= 30)).astype("int8"),
    }
    o = oil.set_index("date")["dcoilwtico"].reindex(dates).interpolate(limit_direction="both")
    D["oil"] = o.to_numpy("float32")
    D["oil_roll7"] = o.rolling(7, min_periods=1).mean().to_numpy("float32")

    # ---------------- thuộc tính tĩnh (lưu mã số, đổi thành category ở cuối)
    stat = series_map.merge(stores, on="store_nbr", how="left")
    cat_codes, cat_levels = {}, {}
    for c in CAT_COLS:
        vals = stat[c].to_numpy()
        levels = np.sort(pd.unique(vals))
        cat_levels[c] = levels
        cat_codes[c] = pd.Categorical(vals, categories=levels).codes.astype("int16")
    cluster = stat["cluster"].to_numpy().astype("int8")

    # ---------------- sinh một khối dòng cho một horizon
    def make_block(T_idx, h):
        d_idx = T_idx + h
        n_o = len(T_idx)
        f = {}
        for name, arr in A.items():
            f[name] = arr[T_idx].ravel()
        for name, arr in B.items():
            f[name] = arr[d_idx].ravel()
        L0 = 7 * int(np.ceil(h / 7))                       # cùng thứ trong tuần, d - L0 <= T
        dl = [Ysh[L0 + 7 * j][d_idx].ravel() for j in range(4)]
        for j, a in enumerate(dl):
            f[f"dowlag_{j + 1}"] = a
        f["dow_mean_4"] = _nanmean_np(dl)
        f["dow_effect"] = f["dow_mean_4"] - f["roll_mean_28"]
        f["promo_change"] = f["promo_roll7"] - f["promo_roll7_T"]
        for name, vec in D.items():
            f[name] = np.repeat(vec[d_idx], n_s)
        f["horizon"] = np.full(n_o * n_s, h, "int8")
        for c in CAT_COLS:
            f[c] = np.tile(cat_codes[c], n_o)
        f["cluster"] = np.tile(cluster, n_o)
        return f, d_idx

    def finish(parts):
        out = {}
        for name in list(parts):
            out[name] = np.concatenate(parts.pop(name))
        for c in CAT_COLS:
            out[c] = pd.Categorical.from_codes(out[c], categories=cat_levels[c])
        return out

    # ---------------- tập huấn luyện + validation
    parts = {}
    sid_one = np.arange(n_s, dtype="int16")
    for h in range(1, HORIZON + 1):
        f, d_idx = make_block(origins, h)
        y = Ynp[d_idx].ravel()
        m = ~np.isnan(y)
        f["sales_log1p"] = y
        f["series_id"] = np.tile(sid_one, len(origins))
        f["date"] = np.repeat(dates.values[d_idx], n_s)
        f["origin"] = np.repeat(dates.values[origins], n_s)
        for name, arr in f.items():
            parts.setdefault(name, []).append(arr[m])
        del f
    tr = finish(parts)
    is_val = (tr["origin"] == dates[v_origin].to_datetime64()).astype("int8")
    lead = ["series_id", "date", "origin", "sales_log1p"]
    feat_names = [c for c in tr if c not in lead]
    train_fe = pd.DataFrame({"series_id": tr["series_id"], "date": tr["date"], "origin": tr["origin"],
                             "is_val": is_val, "sales_log1p": tr["sales_log1p"].astype("float32"),
                             **{c: tr[c] for c in feat_names}})
    del tr

    # ---------------- tập test: một mốc T = ngày cuối train, h = 1..16
    parts = {}
    for h in range(1, HORIZON + 1):
        f, d_idx = make_block(np.array([t_origin]), h)
        f["series_id"] = sid_one
        for name, arr in f.items():
            parts.setdefault(name, []).append(arr)
    te_all = finish(parts)
    te_all = pd.DataFrame({c: te_all[c] for c in ["series_id"] + feat_names})

    te = test[["id", "series_id", "date"]].reset_index(drop=True)
    h_te = (te["date"] - train_end).dt.days.to_numpy()
    assert h_te.min() == 1 and h_te.max() == HORIZON, "test phải là 16 ngày kế tiếp"
    rows = (h_te - 1) * n_s + te["series_id"].to_numpy().astype("int64")
    test_fe = pd.concat([te, te_all[feat_names].iloc[rows].reset_index(drop=True)], axis=1)
    return train_fe, test_fe


def run(raw_dir=RAW_DIR, out_dir=OUT_DIR, start_date="2016-01-01", origin_step=7):
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    train = pd.read_parquet(out_dir / "train_clean.parquet")
    test = pd.read_parquet(out_dir / "test_clean.parquet")
    stores = pd.read_csv(raw_dir / "stores.csv")
    oil = pd.read_csv(raw_dir / "oil.csv", parse_dates=["date"])
    holidays = pd.read_csv(raw_dir / "holidays_events.csv", parse_dates=["date"])
    trans = pd.read_csv(raw_dir / "transactions.csv", parse_dates=["date"])

    train_fe, test_fe = build_features(train, test, stores, oil, holidays, trans, start_date, origin_step)
    train_fe.to_parquet(out_dir / "train_fe_direct.parquet", index=False)
    test_fe.to_parquet(out_dir / "test_fe_direct.parquet", index=False)

    n_feat = train_fe.shape[1] - 5
    print(f"train_fe: {train_fe.shape} | test_fe: {test_fe.shape} | {n_feat} đặc trưng")
    print(f"validation: {int(train_fe['is_val'].sum()):,} dòng")
    return train_fe, test_fe


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", default=RAW_DIR)
    p.add_argument("--out-dir", default=OUT_DIR)
    p.add_argument("--start-date", default="2016-01-01",
                   help="Mốc dự báo sớm nhất dùng để huấn luyện (lag vẫn nhìn về trước nữa).")
    p.add_argument("--origin-step", type=int, default=7,
                   help="Khoảng cách (ngày) giữa hai mốc dự báo. Nhỏ hơn = nhiều dữ liệu hơn, tốn RAM hơn.")
    a = p.parse_args()
    run(a.raw_dir, a.out_dir, a.start_date, a.origin_step)
