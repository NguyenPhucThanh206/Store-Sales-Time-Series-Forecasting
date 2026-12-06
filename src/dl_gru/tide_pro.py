"""Pure TiDE-Pro (Weekday-Aligned Residual Baseline + Multi-Scale Past + Yearly Blend).

Chạy từ thư mục gốc repo:
    python -m src.dl_gru.tide_pro

Đọc    : data/raw/{train,test,stores,holidays_events}.csv, data/processed/{train_clean,test_clean}.parquet
Ghi    : predictions/val/val_pred_tide.npy   (27664,) float32 (thang log1p, theo (series_id, date))
         predictions/test/test_pred_tide.npy (28512,) float32 (thang log1p, theo (series_id, date))
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
PRED_VAL = ROOT / "predictions" / "val"
PRED_TEST = ROOT / "predictions" / "test"

H = 16
QUAKE = ("2016-04-16", "2016-05-31")
VAL_ORIGIN = "2017-07-30"
FINAL_ORIGIN = "2017-08-15"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_raw_arrays():
    train = pd.read_csv(RAW_DIR / "train.csv", parse_dates=["date"])
    test = pd.read_csv(RAW_DIR / "test.csv", parse_dates=["date"])
    stores = pd.read_csv(RAW_DIR / "stores.csv").sort_values("store_nbr").reset_index(drop=True)
    hol = pd.read_csv(RAW_DIR / "holidays_events.csv", parse_dates=["date"])

    dates = pd.date_range(train.date.min(), test.date.max(), freq="D")
    cols = pd.MultiIndex.from_product(
        [stores.store_nbr, sorted(train.family.unique())],
        names=["store_nbr", "family"],
    )
    T, S = len(dates), len(cols)
    idx = lambda d: dates.get_loc(pd.Timestamp(d))

    def wide(df, value):
        return df.pivot(index="date", columns=["store_nbr", "family"], values=value).reindex(
            index=dates, columns=cols
        )

    sales_raw = wide(train, "sales").to_numpy(np.float64)
    promo = np.log1p(wide(pd.concat([train, test]), "onpromotion").fillna(0).to_numpy(np.float32))
    Y = np.log1p(sales_raw).astype(np.float32)

    store_of = cols.get_level_values("store_nbr").to_numpy()
    fam_of = cols.get_level_values("family").to_numpy()

    for s in stores.store_nbr:
        m = store_of == s
        closed = np.nansum(sales_raw[:, m], axis=1) == 0
        Y[np.ix_(closed, m)] = np.nan

    hol_arr = np.zeros((T, S, 5), np.float32)
    st_idx = stores.set_index("store_nbr")
    city_of = st_idx.loc[store_of, "city"].to_numpy()
    state_of = st_idx.loc[store_of, "state"].to_numpy()
    for r in hol[(~hol.transferred.astype(bool)) & hol.date.isin(dates)].itertuples():
        t = idx(r.date)
        where = {
            "National": np.ones(S, bool),
            "Regional": state_of == r.locale_name,
            "Local": city_of == r.locale_name,
        }[r.locale]
        if r.type == "Work Day":
            k = 3
        elif r.type == "Event":
            k = 4
        else:
            k = {"National": 0, "Regional": 1, "Local": 2}[r.locale]
        hol_arr[t, where, k] = 1.0

    code = lambda x: pd.factorize(x, sort=True)[0]
    static = np.stack(
        [
            code(store_of),
            code(fam_of),
            code(city_of),
            code(state_of),
            code(st_idx.loc[store_of, "type"]),
            st_idx.loc[store_of, "cluster"].to_numpy(),
        ],
        axis=1,
    ).astype(np.int64)

    return {
        "dates": dates,
        "cols": cols,
        "store_of": store_of,
        "fam_of": fam_of,
        "sales_raw": sales_raw,
        "Y": Y,
        "promo": promo,
        "hol_arr": hol_arr,
        "static": static,
        "quake_mask": np.asarray((dates >= QUAKE[0]) & (dates <= QUAKE[1])),
    }


def _group_mean(a, keys):
    out = np.empty_like(a)
    for k in np.unique(keys):
        m = keys == k
        out[:, m] = a[:, m].mean(axis=1, keepdims=True)
    return out


def build_covariates(data):
    dates = data["dates"]
    two_pi = 2 * np.pi
    doy = dates.dayofyear.to_numpy(np.float32)
    dom = dates.day.to_numpy(np.float32)
    dow = dates.dayofweek.to_numpy()
    is_payday = ((dates.day == 15) | dates.is_month_end).astype(np.float32)
    since_payday = np.where(dates.day >= 15, dates.day - 15, dates.day).astype(np.float32)

    cal_x = np.concatenate(
        [
            np.eye(7, dtype=np.float32)[dow],
            np.stack(
                [
                    is_payday,
                    since_payday / 16.0,
                    dom / 31.0,
                    np.sin(two_pi * doy / 365.25),
                    np.cos(two_pi * doy / 365.25),
                ],
                axis=1,
            ),
        ],
        axis=1,
    ).astype(np.float32)

    promo = data["promo"]
    promo_fam = _group_mean(promo, data["fam_of"])
    promo_store = _group_mean(promo, data["store_of"])
    ser_x = np.concatenate([np.stack([promo, promo_fam, promo_store], axis=2), data["hol_arr"]], axis=2).astype(np.float32)
    return cal_x, ser_x


class ResBlock(nn.Module):
    def __init__(self, n_in, n_hidden, n_out, dropout, norm=True):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, n_hidden),
            nn.ReLU(),
            nn.Linear(n_hidden, n_out),
            nn.Dropout(dropout),
        )
        self.skip = nn.Linear(n_in, n_out) if n_in != n_out else nn.Identity()
        self.norm = nn.LayerNorm(n_out) if norm else nn.Identity()

    def forward(self, x):
        return self.norm(self.net(x) + self.skip(x))


class TiDEModel(nn.Module):
    def __init__(self, L, n_cov, card, r=4, p=16, hidden=256, dropout=0.2, n_extra_past=12):
        super().__init__()
        self.L = L
        self.p = p
        dims = [8, 8, 4, 4, 2, 4]
        self.emb = nn.ModuleList([nn.Embedding(c, d) for c, d in zip(card, dims)])
        self.proj = ResBlock(n_cov, 64, r, dropout)
        enc_in = 2 * L + (L + H) * r + sum(dims) + n_extra_past
        self.encoder = nn.Sequential(
            ResBlock(enc_in, hidden, hidden, dropout),
            ResBlock(hidden, hidden, hidden, dropout),
        )
        self.decoder = nn.Sequential(
            ResBlock(hidden, hidden, hidden, dropout),
            ResBlock(hidden, hidden, H * p, dropout),
        )
        self.temporal = ResBlock(p + r + n_cov, 64, 1, 0.0, norm=False)
        self.linear_skip = nn.Linear(L, H)

    def forward(self, past_y, seen, cov, st, extra_past=None):
        z = self.proj(cov)
        e = torch.cat([emb(st[:, i]) for i, emb in enumerate(self.emb)], dim=1)
        parts = [past_y, seen, z.flatten(1), e]
        if extra_past is not None:
            parts.append(extra_past)
        d = self.decoder(self.encoder(torch.cat(parts, dim=1))).reshape(len(past_y), H, self.p)
        out = self.temporal(torch.cat([d, z[:, self.L :], cov[:, self.L :]], dim=2)).squeeze(-1)
        return out + self.linear_skip(past_y)


class GPUBatchMaker:
    def __init__(self, data, cal_x, ser_x, L=112, weekday_base=True):
        self.L = L
        self.T, self.S = data["Y"].shape
        self.weekday_base = weekday_base

        Y_np = data["Y"]
        annual_smooth_np = pd.DataFrame(Y_np).rolling(15, center=True, min_periods=1).mean().to_numpy(np.float32)

        self.Y = torch.from_numpy(Y_np).to(DEVICE)
        self.Y_valid = torch.isfinite(self.Y)
        self.Y_zero = torch.nan_to_num(self.Y, 0.0)
        self.annual = torch.from_numpy(annual_smooth_np).to(DEVICE)
        self.annual_valid = torch.isfinite(self.annual)
        self.annual_zero = torch.nan_to_num(self.annual, 0.0)

        self.promo = torch.from_numpy(data["promo"]).to(DEVICE)
        self.cal_x = torch.from_numpy(cal_x).to(DEVICE)
        self.ser_x = torch.from_numpy(ser_x).to(DEVICE)
        self.stat = torch.from_numpy(data["static"]).to(DEVICE)
        self.quake_mask = torch.from_numpy(data["quake_mask"]).to(DEVICE)
        self.dow = torch.from_numpy(data["dates"].dayofweek.to_numpy(np.int64)).to(DEVICE)

        self.n_cov = cal_x.shape[1] + ser_x.shape[2] + 1 + 8
        self.n_extra_past = 12 if weekday_base else 0
        self.offsets = torch.arange(-L + 1, H + 1, device=DEVICE)

    def make_batch(self, o_np, s_np, cut):
        o = torch.from_numpy(o_np).to(DEVICE)
        s = torch.from_numpy(s_np).to(DEVICE)
        t = o[:, None] + self.offsets[None, :]
        col = s[:, None]
        t_past = t[:, : self.L]

        past_z = self.Y_zero[t_past, col]
        seen = self.Y_valid[t_past, col]
        cnt28, sum28 = seen[:, -28:].sum(dim=1), past_z[:, -28:].sum(dim=1)
        cntL, sumL = seen.sum(dim=1), past_z.sum(dim=1)
        level = torch.where(cnt28 > 0, sum28 / cnt28.clamp(min=1), sumL / cntL.clamp(min=1))
        past_y_raw = torch.where(seen, past_z - level[:, None], 0.0)

        extra_past = None
        if self.weekday_base:
            past_dow = self.dow[t_past]
            dow_means = [
                torch.where(seen & (past_dow == d), past_y_raw, 0.0).sum(dim=1)
                / ((seen & (past_dow == d)).sum(dim=1).float() + 4.0)
                for d in range(7)
            ]
            dow_table = torch.stack(dow_means, dim=1)
            all_dow = self.dow[t.clamp(max=self.T - 1)]
            base = level[:, None] + dow_table.gather(1, all_dow)
            past_y = torch.where(seen, past_z - base[:, : self.L], 0.0)
            m7 = past_y_raw[:, -7:].sum(dim=1) / seen[:, -7:].sum(dim=1).clamp(min=1)
            m14 = past_y_raw[:, -14:].sum(dim=1) / seen[:, -14:].sum(dim=1).clamp(min=1)
            m56 = past_y_raw[:, -56:].sum(dim=1) / seen[:, -56:].sum(dim=1).clamp(min=1)
            mL = past_y_raw.sum(dim=1) / cntL.clamp(min=1)
            std28 = torch.sqrt(
                (torch.where(seen[:, -28:], (past_z[:, -28:] - level[:, None]) ** 2, 0.0).sum(dim=1) / cnt28.clamp(min=1)) + 1e-6
            )
            extra_past = torch.stack(dow_means + [m7, m14, m56, mL, std28], dim=1)
        else:
            base = level[:, None].expand(-1, self.L + H)
            past_y = past_y_raw

        p = self.promo[t.clamp(max=self.T - 1), col]
        rel = p - p[:, self.L - 28 : self.L].mean(dim=1, keepdim=True)
        extras = []
        for lag, (zmat, vmat) in [
            (364, (self.Y_zero, self.Y_valid)),
            (365, (self.Y_zero, self.Y_valid)),
            (728, (self.Y_zero, self.Y_valid)),
            (364, (self.annual_zero, self.annual_valid)),
        ]:
            raw_t = t - lag
            t_idx = raw_t.clamp(0, self.T - 1)
            vals = zmat[t_idx, col]
            ok = (raw_t >= 0) & vmat[t_idx, col]
            extras.extend([torch.where(ok, vals - level[:, None], 0.0), ok.float()])

        cov = torch.cat(
            [self.cal_x[t.clamp(max=self.T - 1)], self.ser_x[t.clamp(max=self.T - 1), col], rel[:, :, None], torch.stack(extras, dim=-1)],
            dim=2,
        )

        tf = t[:, self.L :]
        allowed = tf <= cut
        tf_clamped = tf.clamp(max=self.T - 1)
        mask = allowed & self.Y_valid[tf_clamped, col] & (~self.quake_mask[tf_clamped])
        base_fut = base[:, self.L :]
        y = torch.where(mask, self.Y_zero[tf_clamped, col] - base_fut, 0.0)
        return past_y, seen.float(), cov, self.stat[s], extra_past, y, mask.float(), base_fut


def train_one_seed(data, bm, cut, seed, steps=12000, batch=1024, lr=1e-3):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    card = (data["static"].max(axis=0) + 1).tolist()
    model = TiDEModel(L=bm.L, n_cov=bm.n_cov, card=card, n_extra_past=bm.n_extra_past).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    first = max(data["dates"].get_loc(pd.Timestamp("2015-01-01")), bm.L)
    use_amp = DEVICE == "cuda"

    model.train()
    for _ in range(steps):
        o = rng.integers(first, cut, batch)
        s = rng.integers(0, bm.S, batch)
        past_y, seen, cov, st, extra_past, y, mask, _ = bm.make_batch(o, s, cut)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            pred = model(past_y, seen, cov, st, extra_past)
            loss = (((pred - y) ** 2) * mask).sum() / mask.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sch.step()

    model.eval()
    with torch.no_grad():
        o = np.full(bm.S, cut, dtype=np.int64)
        s = np.arange(bm.S, dtype=np.int64)
        past_y, seen, cov, st, extra_past, _, _, base_fut = bm.make_batch(o, s, cut)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            res = model(past_y, seen, cov, st, extra_past)
        return torch.clamp(res.float() + base_fut, min=0.0).cpu().numpy().T


def zero_rule(pred, sales_raw, origin, n=365):
    out = pred.copy()
    out[:, np.nan_to_num(sales_raw[origin - n + 1 : origin + 1]).sum(0) == 0] = 0
    return out


def align_and_save(pred_val, pred_test, data):
    dates, cols = data["dates"], data["cols"]
    o_val = dates.get_loc(pd.Timestamp(VAL_ORIGIN))
    o_test = dates.get_loc(pd.Timestamp(FINAL_ORIGIN))

    tr = pd.read_parquet(PROC_DIR / "train_clean.parquet")
    te = pd.read_parquet(PROC_DIR / "test_clean.parquet")
    val_df = tr[tr["is_val"] == 1].sort_values(["series_id", "date"])
    test_df = te.sort_values(["series_id", "date"])

    def _to_1d(arr, origin, target_df):
        frame = pd.DataFrame(arr, index=dates[origin + 1 : origin + 1 + H], columns=cols)
        frame.index.name = "date"
        long = frame.stack(["store_nbr", "family"], future_stack=True).rename("pred").reset_index()
        merged = target_df[["series_id", "date", "store_nbr", "family"]].merge(
            long, on=["date", "store_nbr", "family"], how="left", validate="one_to_one"
        )
        return merged["pred"].to_numpy(np.float32)

    PRED_VAL.mkdir(parents=True, exist_ok=True)
    PRED_TEST.mkdir(parents=True, exist_ok=True)
    val_1d = _to_1d(pred_val, o_val, val_df)
    test_1d = _to_1d(pred_test, o_test, test_df)
    np.save(PRED_VAL / "val_pred_tide.npy", val_1d)
    np.save(PRED_TEST / "test_pred_tide.npy", test_1d)
    print(f"Saved {PRED_VAL / 'val_pred_tide.npy'} {val_1d.shape} | {PRED_TEST / 'test_pred_tide.npy'} {test_1d.shape}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--val-seeds", type=int, nargs="+", default=[42, 123])
    ap.add_argument("--final-seeds", type=int, nargs="+", default=[42, 123, 7, 2024])
    args = ap.parse_args()

    t0 = time.time()
    data = load_raw_arrays()
    cal_x, ser_x = build_covariates(data)
    bm_wk = GPUBatchMaker(data, cal_x, ser_x, L=112, weekday_base=True)

    o_val = data["dates"].get_loc(pd.Timestamp(VAL_ORIGIN))
    o_test = data["dates"].get_loc(pd.Timestamp(FINAL_ORIGIN))
    pred_val = zero_rule(np.mean([train_one_seed(data, bm_wk, o_val, s, steps=args.steps) for s in args.val_seeds], axis=0), data["sales_raw"], o_val)
    pred_test = zero_rule(np.mean([train_one_seed(data, bm_wk, o_test, s, steps=args.steps) for s in args.final_seeds], axis=0), data["sales_raw"], o_test)
    align_and_save(pred_val, pred_test, data)
    print(f"Done in {(time.time() - t0) / 60:.1f} min.")


if __name__ == "__main__":
    main()
