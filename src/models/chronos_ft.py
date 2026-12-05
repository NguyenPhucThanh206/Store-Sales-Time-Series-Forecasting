"""
Owner: An Đức Minh Trí (24021645) - Nghiên cứu Chronos (fine-tune)
Fine-tune Chronos-2 trên dữ liệu nhóm: sales_log1p + các biến biết trước theo COV_SETS
("promo": chỉ log1p(onpromotion); "cal5": thêm ngày lương, ngày trong tháng, lễ quốc gia, lễ địa phương).

    # cần venv GPU, xem docs/chronos_gpu_amd.md
    python -m src.models.chronos_ft --config s1000_lr1e-5 --folds B,C,D      # chọn cấu hình theo B/C/D
    python -m src.models.chronos_ft --config s1000_lr1e-5 --folds A --test   # chấm A một lần + dự báo test
    python -m src.models.chronos_ft --config cal5_s1000_lr3e-5 --folds B,C,D # bản có biến lịch

Không rò rỉ: với mỗi fold, mô hình chỉ thấy các ngày TRƯỚC ngày bắt đầu fold (cửa sổ huấn luyện được
Chronos2Dataset lấy ngẫu nhiên bên trong lịch sử đó); với test, thấy toàn bộ train tới 2017-08-15.
Cấu hình (số bước, learning rate) chọn theo trung bình B/C/D; A chỉ chấm một lần.

Đầu ra: predictions/val/val_pred_chronos_ft_<config>.npy, predictions/test/test_pred_chronos_ft_<config>.npy,
predictions/experiments/chronos_ft/fold{B,C,D}_chronos_ft_<config>.npy (gitignore), reports/chronos_ft_results.json. Không lưu checkpoint (mỗi bản ~480 MB); chạy lại để tái tạo.
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

from src.features.build_features import PROC_DIR
from src.models import chronos_zs as zs

STATE_PATH = zs.REPORT_DIR / "chronos_ft_results.json"
FOLD_PRED_DIR = zs.PRED_DIR / "experiments" / "chronos_ft"
COV_SETS = {
    "promo": ["promo"],
    "cal5": ["promo", "is_payday", "day_of_month", "hol_national", "hol_local_any"],
}
# biến thể dự báo (chronos_zs.VARIANTS) tương ứng với từng tập biến
VARIANT_OF = {"promo": "c2_log_promo", "cal5": "c2_log_cal5"}
zs.VARIANTS.setdefault("c2_log_cal5", {"model": "amazon/chronos-2", "scale": "log", "covs": COV_SETS["cal5"]})

CONFIGS = {
    "s500_lr1e-5": {"num_steps": 500, "learning_rate": 1e-5},
    "s1000_lr1e-5": {"num_steps": 1000, "learning_rate": 1e-5},
    "s2000_lr1e-5": {"num_steps": 2000, "learning_rate": 1e-5},
    "s1000_lr1e-6": {"num_steps": 1000, "learning_rate": 1e-6},
    "s1000_lr3e-5": {"num_steps": 1000, "learning_rate": 3e-5},
    "s1000_lr1e-4": {"num_steps": 1000, "learning_rate": 1e-4},
    "s2000_lr3e-5": {"num_steps": 2000, "learning_rate": 3e-5},
    "smoke": {"num_steps": 20, "learning_rate": 1e-5},
    # có biến lịch: mỗi chuỗi chiếm 6 hàng trong batch (target + 5 biến) thay vì 2
    "cal5_s1000_lr3e-5": {"num_steps": 1000, "learning_rate": 3e-5, "covs": "cal5"},
    "cal5_s2000_lr3e-5": {"num_steps": 2000, "learning_rate": 3e-5, "covs": "cal5"},
    "cal5_smoke": {"num_steps": 20, "learning_rate": 3e-5, "covs": "cal5"},
}
CONTEXT_LENGTH = 1024       # cửa sổ huấn luyện; đủ 2-3 năm theo ngày, nhẹ hơn mặc định 8192
BATCH_SIZE = 128            # số "chuỗi" mỗi batch (target + covariate tính riêng)


def covs_of(cfg_name):
    """Tên tập biến (khóa của COV_SETS) mà cấu hình dùng; mặc định chỉ promo."""
    return CONFIGS[cfg_name].get("covs", "promo")


def train_inputs(clean: pd.DataFrame, start: pd.Timestamp, covs=("promo",)):
    """Lịch sử trước `start` ở dạng Chronos-2 PreparedInput, mọi biến trong `covs` là biến biết trước."""
    from chronos.chronos2.preprocess import from_list_of_dicts

    covs = list(covs)
    cov = zs.covariate_table()
    hist = clean.loc[clean["date"] < start, ["series_id", "date", "sales_log1p"]].astype({"series_id": "int64"})
    hist = hist.merge(cov[["series_id", "date"] + covs], on=["series_id", "date"], how="left")
    if hist[covs].isna().any().any():
        raise ValueError("Thiếu covariate trong lịch sử")
    data = [{"target": g["sales_log1p"].to_numpy("float32"),
             "past_covariates": {c: g[c].to_numpy("float32") for c in covs}}
            for _, g in hist.groupby("series_id", sort=True)]
    return from_list_of_dicts(data, prediction_length=zs.HORIZON, known_covariates_names=covs)


def finetune(clean, start, cfg_name, tag):
    """Vòng huấn luyện tự viết (thay cho Chronos2Pipeline.fit): HF Trainer cần torch.distributed,
    mà PyTorch ROCm trên Windows không có. Mặc định giống fit(): AdamW, lr giảm tuyến tính về 0,
    không warmup, clip grad 1.0, loss quantile của chính mô hình. Trên GPU dùng autocast bf16
    (RX 9060 XT: 0.67 s/bước so với 5.2 s/bước fp32 ở context 1024, batch 128); dự báo vẫn fp32."""
    import random
    from copy import deepcopy

    from chronos import Chronos2Pipeline
    from chronos.chronos2.dataset import Chronos2Dataset, DatasetMode
    from chronos.chronos2.model import Chronos2Model

    base = zs.load_pipeline("amazon/chronos-2")
    cfg = CONFIGS[cfg_name]
    n = cfg["num_steps"]
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    device = base.model.device
    model = Chronos2Model(deepcopy(base.model.config)).to(device)
    model.load_state_dict(base.model.state_dict())
    model.train()
    ds = Chronos2Dataset(inputs=train_inputs(clean, start, COV_SETS[covs_of(cfg_name)]),
                         context_length=CONTEXT_LENGTH,
                         prediction_length=zs.HORIZON, batch_size=BATCH_SIZE,
                         output_patch_size=base.model_output_patch_size, min_past=zs.HORIZON,
                         mode=DatasetMode.TRAIN)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1 - s / n)
    batches, losses, t0 = iter(ds), [], time.time()
    for step in range(n):
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in next(batches).items()}
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss = model(**batch).loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.detach()))
        if (step + 1) % max(n // 10, 1) == 0:
            print(f"    [{tag}] bước {step + 1}/{n}: loss {np.mean(losses[-max(n // 10, 1):]):.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    model.eval()
    return Chronos2Pipeline(model=model), time.time() - t0, losses


def load_state():
    return json.loads(STATE_PATH.read_text(encoding="utf-8")) if STATE_PATH.exists() else {}


def save_state(state):
    STATE_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def run_fold(clean, cfg_name, fold, state):
    start = pd.Timestamp(zs.FOLDS[fold])
    rows = clean.loc[clean["date"].ge(start) & clean["date"].lt(start + pd.Timedelta(days=zs.HORIZON))]
    rows = rows.sort_values(["series_id", "date"])
    pipe, train_secs, losses = finetune(clean, start, cfg_name, fold)
    fc = zs.forecast(clean, start, VARIANT_OF[covs_of(cfg_name)], pipe=pipe)
    ok = rows["sales_log1p"].notna().to_numpy()
    y = rows["sales_log1p"].to_numpy()[ok]
    scores = {how: zs.rmsle(y, zs.align(rows, start, zs.point(fc, how))[ok]) for how in ("q0.5", "qmean")}
    fold_pred = zs.align(rows, start, zs.point(fc))
    if fold == "A":
        assert len(fold_pred) == 27664
        np.save(zs.PRED_DIR / "val" / f"val_pred_chronos_ft_{cfg_name}.npy", fold_pred)
    else:   # dự báo B/C/D (xếp theo series_id, date) để trộn/kiểm chứng ensemble; thư mục này bị gitignore
        FOLD_PRED_DIR.mkdir(parents=True, exist_ok=True)
        np.save(FOLD_PRED_DIR / f"fold{fold}_chronos_ft_{cfg_name}.npy", fold_pred)
    old = state.get(cfg_name, {}).get(fold)
    if old:
        print(f"  (chạy lại; lần trước qmean {old['rmsle_qmean']:.5f})", flush=True)
    state.setdefault(cfg_name, {"config": CONFIGS[cfg_name], "context_length": CONTEXT_LENGTH,
                                "batch_size": BATCH_SIZE})[fold] = {
        **{f"rmsle_{k}": v for k, v in scores.items()}, "train_seconds": round(train_secs, 1),
        "loss_first_last": [round(float(np.mean(losses[:20])), 4), round(float(np.mean(losses[-20:])), 4)]}
    save_state(state)
    print(f"  {cfg_name:14s} fold {fold}: qmean {scores['qmean']:.5f} | median {scores['q0.5']:.5f} "
          f"(fine-tune {train_secs:.0f}s)", flush=True)
    del pipe
    torch.cuda.empty_cache()


def run_test(clean, cfg_name):
    test = pd.read_parquet(PROC_DIR / "test_clean.parquet").sort_values(["series_id", "date"])
    pipe, _, _ = finetune(clean, zs.TEST_START, cfg_name, "full")
    fc = zs.forecast(clean, zs.TEST_START, VARIANT_OF[covs_of(cfg_name)], pipe=pipe)
    pred = zs.align(test, zs.TEST_START, zs.point(fc))
    assert len(pred) == 28512 and np.isfinite(pred).all()
    np.save(zs.PRED_DIR / "test" / f"test_pred_chronos_ft_{cfg_name}.npy", pred)
    print(f"  {cfg_name}: đã lưu test_pred_chronos_ft_{cfg_name}.npy {pred.shape}", flush=True)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Fine-tune Chronos-2 theo fold")
    p.add_argument("--config", required=True, choices=list(CONFIGS))
    p.add_argument("--folds", default="B,C,D")
    p.add_argument("--test", action="store_true")
    p.add_argument("--rerun", action="store_true", help="chạy lại cả fold đã có điểm (ghi đè điểm cũ)")
    a = p.parse_args()
    print(f"device: {zs.DEVICE}", flush=True)
    clean = pd.read_parquet(PROC_DIR / "train_clean.parquet").sort_values(["series_id", "date"])
    state = load_state()
    for f in a.folds.split(","):
        if f and (a.rerun or f not in state.get(a.config, {})):
            run_fold(clean, a.config, f, state)
    if a.test:
        run_test(clean, a.config)
