"""
Owner  : Doãn Duy Lợi (24021549) – Task T04
Mô tả  : Pipeline cửa sổ trượt L=30 ngày quá khứ → 16 ngày tương lai
         cho 1.782 chuỗi (54 store × 33 family).
         Bao gồm:
           • StoreSalesDataset  – PyTorch Dataset cho Training / Validation
           • StoreSalesTestDataset – PyTorch Dataset cho Inference trên test.csv
           • build_dataloaders()  – Hàm tiện ích tạo DataLoader train/val/test
Input  : data/processed/train_clean.parquet  (output của Thành – T02)
         data/raw/stores.csv                 (thông tin cluster)
         data/processed/val_dates.json       (danh sách ngày Validation)
         data/raw/test.csv                   (tập test Kaggle)
"""

import json
import pathlib
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

# ──────────────────────────────────────────────────────────────
# 0.  ĐƯỜNG DẪN MẶC ĐỊNH
# ──────────────────────────────────────────────────────────────
ROOT = pathlib.Path(__file__).resolve().parents[2]        # Store-Sales-…/
RAW  = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"

# ──────────────────────────────────────────────────────────────
# 1.  BẢNG MÃ HÓA CÁC BIẾN PHÂN LOẠI (categorical encoding)
# ──────────────────────────────────────────────────────────────
def _build_category_maps(
    train_df: pd.DataFrame,
    stores_df: pd.DataFrame,
) -> Dict[str, Dict]:
    """
    Xây dựng bảng ánh xạ category → index (bắt đầu từ 0) cho 3 biến:
      • store_nbr  : 1‑54  → 0‑53
      • family     : 33 loại → 0‑32
      • cluster    : giá trị trong stores.csv → 0‑(K−1)

    Trả về dict: { "store_nbr": {val: idx}, "family": {...}, "cluster": {...} }
    """
    cat_maps: Dict[str, Dict] = {}

    # store_nbr
    unique_stores = sorted(train_df["store_nbr"].unique())
    cat_maps["store_nbr"] = {v: i for i, v in enumerate(unique_stores)}

    # family
    unique_families = sorted(train_df["family"].unique())
    cat_maps["family"] = {v: i for i, v in enumerate(unique_families)}

    # cluster (lấy từ stores.csv, merge qua store_nbr)
    unique_clusters = sorted(stores_df["cluster"].unique())
    cat_maps["cluster"] = {v: i for i, v in enumerate(unique_clusters)}

    return cat_maps


def _store_to_cluster(stores_df: pd.DataFrame) -> Dict[int, int]:
    """Trả về dict store_nbr → cluster."""
    return dict(zip(stores_df["store_nbr"], stores_df["cluster"]))


# ──────────────────────────────────────────────────────────────
# 2.  DYNAMIC FEATURES (chuỗi đặc trưng thay đổi theo ngày)
# ──────────────────────────────────────────────────────────────
# Các cột được chọn làm chuỗi đặc trưng đầu vào (dynamic features).
# Nếu cột nào không tồn tại trong parquet thì bỏ qua.
_DYNAMIC_COLS_CANDIDATES = [
    "log_sales",        # biến mục tiêu (đã log1p)
    "onpromotion",      # số sản phẩm khuyến mãi
    "sin_dow",          # chu kỳ ngày trong tuần (sin)
    "cos_dow",          # chu kỳ ngày trong tuần (cos)
    "sin_month",        # chu kỳ tháng trong năm (sin)
    "cos_month",        # chu kỳ tháng trong năm (cos)
    "sin_day",          # chu kỳ ngày trong tháng (sin)
    "cos_day",          # chu kỳ ngày trong tháng (cos)
    "dayofweek",        # 0=Mon … 6=Sun
    "day",              # ngày trong tháng
    "month",            # tháng
    "is_payday",        # cờ ngày lương (15 & cuối tháng)
    "is_holiday",       # cờ ngày lễ
    "days_to_holiday",  # khoảng cách đến ngày lễ gần nhất
    "oil_price",        # giá dầu (đã nội suy)
    "oil_ma7",          # trung bình trượt giá dầu 7 ngày
    "oil_ma14",         # trung bình trượt giá dầu 14 ngày
    "transactions",     # số giao dịch (nếu có)
]


def _add_cyclic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Tạo các đặc trưng chu kỳ thời gian (sin/cos) cho mạng GRU."""
    df = df.copy()
    if "date" in df.columns:
        dt = pd.to_datetime(df["date"])
        dow   = dt.dt.day_of_week
        day   = dt.dt.day
        month = dt.dt.month

        df["dayofweek"] = dow.astype(np.float32)
        df["day"]       = day.astype(np.float32)
        df["month"]     = month.astype(np.float32)

        df["sin_dow"]   = np.sin(2 * np.pi * dow / 7.0).astype(np.float32)
        df["cos_dow"]   = np.cos(2 * np.pi * dow / 7.0).astype(np.float32)
        df["sin_month"] = np.sin(2 * np.pi * (month - 1) / 12.0).astype(np.float32)
        df["cos_month"] = np.cos(2 * np.pi * (month - 1) / 12.0).astype(np.float32)
        df["sin_day"]   = np.sin(2 * np.pi * (day - 1) / 31.0).astype(np.float32)
        df["cos_day"]   = np.cos(2 * np.pi * (day - 1) / 31.0).astype(np.float32)
    return df


def _select_dynamic_cols(df: pd.DataFrame) -> List[str]:
    """Trả về danh sách cột dynamic thực sự có mặt trong DataFrame."""
    return [c for c in _DYNAMIC_COLS_CANDIDATES if c in df.columns]


# ──────────────────────────────────────────────────────────────
# 3.  XÂY DỰNG CHUỖI SLIDING WINDOW CHO TỪNG CẶP (store, family)
# ──────────────────────────────────────────────────────────────
def _prepare_series(
    df: pd.DataFrame,
    stores_df: pd.DataFrame,
    cat_maps: Dict[str, Dict],
    lookback: int = 30,
    horizon: int = 16,
    mode: str = "train",          # "train" | "val" | "test"
    val_dates: Optional[List[str]] = None,
    test_start: Optional[pd.Timestamp] = None,
) -> List[Dict[str, np.ndarray]]:
    """
    Tạo danh sách các mẫu (sample) từ DataFrame.

    Mỗi mẫu gồm:
      • x_dynamic  : (lookback, n_dynamic_features)   – chuỗi quá khứ
      • y_target   : (horizon,)                        – chuỗi tương lai (log_sales)
      • store_idx  : int   – chỉ số embedding store
      • family_idx : int   – chỉ số embedding family
      • cluster_idx: int   – chỉ số embedding cluster

    Quy tắc:
      - mode="train" : lấy cửa sổ có toàn bộ target trước ngày val.
      - mode="val"   : chỉ lấy 1 cửa sổ cuối sao cho target = val_dates.
      - mode="test"  : lấy lookback ngày trước test_start; chuỗi không có lịch sử được pad 0.
    """
    store_cluster = _store_to_cluster(stores_df)
    dynamic_cols  = _select_dynamic_cols(df)

    # Đảm bảo cột date là datetime & sắp xếp
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)

    samples: List[Dict[str, np.ndarray]] = []

    grouped = df.groupby(["store_nbr", "family"], sort=True)

    for (store, family), grp in grouped:
        grp = grp.sort_values("date").reset_index(drop=True)

        # --- Mã hóa categorical ---
        s_idx = cat_maps["store_nbr"][store]
        f_idx = cat_maps["family"][family]
        c_idx = cat_maps["cluster"][store_cluster[store]]

        # --- Ma trận dynamic ---
        dyn = grp[dynamic_cols].values.astype(np.float32)   # (T, D)
        dates = grp["date"].values                            # numpy datetime64

        T = len(grp)

        if mode == "test":
            if test_start is None:
                raise ValueError("test_start phải được cung cấp cho mode='test'")
            # test.csv chỉ xác định các chuỗi cần dự báo; không được đưa ngày test vào input.
            history = dyn[dates < np.datetime64(test_start)]
            if len(history) < lookback:
                pad_len = lookback - len(history)
                x_dyn = np.concatenate(
                    [np.zeros((pad_len, dyn.shape[1]), dtype=np.float32), history], axis=0
                )
            else:
                x_dyn = history[-lookback:]
            samples.append({
                "x_dynamic"  : x_dyn,
                "y_target"   : np.zeros(horizon, dtype=np.float32),
                "store_idx"  : s_idx,
                "family_idx" : f_idx,
                "cluster_idx": c_idx,
            })
            continue

        if mode == "val":
            # Lấy 1 cửa sổ duy nhất sao cho phần target bắt đầu ở val_dates[0]
            if val_dates is None:
                raise ValueError("val_dates phải được cung cấp cho mode='val'")
            val_start = pd.Timestamp(val_dates[0])
            # Tìm vị trí ngày bắt đầu validation trong chuỗi
            date_series = pd.Series(dates)
            idx_val = date_series[date_series == val_start].index
            if len(idx_val) == 0:
                continue  # chuỗi này không có ngày val
            t_val = idx_val[0]
            history = dyn[max(0, t_val - lookback) : t_val]
            if len(history) < lookback:
                x_dyn = np.concatenate(
                    [np.zeros((lookback - len(history), dyn.shape[1]), dtype=np.float32),
                     history], axis=0
                )
            else:
                x_dyn = history
            y_target = dyn[t_val : t_val + horizon, 0]  # cột 0 = log_sales
            if len(y_target) < horizon:
                continue
            if not np.array_equal(dates[t_val : t_val + horizon],
                                  pd.to_datetime(val_dates).to_numpy()):
                raise ValueError("Ngày target của chuỗi không khớp val_dates")
            samples.append({
                "x_dynamic"  : x_dyn,
                "y_target"   : y_target,
                "store_idx"  : s_idx,
                "family_idx" : f_idx,
                "cluster_idx": c_idx,
            })
            continue

        # mode == "train" ─ sliding window
        if val_dates is not None:
            val_start = pd.Timestamp(val_dates[0])
        else:
            val_start = None

        for t in range(lookback, T - horizon + 1):
            # Cả 16 nhãn phải nằm trước validation, không chỉ nhãn đầu tiên.
            if val_start is not None and pd.Timestamp(dates[t + horizon - 1]) >= val_start:
                break

            x_dyn    = dyn[t - lookback : t]
            y_target = dyn[t : t + horizon, 0]        # log_sales
            samples.append({
                "x_dynamic"  : x_dyn,
                "y_target"   : y_target,
                "store_idx"  : s_idx,
                "family_idx" : f_idx,
                "cluster_idx": c_idx,
            })

    return samples


# ──────────────────────────────────────────────────────────────
# 4.  PYTORCH DATASET WRAPPERS
# ──────────────────────────────────────────────────────────────
class StoreSalesDataset(Dataset):
    """
    PyTorch Dataset cho training / validation.

    Trả về tuple gồm:
      • x_dynamic   : Tensor (lookback, D)
      • cat_ids     : Tensor (3,)   = [store_idx, family_idx, cluster_idx]
      • y_target    : Tensor (horizon,)
    """

    def __init__(self, samples: List[Dict[str, np.ndarray]]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s = self.samples[idx]
        x_dyn   = torch.from_numpy(s["x_dynamic"])                       # (L, D)
        cat_ids = torch.tensor(
            [s["store_idx"], s["family_idx"], s["cluster_idx"]],
            dtype=torch.long,
        )                                                                  # (3,)
        y       = torch.from_numpy(s["y_target"])                         # (H,)
        return x_dyn, cat_ids, y


class StoreSalesTestDataset(Dataset):
    """
    PyTorch Dataset cho Inference (test.csv) – y_target luôn = 0.
    """

    def __init__(self, samples: List[Dict[str, np.ndarray]]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        s = self.samples[idx]
        x_dyn   = torch.from_numpy(s["x_dynamic"])
        cat_ids = torch.tensor(
            [s["store_idx"], s["family_idx"], s["cluster_idx"]],
            dtype=torch.long,
        )
        return x_dyn, cat_ids


# ──────────────────────────────────────────────────────────────
# 5.  HÀM TIỆN ÍCH: build_dataloaders()
# ──────────────────────────────────────────────────────────────
def build_dataloaders(
    lookback: int = 30,
    horizon: int = 16,
    batch_size: int = 1024,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Dict], List[str]]:
    """
    Đọc dữ liệu đã xử lý → xây dựng & trả về 3 DataLoader (train, val, test)
    cùng bảng mã hoá categorical & danh sách dynamic columns.

    Returns
    -------
    train_loader, val_loader, test_loader, cat_maps, dynamic_cols
    """

    # --- Đọc dữ liệu ---
    train_df  = pd.read_parquet(PROC / "train_clean.parquet")
    stores_df = pd.read_csv(RAW / "stores.csv")
    test_df   = pd.read_csv(RAW / "test.csv")

    train_df["date"] = pd.to_datetime(train_df["date"])
    train_df["family"] = train_df["family"].astype(str)
    test_df["family"]  = test_df["family"].astype(str)

    # Chuẩn hoá cột log_sales và các cột thời gian cơ bản nếu chưa có
    if "log_sales" not in train_df.columns:
        if "sales_log1p" in train_df.columns:
            train_df["log_sales"] = train_df["sales_log1p"].fillna(0.0).astype(np.float32)
        elif "sales" in train_df.columns:
            train_df["log_sales"] = np.log1p(train_df["sales"].clip(lower=0)).fillna(0.0).astype(np.float32)
    else:
        train_df["log_sales"] = train_df["log_sales"].fillna(0.0).astype(np.float32)

    # Bổ sung các đặc trưng chu kỳ thời gian (sin/cos encoding)
    train_df = _add_cyclic_features(train_df)

    val_json_path = PROC / "val_dates.json"
    if val_json_path.exists():
        with open(val_json_path, "r") as f:
            val_dates: List[str] = json.load(f)
    elif "is_val" in train_df.columns:
        val_dates = sorted(train_df.loc[train_df["is_val"] == 1, "date"].dt.strftime("%Y-%m-%d").unique().tolist())
    else:
        all_d = sorted(train_df["date"].dt.strftime("%Y-%m-%d").unique().tolist())
        val_dates = all_d[-horizon:]

    # --- Bảng mã hoá ---
    cat_maps = _build_category_maps(train_df, stores_df)

    # --- Bổ sung các cột dynamic tối thiểu cho test_df nếu thiếu ---
    test_df["date"] = pd.to_datetime(test_df["date"])
    if "log_sales" not in test_df.columns:
        test_df["log_sales"] = 0.0

    # Bổ sung các đặc trưng chu kỳ thời gian (sin/cos encoding) cho test
    test_df = _add_cyclic_features(test_df)

    dynamic_cols = _select_dynamic_cols(train_df)

    # Test có đủ mọi chuỗi, kể cả các chuỗi toàn 0 không có trong train_clean.
    # Lịch sử dùng làm input phải kết thúc trước ngày test đầu tiên.
    test_start = test_df["date"].min()
    if test_df.groupby(["store_nbr", "family"]).size().ne(horizon).any():
        raise ValueError("Mỗi chuỗi test phải có đúng horizon ngày")
    # Lấy lookback ngày cuối của mỗi chuỗi từ train_df, nối với test_df để
    # _prepare_series nhìn thấy cả những chuỗi không có lịch sử.
    train_df["date"] = pd.to_datetime(train_df["date"])
    tail_parts = []
    for (store, family), grp in train_df.groupby(["store_nbr", "family"]):
        grp_sorted = grp.sort_values("date")
        tail_parts.append(grp_sorted.tail(lookback))
    tail_df = pd.concat(tail_parts, ignore_index=True)

    # Đảm bảo test_df có các cột cần thiết (fill 0 nếu thiếu)
    for col in dynamic_cols:
        if col not in test_df.columns:
            test_df[col] = 0.0

    combined_test = pd.concat(
        [tail_df[["date", "store_nbr", "family"] + dynamic_cols],
         test_df[["date", "store_nbr", "family"] + dynamic_cols]],
        ignore_index=True,
    )

    # --- Tạo samples ---
    train_samples = _prepare_series(
        train_df, stores_df, cat_maps,
        lookback=lookback, horizon=horizon,
        mode="train", val_dates=val_dates,
    )
    val_samples = _prepare_series(
        train_df, stores_df, cat_maps,
        lookback=lookback, horizon=horizon,
        mode="val", val_dates=val_dates,
    )
    test_samples = _prepare_series(
        combined_test, stores_df, cat_maps,
        lookback=lookback, horizon=horizon,
        mode="test", test_start=test_start,
    )
    if len(test_samples) != test_df[["store_nbr", "family"]].drop_duplicates().shape[0]:
        raise AssertionError("Số chuỗi test sau khi tạo cửa sổ không khớp test.csv")

    # --- DataLoaders ---
    use_pin = torch.cuda.is_available()
    train_ds = StoreSalesDataset(train_samples)
    val_ds   = StoreSalesDataset(val_samples)
    test_ds  = StoreSalesTestDataset(test_samples)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=use_pin, drop_last=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=use_pin,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=use_pin,
    )

    print(f"[Dataset] Train samples : {len(train_ds):,}")
    print(f"[Dataset] Val   samples : {len(val_ds):,}")
    print(f"[Dataset] Test  samples : {len(test_ds):,}")
    print(f"[Dataset] Dynamic cols  : {dynamic_cols}")
    print(f"[Dataset] Cat embed sizes: "
          f"store={len(cat_maps['store_nbr'])}, "
          f"family={len(cat_maps['family'])}, "
          f"cluster={len(cat_maps['cluster'])}")

    return train_loader, val_loader, test_loader, cat_maps, dynamic_cols


# ──────────────────────────────────────────────────────────────
# 5b. TENSOR PHẲNG TỐC ĐỘ CAO CHO HUẤN LUYỆN GPU (Tuần 2 – T12)
# ──────────────────────────────────────────────────────────────
def build_fast_tensors(
    lookback: int = 30,
    horizon: int = 16,
    scale_features: bool = True,
    stride: int = 1,
    include_val_in_train: bool = False,
    val_start_date: Optional[str] = None,
) -> Dict[str, object]:
    """
    Xây dựng tensor liên tục trên RAM/GPU thay cho 2,34 triệu dict Python
    (loại bỏ nút thắt DataLoader CPU, giữ nguyên thứ tự chuỗi và quy tắc chống rò rỉ).

    - include_val_in_train=False (mặc định, Bước 1): toàn bộ H ngày đích nằm trước val_start.
    - include_val_in_train=True  (Bước 2 refit cho Test): dùng toàn bộ lịch sử tới ngày cuối train
      để dự báo test.csv (100% hợp lệ, không rò rỉ tập Test).
    """
    train_df  = pd.read_parquet(PROC / "train_clean.parquet")
    stores_df = pd.read_csv(RAW / "stores.csv")
    test_df   = pd.read_parquet(PROC / "test_clean.parquet")

    train_df["date"]   = pd.to_datetime(train_df["date"])
    test_df["date"]    = pd.to_datetime(test_df["date"])
    train_df["family"] = train_df["family"].astype(str)
    test_df["family"]  = test_df["family"].astype(str)

    if "log_sales" not in train_df.columns:
        train_df["log_sales"] = train_df["sales_log1p"].fillna(0.0).astype(np.float32)
    else:
        train_df["log_sales"] = train_df["log_sales"].fillna(0.0).astype(np.float32)

    train_df = _add_cyclic_features(train_df)

    if scale_features:
        # Nén onpromotion (0..741) bằng log1p và đưa dayofweek/day/month về [0, 1]
        train_df["onpromotion"] = np.log1p(
            train_df["onpromotion"].clip(lower=0).to_numpy(dtype=np.float32)
        )
        train_df["dayofweek"] = (train_df["dayofweek"] / 6.0).astype(np.float32)
        train_df["day"]       = ((train_df["day"] - 1.0) / 30.0).astype(np.float32)
        train_df["month"]     = ((train_df["month"] - 1.0) / 11.0).astype(np.float32)

    val_json_path = PROC / "val_dates.json"
    if val_start_date is not None:
        val_start = np.datetime64(pd.Timestamp(val_start_date))
    elif val_json_path.exists():
        with open(val_json_path, "r") as f:
            val_dates = json.load(f)
        val_start = np.datetime64(pd.Timestamp(val_dates[0]))
    else:
        val_start = np.datetime64(
            train_df.loc[train_df["is_val"] == 1, "date"].min()
        )

    cat_maps      = _build_category_maps(train_df, stores_df)
    store_cluster = _store_to_cluster(stores_df)
    dynamic_cols  = _select_dynamic_cols(train_df)

    train_df = train_df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    X_all     = train_df[dynamic_cols].to_numpy(dtype=np.float32)
    Y_all     = X_all[:, 0]
    # Khuyến mãi đã nén log1p & kẹp [0, 6.5] dùng cho tùy chọn --future-promo (có sẵn trong test.csv)
    raw_promo = train_df["onpromotion"].to_numpy(dtype=np.float32)
    P_all     = np.clip(raw_promo if scale_features else np.log1p(np.clip(raw_promo, 0.0, None)), 0.0, 6.5).astype(np.float32)
    # Mask ngày toàn cửa hàng đóng cửa (tổng doanh số cả 33 nhóm = 0: ngày 1/1, sửa chữa Store 18/25...)
    store_day_total = train_df.groupby(["store_nbr", "date"])["sales"].transform("sum").to_numpy()
    M_all     = (store_day_total > 0).astype(np.float32)
    dates_all = train_df["date"].to_numpy()

    s_ids = train_df["store_nbr"].map(cat_maps["store_nbr"]).to_numpy(dtype=np.int64)
    f_ids = train_df["family"].map(cat_maps["family"]).to_numpy(dtype=np.int64)
    c_ids = train_df["store_nbr"].map(
        lambda s: cat_maps["cluster"][store_cluster[s]]
    ).to_numpy(dtype=np.int64)

    # Tìm ranh giới từng chuỗi bằng 1 lần quét vectorized
    change = np.empty(len(train_df), dtype=bool)
    change[0] = True
    change[1:] = (s_ids[1:] != s_ids[:-1]) | (f_ids[1:] != f_ids[:-1])
    starts_g = np.flatnonzero(change)
    ends_g   = np.append(starts_g[1:], len(train_df))

    train_starts_list: List[np.ndarray] = []
    val_x_list, val_cat_list, val_y_list, val_fp_list = [], [], [], []
    tail_map: Dict[Tuple[int, str], np.ndarray] = {}

    stores_col = train_df["store_nbr"].to_numpy()
    fams_col   = train_df["family"].to_numpy()

    for g0, g1 in zip(starts_g, ends_g):
        d = dates_all[g0:g1]
        T = g1 - g0
        si, fi, ci = int(s_ids[g0]), int(f_ids[g0]), int(c_ids[g0])

        # Lưu lookback ngày cuối của chuỗi phục vụ inference tập test
        tail_map[(int(stores_col[g0]), str(fams_col[g0]))] = X_all[max(g0, g1 - lookback):g1]

        # Cửa sổ Validation: target bắt đầu tại val_start
        vpos = int(np.searchsorted(d, val_start))
        if vpos < T and d[vpos] == val_start and vpos + horizon <= T:
            hist = X_all[g0 + max(0, vpos - lookback):g0 + vpos]
            if len(hist) < lookback:
                pad  = np.zeros((lookback - len(hist), X_all.shape[1]), dtype=np.float32)
                hist = np.concatenate([pad, hist], axis=0)
            val_x_list.append(hist)
            val_cat_list.append([si, fi, ci])
            val_y_list.append(Y_all[g0 + vpos:g0 + vpos + horizon])
            val_fp_list.append(P_all[g0 + vpos:g0 + vpos + horizon])

        # Cửa sổ Train
        if include_val_in_train:
            max_t = T - horizon
        else:
            # Toàn bộ H ngày đích phải nằm trước val_start (chống leak tuyệt đối)
            max_t = min(T - horizon, vpos - horizon) if vpos <= T else (T - horizon)
        if max_t >= lookback:
            ts = np.arange(lookback, max_t + 1, stride)
            abs_t = g0 + ts
            train_starts_list.append(abs_t - lookback)

    train_starts = np.concatenate(train_starts_list).astype(np.int64)
    train_cat    = np.stack(
        [s_ids[train_starts], f_ids[train_starts], c_ids[train_starts]], axis=1
    ).astype(np.int64)

    # Cửa sổ Test đúng thứ tự (store_nbr, family) = series_id của test_clean.parquet
    test_sorted = test_df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    test_x_list, test_cat_list, test_fp_list = [], [], []
    for (st, fam), grp in test_sorted.groupby(["store_nbr", "family"], sort=True):
        hist = tail_map.get((int(st), str(fam)), np.zeros((0, len(dynamic_cols)), dtype=np.float32))
        if len(hist) < lookback:
            pad  = np.zeros((lookback - len(hist), len(dynamic_cols)), dtype=np.float32)
            hist = np.concatenate([pad, hist], axis=0)
        test_x_list.append(hist)
        test_cat_list.append([
            cat_maps["store_nbr"][int(st)],
            cat_maps["family"][str(fam)],
            cat_maps["cluster"][store_cluster[int(st)]],
        ])
        fp = np.clip(np.log1p(np.clip(grp["onpromotion"].to_numpy(dtype=np.float32), 0.0, None)), 0.0, 6.5)
        test_fp_list.append(fp)

    print(f"[FastDataset] Train windows : {len(train_starts):,} (lookback={lookback}, stride={stride}, include_val={include_val_in_train})")
    print(f"[FastDataset] Val   windows : {len(val_x_list):,}")
    print(f"[FastDataset] Test  windows : {len(test_x_list):,}")
    print(f"[FastDataset] Dynamic cols  : {dynamic_cols} (scaled={scale_features}, masked_closed={(M_all == 0).mean()*100:.2f}%)")

    return {
        "X_all":         X_all,
        "Y_all":         Y_all,
        "P_all":         P_all,
        "M_all":         M_all,
        "train_starts":  train_starts,
        "train_cat":     train_cat,
        "val_x":         np.stack(val_x_list, axis=0),
        "val_cat":       np.asarray(val_cat_list, dtype=np.int64),
        "val_y":         np.stack(val_y_list, axis=0),
        "val_fp":        np.stack(val_fp_list, axis=0),
        "test_x":        np.stack(test_x_list, axis=0),
        "test_cat":      np.asarray(test_cat_list, dtype=np.int64),
        "test_fp":       np.stack(test_fp_list, axis=0),
        "cat_maps":      cat_maps,
        "dynamic_cols":  dynamic_cols,
    }


# ──────────────────────────────────────────────────────────────
# 6.  ENTRYPOINT (chạy thử độc lập)
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    tl, vl, ttl, cm, dc = build_dataloaders(batch_size=512)
    # In 1 batch đầu tiên để kiểm tra shape
    for x_dyn, cat_ids, y in tl:
        print(f"  x_dynamic shape : {x_dyn.shape}")   # (B, 30, D)
        print(f"  cat_ids shape   : {cat_ids.shape}")  # (B, 3)
        print(f"  y_target shape  : {y.shape}")        # (B, 16)
        break
