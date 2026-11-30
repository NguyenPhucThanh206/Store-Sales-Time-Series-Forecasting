"""
Owner  : Doãn Duy Lợi (24021549) – Task T09 (Tuần 1) & T12 (Tuần 2)
Mô tả  : Kiến trúc Global Multi-Horizon GRU kèm Embedding (store_nbr, family, cluster)
         và toàn bộ vòng lặp huấn luyện trên GPU.

Kiến trúc mạng:
  ┌──────────────────────────────────────────────────────────────┐
  │  Input chuỗi dynamic   (B, L=30, D)                        │
  │  Input categorical ids  (B, 3)  →  3 × Embedding layers    │
  │                                                              │
  │  GRU (2 layers, hidden=128, dropout=0.2)                    │
  │      ↓                                                       │
  │  Lấy hidden state cuối  (B, hidden_dim)                     │
  │      ↓                                                       │
  │  Concat với Embedding vector (B, hidden_dim + emb_total)    │
  │      ↓                                                       │
  │  FC → ReLU → Dropout → FC → output (B, H=16)               │
  └──────────────────────────────────────────────────────────────┘

Output : predictions/val/val_pred_gru.npy   (trên thang log1p)
         predictions/test/test_pred_gru.npy (trên thang log1p)
"""

import argparse
import pathlib
import time
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")  # Chạy headless, không mở cửa sổ GUI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from torch.utils.data import DataLoader

# ──────────────────────────────────────────────────────────────
# 0.  ĐƯỜNG DẪN MẶC ĐỊNH
# ──────────────────────────────────────────────────────────────
ROOT = pathlib.Path(__file__).resolve().parents[2]
PROC      = ROOT / "data" / "processed"
PRED_VAL  = ROOT / "predictions" / "val"
PRED_TEST = ROOT / "predictions" / "test"
FIGURES   = ROOT / "reports" / "figures"
PRED_VAL.mkdir(parents=True, exist_ok=True)
PRED_TEST.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)


# ══════════════════════════════════════════════════════════════
# 1.  KIẾN TRÚC MÔ HÌNH GRU
# ══════════════════════════════════════════════════════════════
class GlobalMultiHorizonGRU(nn.Module):
    """
    Global Multi-Horizon GRU cho bài toán dự báo chuỗi thời gian.

    Mô hình học toàn cục (global) trên toàn bộ 1.782 chuỗi, sử dụng
    các lớp Embedding để biểu diễn thông tin tĩnh (store, family, cluster)
    và GRU để nắm bắt động lực chuỗi thời gian.

    Xuất trực tiếp vector dự báo H=16 ngày (direct multi-step forecasting)
    để tránh sai số tích lũy (error accumulation) so với dự báo đệ quy.

    Parameters
    ----------
    n_dynamic     : Số lượng đặc trưng dynamic trong chuỗi đầu vào.
    hidden_dim    : Kích thước lớp ẩn của GRU.
    n_gru_layers  : Số lớp GRU chồng nhau.
    horizon       : Số bước dự báo tương lai (H=16).
    n_stores      : Số cửa hàng (cho Embedding).
    n_families    : Số nhóm mặt hàng (cho Embedding).
    n_clusters    : Số cluster (cho Embedding).
    emb_dim_store : Chiều Embedding cho store.
    emb_dim_family: Chiều Embedding cho family.
    emb_dim_cluster: Chiều Embedding cho cluster.
    dropout       : Tỷ lệ Dropout.
    """

    def __init__(
        self,
        n_dynamic: int,
        hidden_dim: int = 128,
        n_gru_layers: int = 2,
        horizon: int = 16,
        n_stores: int = 54,
        n_families: int = 33,
        n_clusters: int = 17,
        emb_dim_store: int = 8,
        emb_dim_family: int = 8,
        emb_dim_cluster: int = 4,
        dropout: float = 0.2,
        pool_mode: str = "last",
        base_days: Optional[int] = None,
        family_to_gru: bool = False,
        use_future_promo: bool = False,
    ):
        super().__init__()

        # ----- Embedding layers cho biến tĩnh -----
        self.emb_store   = nn.Embedding(n_stores,   emb_dim_store)
        self.emb_family  = nn.Embedding(n_families,  emb_dim_family)
        self.emb_cluster = nn.Embedding(n_clusters,  emb_dim_cluster)
        emb_total = emb_dim_store + emb_dim_family + emb_dim_cluster  # 20

        # ----- GRU encoder -----
        # Chỉ nối emb_family (KHÔNG nối emb_store) vào GRU để bắt mùa vụ nhóm hàng
        # (như SCHOOL AND OFFICE SUPPLIES tháng 8) mà không nhớ vẹt đóng cửa từng store.
        self.family_to_gru    = family_to_gru
        self.use_future_promo = use_future_promo
        gru_in = n_dynamic + emb_dim_family if family_to_gru else n_dynamic
        self.gru = nn.GRU(
            input_size=gru_in,
            hidden_size=hidden_dim,
            num_layers=n_gru_layers,
            batch_first=True,
            dropout=dropout if n_gru_layers > 1 else 0.0,
        )
        self.pool_mode = pool_mode
        self.base_days = base_days
        pool_dim = hidden_dim * 3 if pool_mode == "multi" else hidden_dim
        self.norm = nn.LayerNorm(pool_dim)

        # ----- Fully-Connected decoder head (với LayerNorm & Residual) -----
        fc_input = pool_dim + emb_total + (horizon if use_future_promo else 0)
        self.fc = nn.Sequential(
            nn.Linear(fc_input, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, horizon),
        )

        self.horizon = horizon

    def forward(
        self,
        x_dynamic: torch.Tensor,   # (B, L, D)
        cat_ids: torch.Tensor,     # (B, 3)   [store_idx, family_idx, cluster_idx]
        future_promo: Optional[torch.Tensor] = None,  # (B, H) log1p(onpromotion) tương lai
    ) -> torch.Tensor:
        """
        Forward pass với Residual Skip Connection.

        Returns
        -------
        output : Tensor (B, H)  –  dự báo H=16 bước trên thang log1p.
        """
        # ----- Embedding -----
        e_store   = self.emb_store(cat_ids[:, 0])    # (B, emb_dim_store)
        e_family  = self.emb_family(cat_ids[:, 1])   # (B, emb_dim_family)
        e_cluster = self.emb_cluster(cat_ids[:, 2])  # (B, emb_dim_cluster)
        emb_cat = torch.cat([e_store, e_family, e_cluster], dim=1)  # (B, emb_total)

        # ----- GRU -----
        if self.family_to_gru:
            fam_seq = e_family.unsqueeze(1).expand(-1, x_dynamic.size(1), -1)
            gru_in = torch.cat([x_dynamic, fam_seq], dim=2)
        else:
            gru_in = x_dynamic
        gru_out, _ = self.gru(gru_in)                 # (B, L, hidden_dim)
        if self.pool_mode == "multi":
            h_feat = torch.cat(
                [gru_out[:, -1, :], gru_out[:, -7:, :].mean(dim=1), gru_out.mean(dim=1)],
                dim=1,
            )
        else:
            h_feat = gru_out[:, -1, :]
        h_last = self.norm(h_feat)

        # ----- Concat & FC Head -----
        if self.use_future_promo and future_promo is not None:
            combined = torch.cat([h_last, emb_cat, future_promo], dim=1)
        else:
            combined = torch.cat([h_last, emb_cat], dim=1)          # (B, pool_dim+emb)
        delta    = self.fc(combined)                                 # (B, H)

        # ----- Residual Skip Connection -----
        # Cột 0 của x_dynamic chính là log_sales.
        # Lấy trung bình quá khứ (ưu tiên bội số 7 ngày như 28 ngày) làm nền tảng.
        if self.base_days is not None and x_dynamic.size(1) >= self.base_days:
            base_level = x_dynamic[:, -self.base_days:, 0].mean(dim=1, keepdim=True)
        else:
            base_level = x_dynamic[:, :, 0].mean(dim=1, keepdim=True)
        output = delta + base_level                                   # (B, H)

        return output


# ══════════════════════════════════════════════════════════════
# 2.  HÀM TÍNH RMSLE TRÊN THANG LOG1P
# ══════════════════════════════════════════════════════════════
def rmsle_on_log(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Tính RMSLE khi pred và target đều đã ở thang log(1+y).

    RMSLE = sqrt( mean( (log(1+ŷ) − log(1+y))² ) )

    Vì dữ liệu đã được biến đổi log1p trước → RMSLE = RMSE trên thang log.
    """
    return torch.sqrt(nn.functional.mse_loss(pred, target))


# ══════════════════════════════════════════════════════════════
# 3.  VÒNG LẶP HUẤN LUYỆN
# ══════════════════════════════════════════════════════════════
def train_model(
    model: GlobalMultiHorizonGRU,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    n_epochs: int = 60,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    patience: int = 8,
    verbose: bool = True,
) -> Dict[str, List[float]]:
    """
    Huấn luyện mô hình GRU với EarlyStopping và ReduceLROnPlateau.

    Parameters
    ----------
    model         : Instance của GlobalMultiHorizonGRU.
    train_loader  : DataLoader cho tập huấn luyện.
    val_loader    : DataLoader cho tập kiểm định.
    device        : torch.device (cuda / cpu).
    n_epochs      : Số epoch tối đa.
    lr            : Learning rate ban đầu.
    weight_decay  : Hệ số L2 regularization.
    patience      : Số epoch cho phép val loss không giảm (EarlyStopping).
    verbose       : In tiến trình huấn luyện.

    Returns
    -------
    history : Dict với 2 key: "train_loss" và "val_loss" (danh sách RMSLE mỗi epoch).
    """
    model = model.to(device)

    optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3,
    )
    criterion = nn.MSELoss()   # RMSLE = sqrt(MSE) trên thang log

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_state    = None
    epochs_no_improve = 0

    for epoch in range(1, n_epochs + 1):
        t0 = time.time()

        # ── Train ──
        model.train()
        train_mse_sum = 0.0
        train_count   = 0

        for x_dyn, cat_ids, y in train_loader:
            x_dyn   = x_dyn.to(device)
            cat_ids = cat_ids.to(device)
            y       = y.to(device)

            pred = model(x_dyn, cat_ids)       # (B, H)
            loss = criterion(pred, y)

            optimizer.zero_grad()
            loss.backward()
            # Gradient clipping để tránh exploding gradients
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            train_mse_sum += loss.item() * y.size(0)
            train_count   += y.size(0)

        train_rmsle = np.sqrt(train_mse_sum / train_count)

        # ── Validation ──
        model.eval()
        val_mse_sum = 0.0
        val_count   = 0

        with torch.no_grad():
            for x_dyn, cat_ids, y in val_loader:
                x_dyn   = x_dyn.to(device)
                cat_ids = cat_ids.to(device)
                y       = y.to(device)

                pred = model(x_dyn, cat_ids)
                loss = criterion(pred, y)

                val_mse_sum += loss.item() * y.size(0)
                val_count   += y.size(0)

        val_rmsle = np.sqrt(val_mse_sum / val_count)

        # ── Ghi nhận ──
        history["train_loss"].append(train_rmsle)
        history["val_loss"].append(val_rmsle)

        scheduler.step(val_rmsle)

        elapsed = time.time() - t0

        if verbose:
            current_lr = optimizer.param_groups[0]["lr"]
            print(
                f"Epoch {epoch:3d}/{n_epochs} │ "
                f"Train RMSLE: {train_rmsle:.5f} │ "
                f"Val RMSLE: {val_rmsle:.5f} │ "
                f"LR: {current_lr:.2e} │ "
                f"Time: {elapsed:.1f}s"
            )

        # ── Early Stopping ──
        if val_rmsle < best_val_loss:
            best_val_loss     = val_rmsle
            best_state        = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            if verbose:
                print(f"\n[EarlyStopping] Dừng tại epoch {epoch}. "
                      f"Best Val RMSLE = {best_val_loss:.5f}")
            break

    # Khôi phục trọng số tốt nhất
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    if verbose:
        print(f"\n✓ Huấn luyện hoàn tất. Best Val RMSLE = {best_val_loss:.5f}")

    return history


# ══════════════════════════════════════════════════════════════
# 4.  HÀM SINH DỰ BÁO (Inference)
# ══════════════════════════════════════════════════════════════
@torch.no_grad()
def predict(
    model: GlobalMultiHorizonGRU,
    loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    """
    Sinh dự báo cho toàn bộ DataLoader.

    Returns
    -------
    predictions : ndarray (N, H) trên thang log(1+sales).
    """
    model.eval()
    all_preds = []

    for batch in loader:
        # Phân biệt train/val (3 tensors) vs test (2 tensors)
        if len(batch) == 3:
            x_dyn, cat_ids, _ = batch
        else:
            x_dyn, cat_ids = batch

        x_dyn   = x_dyn.to(device)
        cat_ids = cat_ids.to(device)

        pred = model(x_dyn, cat_ids)       # (B, H)
        all_preds.append(pred.cpu().numpy())

    return np.concatenate(all_preds, axis=0)


# ══════════════════════════════════════════════════════════════
# 5.  HẬU XỬ LÝ (Post-processing) & VẼ ĐỒ THỊ
# ══════════════════════════════════════════════════════════════
def apply_postprocessing(
    preds: np.ndarray,
    zero_series_path: Optional[pathlib.Path] = None,
) -> np.ndarray:
    """
    Hậu xử lý mảng dự báo:
      1. Ép tất cả giá trị âm về 0.0 (doanh số không thể âm).
      2. Nếu có zero_series.csv, ép các chuỗi toàn 0 (all_zero) về đúng 0.0.
    """
    # 1. Ép mọi giá trị âm về 0.0
    preds = np.clip(preds, a_min=0.0, a_max=None)

    # 2. Xử lý chuỗi toàn 0 nếu có file thông tin
    if zero_series_path is not None and zero_series_path.exists():
        try:
            zero_df = pd.read_csv(zero_series_path)
            if "series_id" in zero_df.columns and "kind" in zero_df.columns:
                all_zero_ids = zero_df.loc[zero_df["kind"] == "all_zero", "series_id"].unique()
                # Kiểm tra số chuỗi khớp kích thước (1782 chuỗi)
                if len(preds) == 1782:
                    valid_ids = [i for i in all_zero_ids if 0 <= i < 1782]
                    preds[valid_ids, :] = 0.0
                    print(f"  [Post-process] Đã ép {len(valid_ids)} chuỗi toàn 0 về 0.0")
        except Exception as e:
            print(f"  [Post-process] Cảnh báo khi đọc zero_series.csv: {e}")

    return preds


def plot_loss_curve(
    history: Dict[str, List[float]],
    save_path: pathlib.Path,
) -> None:
    """
    Vẽ biểu đồ quá trình học tập (Train vs Val RMSLE) qua các Epoch và lưu ảnh.
    Dùng để chèn vào Slide thuyết trình và Báo cáo nghiệm thu.
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)
    best_idx   = int(np.argmin(history["val_loss"]))
    best_epoch = best_idx + 1
    best_val   = history["val_loss"][best_idx]

    plt.figure(figsize=(9, 5), dpi=150)
    plt.plot(epochs, history["train_loss"], label="Train RMSLE", color="#1f77b4", lw=2)
    plt.plot(epochs, history["val_loss"],   label="Validation RMSLE", color="#ff7f0e", lw=2)

    # Đánh dấu Best Epoch
    plt.axvline(x=best_epoch, color="red", linestyle="--", alpha=0.7,
                label=f"Kỷ lục Epoch {best_epoch} (RMSLE = {best_val:.5f})")
    plt.scatter([best_epoch], [best_val], color="red", s=70, zorder=5)

    plt.title("Quá trình huấn luyện mạng Global Multi-Horizon GRU", fontsize=13, fontweight="bold")
    plt.xlabel("Epoch", fontsize=11)
    plt.ylabel("RMSLE (trên thang log1p)", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"  [Plot] Biểu đồ Loss Curve đã được lưu → {save_path}")


# ══════════════════════════════════════════════════════════════
# 6.  SAVE / LOAD TRỌNG SỐ
# ══════════════════════════════════════════════════════════════
def save_checkpoint(
    model: GlobalMultiHorizonGRU,
    path: Optional[str] = None,
) -> pathlib.Path:
    """Lưu trọng số mô hình ra file .pt"""
    if path is None:
        path = ROOT / "src" / "dl_gru" / "gru_best.pt"
    else:
        path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"[Save] Checkpoint saved → {path}")
    return path


def load_checkpoint(
    model: GlobalMultiHorizonGRU,
    path: Optional[str] = None,
    device: torch.device = torch.device("cpu"),
) -> GlobalMultiHorizonGRU:
    """Nạp trọng số từ file .pt vào mô hình."""
    if path is None:
        path = ROOT / "src" / "dl_gru" / "gru_best.pt"
    else:
        path = pathlib.Path(path)
    model.load_state_dict(torch.load(path, map_location=device))
    model = model.to(device)
    print(f"[Load] Checkpoint loaded ← {path}")
    return model


# ══════════════════════════════════════════════════════════════
# 6.  PIPELINE CHÍNH (Huấn luyện → Dự báo → Lưu .npy)
# ══════════════════════════════════════════════════════════════
def run_full_pipeline(
    # Hyperparameters
    lookback: int = 30,
    horizon: int = 16,
    hidden_dim: int = 128,
    n_gru_layers: int = 2,
    emb_dim_store: int = 8,
    emb_dim_family: int = 8,
    emb_dim_cluster: int = 4,
    dropout: float = 0.2,
    batch_size: int = 1024,
    n_epochs: int = 60,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    patience: int = 8,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Chạy toàn bộ pipeline:
      1. Tạo DataLoader (từ dataset.py)
      2. Khởi tạo mô hình GRU
      3. Huấn luyện với EarlyStopping
      4. Dự báo trên Validation & Test
      5. Lưu kết quả ra .npy

    Returns
    -------
    best_val_rmsle : float
    val_preds      : ndarray (N_val, 16) trên thang log1p
    test_preds     : ndarray (N_test, 16) trên thang log1p
    """
    # Import dataset builder (cùng package)
    try:
        from .dataset import build_dataloaders
    except ImportError:
        from dataset import build_dataloaders

    print("=" * 70)
    print("  GLOBAL MULTI-HORIZON GRU – PIPELINE")
    print("=" * 70)

    # ---- Device ----
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[Device] GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("[Device] CPU (cảnh báo: huấn luyện sẽ chậm)")

    # ---- 1. Data ----
    print("\n── 1. Xây dựng DataLoader ──")
    train_loader, val_loader, test_loader, cat_maps, dynamic_cols = \
        build_dataloaders(
            lookback=lookback,
            horizon=horizon,
            batch_size=batch_size,
        )

    n_dynamic = len(dynamic_cols)

    # ---- 2. Model ----
    print("\n── 2. Khởi tạo mô hình GRU ──")
    model = GlobalMultiHorizonGRU(
        n_dynamic=n_dynamic,
        hidden_dim=hidden_dim,
        n_gru_layers=n_gru_layers,
        horizon=horizon,
        n_stores=len(cat_maps["store_nbr"]),
        n_families=len(cat_maps["family"]),
        n_clusters=len(cat_maps["cluster"]),
        emb_dim_store=emb_dim_store,
        emb_dim_family=emb_dim_family,
        emb_dim_cluster=emb_dim_cluster,
        dropout=dropout,
    )
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Tổng tham số: {total_params:,}")
    print(f"  Input dynamic features: {n_dynamic}")
    print(f"  Hidden dim: {hidden_dim}, GRU layers: {n_gru_layers}")
    print(f"  Embedding dims: store={emb_dim_store}, "
          f"family={emb_dim_family}, cluster={emb_dim_cluster}")

    # ---- 3. Train ----
    print("\n── 3. Huấn luyện ──")
    history = train_model(
        model, train_loader, val_loader, device,
        n_epochs=n_epochs, lr=lr,
        weight_decay=weight_decay, patience=patience,
    )

    best_val_rmsle = min(history["val_loss"])

    # Vẽ và lưu biểu đồ Loss Curve phục vụ Báo cáo & Slide
    loss_curve_path = FIGURES / "gru_loss_curve.png"
    plot_loss_curve(history, loss_curve_path)

    # ---- 4. Predict & Hậu xử lý ----
    print("\n── 4. Sinh dự báo & Hậu xử lý ──")
    val_preds  = predict(model, val_loader, device)    # (N_val, 16)
    test_preds = predict(model, test_loader, device)   # (N_test, 16)

    # Áp dụng hậu xử lý (ép số âm về 0 & xử lý chuỗi toàn 0)
    zero_path  = PROC / "zero_series.csv"
    val_preds  = apply_postprocessing(val_preds, zero_path)
    test_preds = apply_postprocessing(test_preds, zero_path)

    print(f"  Val  predictions shape: {val_preds.shape}")
    print(f"  Test predictions shape: {test_preds.shape}")

    # ---- 5. Save ----
    print("\n── 5. Lưu kết quả ──")
    val_path  = PRED_VAL / "val_pred_gru.npy"
    test_path = PRED_TEST / "test_pred_gru.npy"
    np.save(val_path, val_preds)
    np.save(test_path, test_preds)
    print(f"  ✓ {val_path}")
    print(f"  ✓ {test_path}")

    # Lưu checkpoint
    save_checkpoint(model)

    print("\n" + "=" * 70)
    print(f"  HOÀN TẤT │ Best Val RMSLE = {best_val_rmsle:.5f}")
    print("=" * 70)

    return best_val_rmsle, val_preds, test_preds


# ══════════════════════════════════════════════════════════════
# 7.  PIPELINE TUẦN 2 (T12 + HƯỚNG MỚI SẠCH, HUẤN LUYỆN GPU NHANH)
# ══════════════════════════════════════════════════════════════
def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_fast_gpu(
    model: GlobalMultiHorizonGRU,
    data: Dict[str, object],
    device: torch.device,
    lookback: int = 30,
    horizon: int = 16,
    batch_size: int = 1024,
    n_epochs: int = 45,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    patience: int = 8,
    verbose: bool = True,
) -> Tuple[Dict[str, List[float]], float, int, np.ndarray, np.ndarray]:
    """
    Huấn luyện FP32 chuẩn trực tiếp trên tensor phẳng GPU (bỏ nút thắt DataLoader CPU
    và KHÔNG dùng bfloat16 để giữ nguyên độ chính xác số học ở GRU + Residual Skip).
    """
    model = model.to(device)

    X_flat   = torch.from_numpy(data["X_all"]).to(device)
    Y_flat   = torch.from_numpy(data["Y_all"]).to(device)
    P_flat   = torch.from_numpy(data["P_all"]).to(device) if getattr(model, "use_future_promo", False) and "P_all" in data else None
    M_flat   = torch.from_numpy(data["M_all"]).to(device) if "M_all" in data else None
    starts_t = torch.from_numpy(data["train_starts"]).to(device)
    cats_t   = torch.from_numpy(data["train_cat"]).to(device)

    val_x    = torch.from_numpy(data["val_x"]).to(device)
    val_cat  = torch.from_numpy(data["val_cat"]).to(device)
    val_y    = torch.from_numpy(data["val_y"]).to(device)
    val_fp   = torch.from_numpy(data["val_fp"]).to(device) if P_flat is not None else None
    test_x   = torch.from_numpy(data["test_x"]).to(device)
    test_cat = torch.from_numpy(data["test_cat"]).to(device)
    test_fp  = torch.from_numpy(data["test_fp"]).to(device) if P_flat is not None else None

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-5,
    )
    criterion = nn.MSELoss()

    n_samples = starts_t.size(0)
    ar_L = torch.arange(lookback, device=device).unsqueeze(0)
    ar_H = torch.arange(lookback, lookback + horizon, device=device).unsqueeze(0)

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_epoch    = 1
    best_state    = None
    epochs_no_improve = 0

    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(n_samples, device=device)
        mse_sum = 0.0
        count   = 0

        for i in range(0, n_samples, batch_size):
            idx = perm[i : i + batch_size]
            s   = starts_t[idx].unsqueeze(1)
            xb  = X_flat[s + ar_L]
            yb  = Y_flat[s + ar_H]
            cb  = cats_t[idx]

            optimizer.zero_grad(set_to_none=True)
            fpb  = P_flat[s + ar_H] if P_flat is not None else None
            pred = model(xb, cb, fpb)
            if M_flat is not None:
                mb = M_flat[s + ar_H]
                loss = (((pred - yb) ** 2) * mb).sum() / mb.sum().clamp_min(1.0)
            else:
                loss = criterion(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            mse_sum += float(loss.item()) * xb.size(0)
            count   += xb.size(0)

        train_rmsle = float(np.sqrt(mse_sum / count))

        model.eval()
        with torch.no_grad():
            vp = torch.clamp(model(val_x, val_cat, val_fp), min=0.0)
            val_rmsle = float(torch.sqrt(criterion(vp, val_y)).item())

        history["train_loss"].append(train_rmsle)
        history["val_loss"].append(val_rmsle)
        scheduler.step(val_rmsle)
        current_lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0

        if verbose:
            print(
                f"Epoch {epoch:3d}/{n_epochs} │ "
                f"Train RMSLE: {train_rmsle:.5f} │ "
                f"Val RMSLE: {val_rmsle:.5f} │ "
                f"LR: {current_lr:.2e} │ "
                f"Time: {elapsed:.1f}s"
            )

        if val_rmsle < best_val_loss:
            best_val_loss = val_rmsle
            best_epoch    = epoch
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                if verbose:
                    print(
                        f"\n[EarlyStopping] Dừng tại epoch {epoch}. "
                        f"Best Val RMSLE = {best_val_loss:.5f} (epoch {best_epoch})"
                    )
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    model.eval()
    with torch.no_grad():
        val_preds  = model(val_x, val_cat, val_fp).cpu().numpy()
        test_preds = model(test_x, test_cat, test_fp).cpu().numpy()

    return history, best_val_loss, best_epoch, val_preds, test_preds


def _refit_on_full_data(
    model: GlobalMultiHorizonGRU,
    full_data: Dict[str, object],
    device: torch.device,
    lookback: int = 30,
    horizon: int = 16,
    batch_size: int = 1024,
    refit_epochs: int = 5,
    refit_lr: float = 2e-4,
    weight_decay: float = 1e-5,
) -> np.ndarray:
    """
    Bước 2 (hợp lệ cho Test): tinh chỉnh nhẹ từ checkpoint tốt nhất trên toàn bộ
    dữ liệu train tới ngày cuối (bao gồm 16 ngày tháng 8/2017) trước khi dự báo test.csv.
    """
    X_flat   = torch.from_numpy(full_data["X_all"]).to(device)
    Y_flat   = torch.from_numpy(full_data["Y_all"]).to(device)
    P_flat   = torch.from_numpy(full_data["P_all"]).to(device) if getattr(model, "use_future_promo", False) and "P_all" in full_data else None
    M_flat   = torch.from_numpy(full_data["M_all"]).to(device) if "M_all" in full_data else None
    starts_t = torch.from_numpy(full_data["train_starts"]).to(device)
    cats_t   = torch.from_numpy(full_data["train_cat"]).to(device)
    test_x   = torch.from_numpy(full_data["test_x"]).to(device)
    test_cat = torch.from_numpy(full_data["test_cat"]).to(device)
    test_fp  = torch.from_numpy(full_data["test_fp"]).to(device) if P_flat is not None else None

    optimizer = AdamW(model.parameters(), lr=refit_lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()
    n_samples = starts_t.size(0)
    ar_L = torch.arange(lookback, device=device).unsqueeze(0)
    ar_H = torch.arange(lookback, lookback + horizon, device=device).unsqueeze(0)

    for ep in range(1, refit_epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(n_samples, device=device)
        mse_sum = 0.0
        count   = 0
        for i in range(0, n_samples, batch_size):
            idx = perm[i : i + batch_size]
            s   = starts_t[idx].unsqueeze(1)
            xb  = X_flat[s + ar_L]
            yb  = Y_flat[s + ar_H]
            cb  = cats_t[idx]

            optimizer.zero_grad(set_to_none=True)
            fpb  = P_flat[s + ar_H] if P_flat is not None else None
            pred = model(xb, cb, fpb)
            if M_flat is not None:
                mb = M_flat[s + ar_H]
                loss = (((pred - yb) ** 2) * mb).sum() / mb.sum().clamp_min(1.0)
            else:
                loss = criterion(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            mse_sum += float(loss.item()) * xb.size(0)
            count   += xb.size(0)
        print(
            f"  [Refit Full {ep}/{refit_epochs}] "
            f"Train RMSLE: {np.sqrt(mse_sum / count):.5f} │ Time: {time.time() - t0:.1f}s"
        )

    model.eval()
    with torch.no_grad():
        return model(test_x, test_cat, test_fp).cpu().numpy()


def run_v2_pipeline(
    seeds: Sequence[int] = (42,),
    lookback: int = 30,
    hidden_dim: int = 128,
    n_gru_layers: int = 2,
    dropout: float = 0.15,
    batch_size: int = 1024,
    n_epochs: int = 45,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    patience: int = 15,
    stride: int = 1,
    scale_features: bool = False,
    use_future_promo: bool = False,
    tag: str = "v2",
    refit_epochs: int = 5,
    overwrite_v1: bool = False,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Pipeline Task T12 Tuần 2 (FP32 chuẩn, sửa bug best_state.clone(), tối ưu tốc độ GPU,
    giữ nguyên bản gốc 0.40446 và tùy chọn Refit 5 epoch trên toàn bộ dữ liệu tới 2017-08-15
    cho tập Test sau khi đã chốt Val RMSLE sạch leak).
    """
    try:
        from .dataset import build_fast_tensors
    except ImportError:
        from dataset import build_fast_tensors

    print("=" * 70)
    print("  GLOBAL MULTI-HORIZON GRU – WEEK 2 PIPELINE (T12 FP32)")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[Device] GPU: {torch.cuda.get_device_name(0)}"
        if device.type == "cuda"
        else "[Device] CPU"
    )

    print("\n── 1. Xây dựng Fast GPU Tensors (chống rò rỉ Val) ──")
    data = build_fast_tensors(
        lookback=lookback,
        horizon=16,
        scale_features=scale_features,
        stride=stride,
        include_val_in_train=False,
    )
    full_data = None
    if refit_epochs > 0:
        full_data = build_fast_tensors(
            lookback=lookback,
            horizon=16,
            scale_features=scale_features,
            stride=stride,
            include_val_in_train=True,
        )

    cat_maps  = data["cat_maps"]
    n_dynamic = len(data["dynamic_cols"])
    val_y_np  = data["val_y"]

    val_preds_seeds: List[np.ndarray]  = []
    test_preds_seeds: List[np.ndarray] = []
    best_seed_val = float("inf")
    best_seed_history: Optional[Dict[str, List[float]]] = None
    best_seed_state = None

    for idx, seed in enumerate(seeds, start=1):
        print(f"\n── 2.{idx}. Huấn luyện Seed {seed} ({idx}/{len(seeds)}) ──")
        _set_seed(seed)
        model = GlobalMultiHorizonGRU(
            n_dynamic=n_dynamic,
            hidden_dim=hidden_dim,
            n_gru_layers=n_gru_layers,
            horizon=16,
            n_stores=len(cat_maps["store_nbr"]),
            n_families=len(cat_maps["family"]),
            n_clusters=len(cat_maps["cluster"]),
            dropout=dropout,
            pool_mode="last",
            base_days=28,
            family_to_gru=True,
            use_future_promo=use_future_promo,
        )
        if idx == 1:
            total_params = sum(p.numel() for p in model.parameters())
            print(
                f"  Params: {total_params:,} | L={lookback} | hidden={hidden_dim} "
                f"| dropout={dropout} | bs={batch_size} | lr={lr} | fut_promo={use_future_promo} | FP32"
            )

        history, seed_val, best_ep, vp, tp = train_fast_gpu(
            model, data, device,
            lookback=lookback, horizon=16,
            batch_size=batch_size, n_epochs=n_epochs,
            lr=lr, weight_decay=weight_decay, patience=patience,
        )
        val_preds_seeds.append(np.clip(vp, 0.0, None))
        print(f"  [Seed {seed}] Stage 1 Leak-Free Val RMSLE = {seed_val:.5f} (epoch {best_ep})")

        if seed_val < best_seed_val:
            best_seed_val     = seed_val
            best_seed_history = history
            best_seed_state   = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }

        if refit_epochs > 0 and full_data is not None:
            print(f"  [Seed {seed}] Stage 2 Refit trên toàn bộ dữ liệu tới 2017-08-15 ({refit_epochs} epoch)...")
            tp = _refit_on_full_data(
                model, full_data, device,
                lookback=lookback, horizon=16,
                batch_size=batch_size, refit_epochs=refit_epochs,
                refit_lr=max(lr * 0.2, 1e-4), weight_decay=weight_decay,
            )

        test_preds_seeds.append(np.clip(tp, 0.0, None))
        if device.type == "cuda":
            torch.cuda.empty_cache()

    val_preds  = np.mean(val_preds_seeds, axis=0)
    test_preds = np.mean(test_preds_seeds, axis=0)

    zero_path  = PROC / "zero_series.csv"
    val_preds  = apply_postprocessing(val_preds, zero_path)
    test_preds = apply_postprocessing(test_preds, zero_path)

    ens_val_rmsle = float(np.sqrt(np.mean((val_preds - val_y_np) ** 2)))
    print(f"\n── 3. Kết quả tổng hợp ({len(seeds)} seed) ──")
    print(f"  Stage 1 Leak-Free Val RMSLE = {ens_val_rmsle:.5f}")

    v1_val_path  = PRED_VAL / "val_pred_gru.npy"
    v1_test_path = PRED_TEST / "test_pred_gru.npy"
    if v1_val_path.exists() and v1_test_path.exists():
        v1_val  = np.load(v1_val_path).reshape(-1)
        v1_test = np.load(v1_test_path).reshape(-1)
        v1_rmsle = float(np.sqrt(np.mean((v1_val - val_y_np.reshape(-1)) ** 2)))
        corr = float(np.corrcoef(v1_test, test_preds.reshape(-1))[0, 1])
        print(
            f"  So với bản Tuần 1 (Kaggle 0.40446): "
            f"Val {v1_rmsle:.5f} → {ens_val_rmsle:.5f} | "
            f"Test corr={corr:.5f} | Test mean {v1_test.mean():.4f} vs {test_preds.mean():.4f}"
        )

    if best_seed_history is not None:
        plot_loss_curve(best_seed_history, FIGURES / f"gru_loss_curve_{tag}.png")

    val_v2_path  = PRED_VAL / f"val_pred_gru_{tag}.npy"
    test_v2_path = PRED_TEST / f"test_pred_gru_{tag}.npy"
    np.save(val_v2_path, val_preds.reshape(-1))
    np.save(test_v2_path, test_preds)
    print(f"  ✓ {val_v2_path} {val_preds.reshape(-1).shape}")
    print(f"  ✓ {test_v2_path} {test_preds.shape}")

    if best_seed_state is not None:
        ckpt_v2 = ROOT / "src" / "dl_gru" / f"gru_{tag}_best.pt"
        torch.save(best_seed_state, ckpt_v2)
        print(f"[Save] Checkpoint {tag} saved → {ckpt_v2}")

    if overwrite_v1:
        np.save(v1_val_path, val_preds.reshape(-1))
        np.save(v1_test_path, test_preds)
        print("  ✓ Đã cập nhật đè val_pred_gru.npy & test_pred_gru.npy")

    print("\n" + "=" * 70)
    print(f"  HOÀN TẤT WEEK 2 (T12) │ Val RMSLE = {ens_val_rmsle:.5f}")
    print("=" * 70)
    return ens_val_rmsle, val_preds, test_preds


# ══════════════════════════════════════════════════════════════
# 8.  ENTRYPOINT
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Huấn luyện Global Multi-Horizon GRU (T12)")
    parser.add_argument("--mode", choices=["t12", "v1"], default="t12",
                        help="t12: bản tối ưu Tuần 2 FP32 (mặc định), v1: bản gốc Tuần 1")
    parser.add_argument("--seeds", default="42",
                        help="Danh sách seed cách nhau bằng dấu phẩy (VD: 42 hoặc 42,102,202)")
    parser.add_argument("--lookback", type=int, default=30)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--scale-features", action="store_true",
                        help="Bật nén log1p(onpromotion) & scale [0,1] (mặc định giữ nguyên như bản 0.40446)")
    parser.add_argument("--future-promo", action="store_true",
                        help="Đưa thêm 16 giá trị log1p(onpromotion) tương lai (có sẵn trong test.csv) vào lớp FC cuối")
    parser.add_argument("--tag", default="v2",
                        help="Hậu tố tên file đầu ra (VD: v2, v3) để không ghi đè bản cũ")
    parser.add_argument("--refit-epochs", type=int, default=5,
                        help="Số epoch refit thêm trên toàn bộ dữ liệu tới 2017-08-15 cho tập Test (0 = tắt)")
    parser.add_argument("--overwrite-v1", action="store_true",
                        help="Ghi đè lên val_pred_gru.npy & test_pred_gru.npy (mặc định KHÔNG ghi đè)")
    args = parser.parse_args()

    if args.mode == "v1":
        run_full_pipeline()
    else:
        seed_list = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        run_v2_pipeline(
            seeds=seed_list,
            lookback=args.lookback,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            batch_size=args.batch_size,
            n_epochs=args.epochs,
            lr=args.lr,
            stride=args.stride,
            scale_features=args.scale_features,
            use_future_promo=args.future_promo,
            tag=args.tag,
            refit_epochs=args.refit_epochs,
            overwrite_v1=args.overwrite_v1,
        )
