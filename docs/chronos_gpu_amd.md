# Chạy Chronos trên GPU AMD (Windows, PyTorch ROCm)

Đã thử trên Windows 11 Pro, AMD Radeon RX 9060 XT (gfx1200), driver Adrenalin 26.11.2 (AMD yêu cầu tối thiểu 26.2.2).

PyTorch ROCm dùng một venv **riêng**, nằm ngoài repo, để không đổi torch CPU mà `venv/` của nhóm đang dùng.
Trong PyTorch ROCm, GPU AMD vẫn được gọi là `cuda`.

## Cài đặt (PowerShell)

Yêu cầu Python 3.12 (wheel của AMD là `cp312`).

```powershell
py -3.12 -m venv $HOME\venvs\storesales-rocm
$V = "$HOME\venvs\storesales-rocm\Scripts"
& $V\python -m pip install --upgrade pip

# 1) ROCm SDK 7.2.1
& $V\pip install --no-cache-dir `
  https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl `
  https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl `
  https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl `
  https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm-7.2.1.tar.gz

# 2) PyTorch 2.9.1 + ROCm 7.2.1 (không cần torchvision / torchaudio cho dự án này)
& $V\pip install --no-cache-dir "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl"

# 3) Thư viện cho Chronos; constraints giữ nguyên torch ROCm
"torch==2.9.1+rocm7.2.1" | Out-File -Encoding ascii $HOME\venvs\storesales-rocm\constraints.txt
& $V\pip install -c $HOME\venvs\storesales-rocm\constraints.txt chronos-forecasting pandas pyarrow scikit-learn
```

Kiểm tra:

```powershell
& $V\python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Kết quả mong đợi: `2.9.1+rocm7.2.1 True AMD Radeon RX 9060 XT`.

## Chạy

Từ thư mục gốc repo:

```powershell
& $HOME\venvs\storesales-rocm\Scripts\python -m src.models.chronos_zs --variants c2_log_promo --folds A,B,C,D --test
```

`src/models/chronos_zs.py` tự dùng GPU khi `torch.cuda.is_available()`; ép CPU bằng `--device cpu`.
venv này không có catboost/lightgbm/xgboost, nên chỉ dùng cho Chronos.

## Đo trên fold A (1.729 chuỗi × 16 ngày)

| Biến thể | CPU (12 luồng) | GPU RX 9060 XT | Chênh lệch dự báo lớn nhất |
| --- | ---: | ---: | ---: |
| `c2_log_promo` (1 biến phụ) | 303 s | 76 s | 0.00000 |
| `c2_log_cal` (7 biến phụ) | 1028 s | 269 s | 0.00001 |

Kết quả giống CPU. Cảnh báo `scaled_dot_product_attention` khi chạy là bình thường: bản ROCm trên Windows
chưa có đủ kernel attention tối ưu. AMD ghi rõ toàn bộ ROCm stack chưa được hỗ trợ trên Windows.

## Fine-tune

```powershell
& $HOME\venvs\storesales-rocm\Scripts\python -m src.models.chronos_ft --config s1000_lr3e-5 --folds B,C,D
& $HOME\venvs\storesales-rocm\Scripts\python -m src.models.chronos_ft --config s1000_lr3e-5 --folds A --test
# bản có biến lịch (ngày lương, ngày trong tháng, lễ quốc gia/địa phương)
& $HOME\venvs\storesales-rocm\Scripts\python -m src.models.chronos_ft --config cal5_s1000_lr3e-5 --folds A,B,C,D --test
```

- `Chronos2Pipeline.fit()` dùng Hugging Face Trainer, mà Trainer cần `torch.distributed`; bản PyTorch ROCm
  trên Windows không có module này (`No module named 'torch._C._distributed_c10d'`). `chronos_ft.py` vì vậy
  tự viết vòng huấn luyện (AdamW, lr giảm tuyến tính, clip grad 1.0, loss của chính mô hình).
- Bật autocast bf16 khi huấn luyện: context 1024, batch 128 mất 0,67 s/bước so với 5,2 s/bước ở fp32
  (fp32 dùng 13 GB VRAM). Dự báo vẫn chạy fp32.
- Mỗi fold 1.000 bước mất khoảng 11 phút; checkpoint không được lưu (mỗi bản ~480 MB).
- Fold đã có điểm trong `reports/chronos_ft_results.json` sẽ bị bỏ qua; thêm `--rerun` để chạy lại (ví dụ để lưu
  dự báo B/C/D vào `predictions/experiments/chronos_ft/`). Cùng seed thì chạy lại cho đúng điểm cũ.

Nguồn: [AMD: PyTorch via PIP trên Windows](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/windows/install-pytorch.html),
[bảng tương thích Windows](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/windows/windows_compatibility.html).
