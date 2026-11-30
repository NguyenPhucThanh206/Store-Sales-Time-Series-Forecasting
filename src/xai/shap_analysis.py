"""
Owner: Nguyễn Mạnh Kiên (24021541) - Task T14
Mô tả: Chạy shap.TreeExplainer cho mô hình XGBoost guided (mô hình XGBoost đã chọn),
       xuất Summary Plot, Bar Plot, Dependence Plot, Waterfall Plot và phân tích sai số
       dư theo nhóm (family, store_type, cluster, ngày dự báo, khuyến mãi, ngày lễ...).

Mô hình được giải thích là đúng mô hình sinh submission guided: trung bình 3 booster
seed 0/1/2 (predictions/models/xgb_guided_seed*.ubj). SHAP tuyến tính theo mô hình nên
trung bình SHAP của 3 booster = SHAP của mô hình trung bình.

Guided dùng base_margin (rolling_mean_28 -> rolling_mean_7 -> sales_lag_16 -> 0) cộng
ngoài cây, nên mỗi dự báo (thang log1p, trước clip/ép 0) được tách thành:
    dự báo = base_margin + E[cây] + tổng SHAP của các feature
Summary/Bar/Dependence chỉ giải thích phần cây (độ lệch so với margin); Waterfall hiển thị
base_margin như một thành phần riêng để cộng đúng ra dự báo.

Phân tích sai số dùng predictions/val/xgb_val.npy (mô hình huấn luyện trước fold A, không
thấy nhãn validation), sai số dư = dự báo - thực tế trên thang log1p (RMSLE).

Chạy từ thư mục gốc repo (cần shap trong .venv):
    python -m src.xai.shap_analysis                     # 5000 dòng test, 3 seed
    python -m src.xai.shap_analysis --n-sample 2000 --seeds 0

Output:
    reports/figures/shap_summary.png, shap_bar.png, shap_group_importance.png,
    reports/figures/shap_dependence_<feature>.png, shap_waterfall_<case>.png,
    reports/figures/residual_by_family.png, residual_by_horizon.png,
    reports/xai_shap_results.md
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
import xgboost as xgb  # noqa: E402

from src.features.build_features import (BASE_FEATURES, CAT_FEATURES, HOLIDAY_FEATURES,  # noqa: E402
                                         PROC_DIR, ROOT, TARGET, load_fe)
from src.features.guided_features import FEATURE_GROUPS, restrict_promo_leads  # noqa: E402
from src.models.xgboost import _normalize_numeric_categories  # noqa: E402
from src.models.xgboost_guided import feature_columns, inputs, margin  # noqa: E402

FIG_DIR = ROOT / "reports" / "figures"
REPORT_PATH = ROOT / "reports" / "xai_shap_results.md"
STATE_PATH = ROOT / "predictions" / "experiments" / "guided_results.json"
MODEL_DIR = ROOT / "predictions" / "models"
VAL_PRED_PATH = ROOT / "predictions" / "val" / "xgb_val.npy"
MARGIN_LABEL = "base_margin (rolling_mean_28)"

# Màu: một chuỗi duy nhất -> một hue (slot 1 của bảng màu tham chiếu), chữ/trục ở tông xám.
BAR_COLOR = "#257de0"
TEXT_COLOR = "#191919"
MUTED_COLOR = "#666666"
GRID_COLOR = "#e5e5e5"

# Nhóm feature gốc (BASE_FEATURES) theo nghiệp vụ; nhóm guided lấy từ FEATURE_GROUPS.
BASE_GROUPS = {
    "Định danh cửa hàng/nhóm hàng": CAT_FEATURES,
    "Lịch & ngày lương": ["dayofweek", "day_of_month", "month", "dayofyear",
                          "is_payday", "days_since_payday"],
    "Ngày lễ/sự kiện": [*HOLIDAY_FEATURES, "days_to_holiday", "days_since_holiday"],
    "Giá dầu": ["oil", "oil_ma7", "oil_ma14"],
    "Khuyến mãi (gốc)": ["onpromotion", "onpromotion_ma7", "onpromotion_lead1"],
    "Lag & rolling doanh số (gốc)": ["sales_lag_16", "sales_lag_21", "sales_lag_28",
                                     "sales_lag_364", "rolling_mean_7", "rolling_mean_28",
                                     "rolling_std_28"],
}
GUIDED_GROUP_LABELS = {
    "same_weekday": "Cùng thứ trong tuần (guided)",
    "sparse": "Độ thưa (guided)",
    "long_history": "Lịch sử dài & EWM (guided)",
    "yearly": "Cùng kỳ năm trước (guided)",
    "cross_section": "Trung bình chéo store/family (guided)",
    "promotion": "Khuyến mãi (guided)",
    "transactions": "Giao dịch (guided)",
}


# ----------------------------------------------------------------------------- SHAP

def feature_group_map(columns):
    """Map mỗi feature -> nhãn nhóm; feature không thuộc nhóm nào giữ tên 'Khác'."""
    mapping = {}
    for label, cols in BASE_GROUPS.items():
        mapping.update({c: label for c in cols})
    for group, cols in FEATURE_GROUPS.items():
        mapping.update({c: GUIDED_GROUP_LABELS.get(group, group) for c in cols})
    return {c: mapping.get(c, "Khác") for c in columns}


def load_selection(state_path=STATE_PATH):
    state = json.loads(Path(state_path).read_text(encoding="utf-8"))
    if "selection" not in state:
        raise ValueError(f"{state_path} chưa có cấu hình guided đã chọn (chạy xgboost_guided trước)")
    return state["selection"]


def load_boosters(model_dir=MODEL_DIR, seeds=(0, 1, 2)):
    boosters = []
    for seed in seeds:
        path = Path(model_dir) / f"xgb_guided_seed{seed}.ubj"
        if not path.exists():
            raise FileNotFoundError(f"Thiếu {path}; chạy python -m src.models.xgboost_guided")
        booster = xgb.Booster()
        booster.load_model(str(path))
        booster.set_param({"device": "cpu"})
        boosters.append(booster)
    return boosters


def explain(boosters, X, base_margin, tol=1e-3):
    """TreeSHAP trung bình trên các booster.

    Trả về (values [n, f], tree_base, pred) với pred = base_margin + tree_base + values.sum(1)
    trên thang log1p trước clip. Kiểm tra tính cộng tính, lệch > tol thì báo lỗi.
    """
    values = np.zeros(X.shape, dtype="float64")
    pred = np.zeros(len(X), dtype="float64")
    dm = xgb.DMatrix(X, enable_categorical=True, base_margin=base_margin)
    for booster in boosters:
        values += shap.TreeExplainer(booster)(X).values
        pred += booster.predict(dm)
    values /= len(boosters)
    pred /= len(boosters)
    rest = pred - np.asarray(base_margin, dtype="float64") - values.sum(axis=1)
    tree_base = float(rest.mean())
    err = float(np.abs(rest - tree_base).max())
    if err > tol:
        raise ValueError(f"SHAP không cộng tính với dự báo (lệch tối đa {err:.2e})")
    return values, tree_base, pred


def plot_data(X):
    """Dữ liệu số cho màu/trục của biểu đồ SHAP: category -> mã số nguyên."""
    out = X.copy()
    for col in out.columns:
        if isinstance(out[col].dtype, pd.CategoricalDtype):
            out[col] = out[col].cat.codes.replace(-1, np.nan)
    return out.astype("float64")


def importance_table(values, columns):
    imp = pd.DataFrame({"feature": columns, "mean_abs_shap": np.abs(values).mean(axis=0)})
    imp["group"] = imp["feature"].map(feature_group_map(columns))
    imp["share"] = imp["mean_abs_shap"] / imp["mean_abs_shap"].sum()
    return imp.sort_values("mean_abs_shap", ascending=False, ignore_index=True)


def group_importance(imp):
    out = imp.groupby("group", as_index=False)[["mean_abs_shap", "share"]].sum()
    return out.sort_values("mean_abs_shap", ascending=False, ignore_index=True)


def waterfall_explanation(values, tree_base, base_margin, X, row, columns):
    """Explanation 1 dòng xuất phát từ base_margin + E[cây]; các thanh là điều chỉnh của cây.

    (Nếu vẽ base_margin như một thanh riêng, thanh ~9 log1p lấn át các điều chỉnh ~0.1.)
    """
    return shap.Explanation(
        values=values[row],
        base_values=float(base_margin[row]) + tree_base,
        data=plot_data(X.iloc[[row]]).to_numpy()[0],
        display_data=X.iloc[row].astype(object).to_numpy(),
        feature_names=list(columns))


def pick_waterfall_rows(frame, values):
    """Hai ca: dòng có margin lớn nhất (chuỗi doanh số cao) và dòng cây điều chỉnh mạnh nhất."""
    adjust = values.sum(axis=1)
    level = frame["rolling_mean_28"].fillna(-np.inf).to_numpy()
    rows = {"high_volume": int(np.argmax(level)), "largest_adjustment": int(np.argmax(np.abs(adjust)))}
    if rows["high_volume"] == rows["largest_adjustment"]:
        order = np.argsort(-np.abs(adjust))
        rows["largest_adjustment"] = int(order[1])
    return rows


# ------------------------------------------------------------------------- Residuals

def group_errors(frame, residual, by):
    """RMSLE, độ lệch trung bình và tỷ trọng tổng bình phương sai số theo nhóm `by`."""
    # Giữ dtype category (vd. sales_level có thứ tự) thay vì .to_numpy() làm mất thứ tự.
    data = pd.DataFrame({"group": frame[by].reset_index(drop=True),
                         "sq": np.square(residual), "res": residual})
    agg = data.groupby("group", observed=True).agg(n=("sq", "size"), sse=("sq", "sum"),
                                                   bias=("res", "mean"))
    agg["rmsle"] = np.sqrt(agg["sse"] / agg["n"])
    agg["sse_share"] = agg["sse"] / agg["sse"].sum()
    agg = agg.drop(columns="sse").reset_index().rename(columns={"group": by})
    return agg.sort_values("sse_share", ascending=False, ignore_index=True)


def residual_frame(val, pred):
    """Bảng validation đã chấm điểm kèm cột nhóm phái sinh và sai số dư (log1p)."""
    if len(val) != len(pred):
        raise ValueError(f"Số dòng dự báo {len(pred)} khác validation {len(val)}")
    out = val.copy()
    out["pred"] = np.asarray(pred, dtype="float64")
    out = out.loc[out[TARGET].notna()].copy()
    out["residual"] = out["pred"] - out[TARGET].to_numpy(dtype="float64")
    out["horizon_day"] = (out["date"] - out["date"].min()).dt.days + 1
    out["has_promo"] = np.where(out["onpromotion"].gt(0), "có khuyến mãi", "không khuyến mãi")
    out["holiday"] = np.where(out["is_holiday"].gt(0), "ngày lễ", "ngày thường")
    level = out["rolling_mean_28"].fillna(0.0)
    out["sales_level"] = pd.cut(level, [-np.inf, 0.5, 2, 4, 6, np.inf],
                                labels=["≈0 (<0.5)", "0.5–2", "2–4", "4–6", ">6"])
    return out


# --------------------------------------------------------------------------- Figures

def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED_COLOR)
    ax.tick_params(colors=MUTED_COLOR, labelcolor=TEXT_COLOR)
    ax.grid(axis="x", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)


def save_hbar(labels, values, path, title, xlabel, fmt="{:.3f}", reference=None, ref_label=None):
    fig, ax = plt.subplots(figsize=(8, max(3, 0.32 * len(labels) + 1.2)))
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, color=BAR_COLOR, height=0.7)
    ax.set_yticks(y, labels)
    for yi, v in zip(y, values):
        ax.text(v, yi, " " + fmt.format(v), va="center", fontsize=8, color=TEXT_COLOR)
    if reference is not None:
        ax.axvline(reference, color=MUTED_COLOR, linestyle="--", linewidth=1)
        ax.text(reference, len(labels) - 0.4, f" {ref_label}", color=MUTED_COLOR, fontsize=8)
    ax.set_xlabel(xlabel, color=TEXT_COLOR)
    ax.set_title(title, color=TEXT_COLOR, loc="left", fontsize=11)
    ax.set_xlim(0, max(values) * 1.18)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_vbar(labels, values, path, title, xlabel, ylabel, reference=None, ref_label=None):
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(labels))
    ax.bar(x, values, color=BAR_COLOR, width=0.7)
    ax.set_xticks(x, labels)
    if reference is not None:
        ax.axhline(reference, color=MUTED_COLOR, linestyle="--", linewidth=1)
        ax.text(-0.55, reference, f" {ref_label}", color=MUTED_COLOR, fontsize=8,
                ha="left", va="bottom", bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.set_ylim(0, max(values) * 1.12)
    ax.set_xlabel(xlabel, color=TEXT_COLOR)
    ax.set_ylabel(ylabel, color=TEXT_COLOR)
    ax.set_title(title, color=TEXT_COLOR, loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED_COLOR)
    ax.tick_params(colors=MUTED_COLOR, labelcolor=TEXT_COLOR)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_shap_plot(draw, path, title):
    plt.figure()
    draw()
    fig = plt.gcf()
    fig.axes[0].set_title(title, loc="left", fontsize=11, color=TEXT_COLOR)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------- Report

def md_table(df, float_cols=(), pct_cols=()):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |",
             "| " + " | ".join("---:" if c in float_cols or c in pct_cols or c == "n" else "---"
                               for c in cols) + " |"]
    for r in df.to_dict("records"):  # iterrows ép int -> float khi bảng có cột float
        cells = []
        for c in cols:
            v = r[c]
            if c in pct_cols:
                cells.append(f"{100 * v:.1f}%")
            elif c in float_cols:
                cells.append(f"{v:+.4f}" if c == "bias" else f"{v:.4f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(path, *, meta, imp, groups, errors, cases, overall, figures):
    err_cols = dict(float_cols=("rmsle", "bias"), pct_cols=("sse_share",))
    top = imp.head(20)[["feature", "group", "mean_abs_shap", "share"]]
    text = [
        "# T14 - Giải thích XGBoost guided bằng SHAP & phân tích sai số",
        "",
        "*File sinh tự động bởi `python -m src.xai.shap_analysis`; chạy lại sẽ ghi đè.*",
        "",
        "## Thiết lập",
        "",
        f"- Mô hình: XGBoost guided, trung bình booster seed {meta['seeds']} "
        f"({meta['rounds']} vòng, {meta['n_features']} feature), đúng mô hình sinh "
        "`submissions/submission_xgb_guided.csv`.",
        f"- SHAP: `shap.TreeExplainer` (shap {shap.__version__}, xgboost {xgb.__version__}) trên "
        f"{meta['n_sample']:,} dòng test ngẫu nhiên (seed {meta['sample_seed']}), bỏ "
        "53 chuỗi all_zero vì dự báo của chúng bị ép về 0.",
        f"- Dự báo = base_margin + E[cây] + ΣSHAP. E[cây] = {meta['tree_base']:+.4f}; base_margin "
        f"trung bình trên mẫu = {meta['margin_mean']:.4f}. Kiểm tra cộng tính lệch tối đa "
        f"< 1e-3. Summary/Bar/Dependence giải thích phần cây điều chỉnh quanh rolling_mean_28.",
        f"- Phân tích sai số: `predictions/val/xgb_val.npy` trên fold A (31/07–15/08/2017), "
        f"{overall['n']:,} dòng có nhãn, RMSLE = **{overall['rmsle']:.4f}**, độ lệch trung bình "
        f"(dự báo − thực tế, log1p) = {overall['bias']:+.4f}.",
        "",
        "## Mức quan trọng feature (mean |SHAP|, top 20)",
        "",
        f"![summary](figures/{figures['summary']})",
        "",
        f"![bar](figures/{figures['bar']})",
        "",
        md_table(top, float_cols=("mean_abs_shap",), pct_cols=("share",)),
        "",
        "## Mức quan trọng theo nhóm feature",
        "",
        f"![group](figures/{figures['group']})",
        "",
        md_table(groups, float_cols=("mean_abs_shap",), pct_cols=("share",)),
        "",
        "## Dependence plot",
        "",
        *[f"![dep](figures/{f})" for f in figures["dependence"]],
        "",
        "## Waterfall (giải thích từng dự báo)",
        "",
    ]
    for name, case in cases.items():
        text += [f"**{name}** — store {case['store_nbr']}, {case['family']}, {case['date']}: "
                 f"base_margin {case['margin']:.3f} → dự báo log1p {case['pred']:.3f} "
                 f"(≈ {case['sales']:,.1f} đơn vị doanh số).", "",
                 f"![waterfall](figures/{case['figure']})", ""]
    text += [
        "## Sai số dư theo nhóm (fold A)",
        "",
        "`sse_share` = tỷ trọng của nhóm trong tổng bình phương sai số, tức mức nhóm đó kéo "
        "RMSLE tổng; `bias` > 0 là dự báo cao hơn thực tế.",
        "",
        f"![family](figures/{figures['family']})",
        "",
        f"![horizon](figures/{figures['horizon']})",
        "",
    ]
    titles = {"family": "Nhóm hàng (top 15 theo sse_share)", "store_type": "Loại cửa hàng",
              "cluster": "Cluster (top 10)", "store_nbr": "Cửa hàng (top 10)",
              "horizon_day": "Ngày thứ h của cửa sổ 16 ngày", "dayofweek": "Thứ trong tuần (0 = thứ Hai)",
              "has_promo": "Khuyến mãi", "holiday": "Ngày lễ",
              "sales_level": "Mức doanh số gần đây (rolling_mean_28, log1p)"}
    limits = {"family": 15, "cluster": 10, "store_nbr": 10}
    for by, table in errors.items():
        shown = table.head(limits[by]) if by in limits else table
        if by in ("horizon_day", "dayofweek", "sales_level"):
            shown = shown.sort_values(by, ignore_index=True)
        text += [f"### {titles[by]}", "", md_table(shown, **err_cols), ""]
    Path(path).write_text("\n".join(text), encoding="utf-8")


# ------------------------------------------------------------------------------- Run

def run(proc_dir=PROC_DIR / "xgb_guided", model_dir=MODEL_DIR, state_path=STATE_PATH,
        val_pred_path=VAL_PRED_PATH, fig_dir=FIG_DIR, report_path=REPORT_PATH,
        n_sample=5000, seeds=(0, 1, 2), sample_seed=42, n_dependence=4):
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    selection = load_selection(state_path)
    config = selection["config"]
    cols = feature_columns(config)
    print(f"[T14] Cấu hình guided: {config}; {len(cols)} feature", flush=True)

    train, test = load_fe(proc_dir)
    _normalize_numeric_categories(train, test)
    boosters = load_boosters(model_dir, seeds)
    if any(b.feature_names != cols for b in boosters):
        raise ValueError("Tên feature của booster không khớp cấu hình guided")

    # --- SHAP trên tập test (bỏ chuỗi all_zero bị ép 0)
    te = restrict_promo_leads(test)
    te = te.loc[te["is_zero_series"].eq(0)] if "is_zero_series" in te else te
    rng = np.random.default_rng(sample_seed)
    pick = np.sort(rng.choice(len(te), size=min(n_sample, len(te)), replace=False))
    sample = te.iloc[pick].reset_index(drop=True)
    X = inputs(sample, cols, config)
    base_margin = margin(sample)
    print(f"[T14] TreeExplainer trên {len(X):,} dòng test, {len(boosters)} booster...", flush=True)
    values, tree_base, pred = explain(boosters, X, base_margin)

    expl = shap.Explanation(values=values, base_values=np.full(len(X), tree_base),
                            data=plot_data(X).to_numpy(), feature_names=cols)
    figures = {"summary": "shap_summary.png", "bar": "shap_bar.png",
               "group": "shap_group_importance.png", "dependence": [],
               "family": "residual_by_family.png", "horizon": "residual_by_horizon.png"}
    save_shap_plot(lambda: shap.plots.beeswarm(expl, max_display=20, show=False),
                   fig_dir / figures["summary"], "SHAP Summary - XGBoost guided (phần cây quanh base_margin)")
    save_shap_plot(lambda: shap.plots.bar(expl, max_display=20, show=False),
                   fig_dir / figures["bar"], "Mean |SHAP| - top 20 feature")

    imp = importance_table(values, cols)
    groups = group_importance(imp)
    save_hbar(groups["group"].tolist(), groups["mean_abs_shap"].to_numpy(),
              fig_dir / figures["group"], "Mức quan trọng SHAP theo nhóm feature",
              "Tổng mean |SHAP| (log1p)")

    numeric_top = [f for f in imp["feature"] if f not in CAT_FEATURES][:n_dependence]
    for feat in numeric_top:
        name = f"shap_dependence_{feat}.png"
        save_shap_plot(lambda f=feat: shap.plots.scatter(expl[:, f], color=expl, show=False),
                       fig_dir / name, f"Dependence - {feat}")
        figures["dependence"].append(name)

    cases = {}
    for case, row in pick_waterfall_rows(sample, values).items():
        name = f"shap_waterfall_{case}.png"
        wf = waterfall_explanation(values, tree_base, base_margin, X, row, cols)
        save_shap_plot(lambda w=wf: shap.plots.waterfall(w, max_display=14, show=False),
                       fig_dir / name, f"Waterfall - store {sample['store_nbr'].iloc[row]}, "
                                       f"{sample['family'].iloc[row]}, {sample['date'].iloc[row]:%Y-%m-%d}\n"
                                       f"E[f(X)] = {MARGIN_LABEL} {base_margin[row]:.3f} + E[cây] "
                                       f"{tree_base:+.3f}; f(x) = dự báo log1p")
        cases[case] = {"store_nbr": sample["store_nbr"].iloc[row], "family": sample["family"].iloc[row],
                       "date": f"{sample['date'].iloc[row]:%Y-%m-%d}", "margin": float(base_margin[row]),
                       "pred": float(max(pred[row], 0.0)), "sales": float(np.expm1(max(pred[row], 0.0))),
                       "figure": name}

    # --- Sai số dư trên fold A
    val = train.loc[train["is_val"].eq(1)].reset_index(drop=True)
    res = residual_frame(val, np.load(val_pred_path))
    overall = {"n": len(res), "rmsle": float(np.sqrt(np.mean(np.square(res["residual"])))),
               "bias": float(res["residual"].mean())}
    errors = {by: group_errors(res, res["residual"].to_numpy(), by)
              for by in ("family", "store_type", "cluster", "store_nbr", "horizon_day",
                         "dayofweek", "has_promo", "holiday", "sales_level")}
    fam = errors["family"].head(15).sort_values("rmsle", ascending=False)
    save_hbar(fam["family"].astype(str).tolist(), fam["rmsle"].to_numpy(), fig_dir / figures["family"],
              "RMSLE fold A theo nhóm hàng (15 nhóm đóng góp sai số lớn nhất)", "RMSLE (log1p)",
              reference=overall["rmsle"], ref_label=f"tổng {overall['rmsle']:.3f}")
    hz = errors["horizon_day"].sort_values("horizon_day")
    save_vbar(hz["horizon_day"].astype(str).tolist(), hz["rmsle"].to_numpy(), fig_dir / figures["horizon"],
              "RMSLE fold A theo ngày trong cửa sổ dự báo", "Ngày thứ h (1 = 31/07/2017)", "RMSLE (log1p)",
              reference=overall["rmsle"], ref_label=f"tổng {overall['rmsle']:.3f}")

    meta = {"seeds": list(seeds), "rounds": boosters[0].num_boosted_rounds(), "n_features": len(cols),
            "n_sample": len(X), "sample_seed": sample_seed, "tree_base": tree_base,
            "margin_mean": float(base_margin.mean())}
    write_report(report_path, meta=meta, imp=imp, groups=groups, errors=errors, cases=cases,
                 overall=overall, figures=figures)
    print(f"[T14] Fold A RMSLE {overall['rmsle']:.4f}; top feature: "
          f"{', '.join(imp['feature'].head(5))}", flush=True)
    print(f"[T14] Đã ghi {report_path} và biểu đồ trong {fig_dir}", flush=True)
    return {"importance": imp, "groups": groups, "errors": errors, "overall": overall, "cases": cases}


if __name__ == "__main__":
    import sys
    if hasattr(sys.stdout, "reconfigure"):  # console Windows cp1252 không in được tiếng Việt
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="T14 - SHAP & phân tích sai số XGBoost guided")
    parser.add_argument("--proc-dir", type=Path, default=PROC_DIR / "xgb_guided")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--n-sample", type=int, default=5000)
    parser.add_argument("--seeds", type=lambda s: tuple(int(x) for x in s.split(",")), default=(0, 1, 2))
    parser.add_argument("--n-dependence", type=int, default=4)
    args = parser.parse_args()
    if args.n_sample < 1:
        parser.error("--n-sample phải dương")
    run(proc_dir=args.proc_dir, model_dir=args.model_dir, n_sample=args.n_sample,
        seeds=args.seeds, n_dependence=args.n_dependence)
