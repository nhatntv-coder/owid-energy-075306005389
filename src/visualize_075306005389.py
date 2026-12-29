"""Phase 2: Trực quan hóa 5 nhóm biểu đồ (Seaborn/Matplotlib tĩnh vs. Plotly tương tác).

Đọc trực tiếp dữ liệu đã tiền xử lý từ Phase 1 (hậu tố _306005389), xây dựng đối chiếu
song song 5 nhóm biểu đồ theo tài liệu hướng dẫn và lưu ảnh tĩnh (.png) cùng biểu đồ
tương tác (.html) vào reports/figures/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

# Nếu chạy ở chế độ script (không phải trong IPython/Jupyter) thì dùng backend Agg để lưu ảnh an toàn
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

# Hỗ trợ chạy cả `python src/visualize_075306005389.py` lẫn `python -m src.visualize_075306005389`
try:
    from src.config_075306005389 import (
        CORR_MATRIX_PATH,
        DF_CLEAN_PATH,
        ELEC_SOURCES_PATH,
        FIGURES_DIR,
        FRAC,
        K,
        MIN_YEAR,
        MSSV,
        MSSV_FULL,
        STATS_SUMMARY_PATH,
        TOP8_PATH,
        TREND5_PATH,
        TREND_COUNTRIES,
    )
    from src.preprocessing_075306005389 import configure_console_utf8, run_phase1
except ImportError:
    from config_075306005389 import (
        CORR_MATRIX_PATH,
        DF_CLEAN_PATH,
        ELEC_SOURCES_PATH,
        FIGURES_DIR,
        FRAC,
        K,
        MIN_YEAR,
        MSSV,
        MSSV_FULL,
        STATS_SUMMARY_PATH,
        TOP8_PATH,
        TREND5_PATH,
        TREND_COUNTRIES,
    )
    from preprocessing_075306005389 import configure_console_utf8, run_phase1

# Kiểm tra xem statsmodels có sẵn không để bật trendline="ols" trong Plotly scatter
try:
    import statsmodels.api  # noqa: F401

    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False

# Nhãn định danh cá nhân hóa bắt buộc gắn trên tiêu đề mọi biểu đồ
TITLE_TAG = f"MSSV: {MSSV_FULL} | K = {K}"

# Bảng màu thống nhất giữa Seaborn và Plotly cho nhóm energy_level
ENERGY_LEVEL_PALETTE = {
    "Cao": "#D95F02",   # Cam đậm — mức năng lượng/người trên trung vị
    "Thấp": "#1B9E77",  # Xanh ngọc — mức năng lượng/người dưới trung vị
}

# Bảng màu cho 5 quốc gia xu hướng (Nhóm 4)
TREND_PALETTE = {
    "China": "#D62728",
    "United States": "#1F77B4",
    "India": "#FF7F0E",
    "Germany": "#2CA02C",
    "Vietnam": "#9467BD",
}

# Bảng màu cho 7 nguồn điện (Nhóm 5)
SOURCE_PALETTE = {
    "Than đá": "#4A4A4A",
    "Khí tự nhiên": "#E67E22",
    "Thủy điện": "#2E86C1",
    "Hạt nhân": "#8E44AD",
    "Dầu mỏ": "#A04000",
    "Điện gió": "#16A085",
    "Điện mặt trời": "#F1C40F",
}

# Nhãn rút gọn tiếng Việt cho ma trận tương quan 15x15 để tránh chồng chữ trên trục
CORR_SHORT_LABELS = {
    "year": "Năm",
    "population": "Dân số",
    "gdp": "GDP",
    "primary_energy_consumption": "NL sơ cấp",
    "energy_per_capita": "NL/người",
    "electricity_generation": "Sản lượng điện",
    "greenhouse_gas_emissions": "Phát thải KNK",
    "coal_electricity": "Điện than",
    "gas_electricity": "Điện khí",
    "oil_electricity": "Điện dầu",
    "hydro_electricity": "Thủy điện",
    "nuclear_electricity": "Điện hạt nhân",
    "solar_electricity": "Điện mặt trời",
    "wind_electricity": "Điện gió",
    "log_primary_energy": "log1p(NL sơ cấp)",
}


def setup_seaborn_style() -> None:
    """Thiết lập giao diện Seaborn/Matplotlib sạch, dễ đọc tiếng Việt."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "figure.dpi": 120,
            "savefig.dpi": 200,
        }
    )


def load_phase1_outputs(auto_run_if_missing: bool = True) -> dict:
    """Đọc toàn bộ dữ liệu đã xử lý từ Phase 1 (tự chạy Phase 1 nếu thiếu file)."""
    required_files = [
        DF_CLEAN_PATH,
        TOP8_PATH,
        TREND5_PATH,
        ELEC_SOURCES_PATH,
        CORR_MATRIX_PATH,
        STATS_SUMMARY_PATH,
    ]
    if any(not p.exists() for p in required_files):
        if auto_run_if_missing:
            print("Chưa đủ file đầu ra Phase 1 — đang tự động chạy run_phase1()...")
            return run_phase1()
        missing = [str(p) for p in required_files if not p.exists()]
        raise FileNotFoundError(f"Thiếu file Phase 1: {missing}")

    df_306005389 = pd.read_csv(DF_CLEAN_PATH)
    top8_306005389 = pd.read_csv(TOP8_PATH)
    trend5_306005389 = pd.read_csv(TREND5_PATH)
    elec_sources_306005389 = pd.read_csv(ELEC_SOURCES_PATH)
    corr_matrix_306005389 = pd.read_csv(CORR_MATRIX_PATH, index_col=0)
    with open(STATS_SUMMARY_PATH, encoding="utf-8") as f:
        stats_summary_306005389 = json.load(f)

    return {
        "df_306005389": df_306005389,
        "top8_306005389": top8_306005389,
        "trend5_306005389": trend5_306005389,
        "elec_sources_306005389": elec_sources_306005389,
        "corr_matrix_306005389": corr_matrix_306005389,
        "stats_summary_306005389": stats_summary_306005389,
    }


def _save_mpl_fig(fig: plt.Figure, filename: str, close: bool = True) -> Path:
    """Lưu figure Matplotlib/Seaborn ra reports/figures/."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIGURES_DIR / filename
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    if close:
        plt.close(fig)
    return out_path


def _save_plotly_fig(fig: go.Figure, filename: str) -> Path:
    """Lưu figure Plotly tương tác ra reports/figures/ dưới dạng HTML độc lập."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIGURES_DIR / filename
    fig.write_html(str(out_path), include_plotlyjs="cdn")
    return out_path


# =============================================================================
# NHÓM 1 — PHÂN PHỐI (DISTRIBUTION)
# =============================================================================
def build_group1_distribution(
    df_306005389: pd.DataFrame,
    stats_summary_306005389: dict,
    save: bool = True,
    close_mpl: bool = True,
) -> dict:
    """Nhóm 1: Phân phối log1p(primary_energy_consumption) phân nhóm theo energy_level.

    - Seaborn (tĩnh): Boxplot phía trên kết hợp Histogram + đường mật độ KDE phía dưới.
    - Plotly (tương tác): px.histogram(..., marginal="box", barmode="overlay").
    """
    setup_seaborn_style()

    log_stats = stats_summary_306005389["primary_energy_after_log1p"]
    mean_log = log_stats["mean"]
    median_log = log_stats["median"]
    epc_median = stats_summary_306005389["energy_per_capita_median"]

    # --- 1A. Biểu đồ tĩnh Seaborn (Boxplot + Histplot với KDE) ---
    fig_mpl, (ax_box, ax_hist) = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(11, 6.8),
        sharex=True,
        gridspec_kw={"height_ratios": [1.2, 4.0], "hspace": 0.08},
    )

    # Boxplot phân nhóm Cao / Thấp ở phần trên
    sns.boxplot(
        data=df_306005389,
        x="log_primary_energy",
        y="energy_level",
        order=["Cao", "Thấp"],
        hue="energy_level",
        palette=ENERGY_LEVEL_PALETTE,
        legend=False,
        width=0.55,
        fliersize=3.5,
        ax=ax_box,
    )
    ax_box.set_xlabel("")
    ax_box.set_ylabel("Mức/người")
    ax_box.set_title(
        f"Phân phối tiêu thụ năng lượng sơ cấp (log1p) theo mức năng lượng/người\n"
        f"Ngưỡng phân nhóm: {epc_median:,.2f} kWh/người | {TITLE_TAG}",
        pad=12,
    )

    # Histogram + KDE ở phần dưới
    sns.histplot(
        data=df_306005389,
        x="log_primary_energy",
        hue="energy_level",
        hue_order=["Cao", "Thấp"],
        palette=ENERGY_LEVEL_PALETTE,
        kde=True,
        bins=32,
        alpha=0.45,
        edgecolor="white",
        linewidth=0.6,
        ax=ax_hist,
    )
    # Đường tham chiếu trung bình và trung vị toàn mẫu sau log1p
    ax_hist.axvline(
        mean_log,
        color="#2C3E50",
        linestyle="--",
        linewidth=1.8,
        label=f"Trung bình (Mean) = {mean_log:.2f}",
    )
    ax_hist.axvline(
        median_log,
        color="#C0392B",
        linestyle=":",
        linewidth=2.0,
        label=f"Trung vị (Median) = {median_log:.2f}",
    )
    ax_hist.set_xlabel("Tiêu thụ năng lượng sơ cấp [log1p(TWh)]")
    ax_hist.set_ylabel("Tần suất (số quan sát)")

    # Đặt chú giải ngoài vùng đỉnh phân phối để không che khuất dữ liệu
    handles, labels = ax_hist.get_legend_handles_labels()
    from matplotlib.patches import Patch

    custom_handles = [
        Patch(facecolor=ENERGY_LEVEL_PALETTE["Cao"], alpha=0.55, label="Nhóm Cao (≥ trung vị)"),
        Patch(facecolor=ENERGY_LEVEL_PALETTE["Thấp"], alpha=0.55, label="Nhóm Thấp (< trung vị)"),
        *handles,
    ]
    ax_hist.legend(
        handles=custom_handles,
        title="Chú giải",
        loc="upper right",
        frameon=True,
        facecolor="white",
        framealpha=0.92,
    )

    mpl_path = (
        _save_mpl_fig(fig_mpl, f"fig1_dist_seaborn_{MSSV}.png", close=close_mpl)
        if save
        else None
    )

    # --- 1B. Biểu đồ tương tác Plotly ---
    fig_dist_306005389 = px.histogram(
        df_306005389,
        x="log_primary_energy",
        color="energy_level",
        category_orders={"energy_level": ["Cao", "Thấp"]},
        color_discrete_map=ENERGY_LEVEL_PALETTE,
        marginal="box",
        barmode="overlay",
        nbins=35,
        opacity=0.60,
        hover_data={
            "country": True,
            "year": True,
            "primary_energy_consumption": ":,.2f",
            "energy_per_capita": ":,.1f",
            "log_primary_energy": ":.3f",
        },
        labels={
            "log_primary_energy": "Tiêu thụ năng lượng sơ cấp [log1p(TWh)]",
            "energy_level": "Mức năng lượng/người",
            "count": "Tần suất (số quan sát)",
            "primary_energy_consumption": "Năng lượng sơ cấp (TWh)",
            "energy_per_capita": "Năng lượng/người (kWh)",
            "country": "Quốc gia",
            "year": "Năm",
        },
        title=(
            f"Phân phối tiêu thụ năng lượng sơ cấp (log1p) theo mức năng lượng/người"
            f"<br><sup>Mean = {mean_log:.4f} | Median = {median_log:.4f} | "
            f"Std = {log_stats['std']:.4f} | {TITLE_TAG}</sup>"
        ),
    )
    fig_dist_306005389.add_vline(
        x=mean_log,
        line_dash="dash",
        line_color="#2C3E50",
        annotation_text=f"Mean = {mean_log:.2f}",
        annotation_position="top right",
        row=1,
        col=1,
    )
    fig_dist_306005389.add_vline(
        x=median_log,
        line_dash="dot",
        line_color="#C0392B",
        annotation_text=f"Median = {median_log:.2f}",
        annotation_position="top left",
        row=1,
        col=1,
    )
    fig_dist_306005389.update_layout(
        template="plotly_white",
        yaxis_title="Tần suất (số quan sát)",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            title_text="Mức năng lượng/người:",
        ),
        margin=dict(t=100, b=60, l=65, r=30),
        height=580,
    )

    plotly_path = (
        _save_plotly_fig(fig_dist_306005389, f"fig1_dist_plotly_{MSSV}.html")
        if save
        else None
    )

    return {
        "mpl_fig": None if close_mpl else fig_mpl,
        "mpl_path": mpl_path,
        "fig_dist_306005389": fig_dist_306005389,
        "plotly_path": plotly_path,
    }


# =============================================================================
# NHÓM 2 — SO SÁNH HẠNG MỤC (COMPARISON)
# =============================================================================
def build_group2_comparison(
    df_306005389: pd.DataFrame,
    top8_306005389: pd.DataFrame,
    save: bool = True,
    close_mpl: bool = True,
) -> dict:
    """Nhóm 2: So sánh Top 8 quốc gia có tiêu thụ năng lượng sơ cấp TB/năm cao nhất.

    - Seaborn (tĩnh): Kết hợp sns.barplot() ngang có nhãn số liệu + sns.boxplot() phân phối theo năm.
    - Plotly (tương tác): px.bar(..., orientation="h") và px.box() cùng thứ tự giảm dần.
    """
    setup_seaborn_style()

    max_year = int(df_306005389["year"].max())

    # Thứ tự giảm dần theo primary_energy_mean
    top8_order_306005389 = top8_306005389["country"].tolist()
    df_top8_306005389 = df_306005389.loc[
        df_306005389["country"].isin(top8_order_306005389)
    ].copy()

    # Bảng màu phân biệt 8 quốc gia
    top8_colors = sns.color_palette("viridis", n_colors=len(top8_order_306005389))
    top8_palette = dict(zip(top8_order_306005389, top8_colors))
    top8_palette_hex = {
        c: matplotlib.colors.to_hex(col) for c, col in top8_palette.items()
    }

    # --- 2A. Biểu đồ tĩnh Seaborn (Barplot + Boxplot cạnh nhau) ---
    fig_mpl, (ax_bar, ax_box) = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(16, 6.5),
        sharey=True,
        gridspec_kw={"wspace": 0.08},
    )

    # Subplot trái: Barplot ngang với nhãn số liệu trực tiếp
    sns.barplot(
        data=top8_306005389,
        y="country",
        x="primary_energy_mean",
        order=top8_order_306005389,
        hue="country",
        palette=top8_palette,
        legend=False,
        ax=ax_bar,
    )
    max_bar = float(top8_306005389["primary_energy_mean"].max())
    ax_bar.set_xlim(0, max_bar * 1.42)
    for bar, (_, row) in zip(ax_bar.patches, top8_306005389.iterrows()):
        val = row["primary_energy_mean"]
        yrs = int(row["years_count"])
        ax_bar.text(
            val + max_bar * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{val:,.1f} TWh ({yrs} năm)",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
            color="#222222",
        )
    ax_bar.set_title("Trung bình hằng năm")
    ax_bar.set_xlabel("Tiêu thụ năng lượng sơ cấp trung bình (TWh/năm)")
    ax_bar.set_ylabel("Quốc gia")

    # Subplot phải: Boxplot phân phối qua các năm
    sns.boxplot(
        data=df_top8_306005389,
        y="country",
        x="primary_energy_consumption",
        order=top8_order_306005389,
        hue="country",
        palette=top8_palette,
        legend=False,
        width=0.6,
        flierprops={"marker": "o", "markersize": 4.5, "alpha": 0.75},
        ax=ax_box,
    )
    ax_box.set_title("Phân phối qua các năm")
    ax_box.set_xlabel("Tiêu thụ năng lượng sơ cấp hằng năm (TWh)")
    ax_box.set_ylabel("")

    fig_mpl.suptitle(
        f"Top 8 quốc gia tiêu thụ năng lượng sơ cấp cao nhất\n"
        f"Giai đoạn {MIN_YEAR}–{max_year} (mẫu {FRAC*100:.0f}%) | {TITLE_TAG}",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )

    mpl_path = (
        _save_mpl_fig(fig_mpl, f"fig2_comp_seaborn_{MSSV}.png", close=close_mpl)
        if save
        else None
    )

    # --- 2B. Biểu đồ tương tác Plotly: Bar ngang ---
    fig_comp_bar_306005389 = px.bar(
        top8_306005389,
        x="primary_energy_mean",
        y="country",
        orientation="h",
        color="country",
        color_discrete_map=top8_palette_hex,
        category_orders={"country": top8_order_306005389},
        text=top8_306005389["primary_energy_mean"].map(lambda v: f"{v:,.1f} TWh"),
        hover_data={
            "country": False,
            "years_count": True,
            "primary_energy_mean": ":,.2f",
            "primary_energy_total": ":,.2f",
            "energy_per_capita_mean": ":,.1f",
            "electricity_gen_mean": ":,.2f",
            "ghg_emissions_mean": ":,.2f",
        },
        labels={
            "country": "Quốc gia",
            "primary_energy_mean": "Tiêu thụ năng lượng sơ cấp trung bình (TWh/năm)",
            "primary_energy_total": "Tổng năng lượng sơ cấp trong mẫu (TWh)",
            "years_count": "Số năm trong mẫu",
            "energy_per_capita_mean": "Năng lượng/người trung bình (kWh)",
            "electricity_gen_mean": "Sản lượng điện trung bình (TWh)",
            "ghg_emissions_mean": "Phát thải khí nhà kính trung bình (MtCO2e)",
        },
        title=(
            f"Top 8 quốc gia tiêu thụ năng lượng sơ cấp trung bình cao nhất"
            f"<br><sup>Giai đoạn {MIN_YEAR}–{max_year} (mẫu {FRAC*100:.0f}%) | {TITLE_TAG}</sup>"
        ),
    )
    fig_comp_bar_306005389.update_traces(textposition="outside", cliponaxis=False)
    fig_comp_bar_306005389.update_layout(
        template="plotly_white",
        showlegend=False,
        xaxis=dict(range=[0, max_bar * 1.20]),
        margin=dict(t=95, b=55, l=115, r=40),
        height=500,
    )

    # --- 2C. Biểu đồ tương tác Plotly: Boxplot ---
    fig_comp_box_306005389 = px.box(
        df_top8_306005389,
        x="primary_energy_consumption",
        y="country",
        color="country",
        color_discrete_map=top8_palette_hex,
        category_orders={"country": top8_order_306005389},
        points="outliers",
        hover_data={
            "year": True,
            "primary_energy_consumption": ":,.2f",
            "energy_per_capita": ":,.1f",
            "electricity_generation": ":,.2f",
            "greenhouse_gas_emissions": ":,.2f",
        },
        labels={
            "country": "Quốc gia",
            "primary_energy_consumption": "Tiêu thụ năng lượng sơ cấp hằng năm (TWh)",
            "year": "Năm",
            "energy_per_capita": "Năng lượng/người (kWh)",
            "electricity_generation": "Sản lượng điện (TWh)",
            "greenhouse_gas_emissions": "Phát thải khí nhà kính (MtCO2e)",
        },
        title=(
            f"Phân phối tiêu thụ năng lượng sơ cấp hằng năm của Top 8 quốc gia"
            f"<br><sup>Giai đoạn {MIN_YEAR}–{max_year} (mẫu {FRAC*100:.0f}%) | {TITLE_TAG}</sup>"
        ),
    )
    fig_comp_box_306005389.update_layout(
        template="plotly_white",
        showlegend=False,
        margin=dict(t=95, b=55, l=115, r=30),
        height=520,
    )

    plotly_bar_path = (
        _save_plotly_fig(fig_comp_bar_306005389, f"fig2a_comp_bar_plotly_{MSSV}.html")
        if save
        else None
    )
    plotly_box_path = (
        _save_plotly_fig(fig_comp_box_306005389, f"fig2b_comp_box_plotly_{MSSV}.html")
        if save
        else None
    )

    return {
        "mpl_fig": None if close_mpl else fig_mpl,
        "mpl_path": mpl_path,
        "fig_comp_bar_306005389": fig_comp_bar_306005389,
        "fig_comp_box_306005389": fig_comp_box_306005389,
        "plotly_bar_path": plotly_bar_path,
        "plotly_box_path": plotly_box_path,
    }


# =============================================================================
# NHÓM 3 — TƯƠNG QUAN & MA TRẬN (RELATIONSHIP & MATRIX)
# =============================================================================
def build_group3_relationship_matrix(
    df_306005389: pd.DataFrame,
    corr_matrix_306005389: pd.DataFrame,
    save: bool = True,
    close_mpl: bool = True,
) -> dict:
    """Nhóm 3: Tương quan (Scatter) giữa electricity_generation & greenhouse_gas_emissions
    và Ma trận tương quan (Heatmap).

    - Seaborn (tĩnh): sns.scatterplot() + đường xu hướng + chú thích outlier; sns.heatmap(..., annot=True).
    - Plotly (tương tác): px.scatter(..., hover_data=[...]) và px.imshow(..., text_auto=".2f").
    """
    setup_seaborn_style()

    max_year = int(df_306005389["year"].max())
    r_elec_ghg = float(
        df_306005389["electricity_generation"].corr(
            df_306005389["greenhouse_gas_emissions"]
        )
    )

    # --- 3A. Scatter tĩnh Seaborn ---
    fig_scatter_mpl, ax = plt.subplots(figsize=(11, 6.8))

    sns.scatterplot(
        data=df_306005389,
        x="electricity_generation",
        y="greenhouse_gas_emissions",
        hue="energy_level",
        hue_order=["Cao", "Thấp"],
        palette=ENERGY_LEVEL_PALETTE,
        alpha=0.65,
        s=36,
        edgecolor="white",
        linewidth=0.35,
        ax=ax,
    )

    # Vẽ thêm đường hồi quy tuyến tính OLS để làm nổi bật độ lệch của các điểm ngoại lai
    x_vals = df_306005389["electricity_generation"].to_numpy()
    y_vals = df_306005389["greenhouse_gas_emissions"].to_numpy()
    slope, intercept = np.polyfit(x_vals, y_vals, 1)
    x_line = np.linspace(0, x_vals.max(), 200)
    ax.plot(
        x_line,
        slope * x_line + intercept,
        color="#2C3E50",
        linestyle="--",
        linewidth=1.5,
        label=f"Xu hướng OLS (r = {r_elec_ghg:.4f})",
    )

    # Chú thích một số điểm ngoại lai tiêu biểu có trong mẫu 306005389
    highlight_specs = [
        ("China", 2024, (-165, -28), "right"),
        ("China", 2011, (-135, 38), "right"),
        ("United States", 2024, (40, -42), "left"),
        ("India", 2024, (-45, 78), "center"),
        ("Brazil", 2024, (55, 24), "left"),
    ]
    for country, year, offset, ha in highlight_specs:
        sub = df_306005389[
            (df_306005389["country"] == country) & (df_306005389["year"] == year)
        ]
        if not sub.empty:
            pt = sub.iloc[0]
            px_val = float(pt["electricity_generation"])
            py_val = float(pt["greenhouse_gas_emissions"])
            ax.scatter(
                [px_val],
                [py_val],
                s=75,
                facecolors="none",
                edgecolors="#111111",
                linewidths=1.4,
                zorder=6,
            )
            ax.annotate(
                f"{country} ({year})\n{px_val:,.1f} TWh | {py_val:,.1f} MtCO2e",
                xy=(px_val, py_val),
                xytext=offset,
                textcoords="offset points",
                fontsize=8.2,
                fontweight="bold",
                ha=ha,
                bbox=dict(
                    boxstyle="round,pad=0.25",
                    fc="white",
                    ec="#7F8C8D",
                    alpha=0.92,
                ),
                arrowprops=dict(
                    arrowstyle="->",
                    color="#34495E",
                    lw=1.0,
                    connectionstyle="arc3,rad=0.12",
                ),
                zorder=7,
            )

    ax.set_title(
        f"Quan hệ giữa sản lượng điện và phát thải khí nhà kính\n"
        f"Hệ số tương quan Pearson r = {r_elec_ghg:.4f} | {TITLE_TAG}",
        pad=12,
    )
    ax.set_xlabel("Sản lượng điện (TWh)")
    ax.set_ylabel("Phát thải khí nhà kính (MtCO2e)")
    ax.legend(
        title="Mức năng lượng/người",
        loc="upper left",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
    )

    scatter_mpl_path = (
        _save_mpl_fig(
            fig_scatter_mpl, f"fig3a_scatter_seaborn_{MSSV}.png", close=close_mpl
        )
        if save
        else None
    )

    # --- 3B. Scatter tương tác Plotly ---
    scatter_kwargs = {}
    if HAS_STATSMODELS:
        scatter_kwargs["trendline"] = "ols"
        scatter_kwargs["trendline_scope"] = "overall"
        scatter_kwargs["trendline_color_override"] = "#2C3E50"

    fig_rel_scatter_306005389 = px.scatter(
        df_306005389,
        x="electricity_generation",
        y="greenhouse_gas_emissions",
        color="energy_level",
        category_orders={"energy_level": ["Cao", "Thấp"]},
        color_discrete_map=ENERGY_LEVEL_PALETTE,
        opacity=0.68,
        hover_name="country",
        hover_data={
            "country": True,
            "year": True,
            "primary_energy_consumption": ":,.2f",
            "electricity_generation": ":,.2f",
            "greenhouse_gas_emissions": ":,.2f",
            "coal_electricity": ":,.2f",
            "hydro_electricity": ":,.2f",
            "nuclear_electricity": ":,.2f",
            "energy_level": True,
        },
        labels={
            "electricity_generation": "Sản lượng điện (TWh)",
            "greenhouse_gas_emissions": "Phát thải khí nhà kính (MtCO2e)",
            "primary_energy_consumption": "Tiêu thụ năng lượng sơ cấp (TWh)",
            "coal_electricity": "Điện than (TWh)",
            "hydro_electricity": "Thủy điện (TWh)",
            "nuclear_electricity": "Điện hạt nhân (TWh)",
            "energy_level": "Mức năng lượng/người",
            "country": "Quốc gia",
            "year": "Năm",
        },
        title=(
            f"Quan hệ giữa sản lượng điện và phát thải khí nhà kính"
            f"<br><sup>Hệ số tương quan Pearson r = {r_elec_ghg:.4f} | {TITLE_TAG}</sup>"
        ),
        **scatter_kwargs,
    )
    fig_rel_scatter_306005389.update_layout(
        template="plotly_white",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            title_text="Mức năng lượng/người:",
        ),
        margin=dict(t=100, b=60, l=70, r=30),
        height=600,
    )

    scatter_plotly_path = (
        _save_plotly_fig(
            fig_rel_scatter_306005389, f"fig3a_scatter_plotly_{MSSV}.html"
        )
        if save
        else None
    )

    # --- 3C. Ma trận tương quan (Heatmap) Seaborn & Plotly ---
    corr_display_306005389 = corr_matrix_306005389.rename(
        index=CORR_SHORT_LABELS, columns=CORR_SHORT_LABELS
    )
    n_vars = corr_display_306005389.shape[0]

    fig_heat_mpl, ax_h = plt.subplots(figsize=(13.5, 11))
    sns.heatmap(
        corr_display_306005389,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.5,
        linecolor="white",
        annot_kws={"size": 8.5},
        cbar_kws={"shrink": 0.82, "label": "Hệ số tương quan (r)"},
        ax=ax_h,
    )
    ax_h.set_title(
        f"Ma trận tương quan Pearson giữa {n_vars} biến\n"
        f"Giai đoạn {MIN_YEAR}–{max_year} (mẫu {FRAC*100:.0f}%) | {TITLE_TAG}",
        pad=14,
    )
    ax_h.tick_params(axis="x", rotation=40)
    plt.setp(ax_h.get_xticklabels(), ha="right")
    ax_h.tick_params(axis="y", rotation=0)

    heatmap_mpl_path = (
        _save_mpl_fig(
            fig_heat_mpl, f"fig3b_heatmap_seaborn_{MSSV}.png", close=close_mpl
        )
        if save
        else None
    )

    fig_rel_heatmap_306005389 = px.imshow(
        corr_display_306005389,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="equal",
        labels={"color": "Hệ số r"},
        title=(
            f"Ma trận tương quan Pearson giữa {n_vars} biến"
            f"<br><sup>Giai đoạn {MIN_YEAR}–{max_year} (mẫu {FRAC*100:.0f}%) | {TITLE_TAG}</sup>"
        ),
    )
    fig_rel_heatmap_306005389.update_traces(textfont_size=10)
    fig_rel_heatmap_306005389.update_layout(
        template="plotly_white",
        xaxis=dict(tickangle=-40, side="bottom"),
        margin=dict(t=100, b=110, l=120, r=40),
        width=920,
        height=840,
    )

    heatmap_plotly_path = (
        _save_plotly_fig(
            fig_rel_heatmap_306005389, f"fig3b_heatmap_plotly_{MSSV}.html"
        )
        if save
        else None
    )

    return {
        "scatter_mpl_fig": None if close_mpl else fig_scatter_mpl,
        "scatter_mpl_path": scatter_mpl_path,
        "heatmap_mpl_fig": None if close_mpl else fig_heat_mpl,
        "heatmap_mpl_path": heatmap_mpl_path,
        "fig_rel_scatter_306005389": fig_rel_scatter_306005389,
        "fig_rel_heatmap_306005389": fig_rel_heatmap_306005389,
        "scatter_plotly_path": scatter_plotly_path,
        "heatmap_plotly_path": heatmap_plotly_path,
    }


# =============================================================================
# NHÓM 4 — XU HƯỚNG THỜI GIAN (TREND)
# =============================================================================
def build_group4_trend(
    trend5_306005389: pd.DataFrame,
    save: bool = True,
    close_mpl: bool = True,
) -> dict:
    """Nhóm 4: Xu hướng tiêu thụ năng lượng sơ cấp theo năm của 5 quốc gia tiêu biểu.

    Chủ động tạo lưới đầy đủ (country x year 2000..2024) để các năm không lọt mẫu lấy
    ngẫu nhiên 89% mang giá trị NaN, giúp đường nối ngắt đoạn trung thực như lưu ý của đề.
    """
    setup_seaborn_style()

    max_year = int(trend5_306005389["year"].max())
    n_countries = len(TREND_COUNTRIES)
    full_years = list(range(MIN_YEAR, max_year + 1))

    # Reindex đủ lưới (country, year) để thể hiện rõ đoạn ngắt khi thiếu năm trong mẫu 89%
    full_index = pd.MultiIndex.from_product(
        [TREND_COUNTRIES, full_years], names=["country", "year"]
    )
    trend5_full_306005389 = (
        trend5_306005389.set_index(["country", "year"])
        .reindex(full_index)
        .reset_index()
    )
    # Tạo mã đoạn liên tục (segment_id) theo từng quốc gia để sns.lineplot ngắt đường thật sự tại năm thiếu
    trend5_plot_306005389 = trend5_306005389.sort_values(["country", "year"]).copy()
    year_gap = trend5_plot_306005389.groupby("country")["year"].diff().fillna(1) > 1
    trend5_plot_306005389["segment_id"] = (
        trend5_plot_306005389["country"]
        + "_"
        + year_gap.groupby(trend5_plot_306005389["country"]).cumsum().astype(str)
    )

    # Ghi nhận các năm thiếu của từng quốc gia để hiển thị chú thích
    missing_years_306005389 = {}
    for c in TREND_COUNTRIES:
        present = set(trend5_306005389.loc[trend5_306005389["country"] == c, "year"])
        missing_years_306005389[c] = sorted(set(full_years) - present)

    # --- 4A. Lineplot tĩnh Seaborn ---
    fig_mpl, ax = plt.subplots(figsize=(12, 6.6))

    sns.lineplot(
        data=trend5_plot_306005389,
        x="year",
        y="primary_energy_consumption",
        hue="country",
        hue_order=TREND_COUNTRIES,
        units="segment_id",
        estimator=None,
        palette=TREND_PALETTE,
        marker="o",
        markersize=5.5,
        linewidth=2.1,
        ax=ax,
    )

    ax.set_title(
        f"Xu hướng tiêu thụ năng lượng sơ cấp của {n_countries} quốc gia ({MIN_YEAR}–{max_year})\n"
        f"Mẫu ngẫu nhiên {FRAC*100:.0f}% | {TITLE_TAG}",
        pad=12,
    )
    ax.set_xlabel("Năm")
    ax.set_ylabel("Tiêu thụ năng lượng sơ cấp (TWh)")
    ax.set_xticks(range(MIN_YEAR, max_year + 1, 2))
    ax.set_xlim(MIN_YEAR - 0.5, max_year + 0.7)
    ax.legend(
        title="Quốc gia",
        loc="upper left",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
    )

    # Chú thích ngắn các năm thiếu ngay dưới đáy hình (không che đường dữ liệu)
    missing_note = (
        f"Đường nối ngắt tại các năm khuyết trong mẫu {FRAC*100:.0f}% — "
        + " | ".join(
            f"{c}: {', '.join(map(str, yrs))}"
            for c, yrs in missing_years_306005389.items()
        )
    )
    fig_mpl.text(
        0.5,
        -0.02,
        missing_note,
        ha="center",
        va="top",
        fontsize=8.3,
        color="#555555",
        style="italic",
    )

    mpl_path = (
        _save_mpl_fig(fig_mpl, f"fig4_trend_seaborn_{MSSV}.png", close=close_mpl)
        if save
        else None
    )

    # --- 4B. Lineplot tương tác Plotly ---
    fig_trend_306005389 = px.line(
        trend5_full_306005389,
        x="year",
        y="primary_energy_consumption",
        color="country",
        category_orders={"country": TREND_COUNTRIES},
        color_discrete_map=TREND_PALETTE,
        markers=True,
        hover_data={
            "country": True,
            "year": True,
            "primary_energy_consumption": ":,.2f",
            "energy_per_capita": ":,.1f",
            "electricity_generation": ":,.2f",
            "greenhouse_gas_emissions": ":,.2f",
        },
        labels={
            "year": "Năm",
            "primary_energy_consumption": "Tiêu thụ năng lượng sơ cấp (TWh)",
            "energy_per_capita": "Năng lượng/người (kWh)",
            "electricity_generation": "Sản lượng điện (TWh)",
            "greenhouse_gas_emissions": "Phát thải khí nhà kính (MtCO2e)",
            "country": "Quốc gia",
        },
        title=(
            f"Xu hướng tiêu thụ năng lượng sơ cấp của {n_countries} quốc gia ({MIN_YEAR}–{max_year})"
            f"<br><sup>Mẫu ngẫu nhiên {FRAC*100:.0f}% (ngắt đoạn tại các năm khuyết) | {TITLE_TAG}</sup>"
        ),
    )
    # Bảo đảm connectgaps=False để Plotly không nối thẳng qua các năm bị thiếu
    fig_trend_306005389.update_traces(
        connectgaps=False, marker=dict(size=7), line=dict(width=2.4)
    )
    fig_trend_306005389.update_layout(
        template="plotly_white",
        xaxis=dict(dtick=2),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            title_text="Quốc gia:",
        ),
        margin=dict(t=105, b=65, l=70, r=30),
        height=560,
    )

    plotly_path = (
        _save_plotly_fig(fig_trend_306005389, f"fig4_trend_plotly_{MSSV}.html")
        if save
        else None
    )

    return {
        "trend5_full_306005389": trend5_full_306005389,
        "missing_years_306005389": missing_years_306005389,
        "mpl_fig": None if close_mpl else fig_mpl,
        "mpl_path": mpl_path,
        "fig_trend_306005389": fig_trend_306005389,
        "plotly_path": plotly_path,
    }


# =============================================================================
# NHÓM 5 — CƠ CẤU / TỶ TRỌNG (COMPOSITION - MỞ RỘNG)
# =============================================================================
def build_group5_composition(
    elec_sources_306005389: pd.DataFrame,
    save: bool = True,
    close_mpl: bool = True,
) -> dict:
    """Nhóm 5: Cơ cấu tỷ trọng sản lượng điện theo nguồn (Donut chart).

    - Matplotlib (tĩnh): plt.pie() dạng vành khuyên với chú giải bên phải tránh chồng nhãn.
    - Plotly (tương tác): px.pie(..., hole=0.4).
    """
    setup_seaborn_style()

    labels = elec_sources_306005389["source_label"].tolist()
    values = elec_sources_306005389["total_twh"].to_numpy()
    shares = elec_sources_306005389["share_pct"].to_numpy()
    total_twh = float(values.sum())
    n_sources = len(labels)
    colors = [SOURCE_PALETTE.get(lbl, "#7F8C8D") for lbl in labels]

    # --- 5A. Biểu đồ vành khuyên tĩnh Matplotlib (plt.pie) ---
    fig_mpl, ax = plt.subplots(figsize=(11, 6.8))

    # Chỉ hiển thị % trực tiếp trên các lát >= 4% để tránh chồng chữ ở lát nhỏ
    def _autopct(pct: float) -> str:
        return f"{pct:.1f}%" if pct >= 4.0 else ""

    wedges, _, autotexts = ax.pie(
        values,
        colors=colors,
        startangle=90,
        counterclock=False,
        autopct=_autopct,
        pctdistance=0.79,
        wedgeprops=dict(width=0.42, edgecolor="white", linewidth=2.2),
        textprops=dict(color="white", fontweight="bold", fontsize=10),
    )

    # Hiển thị tổng sản lượng ngay tại tâm vòng khuyên
    ax.text(
        0,
        0,
        f"Tổng {n_sources} nguồn\n{total_twh:,.1f}\nTWh",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color="#2C3E50",
    )

    # Chú giải chi tiết đặt bên phải (không che khuất bất kỳ lát cắt nào)
    legend_labels = [
        f"{lbl}: {val:,.1f} TWh ({pct:.2f}%)"
        for lbl, val, pct in zip(labels, values, shares)
    ]
    ax.legend(
        wedges,
        legend_labels,
        title="Nguồn phát điện",
        loc="center left",
        bbox_to_anchor=(0.95, 0.5),
        frameon=True,
        facecolor="white",
        fontsize=9.5,
    )
    ax.set_title(
        f"Cơ cấu sản lượng điện theo {n_sources} nguồn phát\n"
        f"Tổng hợp mẫu {FRAC*100:.0f}% | {TITLE_TAG}",
        pad=14,
    )
    ax.set(aspect="equal")

    mpl_path = (
        _save_mpl_fig(fig_mpl, f"fig5_comp_matplotlib_{MSSV}.png", close=close_mpl)
        if save
        else None
    )

    # --- 5B. Biểu đồ vành khuyên tương tác Plotly ---
    fig_comp_donut_306005389 = px.pie(
        elec_sources_306005389,
        values="total_twh",
        names="source_label",
        hole=0.4,
        color="source_label",
        color_discrete_map=SOURCE_PALETTE,
        category_orders={"source_label": labels},
        hover_data=["share_pct", "source_col"],
        labels={
            "source_label": "Nguồn phát điện",
            "total_twh": "Tổng sản lượng (TWh)",
            "share_pct": "Tỷ trọng (%)",
            "source_col": "Cột dữ liệu gốc",
        },
        title=(
            f"Cơ cấu sản lượng điện theo {n_sources} nguồn phát"
            f"<br><sup>Tổng {total_twh:,.1f} TWh (mẫu {FRAC*100:.0f}%) | {TITLE_TAG}</sup>"
        ),
    )
    fig_comp_donut_306005389.update_traces(
        textposition="inside",
        textinfo="percent+label",
        insidetextorientation="horizontal",
        hovertemplate=(
            "<b>%{label}</b><br>"
            "Tổng sản lượng: %{value:,.2f} TWh<br>"
            "Tỷ trọng: %{percent}<extra></extra>"
        ),
    )
    fig_comp_donut_306005389.update_layout(
        template="plotly_white",
        annotations=[
            dict(
                text=f"<b>{total_twh:,.0f}</b><br>TWh",
                x=0.5,
                y=0.5,
                font_size=15,
                showarrow=False,
            )
        ],
        legend=dict(
            orientation="v",
            yanchor="middle",
            y=0.5,
            xanchor="left",
            x=1.02,
            title_text="Nguồn phát điện",
        ),
        margin=dict(t=100, b=40, l=40, r=140),
        height=560,
    )

    plotly_path = (
        _save_plotly_fig(fig_comp_donut_306005389, f"fig5_comp_plotly_{MSSV}.html")
        if save
        else None
    )

    return {
        "mpl_fig": None if close_mpl else fig_mpl,
        "mpl_path": mpl_path,
        "fig_comp_donut_306005389": fig_comp_donut_306005389,
        "plotly_path": plotly_path,
    }


def run_phase2(save: bool = True, close_mpl: bool = True) -> dict:
    """Chạy trọn vẹn Phase 2: dựng toàn bộ 5 nhóm biểu đồ Seaborn/Matplotlib & Plotly."""
    data_306005389 = load_phase1_outputs(auto_run_if_missing=True)

    df_306005389 = data_306005389["df_306005389"]
    top8_306005389 = data_306005389["top8_306005389"]
    trend5_306005389 = data_306005389["trend5_306005389"]
    elec_sources_306005389 = data_306005389["elec_sources_306005389"]
    corr_matrix_306005389 = data_306005389["corr_matrix_306005389"]
    stats_summary_306005389 = data_306005389["stats_summary_306005389"]

    print("=" * 72)
    print(f"PHASE 2 — TRỰC QUAN HÓA 5 NHÓM BIỂU ĐỒ ({TITLE_TAG})")
    print("=" * 72)
    print(f"Đã nạp df_306005389: {df_306005389.shape} | statsmodels={HAS_STATSMODELS}")

    g1 = build_group1_distribution(
        df_306005389, stats_summary_306005389, save=save, close_mpl=close_mpl
    )
    g2 = build_group2_comparison(
        df_306005389, top8_306005389, save=save, close_mpl=close_mpl
    )
    g3 = build_group3_relationship_matrix(
        df_306005389, corr_matrix_306005389, save=save, close_mpl=close_mpl
    )
    g4 = build_group4_trend(trend5_306005389, save=save, close_mpl=close_mpl)
    g5 = build_group5_composition(
        elec_sources_306005389, save=save, close_mpl=close_mpl
    )

    saved_files = [
        g1["mpl_path"],
        g1["plotly_path"],
        g2["mpl_path"],
        g2["plotly_bar_path"],
        g2["plotly_box_path"],
        g3["scatter_mpl_path"],
        g3["scatter_plotly_path"],
        g3["heatmap_mpl_path"],
        g3["heatmap_plotly_path"],
        g4["mpl_path"],
        g4["plotly_path"],
        g5["mpl_path"],
        g5["plotly_path"],
    ]

    if save:
        print("\nĐã xuất toàn bộ biểu đồ tĩnh (.png) & tương tác (.html) vào reports/figures/:")
        for p in saved_files:
            if p is not None:
                print(f"  - {p.relative_to(FIGURES_DIR.parent.parent)}")

    return {
        "data": data_306005389,
        "fig_dist_306005389": g1["fig_dist_306005389"],
        "fig_comp_bar_306005389": g2["fig_comp_bar_306005389"],
        "fig_comp_box_306005389": g2["fig_comp_box_306005389"],
        "fig_rel_scatter_306005389": g3["fig_rel_scatter_306005389"],
        "fig_rel_heatmap_306005389": g3["fig_rel_heatmap_306005389"],
        "fig_trend_306005389": g4["fig_trend_306005389"],
        "fig_comp_donut_306005389": g5["fig_comp_donut_306005389"],
        "missing_years_306005389": g4["missing_years_306005389"],
        "saved_files": saved_files,
        "groups": {"g1": g1, "g2": g2, "g3": g3, "g4": g4, "g5": g5},
    }


if __name__ == "__main__":
    configure_console_utf8()
    run_phase2(save=True, close_mpl=True)