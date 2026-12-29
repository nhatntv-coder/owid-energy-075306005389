"""Phase 1: Khảo sát, cá nhân hóa theo MSSV (9 số cuối) và tiền xử lý dữ liệu OWID Energy.

Kết quả đầu ra được lưu vào data/processed/ với hậu tố _306005389 để Phase 2 đọc trực tiếp.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Hỗ trợ chạy cả dạng `python src/preprocessing_075306005389.py` lẫn `python -m src.preprocessing_075306005389`
try:
    from src.config_075306005389 import (
        CORR_MATRIX_PATH,
        DF_CLEAN_PATH,
        ELEC_SOURCES_PATH,
        ELECTRICITY_SOURCE_COLS,
        FRAC,
        K,
        KEY_QUANT_COLS,
        MIN_YEAR,
        MSSV,
        MSSV_FULL,
        PROCESSED_DIR,
        RAW_DATA_PATH,
        SELECTED_COLS,
        STATS_SUMMARY_PATH,
        TOP8_PATH,
        TREND5_PATH,
        TREND_COUNTRIES,
    )
except ImportError:
    from config_075306005389 import (
        CORR_MATRIX_PATH,
        DF_CLEAN_PATH,
        ELEC_SOURCES_PATH,
        ELECTRICITY_SOURCE_COLS,
        FRAC,
        K,
        KEY_QUANT_COLS,
        MIN_YEAR,
        MSSV,
        MSSV_FULL,
        PROCESSED_DIR,
        RAW_DATA_PATH,
        SELECTED_COLS,
        STATS_SUMMARY_PATH,
        TOP8_PATH,
        TREND5_PATH,
        TREND_COUNTRIES,
    )

# Nhãn tiếng Việt cho các nguồn điện để tiện hiển thị ở Phase 2
SOURCE_LABELS = {
    "coal_electricity": "Than đá",
    "gas_electricity": "Khí tự nhiên",
    "oil_electricity": "Dầu mỏ",
    "hydro_electricity": "Thủy điện",
    "nuclear_electricity": "Hạt nhân",
    "solar_electricity": "Điện mặt trời",
    "wind_electricity": "Điện gió",
}


def configure_console_utf8() -> None:
    """Đảm bảo console Windows in tiếng Việt UTF-8 không bị lỗi mã hóa."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")


def step1_explore_raw(raw_path: Path) -> pd.DataFrame:
    """Bước 1: Đọc dữ liệu gốc và khảo sát kích thước, kiểu dữ liệu, năm, giá trị thiếu."""
    print("=" * 72)
    print("BƯỚC 1 — KHẢO SÁT DỮ LIỆU GỐC")
    print("=" * 72)

    df_raw_306005389 = pd.read_csv(raw_path)

    print(f"Đường dẫn file: {raw_path}")
    print(f"Kích thước dữ liệu gốc (df.shape): {df_raw_306005389.shape}")
    print(
        f"Phạm vi năm: {int(df_raw_306005389['year'].min())} -> "
        f"{int(df_raw_306005389['year'].max())}"
    )
    print(f"Tổng số ô thiếu (NaN): {int(df_raw_306005389.isna().sum().sum()):,}")
    print("\nThông tin tổng quát (df.info):")
    df_raw_306005389.info(verbose=False)

    print("\nSố giá trị thiếu ở các cột trọng tâm (trước khi lọc):")
    print(df_raw_306005389[SELECTED_COLS].isna().sum())

    return df_raw_306005389


def step2_filter_scope(df_raw_306005389: pd.DataFrame) -> pd.DataFrame:
    """Bước 2: Lọc quốc gia hợp lệ (có iso_code), year >= 2000 và giữ 16 cột trọng tâm."""
    print("\n" + "=" * 72)
    print("BƯỚC 2 — LỌC PHẠM VI PHÂN TÍCH (TRƯỚC KHI LẤY MẪU)")
    print("=" * 72)

    # Loại các dòng tổng hợp châu lục/khu vực (World, Europe, OECD...) vì không có mã iso_code
    # và chỉ lấy dữ liệu từ năm 2000 trở đi bằng .loc[...] để tránh cảnh báo SettingWithCopy
    mask_valid = df_raw_306005389["iso_code"].notna() & (
        df_raw_306005389["year"] >= MIN_YEAR
    )
    df_filtered_306005389 = df_raw_306005389.loc[mask_valid, SELECTED_COLS].copy()

    print(
        f"Kích thước sau lọc (iso_code notna & year >= {MIN_YEAR}): "
        f"{df_filtered_306005389.shape}"
    )
    print(f"Số quốc gia/vùng lãnh thổ hợp lệ: {df_filtered_306005389['country'].nunique()}")
    print(
        f"Phạm vi năm sau lọc: {int(df_filtered_306005389['year'].min())} -> "
        f"{int(df_filtered_306005389['year'].max())}"
    )
    print(
        f"Số dòng trùng cặp (country, year): "
        f"{int(df_filtered_306005389.duplicated(subset=['country', 'year']).sum())}"
    )
    return df_filtered_306005389


def step3_personalized_sample(df_filtered_306005389: pd.DataFrame) -> pd.DataFrame:
    """Bước 3: Lấy mẫu ngẫu nhiên có tái lập theo MSSV (9 số cuối = 306005389)."""
    print("\n" + "=" * 72)
    print("BƯỚC 3 — LẤY MẪU CÁ NHÂN HÓA")
    print("=" * 72)

    print(f"MSSV đầy đủ: {MSSV_FULL} -> 9 số cuối dùng tính toán: {MSSV}")
    print(f"K = {MSSV} % 10 (nếu 0 thì gán 10) => K = {K}")
    print(f"Tỷ lệ lấy mẫu frac = 0.80 + 0.01 * {K} = {FRAC:.2f} ({FRAC * 100:.0f}%)")

    # Cố định random_state=MSSV để giảng viên chạy lại ra đúng cùng lát cắt dữ liệu
    df_sample_306005389 = df_filtered_306005389.sample(
        frac=FRAC, random_state=MSSV
    ).copy()

    print(f"Kích thước sau khi lấy mẫu: {df_sample_306005389.shape}")
    print("\nSố giá trị thiếu ngay sau khi lấy mẫu:")
    print(df_sample_306005389.isna().sum())
    return df_sample_306005389


def step4_handle_missing(df_sample_306005389: pd.DataFrame) -> pd.DataFrame:
    """Bước 4: Xử lý giá trị thiếu cho các cột định lượng chính và các nguồn điện."""
    print("\n" + "=" * 72)
    print("BƯỚC 4 — XỬ LÝ GIÁ TRỊ THIẾU")
    print("=" * 72)

    rows_before = len(df_sample_306005389)

    # 1) Loại bỏ các dòng thiếu bất kỳ chỉ tiêu định lượng cốt lõi nào để không làm méo
    #    phân phối và biểu đồ chính (tiêu thụ sơ cấp, năng lượng/người, điện, phát thải KNK).
    #    Không dùng fillna(0) ở đây vì sẽ biến các nước chưa có số liệu thành mức 0 giả.
    df_306005389 = df_sample_306005389.dropna(subset=KEY_QUANT_COLS).copy()
    rows_dropped = rows_before - len(df_306005389)

    # 2) Với 7 cột sản lượng điện theo nguồn, các ô thiếu chủ yếu rơi vào quốc gia không phát
    #    hoặc chưa khai báo nguồn điện đó (tổng 7 nguồn sau khi điền 0 gần khớp electricity_generation).
    #    Do đó điền 0.0 để biểu đồ cơ cấu nguồn điện không bị mất dòng.
    source_na_before = df_306005389[ELECTRICITY_SOURCE_COLS].isna().sum().to_dict()
    df_306005389[ELECTRICITY_SOURCE_COLS] = df_306005389[
        ELECTRICITY_SOURCE_COLS
    ].fillna(0.0)

    # 3) Riêng cột `gdp` bị thiếu toàn bộ năm 2023-2024 và một số lãnh thổ nhỏ (~1.166 dòng).
    #    Giữ nguyên NaN (không drop để không mất dữ liệu năm gần đây, không điền 0 để tránh
    #    sai lệch quy mô kinh tế). Ở Phase 2, biểu đồ nào dùng GDP sẽ lọc .dropna(subset=['gdp']).
    gdp_na_count = int(df_306005389["gdp"].isna().sum())

    print(
        f"Đã loại {rows_dropped} dòng thiếu ở {KEY_QUANT_COLS} "
        f"(còn lại {len(df_306005389)} dòng)."
    )
    print(f"Đã điền 0.0 cho các ô thiếu ở 7 cột nguồn điện: {source_na_before}")
    print(
        f"Giữ nguyên {gdp_na_count} giá trị NaN ở cột 'gdp' "
        "(tránh mất dữ liệu năm 2023-2024 và tránh sai lệch khi điền 0)."
    )
    print("\nKiểm tra giá trị thiếu sau xử lý:")
    print(df_306005389.isna().sum())

    return df_306005389


def step5_numpy_transforms(df_306005389: pd.DataFrame) -> dict:
    """Bước 5: Biến đổi số học bằng NumPy (energy_level, log_primary_energy, phân vị)."""
    print("\n" + "=" * 72)
    print("BƯỚC 5 — BIẾN ĐỔI SỐ HỌC BẰNG NUMPY")
    print("=" * 72)

    df_306005389 = df_306005389.copy()

    # 1) Phân nhóm năng lượng/người thành "Cao" và "Thấp" dựa trên trung vị (median)
    epc_values = df_306005389["energy_per_capita"].to_numpy()
    epc_median = float(np.median(epc_values))
    df_306005389["energy_level"] = np.where(epc_values >= epc_median, "Cao", "Thấp")

    # 2) Dùng np.log1p(x) = ln(1 + x) để giảm độ lệch phải của primary_energy_consumption
    #    và xử lý an toàn các dòng có giá trị bằng 0 (tránh tạo ra -inf như np.log).
    pec_values = df_306005389["primary_energy_consumption"].to_numpy()
    df_306005389["log_primary_energy"] = np.log1p(pec_values)

    # 3) Xác định ngưỡng phân vị cá nhân hóa [K%, 100 - K%] = [9%, 91%] bằng np.percentile()
    p_low, p_high = K, 100 - K
    pec_p_low, pec_p_high = [float(x) for x in np.percentile(pec_values, [p_low, p_high])]
    epc_p_low, epc_p_high = [float(x) for x in np.percentile(epc_values, [p_low, p_high])]

    # Gắn nhãn phân vị cho primary_energy_consumption để tiện lọc/tô màu ở Phase 2
    df_306005389["pec_percentile_band"] = np.select(
        [pec_values <= pec_p_low, pec_values >= pec_p_high],
        [f"Dưới {p_low}%", f"Trên {p_high}%"],
        default=f"Trong khoảng {p_low}%-{p_high}%",
    )

    print(f"Trung vị energy_per_capita: {epc_median:,.2f} kWh/người")
    print("Phân bố nhóm energy_level:")
    print(df_306005389["energy_level"].value_counts().to_string())
    print(
        f"\nNgưỡng phân vị [{p_low}%, {p_high}%] của primary_energy_consumption: "
        f"[{pec_p_low:,.4f}, {pec_p_high:,.2f}] TWh"
    )
    print(
        f"Ngưỡng phân vị [{p_low}%, {p_high}%] của energy_per_capita: "
        f"[{epc_p_low:,.2f}, {epc_p_high:,.2f}] kWh/người"
    )
    print("Phân bố nhóm pec_percentile_band:")
    print(df_306005389["pec_percentile_band"].value_counts().to_string())

    transform_info = {
        "energy_per_capita_median": epc_median,
        "percentile_low": p_low,
        "percentile_high": p_high,
        "primary_energy_percentiles": {"low": pec_p_low, "high": pec_p_high},
        "energy_per_capita_percentiles": {"low": epc_p_low, "high": epc_p_high},
        "energy_level_counts": df_306005389["energy_level"].value_counts().to_dict(),
    }
    return {"df": df_306005389, "transform_info": transform_info}


def step6_stats_and_tables(
    df_306005389: pd.DataFrame, transform_info: dict
) -> dict:
    """Bước 6: In thống kê mô tả và tạo sẵn 4 bảng tổng hợp cho Phase 2."""
    print("\n" + "=" * 72)
    print("BƯỚC 6 — THỐNG KÊ MÔ TẢ & TẠO BẢNG TỔNG HỢP CHO PHASE 2")
    print("=" * 72)

    # Thống kê trước & sau np.log1p() cho primary_energy_consumption (giữ lại cho Câu 1 Phase 2)
    pec_raw = df_306005389["primary_energy_consumption"].to_numpy()
    pec_log = df_306005389["log_primary_energy"].to_numpy()

    stats_before = {
        "mean": float(np.mean(pec_raw)),
        "median": float(np.median(pec_raw)),
        "std": float(np.std(pec_raw)),
        "std_ddof1": float(np.std(pec_raw, ddof=1)),
        "skew": float(df_306005389["primary_energy_consumption"].skew()),
        "min": float(np.min(pec_raw)),
        "max": float(np.max(pec_raw)),
        "zero_count": int(np.sum(pec_raw == 0)),
    }
    stats_after = {
        "mean": float(np.mean(pec_log)),
        "median": float(np.median(pec_log)),
        "std": float(np.std(pec_log)),
        "std_ddof1": float(np.std(pec_log, ddof=1)),
        "skew": float(df_306005389["log_primary_energy"].skew()),
        "min": float(np.min(pec_log)),
        "max": float(np.max(pec_log)),
    }

    print("\n[Thống kê primary_energy_consumption TRƯỚC np.log1p()]")
    print(
        f"  mean   = {stats_before['mean']:,.4f} TWh | "
        f"median = {stats_before['median']:,.4f} TWh | "
        f"std (ddof=0) = {stats_before['std']:,.4f} TWh | "
        f"skew = {stats_before['skew']:.4f} | "
        f"số dòng bằng 0 = {stats_before['zero_count']}"
    )
    print("[Thống kê log_primary_energy SAU np.log1p()]")
    print(
        f"  mean   = {stats_after['mean']:,.4f} | "
        f"median = {stats_after['median']:,.4f} | "
        f"std (ddof=0) = {stats_after['std']:,.4f} | "
        f"skew = {stats_after['skew']:.4f}"
    )

    # Thống kê mô tả đầy đủ các cột định lượng trọng tâm
    desc_cols = [*KEY_QUANT_COLS, "log_primary_energy", "population", "gdp"]
    print("\nBảng df.describe() cho các cột trọng tâm:")
    print(df_306005389[desc_cols].describe().round(2).to_string())

    # Bảng 1: Top 8 quốc gia theo tiêu thụ năng lượng sơ cấp trung bình/năm
    top8_306005389 = (
        df_306005389.groupby("country", as_index=False)
        .agg(
            years_count=("year", "count"),
            primary_energy_mean=("primary_energy_consumption", "mean"),
            primary_energy_total=("primary_energy_consumption", "sum"),
            energy_per_capita_mean=("energy_per_capita", "mean"),
            electricity_gen_mean=("electricity_generation", "mean"),
            ghg_emissions_mean=("greenhouse_gas_emissions", "mean"),
        )
        .sort_values("primary_energy_mean", ascending=False)
        .head(8)
        .reset_index(drop=True)
    )
    print("\nBảng top8_306005389 (Top 8 quốc gia tiêu thụ năng lượng sơ cấp TB/năm):")
    print(top8_306005389.round(2).to_string(index=False))

    # Bảng 2: Xu hướng 5 quốc gia theo năm (China, United States, India, Vietnam, Germany)
    trend5_306005389 = (
        df_306005389.loc[df_306005389["country"].isin(TREND_COUNTRIES)]
        .groupby(["country", "year"], as_index=False)
        .agg(
            primary_energy_consumption=("primary_energy_consumption", "mean"),
            energy_per_capita=("energy_per_capita", "mean"),
            electricity_generation=("electricity_generation", "mean"),
            greenhouse_gas_emissions=("greenhouse_gas_emissions", "mean"),
            log_primary_energy=("log_primary_energy", "mean"),
        )
        .sort_values(["country", "year"])
        .reset_index(drop=True)
    )
    print(
        f"\nBảng trend5_306005389 ({len(TREND_COUNTRIES)} quốc gia: {', '.join(TREND_COUNTRIES)}): "
        f"shape = {trend5_306005389.shape}"
    )

    # Bảng 3: Tổng sản lượng điện theo từng nguồn (TWh và %)
    source_totals = df_306005389[ELECTRICITY_SOURCE_COLS].sum()
    total_all_sources = float(source_totals.sum())
    elec_sources_306005389 = (
        pd.DataFrame(
            {
                "source_col": source_totals.index,
                "source_label": [SOURCE_LABELS[c] for c in source_totals.index],
                "total_twh": source_totals.values,
                "share_pct": (source_totals.values / total_all_sources) * 100.0,
            }
        )
        .sort_values("total_twh", ascending=False)
        .reset_index(drop=True)
    )
    print("\nBảng elec_sources_306005389 (Tổng sản lượng điện theo nguồn):")
    print(elec_sources_306005389.round(2).to_string(index=False))

    # Bảng 4: Ma trận tương quan của các biến số
    corr_matrix_306005389 = df_306005389.corr(numeric_only=True)
    print(f"\nBảng corr_matrix_306005389: shape = {corr_matrix_306005389.shape}")

    stats_summary = {
        "mssv_full": MSSV_FULL,
        "mssv_last9": MSSV,
        "K": K,
        "frac": FRAC,
        "min_year": MIN_YEAR,
        "selected_cols_count": len(SELECTED_COLS),
        "selected_cols": SELECTED_COLS,
        "trend_countries": TREND_COUNTRIES,
        "primary_energy_before_log1p": stats_before,
        "primary_energy_after_log1p": stats_after,
        **transform_info,
    }

    return {
        "top8_306005389": top8_306005389,
        "trend5_306005389": trend5_306005389,
        "elec_sources_306005389": elec_sources_306005389,
        "corr_matrix_306005389": corr_matrix_306005389,
        "stats_summary": stats_summary,
    }


def save_outputs(
    df_306005389: pd.DataFrame, tables: dict, shapes: dict
) -> None:
    """Lưu toàn bộ DataFrame sạch, 4 bảng tổng hợp và file thống kê JSON cho Phase 2."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df_306005389.to_csv(DF_CLEAN_PATH, index=False, encoding="utf-8")
    tables["top8_306005389"].to_csv(TOP8_PATH, index=False, encoding="utf-8")
    tables["trend5_306005389"].to_csv(TREND5_PATH, index=False, encoding="utf-8")
    tables["elec_sources_306005389"].to_csv(
        ELEC_SOURCES_PATH, index=False, encoding="utf-8"
    )
    tables["corr_matrix_306005389"].to_csv(CORR_MATRIX_PATH, encoding="utf-8")

    summary_payload = {**tables["stats_summary"], "shapes": shapes}
    with open(STATS_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 72)
    print("ĐÃ LƯU KẾT QUẢ PHASE 1 VÀO data/processed/")
    print("=" * 72)
    for p in (
        DF_CLEAN_PATH,
        TOP8_PATH,
        TREND5_PATH,
        ELEC_SOURCES_PATH,
        CORR_MATRIX_PATH,
        STATS_SUMMARY_PATH,
    ):
        print(f"  - {p.relative_to(PROCESSED_DIR.parent.parent)}")


def run_phase1() -> dict:
    """Thực thi trọn vẹn 6 bước tiền xử lý Phase 1 và trả về các biến có hậu tố _306005389."""
    df_raw_306005389 = step1_explore_raw(RAW_DATA_PATH)
    df_filtered_306005389 = step2_filter_scope(df_raw_306005389)
    df_sample_306005389 = step3_personalized_sample(df_filtered_306005389)
    df_step4_306005389 = step4_handle_missing(df_sample_306005389)

    step5_result = step5_numpy_transforms(df_step4_306005389)
    df_306005389 = step5_result["df"]

    tables = step6_stats_and_tables(df_306005389, step5_result["transform_info"])

    shapes = {
        "raw": list(df_raw_306005389.shape),
        "filtered": list(df_filtered_306005389.shape),
        "sampled": list(df_sample_306005389.shape),
        "cleaned": list(df_306005389.shape),
        "top8": list(tables["top8_306005389"].shape),
        "trend5": list(tables["trend5_306005389"].shape),
        "elec_sources": list(tables["elec_sources_306005389"].shape),
        "corr_matrix": list(tables["corr_matrix_306005389"].shape),
    }

    save_outputs(df_306005389, tables, shapes)

    return {
        "df_306005389": df_306005389,
        "top8_306005389": tables["top8_306005389"],
        "trend5_306005389": tables["trend5_306005389"],
        "elec_sources_306005389": tables["elec_sources_306005389"],
        "corr_matrix_306005389": tables["corr_matrix_306005389"],
        "stats_summary_306005389": {**tables["stats_summary"], "shapes": shapes},
    }


if __name__ == "__main__":
    configure_console_utf8()
    run_phase1()
