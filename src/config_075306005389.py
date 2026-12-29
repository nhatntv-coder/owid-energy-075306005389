"""Cấu hình đường dẫn và tham số cá nhân hóa theo MSSV (Phase 1 & Phase 2)."""

from pathlib import Path

# Đường dẫn gốc của project (độc lập với thư mục hiện hành khi chạy script)
BASE_DIR = Path(__file__).resolve().parent.parent
# Ưu tiên data/raw/owid-energy-data.csv; dự phòng trường hợp đặt chung thư mục gốc với notebook/script
_RAW_CANDIDATES = [
    BASE_DIR / "data" / "raw" / "owid-energy-data.csv",
    BASE_DIR / "owid-energy-data.csv",
    Path.cwd() / "owid-energy-data.csv",
]
RAW_DATA_PATH = next((p for p in _RAW_CANDIDATES if p.exists()), _RAW_CANDIDATES[0])
PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Mã số sinh viên đầy đủ (12 chữ số) và 9 chữ số cuối dùng cho tính toán/seed.
# Lưu ý: pandas/numpy yêu cầu random_state nằm trong [0, 2**32 - 1] = [0, 4294967295],
# nên MSSV 12 số (75306005389) sẽ bị lỗi tràn giới hạn; lấy 9 số cuối (306005389) là hợp lệ.
MSSV_FULL = "075306005389"
MSSV = int(MSSV_FULL[-9:])  # 306005389

# Tính hệ số K và tỷ lệ lấy mẫu frac theo quy ước đề bài
K = MSSV % 10
if K == 0:
    K = 10

FRAC = round(0.80 + 0.01 * K, 2)  # 0.89 với K = 9

# Năm bắt đầu phạm vi phân tích
MIN_YEAR = 2000

# Các cột định lượng trọng tâm dùng để loại dòng thiếu ở Bước 4
KEY_QUANT_COLS = [
    "primary_energy_consumption",
    "energy_per_capita",
    "electricity_generation",
    "greenhouse_gas_emissions",
]

# Các cột sản lượng điện theo nguồn (đơn vị: TWh)
ELECTRICITY_SOURCE_COLS = [
    "coal_electricity",
    "gas_electricity",
    "oil_electricity",
    "hydro_electricity",
    "nuclear_electricity",
    "solar_electricity",
    "wind_electricity",
]

# Danh sách 16 cột trọng tâm giữ lại ở Bước 2 (thông tin định danh, vĩ mô, năng lượng & 7 nguồn điện)
SELECTED_COLS = [
    "country",
    "year",
    "iso_code",
    "population",
    "gdp",
    *KEY_QUANT_COLS,
    *ELECTRICITY_SOURCE_COLS,
]

# 5 quốc gia chọn để theo dõi xu hướng theo năm (gồm Việt Nam và các nền kinh tế lớn)
TREND_COUNTRIES = [
    "China",
    "United States",
    "India",
    "Vietnam",
    "Germany",
]

# Tên file đầu ra đã tiền xử lý trong data/processed/
DF_CLEAN_PATH = PROCESSED_DIR / f"df_{MSSV}.csv"
TOP8_PATH = PROCESSED_DIR / f"top8_{MSSV}.csv"
TREND5_PATH = PROCESSED_DIR / f"trend5_{MSSV}.csv"
ELEC_SOURCES_PATH = PROCESSED_DIR / f"elec_sources_{MSSV}.csv"
CORR_MATRIX_PATH = PROCESSED_DIR / f"corr_matrix_{MSSV}.csv"
STATS_SUMMARY_PATH = PROCESSED_DIR / f"phase1_stats_{MSSV}.json"
