# Phân tích dữ liệu Năng lượng OWID — MSSV `075306005389`

## Tham số cá nhân hóa

- **MSSV đầy đủ:** `075306005389` (12 chữ số)
- **MSSV dùng tính toán (9 số cuối):** `306005389` (`int("075306005389"[-9:])`, hợp lệ với giới hạn seed 32-bit của pandas/NumPy)
- **K:** `306005389 % 10 = 9` (có kiểm tra điều kiện `if K == 0: K = 10`)
- **frac:** `0.80 + 0.01 * 9 = 0.89` (89%)
- **Hậu tố đặt tên biến/bảng:** `_306005389` (ví dụ: `df_306005389`, `top8_306005389`, `trend5_306005389`, `elec_sources_306005389`, `corr_matrix_306005389`)

## Cấu trúc thư mục

```text
owid-energy-075306005389/
├── .gitignore
├── README.md
├── requirements.txt
├── data/
│   ├── raw/
│   │   └── owid-energy-data.csv
│   └── processed/                    # Output sinh ra khi chạy Phase 1
│       ├── df_306005389.csv
│       ├── top8_306005389.csv
│       ├── trend5_306005389.csv
│       ├── elec_sources_306005389.csv
│       ├── corr_matrix_306005389.csv
│       └── phase1_stats_306005389.json
├── reports/
│   └── figures/                      # Biểu đồ Phase 2
└── src/
    ├── __init__.py
    ├── config_075306005389.py        # Cấu hình đường dẫn & tham số MSSV
    ├── preprocessing_075306005389.py # Phase 1: 6 bước tiền xử lý dữ liệu
    └── visualize_075306005389.py     # Phase 2: trực quan hóa (chưa triển khai)
```

## Cài đặt & chạy Phase 1

```bash
pip install -r requirements.txt
py -3.14 src/preprocessing_075306005389.py
```

## Bộ số thống kê `primary_energy_consumption` (lưu cho Câu 1 — Phase 2)

| Chỉ số | Trước `np.log1p()` (TWh) | Sau `np.log1p()` |
| --- | ---: | ---: |
| `mean` | `703.4759` | `3.9673` |
| `median` | `43.4990` | `3.7955` |
| `std` (`ddof=0`) | `3092.3706` | `2.3630` |
| `skew` | `9.5014` | `0.2442` |

## Phase 1 — Gate kiểm tra

- [x] Thực hiện Bước 2 (lọc `iso_code.notna()` và `year >= 2000`) trước Bước 3 (lấy mẫu `frac=0.89`, `random_state=306005389`) và xử lý đúng điều kiện `K == 0 -> K = 10`.
- [x] Toàn bộ bảng tổng hợp và DataFrame có hậu tố `_306005389`, chạy lại từ đầu không báo lỗi và không còn giá trị thiếu ngoài ý muốn ở các cột vẽ biểu đồ (cột `gdp` giữ nguyên `NaN` có giải thích).
- [x] Ghi chú thích (`# comment`) rõ ràng cho các bước chính và lưu lại bộ số `mean`, `median`, `std` trước/sau `np.log1p()`.
