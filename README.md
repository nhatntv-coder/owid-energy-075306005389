# Phân tích dữ liệu Năng lượng OWID — MSSV `075306005389`

## Tham số cá nhân hóa

- **MSSV:** `075306005389` (khi khai báo số nguyên trong Python dùng `75306005389` hoặc `int("075306005389")`)
- **K:** `75306005389 % 10 = 9`
- **frac:** `0.80 + 0.01 * 9 = 0.89` (89%)
- **Hậu tố đặt tên biến/bảng:** `_075306005389` (ví dụ: `df_075306005389`, `top8_075306005389`)

## Cấu trúc thư mục gốc

```text
owid-energy-075306005389/
├── .gitignore
├── README.md
├── requirements.txt
├── phase1_075306005389.py   # File rỗng để triển khai Phase 1
└── owid-energy-data.csv     # Đặt cùng thư mục với file Phase 1
```

## Cài đặt môi trường

```bash
pip install -r requirements.txt
```

## Phase 1 — Gate kiểm tra

- [ ] Thực hiện Bước 2 (lọc `iso_code` và `year >= 2000`) trước Bước 3 (lấy mẫu `frac=0.89`, `random_state=75306005389`) và xử lý đúng điều kiện `K == 0 -> K = 10`.
- [ ] Toàn bộ bảng tổng hợp và DataFrame có hậu tố `_075306005389`, chạy lại từ đầu không báo lỗi và không còn giá trị thiếu ngoài ý muốn ở các cột vẽ biểu đồ.
- [ ] Ghi chú thích (`# comment`) bằng lời của mình cho các bước chính và lưu lại bộ số `mean`, `median`, `std` trước/sau `np.log1p()`.
