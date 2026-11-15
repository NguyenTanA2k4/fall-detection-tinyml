# Khóa luận: Phát hiện té ngã bằng TinyML trên ESP32-S3

Tệp bàn giao ngữ cảnh cho phiên Claude chạy trên máy cá nhân. Đặt tệp này ở thư mục gốc `C:\KLTN\fall-detection-tinyml\`.

## Đề tài và người thực hiện

- **Đề tài:** "Phát hiện té ngã trên thiết bị đeo người bằng mô hình TinyML tối ưu: khảo sát đánh đổi tài nguyên và chiến lược suy luận phân tầng trên ESP32-S3".
- **Sinh viên:** Nguyễn Tấn Anh (22000615), Bùi Nguyễn Mai Bon (22001525).
- **Giảng viên hướng dẫn:** ThS. Võ Quang Hoàng Khang.

## Quy tắc bắt buộc

- Trao đổi bằng **tiếng Việt**.
- **Không bao giờ chạy `pip install --upgrade`.**
- Ổ D bị lỗi quyền truy cập, nên mọi thứ để trên **ổ C**.
- **Môi trường Python:** conda env `fall` gồm Python 3.10, TensorFlow 2.15.0, tensorflow-model-optimization 0.7.5.
- **Nguồn số liệu duy nhất:** `results/tong_hop_so_lieu.txt`, sinh bởi `python dump_results.py`. Không lấy số từ đầu ra terminal hay từ trí nhớ. Đã từng có lỗi nghiêm trọng vì đọc nhầm cột trên terminal.
- Chạy bằng **Command Prompt**, không dùng PowerShell. Lưu ý chuyển hướng đầu ra: `python dump_results.py > results\tong_hop_so_lieu.txt`.
- **Firmware:**
  - Dùng ESP-IDF v5.3, thư mục `C:\esp\projects\`.
  - Nếu build bị `cc1plus: out of memory` thì chạy `cd build && ninja -j 2`.
  - Cổng COM hay đổi giữa COM3 và COM4.
  - Bo kẹt ở chế độ DOWNLOAD thì nhấn RST, không giữ BOOT.

## Cấu trúc dự án

- `src/data/`
  - `parse_sisfall.py`: đọc dữ liệu SisFall.
  - `windowing.py`: hạ tần số xuống 50 Hz, cửa sổ 2 giây, bước nhảy 1 giây.
  - `splits.py`: chia LOSO và hàm `assert_no_leakage`.
- `src/metrics.py`: `event_metrics` là định nghĩa sự kiện **lỏng**; `event_metrics_v2` là định nghĩa **chặt** (lệch vị trí ±1 giây, thời gian trơ 5 giây). Mọi kết quả chính thức dùng v2.
- `src/models/cnn.py`
  - `build_cnn1d`: B1, 33.953 tham số.
  - `build_ds_cnn`: B2 với bộ lọc (16, 32, 32), 2.369 tham số; tầng lọc với bộ lọc (8, 16, 16), 801 tham số.
- `src/optimize/`: `quantize.py`, `prune.py`.
- Các script chạy thí nghiệm:
  - `run_baseline_b0.py`, `run_baseline_b1.py` (tham số `--model B1|B2`)
  - `run_quantize.py`, `run_prune.py`
  - `run_cascade_v2.py`: phân tầng, chọn điểm làm việc trên tập kiểm định
  - `export_models.py`, `make_figures.py`, `dump_results.py`, `check_macs.py`
- `deploy/`: mô hình dạng `.cc/.h`, `golden_vectors.h`, `*_meta.json`.
- **Firmware** trong `C:\esp\projects\`:
  - `fall_bench`: đo độ trễ và vùng nhớ. Chọn mô hình bằng `#define MODEL_ID` trong `main/main.cc`; đổi thư viện bằng khối ESP-NN trong `sdkconfig` (bản gốc ESP-NN: `sdkconfig.espnn.bak`).
  - `mpu_test`, `i2c_scan`.
  - `power_bench`: đo năng lượng, chưa chạy.

## Tài liệu (bản mới nhất)

- **Đề cương v3.2:** `De_cuong_TinyML_Fall_Detection_v3.2.docx`.
- **Chương 4 (tệp tích lũy kết quả):** `chuong4_ketqua.md`. Đầu tệp có bảng trạng thái thực nghiệm.
- **Biên bản rà soát:** `Ra_soat_24-09.md` và `Ra_soat_lan2_24-10.md`.
- **Mạch lập luận:** `mach_lap_luan_khoa_luan.md`.

## Số liệu chuẩn

Đánh giá LOSO 23 vòng trên nhóm SA, định nghĩa sự kiện chặt, 16,67 giờ dữ liệu, 1.723 sự kiện.

| | B1 | B2 | Phân tầng (mục tiêu 0,980) |
|---|---|---|---|
| Độ nhạy sự kiện | 0,9861 | 0,9925 | 0,9832 |
| Độ chính xác sự kiện | 0,9842 | 0,9656 | 0,9859 |
| Cảnh báo sai mỗi giờ | 1,67 | 3,77 | 1,49 |
| Độ trễ trên ESP32-S3 | 8.537 µs | 3.020 µs | 2.208 µs (tính từ 1.801 + 0,0476 × 8.537) |
| Vùng nhớ đo thật | 28,84 KB | 7,00 KB | 4,78 + 28,84 KB |
| Số phép nhân cộng | 1.074.080 | **83.232** | tầng lọc **28.816** |

- **Tỉ lệ kích hoạt tầng 2:** 4,76 %.
- **Mức giảm độ trễ thật:** 3,87 lần. Nếu tính theo số phép tính thì là 13,43 lần.
- **ESP-NN so với C thuần:** tầng lọc 5.630 → 1.801 µs (3,13 lần); B2 12.354 → 3.020 µs (4,09 lần); B1 72.564 → 8.537 µs (8,50 lần). Vùng nhớ B1: 9,82 KB (C thuần) so với 28,84 KB (ESP-NN).
- **Mô hình tỉa 0,7 trên thiết bị (15/11):** không cấu trúc 47.240 byte, 28,84 KB, 8.555 µs (như B1); có cấu trúc 3.770 tham số, 108.265 phép nhân cộng, 14,20 KB tệp, 6,15 KB vùng nhớ, 2.485 µs (nhanh hơn B2 18 %).
- **Vùng nhớ:** ước lượng trên máy tính bi quan 2,6–3,45 lần so với đo thật (4 mô hình). Heap trống 266 KB, khối liền mạch lớn nhất 204.800 byte.

## Lỗi đã biết, không được lặp lại

1. **Lỗi đếm số phép tính.** `SeparableConv1D` không kế thừa `Conv1D` trong Keras, nên phải kiểm tra `SeparableConv1D` trước. Số cũ 12.016 / 24.032 / 17,00 lần / 18,9 lần là SAI. `run_cascade_v2.py` cần được sửa theo hàm `macs_conv1d` trong `run_cascade.py` mới.
2. **Điểm đo năng lượng.** INA219 nằm SAU IP5306, nên số đo gồm ổn áp 3,3 V và đèn báo trên bo, nhưng không gồm tổn hao IP5306. Hiệu suất 0,85 của IP5306 là giả định.
3. **Dấu trục của MPU6050.** Trục y ngược dấu với SisFall: SisFall có trung bình y là −0,662 g, MPU6050 đặt đứng đọc được +0,98 g. Phải đảo dấu trước khi chạy mô hình với cảm biến thật.
4. **Phân biệt lần chạy.** Mỗi bảng phải ghi rõ lần chạy nào (định nghĩa lỏng hay chặt). B1 không lặp lại tuyệt đối giữa các lần huấn luyện.
5. **Chọn ngưỡng.** Không chọn ngưỡng hay điểm làm việc trên tập kiểm tra.

## Việc đang chờ (theo thứ tự)

1. Chạy `python check_macs.py`. Kết quả mong đợi: `False`, 28.816 / 83.232 / 1.074.080.
2. Sửa hàm đếm phép tính trong `run_cascade_v2.py`. Chép `make_figures.py` mới rồi sinh lại hình h8 và h10.
3. Đối chiếu ba điểm:
   - Mục 4.8.3: lần chạy phân tầng cũ dùng định nghĩa lỏng hay chặt.
   - Ngưỡng trong `deploy/tang1_dscnn_nho_meta.json` có phải 0,357 không.
   - Độ nhạy cửa sổ của SA23 trong các tệp `_evv2_loso.csv`.
4. Đo năng lượng bằng `power_bench`: 7 chế độ × 3 lần, khoảng 23 phút, chạy pin. Cắm USB để đọc kết quả. Giữ BOOT rồi nhấn RST để xóa dữ liệu cũ.
5. ~~Nạp hai mô hình tỉa 0,7; đo C thuần cho B1, B2~~ — xong 15/11, log trong `results/esp32_measurements/`. `fall_bench` hiện về lại ESP-NN, `MODEL_ID tang2_b1`; firmware có `vTaskDelay(1)` giữa các lần đo (bản C thuần của B1 làm watchdog 5 s kích hoạt).
6. ~~Nhóm cao tuổi và vòng SE06~~ — xong 15/11 bằng `run_caotuoi.py` (mô hình INT8 bản triển khai), chương 4 mục 4.11. SE06 độ nhạy sự kiện: B1 = phân tầng 0,920; B2 0,987; B0 0,680. Cảnh báo sai mỗi giờ trên ADL 15 người SE: B1 = phân tầng 1,20; B2 15,4; tỉa có cấu trúc 31,0; B0 75,6. Tỉ lệ kích hoạt tầng 2 trên ADL SE 0,32 % → 1.828 µs, 4,67 lần. Ngưỡng tầng lọc tính lại trên kiểm định SA là 0,367 (bản nạp dùng 0,357).
7. Demo đeo ở thắt lưng (tuần 13–14): suy luận thời gian thực, cảnh báo bằng đèn RGB, giám sát qua cổng nối tiếp, quay video dự phòng.

## Phần cứng

ESP32-S3 (bo có ổn áp 3,3 V), breadboard 830 lỗ, ADXL345, MPU6050 (đã kiểm chứng), INA219 ở địa chỉ 0x40 (đã kiểm chứng, nhiễu ±0,3 mA), pin LiPo 3,7 V 2.000 mAh, mô-đun IP5306.

Chân I2C: SDA là GPIO8, SCL là GPIO9.
