#P Phụ lục A. Kết quả phân tầng với tầng lọc ngưỡng

@table Kiến trúc phân tầng với tầng lọc ngưỡng trên đỉnh SMV, LOSO 23 vòng (lượt chạy riêng, khác lượt của tầng lọc DS-CNN ở Chương 4) {#tab:pl_nguong}
| Mục tiêu độ nhạy tầng lọc (kiểm định) | Tỉ lệ kích hoạt | Độ nhạy tầng lọc (kiểm tra) | Độ nhạy sự kiện | Độ chính xác sự kiện | Cảnh báo sai mỗi giờ |
| 0,900 | 10,14 % | 0,8367 | 0,8307 | 0,9948 | 0,36 |
| 0,950 | 13,58 % | 0,9155 | 0,9090 | 0,9935 | 0,54 |
| 0,980 | 17,36 % | 0,9639 | 0,9571 | 0,9919 | 0,78 |
| 0,990 | 19,32 % | 0,9824 | 0,9757 | 0,9918 | 0,84 |
| 0,999 | 20,66 % | 0,9932 | 0,9861 | 0,9898 | 1,08 |
| 0,9999 | 20,83 % | 0,9932 | 0,9861 | 0,9898 | 1,08 |

#P Phụ lục B. Mã nguồn và tệp kết quả

@table Các chương trình chính của khóa luận {#tab:pl_ma}
| Tệp | Chức năng |
| build_dataset.py | Đọc SisFall, hạ tần số, phân đoạn cửa sổ, gán nhãn, lưu tệp dữ liệu |
| src/data/splits.py | Sinh vòng LOSO trên nhóm SA và hàm kiểm tra rò rỉ |
| src/metrics.py | Chỉ số mức cửa sổ, định nghĩa sự kiện lỏng và chặt |
| src/models/cnn.py | Kiến trúc B1, B2 và tầng lọc DS-CNN nhỏ |
| run_baseline_b0.py, run_baseline_b1.py | Đánh giá ba mô hình đối chứng |
| run_quantize.py, run_prune.py | Thí nghiệm lượng tử hóa và tỉa mô hình |
| run_cascade_v2.py | Kiến trúc phân tầng, chọn điểm làm việc trên tập kiểm định, kèm mốc B1 chạy liên tục cùng lượt |
| run_tanso.py | Quét tần số lấy mẫu 10–100 Hz cho B1, B2 (RQ1) |
| export_tanso.py | Xuất B1, B2 INT8 ở 10–100 Hz để đo trên thiết bị (chế độ quét tần số của fall_bench) |
| run_caotuoi.py | Vòng riêng SE06 và cảnh báo sai trên nhóm cao tuổi |
| run_caotuoi_tanso.py | Nhóm cao tuổi với B1, B2 INT8 ở 10–100 Hz |
| run_hatgiong.py | Lặp lại với nhiều hạt giống huấn luyện (nhóm cao tuổi; LOSO B1 ở 10 và 50 Hz) |
| run_hatgiong_phantang.py | Phân tầng với nhiều hạt giống, so với B1 INT8 cùng lượt |
| run_int8_10hz.py | B1 ở 10 Hz: bản dấu phẩy động và INT8 của cùng mô hình, LOSO, bốn hạt giống |
| export_models.py, export_pruned.py | Huấn luyện mô hình triển khai, xuất tệp mô hình và golden vectors |
| check_macs.py | Đếm số phép nhân cộng, kiểm chứng lỗi lớp tách kênh |
| dump_results.py | Tổng hợp mọi kết quả vào một tệp số liệu duy nhất |
| fall_bench (ESP-IDF) | Đo độ trễ, vùng nhớ và kiểm chứng golden vectors trên ESP32-S3 |
| power_bench (ESP-IDF) | Đo năng lượng bằng INA219, nguồn 5 V riêng không qua USB |
| fall_demo (ESP-IDF) | Suy luận thời gian thực với MPU6050 (phân tầng 50 Hz hoặc B1 ở 10 Hz) |
| fall_demo/main/giam_sat.cc, trang_giam_sat.html | Khối giám sát: WiFi, trang web tại chỗ, MQTT, Telegram, đổi WiFi trên trang |
| web/index.html | Trang xem từ xa đặt trên GitHub Pages (nguyentana2k4.github.io/falldemo) |
| phan_tich_demo.py | Đối chiếu cảnh báo với mốc thời gian trong nhật ký thử nghiệm |
