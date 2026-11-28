# Chương 4 — Thực nghiệm và kết quả

> **Cách dùng tệp này.** Đây là tệp tích lũy, viết dần theo tiến độ thực nghiệm, không phải bản thảo cuối. Mỗi lần chạy được một thí nghiệm thì ghi ngay: bảng số, hình, và nhận xét. Đến tuần 15 chỉ việc biên tập lại thành văn liền mạch. Mọi con số đều phải sinh ra từ script trong `results/`, không gõ tay.

> **Rà soát ngày 24/09.** Toàn bộ con số trong chương đã được đối chiếu lại với `results/tong_hop_so_lieu.txt`, nhật ký chạy các script và nhật ký cổng nối tiếp của ESP32-S3. Danh sách lỗi đã sửa nằm trong tệp `Ra_soat_24-09.md`. Hai quy ước dùng từ đây về sau:
> - Mỗi bảng ghi rõ **lần chạy nào** sinh ra nó. B1 có hai lần chạy 23 vòng khác nhau về định nghĩa sự kiện (lần đầu định nghĩa lỏng, lần sau định nghĩa chặt), và kết quả huấn luyện của B1 không lặp lại tuyệt đối giữa hai lần chạy, nên các mục dùng lần chạy khác nhau sẽ lệch nhau ở chữ số thứ ba.
> - Các ô **"chưa thực hiện"** được giữ nguyên trong văn bản thay vì xóa đi, để bản thảo cuối không vô tình hứa những gì chưa làm.

> **Xác minh trên máy ngày 14/11:** lỗi đếm số phép tính được xác nhận bằng mã `src/models/cnn.py` (cấu trúc Conv1D → 2 × SeparableConv1D); lần chạy phân tầng cũ dùng định nghĩa lỏng; ngưỡng 0,357 đúng; SA23 = 0,897 ở lần chạy chính thức; `arena_size_bytes` cộng cả trọng số.

> **Đo bổ sung trên thiết bị ngày 15/11:** hai mô hình B1 tỉa 0,7 (không cấu trúc, có cấu trúc) đã nạp lên `fall_bench`, golden vectors đạt 8/8 cả hai; kết quả ở mục 4.7.1, 4.7.3, 4.9.3–4.9.5. Bản C thuần của B1 và B2 đã đo; kết quả ở mục 4.9.6. B2 được đo lại lần hai: 2.996,6 µs so với 3.020 µs lần đầu (lệch 0,8 %), vùng nhớ trùng khít — số đo trên thiết bị lặp lại tốt.

> **Rà soát lần 2 ngày 24/10.** Phát hiện **lỗi đếm số phép nhân cộng**: hàm `macs_conv1d` bỏ sót hoàn toàn các lớp `SeparableConv1D`, vì trong Keras lớp này không kế thừa `Conv1D` nên điều kiện `isinstance(l, Conv1D)` trả về sai. Số phép tính của hai mô hình tách kênh vì vậy chỉ gồm lớp tích chập đầu và lớp kết nối đầy đủ: tầng lọc 12.000 + 16 = 12.016, B2 24.000 + 32 = 24.032. Tính đúng theo cấu trúc mô hình (in trong nhật ký huấn luyện B2) là **28.816** và **83.232**. B1 không dùng lớp tách kênh nên con số 1.074.080 vẫn đúng. Mọi con số dẫn xuất (mức giảm chi phí theo số phép tính, hệ số sai lệch 18,9 lần) đã được tính lại trong chương này; kết luận định tính không đổi. Chi tiết trong `Ra_soat_lan2_24-10.md`.

### Bảng trạng thái thực nghiệm

| Hạng mục | Trạng thái | Mục |
|---|---|---|
| Kiểm chứng dữ liệu, giao thức chia, chống rò rỉ | Xong | 4.1 |
| B0, B1, B2 — 23 vòng LOSO | Xong | 4.2–4.4 |
| Lượng tử hóa B1, B2 — 23 vòng | Xong | 4.6 |
| Tỉa: 4 tỉ lệ × 3 vòng, tỉ lệ 0,7 × 23 vòng | Xong | 4.7 |
| Phân tầng, tầng lọc DS-CNN nhỏ và ngưỡng — 23 vòng | Xong | 4.8 |
| Độ trễ, vùng nhớ trên ESP32-S3 cho 3 mô hình triển khai | Xong | 4.9.3 |
| Độ trễ trên thiết bị của hai mô hình **đã tỉa** 0,7 (phần độ trễ của H3) | Xong (15/11) | 4.7.1, 4.7.3 |
| Kiểm chứng cảm biến MPU6050 và cảm biến dòng INA219 | Xong | 4.9.9 |
| Đo năng lượng bằng INA219 | Firmware đã viết, **chưa đo** | 4.9.10 |
| Bản C thuần cho B1 và B2 (RQ4, mọi cấu hình chính) | Xong (15/11) | 4.9.6 |
| Suy luận thời gian thực với cảm biến thật trên thiết bị | **Một phần** (16/11): vòng xử lý chạy liên tục đã kiểm chứng; chưa thử theo kịch bản có đối chiếu | 4.9.9 |
| Vòng lặp riêng SE06; cảnh báo sai của B1, B2, phân tầng trên nhóm cao tuổi | Xong (15/11) | 4.11 |
| RQ1 — quét tần số lấy mẫu 25/50/100/200 Hz | **Chưa thực hiện** | — |
| Lặp nhiều hạt giống ngẫu nhiên | **Chưa thực hiện**, mọi kết quả dùng hạt giống 42 | — |
| Tỉ lệ kích hoạt tầng lọc theo mức vận động (hứa ở 4.3.6) | **Chưa thực hiện** | 4.3.6 |
| Đường biên đánh đổi đầy đủ | Mới có bản sơ bộ 3 điểm | 4.10 |

---

## 4.1. Cấu hình thực nghiệm

| Hạng mục | Giá trị | Nguồn |
|---|---|---|
| Bộ dữ liệu | SisFall | `data/raw/` |
| Tổng tệp hợp lệ | 4.505 (1.798 ngã / 2.707 thường ngày) | `explore_data.py` |
| Tần số lấy mẫu | 50 Hz (hạ từ 200 Hz, có lọc chống chồng phổ) | `configs/base.yaml` |
| Độ dài cửa sổ | 2,0 s = 100 mẫu | `configs/base.yaml` |
| Độ chồng lấn | 50 % (bước 1,0 s) | `configs/base.yaml` |
| Biên gán nhãn dương | ±0,5 s quanh đỉnh SMV | `configs/base.yaml` |
| Kênh đầu vào | 3 trục gia tốc ADXL345 | — |
| Tổng cửa sổ sau phân đoạn | 74.775 | `build_dataset.py` |
| Cửa sổ dương | 1.836 (2,46 %) | `build_dataset.py` |
| Mất cân bằng | 1 : 39,7 | `build_dataset.py` |
| Giao thức đánh giá | LOSO trên 23 đối tượng nhóm SA | `test_splits.py` |
| Ngưỡng quyết định | Cố định 0,5 (xem mục 4.4) | — |
| Batch size | 256 | — |
| Hạt giống ngẫu nhiên | 42 | `configs/base.yaml` |
| Môi trường | TensorFlow 2.15.0, tfmot 0.7.5, Python 3.10 | `requirements.txt` |

### 4.1.1. Kiểm chứng tính đúng đắn của dữ liệu

Trước khi huấn luyện, phép quy đổi từ giá trị ADC sang đơn vị vật lý được kiểm chứng bằng cách tính gia tốc tổng hợp trên các đoạn tín hiệu tĩnh của nhiều tệp và nhiều đối tượng.

| Tệp kiểm chứng | SMV cửa sổ tĩnh nhất |
|---|---|
| D01_SA01_R01 | 1,003 g |
| D07_SA01_R01 | 1,004 g |
| D01_SA02_R01 | 0,988 g |

Sai lệch dưới 1,2 % so với gia tốc trọng trường. *(Hình: `figures/kiem_chung_smv.png`)*

### 4.1.2. Kiểm chứng giao thức chia dữ liệu

| Kiểm tra | Kết quả |
|---|---|
| LOSO trên nhóm SA | 23 vòng lặp, không rò rỉ theo đối tượng hay lần thử |
| Vòng lặp có mẫu dương trong tập kiểm tra | 23/23 |
| Đối chứng LOSO trên toàn bộ 38 đối tượng | 14 vòng lặp có tập kiểm tra rỗng mẫu dương |
| Vòng lặp riêng SE06 | 2.466 cửa sổ kiểm tra, 78 dương |
| Tập đo cảnh báo sai (nhóm SE, chỉ mẫu âm) | 18.209 cửa sổ ≈ 5,1 giờ |
| Kiểm chứng ngược hàm phát hiện rò rỉ | Phát hiện đúng khi cố tình chia ngẫu nhiên theo cửa sổ |

*Hai thành phần còn lại của giao thức ba phần — vòng lặp riêng SE06 và phép đo cảnh báo sai trên nhóm cao tuổi — đã chạy ngày 15/11 cho B0, B1, B2, phân tầng và mô hình tỉa có cấu trúc; kết quả ở mục 4.11.*

### 4.1.3. Quy trình chuẩn hóa và chống rò rỉ khi huấn luyện

Trong mỗi vòng lặp LOSO, ba biện pháp sau được áp dụng:

- Tập kiểm định được tách **theo đối tượng** (3 đối tượng), không tách ngẫu nhiên theo cửa sổ.
- Thống kê chuẩn hóa chỉ tính trên phần dữ liệu huấn luyện của **riêng vòng lặp đó**, sau đó áp lên tập kiểm định và kiểm tra.
- Dừng sớm theo AUPRC trên tập kiểm định, không theo độ chính xác hay hàm mất mát. Với lớp dương chiếm 2,46 %, độ chính xác trên tập kiểm định gần như không biến thiên nên không dùng làm tiêu chí dừng được.

---

## 4.2. Bảng kết quả tổng hợp ba mô hình đối chứng

> **Nguồn số liệu.** Mọi con số trong mục này lấy trực tiếp từ `results/b1_bs256_s42_fixthr0.5_evv2_summary.json` và tệp tương ứng của B2, được sinh bởi `dump_results.py`. Bản tổng hợp đầy đủ lưu tại `results/tong_hop_so_lieu.txt`.

### 4.2.1. Hai định nghĩa đánh giá mức sự kiện

Kết quả được đánh giá ở cả hai mức, và ở mức sự kiện dùng hai định nghĩa song song.

| | Định nghĩa lỏng | **Định nghĩa chặt** |
|---|---|---|
| Điều kiện phát hiện đúng | Có bất kỳ cửa sổ dương nào trong lần thử | Có cửa sổ dương mà tâm nằm trong ±1,0 giây quanh vùng sự kiện thật |
| Cảnh báo ngoài vùng sự kiện | Bỏ qua | Tính là cảnh báo sai |
| Gộp cảnh báo liên tiếp | Không | Có, thời gian trơ 5 giây |
| Độ chính xác mức sự kiện | Không tính được | Có |
| Cảnh báo sai trên giờ ghi hình | Không tính được | Có |

**Định nghĩa chặt được dùng làm chỉ số chính.** Lý do không nằm ở việc nó cho con số thấp hơn — chênh lệch giữa hai định nghĩa chỉ khoảng 0,3 điểm phần trăm — mà ở chỗ nó **tính được hai chỉ số mà định nghĩa lỏng không tính được**: độ chính xác mức sự kiện và số cảnh báo sai trên giờ. Hai chỉ số này mới cho biết thiết bị có gây phiền toái hay không, điều mà độ nhạy đơn thuần không phản ánh.

| Mô hình | Định nghĩa lỏng | Định nghĩa chặt | Chênh lệch |
|---|---|---|---|
| B1 | 0,9896 | 0,9861 | 0,35 điểm |
| B2 | 0,9954 | 0,9925 | 0,29 điểm |

Mức chênh nhỏ cho thấy các cảnh báo mà mô hình phát ra hầu hết đều nằm đúng vùng sự kiện, không phải lệch thời điểm. Đây là kết quả tích cực về chất lượng mô hình.

### 4.2.2. Bảng kết quả chính

| Chỉ số | B0 — ngưỡng | B1 — CNN 1D | B2 — CNN tách kênh |
|---|---|---|---|
| Số tham số | — | 33.953 | **2.369** |
| Dung lượng FP32 | — | 132,6 KB | **9,3 KB** |
| **Độ nhạy mức sự kiện** | 0,919 | 0,9861 ± 0,0218 | **0,9925 ± 0,0126** |
| **Độ chính xác mức sự kiện** | — | **0,9842 ± 0,0203** | 0,9656 ± 0,0352 |
| **F1 mức sự kiện** | — | **0,9849** | 0,9786 |
| **Cảnh báo sai trên giờ ghi hình** | — | **1,67** | 3,77 |
| Số sự kiện bỏ sót (tổng 1.723) | — | 24 | **13** |
| Số cảnh báo sai (tổng 16,67 giờ) | — | **28** | 63 |
| Độ nhạy mức cửa sổ | 0,919 ± 0,092 | 0,9676 ± 0,0303 | **0,9814 ± 0,0236** |
| Độ đặc hiệu | 0,888 ± 0,026 | **0,9952 ± 0,0021** | 0,9872 ± 0,0040 |
| Độ chính xác dương tính mức cửa sổ | 0,216 ± 0,047 | **0,8700 ± 0,0498** | 0,7161 ± 0,0568 |
| F1 mức cửa sổ | 0,347 ± 0,062 | **0,9150 ± 0,0285** | 0,8266 ± 0,0400 |
| MCC | 0,413 ± 0,063 | **0,9141** | 0,8318 |
| Thời gian chạy 23 vòng | 4 s | 2.518 s | 2.674 s |

*B1 và B2 dùng ngưỡng quyết định cố định 0,5, giao thức LOSO 23 vòng trên nhóm SA. Tổng thời lượng dữ liệu kiểm tra: 16,67 giờ ghi hình, gồm 1.723 sự kiện té ngã.*

*Lưu ý khi đọc cột B0. Độ nhạy mức sự kiện của B0 (0,919) tính theo **định nghĩa lỏng**, vì B0 được chạy trước khi có định nghĩa chặt; nó không so sánh trực tiếp được với hai cột bên phải. Theo định nghĩa lỏng, B1 đạt 0,9896 và B2 đạt 0,9954 (mục 4.2.1). B0 cũng chưa có số cảnh báo sai theo định nghĩa chặt trên 16,67 giờ; con số cảnh báo sai của B0 ở mục 4.3.5 đo trên tập khác (nhóm cao tuổi) và theo đơn vị cửa sổ.*

### 4.2.3. Hai mức đánh giá xếp hạng hai mô hình ngược nhau

| Chỉ số | B1 | B2 | Mô hình tốt hơn |
|---|---|---|---|
| Độ chính xác dương tính **mức cửa sổ** | 0,8700 | 0,7161 | **B1**, hơn 15,4 điểm |
| Độ nhạy **mức sự kiện** | 0,9861 | 0,9925 | **B2**, hơn 0,64 điểm |
| Số sự kiện bỏ sót | 24 | **13** | **B2**, ít hơn 46 % |
| Độ chính xác **mức sự kiện** | **0,9842** | 0,9656 | **B1** |
| Cảnh báo sai trên giờ | **1,67** | 3,77 | **B1**, ít hơn 56 % |

Ở mức cửa sổ, B1 vượt B2 rõ rệt về độ chính xác dương tính. Ở mức sự kiện, B2 bắt được nhiều sự kiện hơn — bỏ sót 13 so với 24 — nhưng phải trả giá bằng số cảnh báo sai cao hơn gấp đôi.

**Giải thích.** B2 có xu hướng báo động rộng tay hơn. Điều này giúp nó ít bỏ sót hơn, nhưng đồng thời sinh nhiều cảnh báo thừa hơn. Đây là biểu hiện của cùng một xu hướng đã quan sát ở mục 4.7.4 khi tỉa mô hình: mô hình nhỏ hơn giữ được hoặc tăng nhẹ độ nhạy, nhưng kém chính xác hơn.

**Ý nghĩa chọn mô hình.** Với bài toán có chi phí lỗi bất đối xứng, 11 sự kiện bỏ sót ít hơn có giá trị cao hơn 35 cảnh báo thừa trên 16,67 giờ. Nhưng khoảng cách không lớn và kết luận không hiển nhiên — đây là một đánh đổi thật sự cần cân nhắc, không phải một lựa chọn rõ ràng.

Đường cong Precision–Recall gộp 23 vòng (hình `h9_precision_recall.png`) xác nhận chiều xếp hạng ở mức cửa sổ: diện tích dưới đường cong (AP) của B1 là 0,9727, của B2 là 0,9242, và đường của B1 nằm trên đường của B2 gần như trên toàn dải độ nhạy.

Điều quan trọng hơn về mặt phương pháp: nếu chỉ nhìn chỉ số mức cửa sổ, B1 trông vượt trội hẳn và B2 sẽ bị loại. Mức sự kiện cho bức tranh khác. Vì thiết bị thật hoạt động theo sự kiện, đây mới là mức đánh giá đúng.

### 4.2.4. Ba nhận xét chính

1. **Học sâu vượt xa bộ phát hiện ngưỡng ở mọi chỉ số mức cửa sổ.** Độ chính xác dương tính tăng từ 0,216 lên 0,870 (B1) và 0,716 (B2); độ đặc hiệu tăng từ 0,888 lên trên 0,987. So sánh mức sự kiện với B0 chỉ làm được theo định nghĩa lỏng: 0,919 so với 0,9896 và 0,9954.
2. **Hai mức đánh giá xếp hạng hai mô hình ngược nhau** (mục 4.2.3). Chỉ nhìn mức cửa sổ thì B2 bị loại; nhìn mức sự kiện thì B2 bỏ sót ít hơn B1.
3. **Mô hình nhỏ hơn 14 lần không kém về độ nhạy.** B2 có 2.369 tham số so với 33.953 của B1 mà độ nhạy ở cả hai mức đều cao hơn. Cái giá nằm ở độ chính xác và số cảnh báo sai.

## 4.3. Kết quả chi tiết mô hình đối chứng B0 — bộ phát hiện ngưỡng

Đặc trưng duy nhất: đỉnh gia tốc tổng hợp trong cửa sổ. Ngưỡng chọn trên tập kiểm định tách theo đối tượng, theo tiêu chí giữ độ nhạy tối thiểu 0,95. Ngưỡng làm việc trung bình 3,12 g, độ lệch chuẩn 0,07 — rất ổn định giữa các vòng lặp.

### 4.3.1. Phân tích cảnh báo sai theo mã hoạt động

| Mã | Hoạt động | Cảnh báo sai | Tổng cửa sổ | Tỉ lệ |
|---|---|---|---|---|
| D04 | Chạy bộ nhanh | 3.007 | 3.652 | **82,3 %** |
| D03 | Chạy bộ chậm | 1.500 | 3.840 | 39,1 % |
| D19 | Nhảy với lấy vật trên cao | 475 | 1.320 | 36,0 % |
| D06 | Lên xuống cầu thang nhanh | 667 | 2.832 | 23,6 % |
| D18 | Bước hụt khi đi bộ | 221 | 1.319 | 16,8 % |
| D11 | Đang ngồi, đổ người vào ghế | 194 | 2.082 | 9,3 % |

*Bảng chỉ liệt kê các mã hoạt động thường ngày. Các cửa sổ nền trong tệp té ngã cũng sinh cảnh báo sai, đáng kể nhất là F05 (ngã khi chạy bộ) với 328/1.558 cửa sổ nền, tức 21,1 %, do phần chạy bộ trước cú ngã.*

**Nhận xét.** Nguồn cảnh báo sai chính không phải các động tác đơn lẻ có đỉnh gia tốc cao, mà là **vận động cường độ trung bình lặp lại liên tục**. Chạy bộ nhanh sinh ra hàng trăm cú va chạm gót chân trong mỗi lần thử, mỗi cú tạo một đỉnh cục bộ đủ vượt ngưỡng. Ngược lại, bước hụt (D18) tuy có đỉnh đơn lẻ tới 8,02 g nhưng chỉ xuất hiện một lần trong 12 giây nên đóng góp ít hơn nhiều.

### 4.3.2. Phân tích bỏ sót theo tư thế trước khi ngã

| Tư thế trước khi ngã | Số mã | Đỉnh SMV trung vị | Tỉ lệ bỏ sót |
|---|---|---|---|
| Đang ngồi (F13–F15) | 3 | 4,42 g | 18,8 % |
| Đang ngồi xuống (F10–F12) | 3 | 4,97 g | 11,5 % |
| Đang đứng dậy (F08–F09) | 2 | 5,10 g | 10,0 % |
| Đang đi bộ (F01–F04, F06, F07) | 6 | 6,08 g | 4,9 % |
| Đang chạy bộ (F05) | 1 | 6,51 g | 0,0 % |

**Nhận xét.** Ở mức nhóm tư thế, quan hệ là đơn điệu: tư thế ban đầu càng thấp thì thế năng càng nhỏ, động năng va chạm càng nhỏ, đỉnh gia tốc càng thấp và tỉ lệ bỏ sót càng cao. Mã F13 (ngã về trước khi đang ngồi) là trường hợp khó nhất với 33,3 % bị bỏ sót.

Quan hệ này **không đúng ở mức từng mã**: F14 thuộc nhóm "đang ngồi" nhưng chỉ bị bỏ sót 7,3 %, thấp hơn F07 thuộc nhóm "đang đi bộ" với 13,9 %. Kết luận vì vậy chỉ phát biểu ở mức nhóm.

**Một dự đoán bị bác bỏ.** Đề cương (mục 11.3) dự đoán kiểu ngã khi đang chạy bộ (F05) sẽ khó nhất, vì vận động nền lớn che lấp dấu hiệu va chạm. Kết quả ngược lại: F05 **không bị bỏ sót lần nào** ở B0. Đỉnh va chạm của F05 (trung vị 6,51 g) cao hơn hẳn vận động nền; cái khó của F05 nằm ở phía cảnh báo sai (cửa sổ nền 21,1 %, mục 4.3.1), không nằm ở phía bỏ sót.

*(Hình: `figures/b0_phantich_loi.png`; dữ liệu: `results/b0_loi_theo_kieunga.csv`)*

### 4.3.3. Bằng chứng về giới hạn nguyên lý của phương pháp ngưỡng

| Đại lượng | Đỉnh SMV trung vị |
|---|---|
| Ngưỡng làm việc của B0 | 3,12 g |
| Chạy bộ nhanh (D04) — hoạt động thường ngày | 3,77 g |
| Ngã về trước khi đang ngồi (F13) — sự kiện cần phát hiện | 3,47 g |

**Nhận xét.** Hai phân bố không chỉ chồng lấn mà **đảo ngược ở vùng khó**: cú ngã khó nhất có đỉnh gia tốc *thấp hơn* một hoạt động thường ngày phổ biến. Với đối tượng có biên độ thấp như SA23, đỉnh trung vị của ba mã F13–F15 chỉ 2,27–2,68 g (mục 4.3.4); muốn bắt được các cú ngã này phải hạ ngưỡng xuống dưới khoảng 2,3 g, tức nằm sâu dưới trung vị của chạy bộ nhanh, khiến tỉ lệ cảnh báo sai tăng vọt.

Kết luận: **không tồn tại ngưỡng đơn nào cho kết quả chấp nhận được trên đặc trưng một chiều này.** Đây không phải nhận định so sánh mà là giới hạn về nguyên lý, và là căn cứ trực tiếp cho sự cần thiết của tầng phân loại phía sau trong kiến trúc phân tầng.

### 4.3.4. Biến thiên giữa các đối tượng và bằng chứng đối chứng

Đỉnh SMV trung vị của cửa sổ dương dao động từ 3,24 g (SA23) đến 7,27 g (SA17) — chênh hơn hai lần giữa các đối tượng. SA23 là ngoại lệ rõ rệt với z = −2,66 so với 22 đối tượng còn lại, và 44,9 % cửa sổ dương nằm dưới ngưỡng; hai mã F14 và F15 bị bỏ sót hoàn toàn.

Giả thuyết ban đầu cho rằng nguyên nhân là khối lượng cơ thể **đã bị bác bỏ**: SA08 nặng 41,5 kg (nhẹ hơn SA23 6,5 kg) nhưng có đỉnh trung vị 7,09 g, cao thứ nhì toàn nhóm. Giải thích còn lại hợp lý hơn là **khác biệt về cách thực hiện động tác** — mức độ buông thả khi ngã mô phỏng — hoặc khác biệt về độ chặt của dây đeo thiết bị.

**Bằng chứng đối chứng trên cùng một đối tượng:**

| Mô hình | Độ nhạy trên SA23 |
|---|---|
| B0 — ngưỡng | 0,551 |
| B1 — CNN 1D | **0,897** |
| B2 — CNN tách kênh | **0,897** |

*Độ nhạy mức cửa sổ. Đã đối chiếu (14/11): lần chạy chính thức (`_evv2_loso.csv`) cho đúng 0,897 ở cả B1 và B2 (70/78 cửa sổ dương), trùng với lần chạy đầu.*

Cả hai mô hình học sâu đều nâng độ nhạy trên đối tượng khó nhất từ 0,551 lên 0,897. Đây là bằng chứng trực tiếp cho lập luận ở mục 4.3.3: mô hình học sâu không phụ thuộc vào giá trị đỉnh tuyệt đối nên xử lý được đối tượng có biên độ tín hiệu thấp bất thường.

**Ý nghĩa phương pháp.** Biến thiên này mang bản chất hành vi chứ không phải sinh trắc, nên không thể suy đoán trước từ thông tin nhân trắc học. Nếu chia dữ liệu ngẫu nhiên theo cửa sổ, các cửa sổ của SA23 sẽ xuất hiện trong tập huấn luyện và mô hình sẽ học được đặc điểm riêng của đối tượng này, dẫn đến chỉ số cao giả tạo. Giao thức LOSO phơi bày đúng loại khó khăn mà hệ thống sẽ gặp với người dùng chưa từng thấy. SA23 là đối tượng có độ nhạy thấp nhất ở B0 và B2, và thấp thứ nhì ở B1 trong lần chạy chính thức (thấp nhất là SA01 với 0,880). Việc SA23 luôn nằm trong nhóm khó nhất ở cả ba mô hình cho thấy đây là khó khăn cố hữu của dữ liệu chứ không phải hạn chế của một phương pháp cụ thể.

### 4.3.5. Chỉ số cảnh báo sai và giới hạn của phép đo

Ở ngưỡng 3,12 g, trên tập âm nhóm cao tuổi (18.209 cửa sổ ≈ 5,1 giờ), B0 sinh ra 1.989 cửa sổ cảnh báo sai, tương đương khoảng **390 cảnh báo sai trên mỗi giờ hoạt động**.

Hai lưu ý bắt buộc khi diễn giải con số này:

- **Độ phân giải.** Một cửa sổ sai duy nhất đã tương đương 0,2 lần/giờ. Đây là giá trị nhỏ nhất khác không mà phép đo phân biệt được.
- **Tính đại diện.** Tập âm gồm các hoạt động thực hiện có chủ đích và liên tục, trong đó chạy bộ và lên xuống cầu thang chiếm tỉ trọng lớn hơn nhiều so với một ngày sinh hoạt thực tế của người cao tuổi. Do đó con số trên là **cận trên bi quan**, không phải ước lượng trải nghiệm sử dụng thật.

Vì lý do này, chỉ số được báo cáo theo đơn vị *trên mỗi giờ hoạt động*; đơn vị *trên ngày* chỉ nêu kèm giả định tường minh về số giờ vận động.

### 4.3.6. Tham số vận hành ước lượng cho kiến trúc phân tầng

Với vai trò tầng lọc, B0 ở ngưỡng 3,12 g cho tỉ lệ kích hoạt tầng sau khoảng **13 %** số cửa sổ, tương ứng giảm khoảng bảy đến tám lần số lần chạy mạng nơ-ron so với suy luận liên tục.

Con số ước lượng này được xác nhận ở thí nghiệm phân tầng đầy đủ (mục 4.8): tầng lọc ngưỡng tại mức mục tiêu độ nhạy 0,95 trên tập kiểm định — cùng tiêu chí chọn ngưỡng với B0 — cho tỉ lệ kích hoạt 13,58 %.

Tuy nhiên tỉ lệ này **không phải hằng số** mà phụ thuộc mạnh vào mức vận động:

| Hoạt động | Tỉ lệ cửa sổ vượt ngưỡng |
|---|---|
| Chạy bộ nhanh (D04) | 82,3 % |
| Chạy bộ chậm (D03) | 39,1 % |
| Các mã hoạt động thường ngày còn lại ngoài D19, D06, D18, D11 | không quá 8,0 % (không lọt vào 10 mã đứng đầu) |

Hệ quả cho giả thuyết H1: mức tiết kiệm phụ thuộc thói quen vận động của người dùng. Với người cao tuổi ít vận động, mức tiết kiệm cao hơn đáng kể so với con số trung bình.

> **Đã làm một phần (15/11).** Trên hoạt động thường ngày của nhóm cao tuổi, tầng lọc DS-CNN nhỏ chỉ kích hoạt 0,32 % số cửa sổ, và ở hai mã chạy bộ chỉ 0,06–0,07 % — tức sự phụ thuộc vào cường độ vận động yếu hơn hẳn tầng lọc ngưỡng (mục 4.11.4). Phần còn thiếu là bảng tương tự trên nhóm SA. Đề xuất báo cáo H1 dưới dạng khoảng giá trị theo mức vận động chưa được làm đầy đủ cho kiến trúc phân tầng cuối cùng (tầng lọc DS-CNN nhỏ). Việc này làm được mà không cần huấn luyện lại: tính tỉ lệ kích hoạt theo từng mã hoạt động từ dự đoán đã lưu của lần chạy `cascade_v2`. Nếu không kịp làm, cần xóa câu hứa này khỏi bản thảo.

---

## 4.4. Thí nghiệm về cách chọn ngưỡng quyết định

Mô hình học sâu xuất ra xác suất, cần một ngưỡng để chuyển thành nhãn. Hai phương án được so sánh trên cùng mô hình B1, cùng hạt giống, cùng giao thức:

- **Phương án A — ngưỡng chọn theo từng vòng lặp**: với mỗi vòng LOSO, chọn ngưỡng cao nhất trên tập kiểm định mà vẫn đạt độ nhạy tối thiểu 0,95.
- **Phương án B — ngưỡng cố định 0,5** chung cho mọi vòng lặp.

| Chỉ số | A — theo vòng lặp | B — cố định 0,5 |
|---|---|---|
| Ngưỡng | 0,40 – 0,91 (dao động) | 0,5 |
| Độ nhạy (cửa sổ) | 0,956 | **0,969** |
| Độ nhạy (sự kiện) | 0,984 | **0,991** |
| Độ đặc hiệu | **0,997** | 0,995 |
| Độ chính xác dương tính | **0,904** | 0,869 |
| F1 | **0,929** | 0,915 |
| Số đối tượng không bỏ sót sự kiện nào | 11/23 | **14/23** |

*Nguồn: lần chạy 23 vòng đầu tiên của B1 (định nghĩa sự kiện lỏng, trước khi có định nghĩa chặt). Vì là một lần huấn luyện khác, độ nhạy cửa sổ của phương án B ở đây (0,969) lệch nhẹ so với 0,9676 ở mục 4.2.*

**Nhận xét.** Kết quả ngược với dự đoán ban đầu. Phương án ngưỡng cố định cho độ nhạy **cao hơn** ở cả hai mức đánh giá, đổi lại độ chính xác dương tính thấp hơn 3,5 điểm phần trăm. Với bài toán có chi phí lỗi bất đối xứng như phát hiện té ngã, đây là đánh đổi có lợi.

Nguyên nhân nằm ở tiêu chí chọn ngưỡng của phương án A: việc luôn lấy giá trị cao nhất còn thỏa ràng buộc khiến ngưỡng bị đẩy sát mép, tối ưu cho tập kiểm định nhưng khái quát kém sang đối tượng chưa từng thấy. Đây là một dạng quá khớp ở khâu chọn siêu tham số chứ không phải ở khâu huấn luyện.

**Ý nghĩa triển khai.** Kết quả này quan trọng hơn con số: nó cho thấy **một ngưỡng cố định duy nhất hoạt động tốt trên 23 đối tượng chưa từng thấy**. Đây là điều kiện cần để triển khai, vì thiết bị nhúng chỉ nạp được một ngưỡng dùng chung cho mọi người dùng, không thể hiệu chỉnh theo từng cá nhân. Toàn bộ thực nghiệm từ đây trở đi dùng ngưỡng cố định 0,5 làm cấu hình chính.

**Lưu ý về phương pháp — cần nêu trung thực khi bảo vệ.** Việc chọn giữa hai phương án A và B được quyết định sau khi đã nhìn kết quả LOSO, tức cũng là một lựa chọn dựa trên tập kiểm tra — cùng loại vấn đề đã được giảng viên chỉ ra ở mục 4.8.3. Mức thiên lệch ở đây nhỏ: chỉ có hai phương án, và phương án được chọn là giá trị mặc định 0,5, không phải một giá trị tinh chỉnh. Dù vậy, trong bản thảo nên nói rõ quyết định này được đưa ra sau khi xem kết quả, thay vì trình bày như một lựa chọn định trước.

---

## 4.5. Ghi chú về chi phí tính toán của thực nghiệm

| Cấu hình | Thời gian 23 vòng LOSO |
|---|---|
| B0 (không cần huấn luyện) | 4 s |
| B1, batch size 64, 30 epoch | ước tính ~74 phút (194 s/vòng × 23, đo trên 3 vòng) |
| B1, batch size 256, 30 epoch | ước tính ~44 phút (115 s/vòng × 23, đo trên 2 vòng) |
| B1, batch size 256, cấu hình đầy đủ | 50 phút (lần chạy đầu), 42 phút (lần chạy định nghĩa chặt) |
| B2, batch size 256, cấu hình đầy đủ | 45 phút (lần chạy đầu), 45 phút (lần chạy định nghĩa chặt) |

Ở cùng 30 epoch, tăng batch size từ 64 lên 256 rút ngắn thời gian mỗi vòng 1,7 lần mà không làm giảm chất lượng — trên cùng hai đối tượng SA01 và SA02, F1 thậm chí nhích lên (0,895 → 0,910 và 0,920 → 0,926). Tăng tiếp lên 512 chỉ nhanh thêm 10 % nhưng F1 giảm nhẹ, nên batch size 256 được chọn làm cấu hình chuẩn.

Con số 45–50 phút cho một cấu hình một hạt giống là cơ sở lập kế hoạch cho ma trận khảo sát ở giai đoạn sau: chạy LOSO đầy đủ chỉ khả thi cho các cấu hình cuối. Đề cương mục 6.4 dự kiến sàng lọc bằng chia theo nhóm 5 phần; thực tế giai đoạn sàng lọc dùng LOSO rút gọn trên 3 hoặc 5 đối tượng đầu, vẫn tách theo đối tượng.

Thí nghiệm lượng tử hóa và tỉa có chi phí cao hơn đáng kể do phải huấn luyện nhiều biến thể trong mỗi vòng lặp:

| Thí nghiệm | Số vòng | Thời gian |
|---|---|---|
| Lượng tử hóa B2 (4 biến thể) | 5 | 724 s |
| Lượng tử hóa B1 (4 biến thể) | 5 | 784 s |
| Tỉa, tỉ lệ 0,30 (3 biến thể) | 3 | 1.055 s |
| Tỉa, tỉ lệ 0,50 | 3 | 826 s |
| Tỉa, tỉ lệ 0,70 | 3 | 789 s |
| Tỉa, tỉ lệ 0,85 | 3 | 877 s |

Thời gian thí nghiệm tỉa không đơn điệu theo mức nén: giảm từ tỉ lệ 0,30 đến 0,70 nhưng tăng lại ở 0,85. Mỗi lần chạy gồm cả huấn luyện mô hình gốc có dừng sớm, nên một nguyên nhân khả dĩ là số epoch thực tế của mô hình gốc thay đổi giữa các lần chạy; nhật ký chưa ghi số epoch nên chưa kiểm chứng được. Ngoài ra, phần suy luận bằng trình thông dịch TensorFlow Lite chạy từng mẫu một chứ không theo lô, nên chiếm phần lớn thời gian đánh giá; đây cũng chính là cách mô hình sẽ chạy trên thiết bị thật.

---

## 4.6. Kết quả lượng tử hóa

Bốn biến thể được so sánh trên cùng mô hình, cùng hạt giống. Thí nghiệm được chạy thử trên 5 vòng LOSO đầu tiên (SA01–SA05), sau đó chạy lại trên đầy đủ 23 vòng; **mọi bảng trong mục này là kết quả 23 vòng**.

| Biến thể | Trọng số | Kích hoạt | Nạp được lên vi điều khiển |
|---|---|---|---|
| `fp32_keras` | float32 | float32 | Không |
| `fp32_tflite` | float32 | float32 | Có, nhưng tốn bộ nhớ |
| `dynamic_int8` | int8 | float32 | Có |
| `full_int8` | int8 | int8 | Có, tối ưu nhất |

Tập đại diện dùng cho hiệu chỉnh lượng tử hóa được lấy **50 % mẫu dương và 50 % mẫu âm** từ phần dữ liệu huấn luyện của riêng từng vòng lặp. Đây là chi tiết then chốt: nếu lấy mẫu ngẫu nhiên theo phân bố tự nhiên, với tỉ lệ dương 2,46 % thì 300 mẫu chỉ chứa khoảng 7 mẫu dương, khiến dải lượng tử hóa không bao phủ vùng gia tốc cao của cú va chạm.

*Toàn bộ số liệu trong mục này chạy trên **đầy đủ 23 vòng LOSO**. Dòng `fp32_tflite` của B1 (độ nhạy 0,9694) trùng với lần chạy B1 đầu tiên ở mục 4.4 và lệch nhẹ so với 0,9676 ở mục 4.2, vì mục 4.2 dùng một lần huấn luyện khác. Với B2, dòng `fp32_tflite` (0,9814) trùng với lần chạy định nghĩa chặt ở mục 4.2; lần chạy B2 đầu tiên cho 0,9796. Cột độ nhạy sự kiện trong mục này theo định nghĩa lỏng.*

### 4.6.1. Kết quả trên B1 (33.953 tham số)

| Biến thể | Kích thước tệp | Vùng nhớ tensor | Độ nhạy | Độ đặc hiệu | Precision | F1 | Độ nhạy sự kiện |
|---|---|---|---|---|---|---|---|
| `fp32_tflite` | 138,84 KB | 392,93 KB | 0,9694 ± 0,0259 | 0,9952 | 0,8691 | 0,9155 | 0,9913 |
| `dynamic_int8` | 44,46 KB (32,0 %) | 215,84 KB (54,9 %) | 0,9699 ± 0,0244 | 0,9952 | 0,8686 | 0,9155 | 0,9925 |
| **`full_int8`** | **46,13 KB (33,2 %)** | **85,66 KB (21,8 %)** | **0,9716 ± 0,0238** | 0,9951 | 0,8659 | 0,9147 | **0,9936** |

### 4.6.2. Kết quả trên B2 (2.369 tham số)

| Biến thể | Kích thước tệp | Vùng nhớ tensor | Độ nhạy | Độ đặc hiệu | Precision | F1 | Độ nhạy sự kiện |
|---|---|---|---|---|---|---|---|
| `fp32_tflite` | 17,44 KB | 92,99 KB | 0,9814 ± 0,0236 | 0,9872 | 0,7161 | 0,8266 | 0,9954 |
| `dynamic_int8` | 14,87 KB (85,3 %) | 90,22 KB (97,0 %) | 0,9814 ± 0,0236 | 0,9872 | 0,7157 | 0,8263 | 0,9954 |
| **`full_int8`** | **15,61 KB (89,5 %)** | **23,51 KB (25,3 %)** | **0,9837 ± 0,0234** | 0,9863 | 0,7030 | 0,8186 | **0,9965** |

### 4.6.3. Lượng tử hóa không làm suy giảm độ nhạy

Ở cả hai mô hình, lượng tử hóa toàn phần làm độ nhạy **tăng nhẹ** chứ không giảm: B1 từ 0,9694 lên 0,9716, B2 từ 0,9814 lên 0,9837. Độ nhạy mức sự kiện cũng tăng ở cả hai. Mức tăng khoảng 0,002 nằm trong phạm vi nhiễu và không nên diễn giải là lượng tử hóa cải thiện mô hình; điều đáng kết luận là nó **không gây suy giảm**.

Cái giá nằm ở precision: B1 giảm 0,3 điểm phần trăm, B2 giảm 1,3 điểm. Với bài toán có chi phí lỗi bất đối xứng, đánh đổi này có lợi.

Kết luận: lượng tử hóa số nguyên 8 bit toàn phần **không làm suy giảm khả năng phát hiện**, với điều kiện tập đại diện dùng để hiệu chỉnh chứa đủ mẫu của cả hai lớp. Điều kiện này quan trọng: nếu lấy mẫu ngẫu nhiên theo phân bố tự nhiên, với tỉ lệ dương 2,46 % thì 300 mẫu chỉ chứa khoảng 7 mẫu dương, và dải lượng tử hóa sẽ không bao phủ vùng gia tốc cao của cú va chạm.

### 4.6.4. Lợi ích nằm ở vùng nhớ tensor, không phải ở dung lượng tệp

Đây là kết quả quan trọng nhất của mục này, và ngược với kỳ vọng thông thường rằng lượng tử hóa chủ yếu để giảm dung lượng lưu trữ.

| Mô hình | Tệp giảm còn | Vùng nhớ tensor giảm còn |
|---|---|---|
| B1 | 33,2 % | **21,8 %** |
| B2 | 89,5 % | **25,3 %** |

Với B2, lượng tử hóa toàn phần chỉ làm tệp nhỏ đi 10,5 % nhưng cắt vùng nhớ tensor xuống còn một phần tư. Vì vùng nhớ mới là ràng buộc thực sự trên vi điều khiển, còn bộ nhớ chương trình thì dư dả, đây mới là lợi ích đáng kể.

**Ý nghĩa cụ thể với phần cứng đích.** Theo ước lượng thô, B1 ở dạng dấu phẩy động cần khoảng 393 KB vùng nhớ tensor, vượt khối bộ nhớ liền mạch lớn nhất đo được trên ESP32-S3 là 204.800 byte (mục 4.9.1). Tuy nhiên mục 4.9.4 cho thấy phương pháp ước lượng này bi quan khoảng ba lần. Nếu áp cùng hệ số, B1 dấu phẩy động cần khoảng 131 KB: **vẫn nạp được**, nhưng chiếm khoảng hai phần ba khối liền mạch. Sau lượng tử hóa toàn phần, B1 đo thật chỉ dùng 28,84 KB.

Kết luận đúng vì vậy là: lượng tử hóa toàn phần **giảm khoảng bốn lần vùng nhớ tensor** và giải phóng phần lớn ngân sách bộ nhớ, chứ không phải điều kiện bắt buộc để B1 nạp được. Hệ số ba lần là ngoại suy từ mô hình số nguyên; vùng nhớ thật của B1 dấu phẩy động chưa được đo trên thiết bị.

### 4.6.5. Lượng tử hóa động là lựa chọn kém nhất cho vi điều khiển

Biến thể `dynamic_int8` chỉ nén trọng số, còn các tensor kích hoạt vẫn ở dạng dấu phẩy động. Hệ quả thể hiện rõ trong số liệu:

| Mô hình | `dynamic_int8` — tệp | `dynamic_int8` — vùng nhớ |
|---|---|---|
| B1 | 32,0 % | 54,9 % |
| B2 | 85,3 % | **97,0 %** |

Với B2, vùng nhớ gần như không giảm chút nào. Nguyên nhân là vùng nhớ tensor chủ yếu do các tensor kích hoạt trung gian quyết định, mà những tensor này không được nén trong chế độ động.

Kết luận: **chỉ lượng tử hóa toàn phần mới có ý nghĩa với vi điều khiển.** Lượng tử hóa động phù hợp cho môi trường máy chủ nơi bộ nhớ dồi dào và mục tiêu chính là giảm dung lượng lưu trữ.

### 4.6.6. Hiệu quả nén tệp phụ thuộc kích thước mô hình

Tệp định dạng TensorFlow Lite gồm hai phần: trọng số, và phần mô tả cấu trúc gồm danh sách toán tử, mô tả tensor và tham số lượng tử hóa cho từng tensor. Phần mô tả này gần như không đổi theo kích thước mô hình.

| | B2 | B1 |
|---|---|---|
| Số tham số | 2.369 | 33.953 |
| Trọng số thuần FP32 | 9,25 KB | 132,63 KB |
| Trọng số thuần INT8 | 2,31 KB | 33,16 KB |
| Chi phí định dạng ở tệp INT8 | 13,30 KB | 12,97 KB |
| **Tỉ lệ trọng số trong tệp INT8** | **14,8 %** | **71,9 %** |
| **Tệp INT8 so với tệp FP32** | **89,5 %** | **33,2 %** |

Chi phí định dạng gần như là một hằng số khoảng 13 KB ở cả hai mô hình. Với B1, trọng số chiếm phần áp đảo nên nén trọng số bốn lần kéo theo tệp giảm ba lần. Với B2, chi phí định dạng lấn át trọng số nên cùng mức nén bốn lần chỉ làm tệp nhỏ đi khoảng 10 %.

**Hệ quả thực tiễn.** Với các mô hình rất nhỏ, việc đánh giá hiệu quả lượng tử hóa qua dung lượng tệp là sai lệch: phần lớn tệp là chi phí cố định của định dạng, không phải tham số. Chỉ số cần theo dõi là vùng nhớ tensor, và ở chỉ số này lượng tử hóa toàn phần cho mức giảm ổn định khoảng bốn lần bất kể kích thước mô hình.

### 4.6.7. Lưu ý về phương pháp đo

Con số vùng nhớ tensor trong các bảng trên là **ước lượng thô**, tính bằng cách cộng dung lượng của toàn bộ tensor trong mô hình. Thư viện TensorFlow Lite Micro có cơ chế tái sử dụng bộ đệm giữa các lớp, nên vùng nhớ thực tế cấp phát trên thiết bị sẽ nhỏ hơn con số này.

**Đã đo trên thiết bị.** Số đo thật cho ba mô hình số nguyên đã triển khai nằm ở mục 4.9.3; đối chiếu ước lượng với đo thật ở mục 4.9.4 cho hệ số bi quan 2,6–3,45 lần. Các con số trong mục 4.6 chỉ dùng để so sánh tương đối giữa các biến thể lượng tử hóa. Hai biến thể dấu phẩy động và lượng tử hóa động chưa được đo trên thiết bị.

*(Dữ liệu: `results/quant_b1_f23_s42_agg.csv`, `results/quant_b2_f23_s42_agg.csv`; bản chạy thử 5 vòng: `results/quant_b*_f5_s42*.csv`; mô hình đã chuyển đổi: `models_out/*.tflite`)*

## 4.7. Kết quả tỉa mô hình và kiểm chứng giả thuyết H3

Thí nghiệm được thiết kế để kiểm chứng giả thuyết H3: tỉa theo từng phần tử trọng số không đem lại lợi ích đo được trên vi điều khiển, vì thư viện suy luận không có nhân tính toán cho ma trận thưa; chỉ tỉa theo bộ lọc mới tạo ra mức giảm thật.

Ba biến thể được so sánh trên cùng mô hình gốc B1, cùng hạt giống, đánh giá trên 3 vòng LOSO đầu tiên. **Cả ba đều đã qua lượng tử hóa INT8 toàn phần** trước khi đo, để bảo đảm so sánh diễn ra ở đúng dạng sẽ triển khai.

| Biến thể | Cách làm |
|---|---|
| Gốc | Không tỉa |
| Tỉa không cấu trúc | Đưa một tỉ lệ trọng số về 0, giữ nguyên hình dạng tensor |
| Tỉa có cấu trúc | Xếp hạng bộ lọc theo chuẩn L1, dựng lại mô hình với số kênh nhỏ hơn, sao chép trọng số của các bộ lọc được giữ, rồi tinh chỉnh 20 epoch |

### 4.7.1. Tỉa không cấu trúc không thay đổi bất kỳ chỉ số tài nguyên nào

| Tỉ lệ tỉa | Độ thưa đạt được | Số tham số | Kích thước tệp | Vùng nhớ tensor |
|---|---|---|---|---|
| 0,30 | 0,30 | 33.953 | 46,13 KB | 85,66 KB |
| 0,50 | 0,50 | 33.953 | 46,13 KB | 85,66 KB |
| 0,70 | 0,70 | 33.953 | 46,13 KB | 85,66 KB |
| 0,85 | 0,85 | 33.953 | 46,13 KB | 85,66 KB |
| *Mô hình gốc* | *0* | *33.953* | *46,13 KB* | *85,66 KB* |

Bốn tỉ lệ tỉa khác nhau, từ 30 % đến 85 % trọng số bị đưa về 0, cho **ba chỉ số tài nguyên giống hệt mô hình gốc đến từng chữ số**. Đây không phải mức giảm nhỏ mà là **không giảm gì cả**.

Nguyên nhân nằm ở cơ chế lưu trữ và tính toán: các trọng số bằng 0 vẫn được lưu như số 0 trong tensor dày và vẫn tham gia phép nhân. Thư viện suy luận trên vi điều khiển không có nhân tính toán cho ma trận thưa nên không khai thác được cấu trúc thưa này.

**Kiểm chứng lại trên đầy đủ 23 vòng LOSO.** Tỉ lệ 0,70 đã được chạy lại trên toàn bộ 23 vòng để loại trừ khả năng kết quả chỉ đúng với một tập con nhỏ. Ba chỉ số tài nguyên vẫn giữ nguyên: 33.953 tham số, 46,13 KB kích thước tệp, 85,66 KB vùng nhớ tensor — trùng khít mô hình gốc đến từng chữ số, dù 70 % trọng số đã bị đưa về 0.

**Phần tài nguyên tĩnh của H3 được xác nhận** ở cả bốn tỉ lệ tỉa và ở lần chạy lại 23 vòng, không có ngoại lệ.

**Đo trên ESP32-S3 (15/11).** Mô hình B1 tỉa không cấu trúc ở tỉ lệ 0,7 được xuất bằng `export_pruned.py` (cùng cách huấn luyện với `export_models.py`) và nạp lên `fall_bench`, cùng cấu hình với mục 4.9.1:

| | B1 gốc | B1 tỉa không cấu trúc 0,7 |
|---|---|---|
| Trọng số bằng 0 | ≈ 0 % | 70,0 % |
| Kích thước tệp | 47.240 byte | **47.240 byte** |
| Vùng nhớ tensor đo thật | 28,84 KB | **28,84 KB** |
| Độ trễ đo thật | 8.537 µs | **8.554,9 µs** (+0,2 %) |
| Golden vectors | 8/8 | 8/8 |

Mức chênh độ trễ 0,2 % nhỏ hơn độ tản mát của chính phép đo (1,3 % giữa lần nhanh nhất và chậm nhất), tức hai mô hình chạy nhanh như nhau. **H3 được xác nhận đầy đủ cả ba vế** — tham số, bộ nhớ và thời gian chạy — bằng số đo trên thiết bị: đưa 70 % trọng số về 0 không đem lại lợi ích tài nguyên nào, vì thư viện nhân tính toán dùng tensor dày và vẫn nhân đủ mọi phần tử, kể cả phần tử bằng 0. *(Nhật ký: `results/esp32_measurements/tia07_khongcautruc_espnn.txt`.)*

### 4.7.2. Ở mức nén cao, tỉa không cấu trúc còn gây hại

| Tỉ lệ tỉa | Δ độ nhạy | Δ F1 | Precision |
|---|---|---|---|
| 0,30 | −0,0221 | +0,0088 | 0,891 |
| 0,50 | −0,0088 | +0,0063 | 0,873 |
| 0,70 | 0,0000 | +0,0109 | 0,865 |
| **0,85** | +0,0088 | **−0,0396** | **0,802** |
| 0,70 — 23 vòng | +0,0057 | +0,0131 | 0,884 |

*Các dòng 3 vòng so với mô hình gốc của cùng lần chạy. Dòng cuối là lần chạy lại 23 vòng (gốc: độ nhạy 0,9722, F1 0,9150, precision 0,8659).*

Ở ba tỉ lệ đầu, chất lượng gần như không đổi — chênh lệch nằm trong phạm vi nhiễu của 3 vòng lặp; lần chạy 23 vòng ở tỉ lệ 0,70 thậm chí cho F1 nhỉnh hơn mô hình gốc. Nhưng ở tỉ lệ 0,85, chỉ số F1 giảm 3,96 điểm phần trăm do precision tụt từ 0,880 xuống 0,802.

Kết luận về H3 vì vậy có thể bổ sung: tỉa không cấu trúc trên vi điều khiển **không thu được lợi ích tài nguyên nào**, và khi ép tới mức nén cao còn có dấu hiệu làm giảm chất lượng. Vế sau chỉ dựa trên một điểm dữ liệu (tỉ lệ 0,85, 3 vòng), nên trong bản thảo phải trình bày là dấu hiệu, không phải kết luận.

### 4.7.3. Tỉa có cấu trúc: đường cong đánh đổi

**Tài nguyên** (tất định, không phụ thuộc số vòng lặp; mô hình gốc: 33.953 tham số, 46,13 KB tệp, 85,66 KB vùng nhớ ước lượng):

| Tỉ lệ tỉa | Số tham số | Kích thước tệp | Vùng nhớ tensor (ước lượng) |
|---|---|---|---|
| 0,30 | 17.358 (51,1 %) | 28,96 KB (62,8 %) | 54,20 KB (63,3 %) |
| 0,50 | 9.329 (27,5 %) | 20,38 KB (44,2 %) | 36,49 KB (42,6 %) |
| 0,70 | 3.770 (11,1 %) | 14,20 KB (30,8 %) | 21,20 KB (24,7 %) |
| 0,85 | 1.310 (3,9 %) | 11,26 KB (24,4 %) | 11,39 KB (13,3 %) |

**Đo trên ESP32-S3 tại tỉ lệ 0,7 (15/11).** Mô hình còn [10, 19, 19] bộ lọc, 3.770 tham số, **108.265 phép nhân cộng** (tính từ cấu trúc, theo cùng cách đếm với mục 4.9.5).

| | B1 gốc | B1 tỉa có cấu trúc 0,7 | Giảm |
|---|---|---|---|
| Số tham số | 33.953 | 3.770 | 9,01 lần |
| Số phép nhân cộng | 1.074.080 | 108.265 | 9,92 lần |
| Kích thước tệp | 47.240 byte | 14.536 byte | 3,25 lần |
| Vùng nhớ tensor đo thật | 28,84 KB | **6,15 KB** | 4,69 lần |
| Độ trễ đo thật | 8.537 µs | **2.485 µs** | **3,44 lần** |
| Golden vectors | 8/8 | 8/8 | — |

Tỉa theo bộ lọc tạo ra **mức giảm thật** trên thiết bị, đúng như vế thứ hai của H3. Nhưng mức giảm độ trễ (3,44 lần) chỉ bằng khoảng một phần ba mức giảm số phép tính (9,92 lần), dù hai mô hình cùng họ tích chập thường. Đây là bằng chứng mới cho RQ4, phân tích ở mục 4.9.5. *(Nhật ký: `results/esp32_measurements/tia07_cocautruc_espnn.txt`.)*

**Chất lượng**, so với mô hình gốc **huấn luyện trong cùng lần chạy**. Mỗi tỉ lệ là một lần chạy riêng có mô hình gốc riêng, và mô hình gốc dao động đáng kể giữa các lần chạy (độ nhạy 0,947–0,951 trên 3 vòng, 0,972 trên 23 vòng), nên chỉ so sánh trong cùng dòng mới có nghĩa.

| Tỉ lệ tỉa | Số vòng | Độ nhạy (tỉa / gốc) | Precision (tỉa / gốc) | F1 (tỉa / gốc) | Độ nhạy sự kiện (tỉa / gốc) |
|---|---|---|---|---|---|
| 0,30 | 3 | 0,943 / 0,951 | 0,830 / 0,855 | 0,881 / 0,900 | 0,991 / 0,987 |
| 0,50 | 3 | 0,938 / 0,947 | 0,810 / 0,855 | 0,868 / 0,898 | 0,991 / 0,991 |
| 0,70 | 3 | 0,947 / 0,947 | 0,795 / 0,845 | 0,864 / 0,893 | 0,996 / 0,996 |
| **0,70** | **23** | **0,977 / 0,972** | **0,780 / 0,866** | **0,866 / 0,915** | **0,997 / 0,995** |
| 0,85 | 3 | 0,965 / 0,947 | 0,682 / 0,880 | 0,798 / 0,911 | 0,996 / 0,987 |

*Độ nhạy sự kiện theo định nghĩa lỏng. Dòng in đậm là lần chạy lại tỉ lệ 0,70 trên đầy đủ 23 vòng LOSO.*

**Đối chiếu 3 vòng và 23 vòng tại tỉ lệ 0,70.**

| Chỉ số | 3 vòng | 23 vòng | Mô hình gốc (23 vòng) |
|---|---|---|---|
| Độ nhạy | 0,947 | **0,977** | 0,972 |
| Độ nhạy mức sự kiện | 0,996 | **0,997** | 0,995 |
| Precision | 0,795 | 0,780 | 0,866 |
| F1 | 0,864 | 0,866 | 0,915 |
| Chênh lệch F1 so với gốc | −2,88 điểm | **−4,88 điểm** | — |

Khi tăng số vòng lặp, xu hướng giữ nguyên nhưng biên độ rõ hơn. Độ nhạy của mô hình sau khi tỉa **vượt mô hình gốc** (0,977 so với 0,972), và độ nhạy mức sự kiện cũng vậy (0,997 so với 0,995). Đổi lại, precision tụt sâu hơn so với kết quả 3 vòng, khiến mức giảm F1 nới rộng từ 2,88 lên 4,88 điểm phần trăm.

Kết luận định tính ở mục 4.7.4 được củng cố bằng dữ liệu đầy đủ: tỉa theo bộ lọc **giữ nguyên độ nhạy nhưng làm giảm độ chính xác dương tính**, chứ không phải kém đi đồng đều ở mọi chỉ số.

### 4.7.4. Độ nhạy không suy giảm, nhưng độ chính xác dương tính thì có

Đây là phát hiện chính của mục này, và nó ngược với kỳ vọng thông thường rằng nén mô hình sẽ làm giảm khả năng phát hiện.

So với mô hình gốc cùng lần chạy, độ nhạy mức cửa sổ thay đổi trong khoảng −0,9 đến +1,8 điểm phần trăm: giảm nhẹ ở 0,30 và 0,50, không đổi ở 0,70, tăng ở 0,85. Trên 3 vòng chỉ có 227 cửa sổ dương, nên 1 điểm phần trăm tương đương khoảng 2 cửa sổ và mức tăng lớn nhất 1,8 điểm chỉ khoảng 4 cửa sổ. Kết luận đúng vì vậy là **độ nhạy không suy giảm một cách có hệ thống**, chứ không phải độ nhạy tăng theo mức nén. Độ nhạy mức sự kiện cũng vậy: chênh lệch so với mô hình gốc không vượt 0,9 điểm, không lớn hơn mức dao động của chính mô hình gốc (0,987–0,996 trên 3 vòng).

Đại lượng suy giảm **có hệ thống** là độ chính xác dương tính. So với mô hình gốc cùng lần chạy, mức giảm tăng dần theo tỉ lệ tỉa: 2,5 điểm ở 0,30; 4,5 điểm ở 0,50; 5,0 điểm ở 0,70 (8,6 điểm khi chạy đủ 23 vòng); rồi 19,8 điểm ở 0,85.

**Cách giải thích.** Mô hình càng nhỏ thì khả năng phân biệt các trường hợp tinh vi càng giảm, nên nó có xu hướng phản ứng rộng hơn: giữ được độ nhạy nhưng báo động nhiều hơn trên các hoạt động gây nhầm. Quy luật này lặp lại đúng những gì đã quan sát khi so sánh B1 với B2 ở mục 4.2.3, nơi mô hình nhỏ hơn 14 lần cũng cho độ nhạy cao hơn và precision thấp hơn. Tính cả bốn mức tỉa và phép so sánh B1–B2, đã có năm quan sát cùng chỉ về một hướng. Lưu ý các quan sát này dùng chung một hạt giống ngẫu nhiên và phần lớn chỉ trên 3 vòng, nên đây là xu hướng nhất quán chứ chưa phải kết luận thống kê.

### 4.7.5. Mô hình B1 dư thừa năng lực đối với bài toán

Việc cắt bỏ 70 % số bộ lọc mà độ nhạy vẫn giữ nguyên (0,947 so với 0,947 trên 3 vòng; 0,977 so với 0,972 trên 23 vòng), và cắt tới 85 % mà độ nhạy không giảm, cho thấy phần lớn năng lực biểu diễn của B1 không được bài toán này sử dụng đến. Ở tỉ lệ 0,85, mô hình chỉ còn 1.310 tham số — nhỏ hơn cả B2 vốn có 2.369 tham số — mà vẫn hoạt động tốt về mặt phát hiện.

**So với một mô hình nhỏ thiết kế từ đầu.** Đối chiếu mô hình tỉa 0,70 (3.770 tham số) với B2 (2.369 tham số), cùng lượng tử hóa số nguyên, cùng 23 vòng:

| | Tỉa có cấu trúc 0,70 | B2 (`full_int8`, mục 4.6.2) |
|---|---|---|
| Số tham số | 3.770 | 2.369 |
| Độ nhạy mức cửa sổ | 0,977 | 0,984 |
| Precision | **0,780** | 0,703 |
| F1 | **0,866** | 0,819 |
| Vùng nhớ tensor ước lượng | 21,20 KB | 23,51 KB |
| Vùng nhớ tensor **đo thật** | **6,15 KB** | 7,00 KB |
| Số phép nhân cộng | 108.265 | 83.232 |
| Độ trễ **đo thật** | **2.485 µs** | 3.020 µs |

Hai mô hình có độ nhạy tương đương, nhưng mô hình tỉa có precision cao hơn khoảng 8 điểm. Số đo trên thiết bị (15/11) còn nghiêng thêm về mô hình tỉa: dù nhiều hơn 59 % tham số và 30 % phép tính, nó **nhanh hơn B2 18 %** và tốn ít vùng nhớ hơn 12 %. Vì vậy **không thể kết luận** rằng thiết kế nhỏ từ đầu tốt hơn nén dần: với cùng cỡ mô hình, tỉa từ B1 cho chất lượng tốt hơn, đổi lại tốn thêm thời gian huấn luyện và tinh chỉnh. *(Bản trước kết luận ngược lại; kết luận đó không được số liệu ủng hộ. Độ nhạy sự kiện của hai mô hình chỉ có theo định nghĩa lỏng, 0,997 và 0,9965, nên chưa so được precision mức sự kiện. Mô hình nạp lên thiết bị huấn luyện một lần trên toàn nhóm SA như mục 4.9.1; các chỉ số chất lượng trong bảng lấy từ LOSO.)*

### 4.7.6. Chênh lệch giữa mức giảm tham số và mức giảm tệp

| Tỉ lệ tỉa | Tham số giảm còn | Tệp giảm còn | Vùng nhớ giảm còn |
|---|---|---|---|
| 0,30 | 51,1 % | 62,8 % | 63,3 % |
| 0,50 | 27,5 % | 44,2 % | 42,6 % |
| 0,70 | 11,1 % | 30,8 % | 24,7 % |
| 0,85 | 3,9 % | 24,4 % | 13,3 % |

Mức giảm kích thước tệp luôn thấp hơn mức giảm tham số, và khoảng cách nới rộng khi nén mạnh: ở tỉ lệ 0,85, tham số còn 3,9 % nhưng tệp vẫn còn 24,4 %.

Nguyên nhân chính là chi phí định dạng đã phân tích ở mục 4.6.6 — phần mô tả cấu trúc trong tệp gần như không đổi theo kích thước mô hình. Ở tỉ lệ 0,85, tệp 11,26 KB gần như hoàn toàn là chi phí định dạng.

Vùng nhớ tensor giảm chậm hơn số tham số ở mọi tỉ lệ (13,3 % so với 3,9 % ở tỉ lệ 0,85), nhưng **nhanh hơn kích thước tệp** từ tỉ lệ 0,50 trở lên (13,3 % so với 24,4 % ở tỉ lệ 0,85). Với mô hình nhỏ, kích thước tệp vì vậy là chỉ số kém nhạy nhất để đánh giá hiệu quả nén, như đã thấy ở mục 4.6.6.

### 4.7.7. Một hướng thiết kế phát sinh từ kết quả

Cấu hình tỉa 0,85 có đặc tính rất phù hợp với vai trò **tầng lọc** trong kiến trúc suy luận phân tầng: độ nhạy cao nhất trong bốn tỉ lệ chạy 3 vòng (0,965), độ chính xác dương tính thấp (0,682), và chỉ chiếm 11,39 KB vùng nhớ tensor.

Đối chiếu với bộ phát hiện ngưỡng hiện đang giữ vai trò này:

| Ứng viên tầng lọc | Độ nhạy | Độ đặc hiệu | Chi phí |
|---|---|---|---|
| Ngưỡng trên gia tốc tổng hợp | 0,919 | 0,888 | Gần bằng không |
| Mô hình B1 tỉa 0,85 | **0,965** | **0,986** | 11,39 KB vùng nhớ |

Mô hình tỉa vừa nhạy hơn vừa lọc tốt hơn đáng kể. Với độ đặc hiệu 0,986 thay vì 0,888, tỉ lệ cửa sổ âm lọt qua tầng lọc giảm từ 11,2 % xuống 1,4 %, tức khoảng tám lần. Cái giá là chi phí tính toán của tầng lọc không còn xấp xỉ bằng không. *(Hai dòng của bảng đến từ hai thí nghiệm khác nhau: B0 23 vòng và tỉa 3 vòng.)*

**Đã thực hiện ở mục 4.8** với một biến thể: thay vì B1 tỉa 0,85, tầng lọc mạng nơ-ron được chọn là một DS-CNN nhỏ 801 tham số, huấn luyện trực tiếp, vì rẻ hơn về số tham số (801 so với 1.310) và không cần qua bước tỉa. Kết quả trên thiết bị ở mục 4.9.7 cho thấy dự đoán "chi phí tầng lọc không còn xấp xỉ bằng không" trở thành yếu tố chi phối.

### 4.7.8. Lưu ý về phạm vi kết luận

Khảo sát toàn dải bốn tỉ lệ tỉa chạy trên 3 vòng LOSO đầu tiên để tiết kiệm thời gian tính toán. Tỉ lệ 0,7 — được chọn làm cấu hình đại diện — **đã được chạy lại trên đầy đủ 23 vòng** và kết quả trình bày ở mục 4.7.3.

**Vì sao chọn 0,7.** Trên phép quét bốn tỉ lệ (mục 4.7.3), 0,7 là tỉ lệ cao nhất trước khi độ chính xác dương tính sụt mạnh: so với mô hình gốc cùng lần chạy, precision giảm 5,0 điểm ở 0,7 nhưng giảm 19,8 điểm ở 0,85, trong khi số tham số chỉ bớt thêm từ 11 % xuống 4 %. Đây là điểm gãy của đường cong đánh đổi. *Lưu ý phương pháp:* việc chọn dựa trên kết quả LOSO 3 vòng, tức trên tập kiểm tra; mức thiên lệch nhỏ vì chỉ chọn trong bốn giá trị cách đều, và lựa chọn chỉ quyết định cấu hình nào được khảo sát sâu hơn chứ không dùng để báo cáo con số tốt nhất. Với tỉa không cấu trúc, kết quả tài nguyên giống nhau ở mọi tỉ lệ nên lựa chọn không ảnh hưởng tới kết luận H3.

**Đã xuất để nạp lên thiết bị (15/11)** bằng `export_pruned.py`, huấn luyện giống `export_models.py`: mô hình tỉa không cấu trúc có 33.953 tham số, 70,0 % trọng số bằng 0, tệp **47.240 byte — trùng từng byte với `tang2_b1.tflite`**; mô hình tỉa có cấu trúc còn [10, 19, 19] bộ lọc, 3.770 tham số, tệp 14,20 KB. Số đo trên ESP32-S3 nằm ở mục 4.7.1 (không cấu trúc) và 4.7.3 (có cấu trúc).

Cần phân biệt hai loại kết luận:

- **Kết luận về tài nguyên** (số tham số, kích thước tệp, vùng nhớ tensor) mang tính tất định, không phụ thuộc vào việc chọn vòng lặp nào. Các con số này dùng trực tiếp được ở mọi tỉ lệ.
- **Kết luận về chất lượng** (độ nhạy, precision, F1) chịu ảnh hưởng của số vòng lặp. Đối chiếu giữa 3 vòng và 23 vòng tại tỉ lệ 0,7 cho thấy xu hướng giữ nguyên nhưng mức suy giảm F1 rõ hơn khi chạy đầy đủ: 4,88 điểm thay vì 2,88 điểm. Với ba tỉ lệ còn lại, các con số chất lượng nên được xem là chỉ báo xu hướng chứ không phải giá trị chính thức.

Hai điểm khác chưa khảo sát:

- Số bộ lọc giữ lại được chọn theo cùng một tỉ lệ cho mọi tầng. Việc phân bổ tỉ lệ tỉa khác nhau cho từng tầng chưa được thử.
- Toàn bộ thí nghiệm dùng một hạt giống ngẫu nhiên duy nhất. Chạy lại với nhiều hạt giống sẽ cho ước lượng độ ổn định tốt hơn.

*(Dữ liệu: `results/prune_r0.3_f3_s42.csv`, `results/prune_r0.5_f3_s42.csv`, `results/prune_r0.7_f3_s42.csv`, `results/prune_r0.85_f3_s42.csv`, `results/prune_r0.7_f23_s42.csv`)*

## 4.8. Kết quả kiến trúc suy luận phân tầng

Đây là mục kiểm chứng hai giả thuyết H1 và H2, tức phần đóng góp chính của khóa luận.

### 4.8.1. Thiết kế thí nghiệm

Tầng 2 trong mọi cấu hình là mô hình B1 đã lượng tử hóa số nguyên 8 bit. Ba phương án tầng lọc được so sánh:

| Tầng 1 | Số phép nhân cộng | Vùng nhớ tensor — ước lượng | Vùng nhớ tensor — đo thật |
|---|---|---|---|
| Ngưỡng trên đỉnh gia tốc tổng hợp | 300 | không đáng kể | không cần mô hình |
| DS-CNN nhỏ (8, 16, 16 bộ lọc) | 28.816 | 12,4 KB | 4,78 KB |
| DS-CNN (B2: 16, 32, 32 bộ lọc) | 83.232 | 23,5 KB | 7,00 KB |
| *Tầng 2 — B1 để đối chiếu* | *1.074.080* | *85,7 KB* | *28,84 KB* |

*Số phép nhân cộng của hai mô hình tách kênh đã được tính lại sau khi sửa lỗi bỏ sót lớp `SeparableConv1D` (xem đầu chương). Cách tính, ví dụ với tầng lọc: lớp tích chập đầu 100 × 5 × 3 × 8 = 12.000; lớp tách kênh thứ nhất 50 × (5 × 8 + 8 × 16) = 8.400; lớp tách kênh thứ hai 25 × (5 × 16 + 16 × 16) = 8.400; lớp kết nối đầy đủ 16.*

Thí nghiệm có hai giai đoạn. **Giai đoạn khảo sát** chạy 3 vòng LOSO, quét điểm làm việc của tầng 1 qua 60–96 giá trị và chọn điểm tốt nhất trên tập kiểm tra; giai đoạn này sinh ra kết quả ở mục 4.8.2 và mục 4.8.11. **Giai đoạn chính thức** chạy 23 vòng, chọn điểm làm việc trên tập kiểm định theo sáu mức mục tiêu định trước (mục 4.8.3); mọi kết quả từ mục 4.8.5 trở đi thuộc giai đoạn này. Tại mỗi điểm làm việc, ba đại lượng được ghi nhận: tỉ lệ kích hoạt tầng 2, độ nhạy của riêng tầng 1, và độ nhạy của toàn hệ thống.

Chi phí trung bình được tính theo công thức:

> chi phí = (chi phí tầng 1) + (chi phí tầng 2) × (tỉ lệ kích hoạt)

Đơn vị là số phép nhân cộng, dùng để so sánh tương đối. Con số tuyệt đối về độ trễ và năng lượng được đo trên thiết bị và trình bày ở mục 4.9.

> **Cảnh báo về đơn vị đo.** Kết quả ở mục 4.9.5 cho thấy số phép nhân cộng **không** dự đoán được độ trễ khi so sánh giữa hai họ kiến trúc khác nhau, với sai lệch khoảng 7,9 lần. Mọi tỉ lệ chi phí trong mục 4.8 do đó chỉ có giá trị so sánh giữa các điểm làm việc của **cùng một phương án tầng 1**, không dùng để so sánh giữa các phương án tầng 1 khác nhau hoặc để kết luận về mức tiết kiệm tuyệt đối.

### 4.8.2. Hai cách huấn luyện tầng 2 và ảnh hưởng quyết định của lựa chọn này

Vì tầng 2 chỉ nhận được những cửa sổ đã lọt qua tầng 1, giả thiết ban đầu là nên huấn luyện tầng 2 trên đúng phân bố đó. Thí nghiệm đối chứng cho thấy giả thiết này **sai**, và sai với mức rất lớn.

| Tầng 1 | Kích hoạt (đã lọc / toàn bộ) | Độ nhạy — tầng 2 huấn luyện trên dữ liệu đã lọc | Độ nhạy — tầng 2 huấn luyện trên toàn bộ dữ liệu | Chênh lệch |
|---|---|---|---|---|
| Ngưỡng | 24,0 % / 24,0 % | 0,916 | **0,938** | +2,2 điểm |
| DS-CNN nhỏ | 4,4 % / 4,9 % | 0,732 | **0,960** | **+22,9 điểm** |
| DS-CNN (B2) | 4,8 % / 4,3 % | 0,779 | **0,960** | **+18,1 điểm** |

*Nguồn: giai đoạn khảo sát, 3 vòng LOSO, độ nhạy mức cửa sổ. Điểm làm việc chọn trên tập kiểm tra theo phương pháp cũ (xem mục 4.8.3), nên hai cột không cùng điểm làm việc tầng 1. Mức chênh 18–23 điểm lớn hơn nhiều so với độ lệch do cách chọn điểm (dưới 1 điểm, mục 4.8.3), nên kết luận định tính không bị ảnh hưởng. Riêng với tầng lọc DS-CNN nhỏ, độ nhạy tầng 1 ở cột "đã lọc" là 0,956 — tức tầng 2 huấn luyện trên dữ liệu đã lọc tự làm mất 22 điểm so với cận trên của nó.*

**Nguyên nhân.** Thống kê lượng dữ liệu còn lại sau khi lọc tại điểm hiệu chuẩn gợi ý nguyên nhân chính:

| Tầng 1 | Cửa sổ còn lại | Tỉ lệ | Mẫu dương còn lại |
|---|---|---|---|
| Ngưỡng | 9.010 | 19,3 % | 1.429 |
| DS-CNN nhỏ | 2.335 | 5,0 % | 1.448 |
| DS-CNN (B2) | 2.015 | 4,3 % | 1.450 |
| *Toàn bộ* | *46.624* | *100 %* | *1.450* |

Mô hình B1 có 33.953 tham số. Khi tầng 1 là mạng nơ-ron, tập huấn luyện của tầng 2 chỉ còn khoảng 2.000 cửa sổ, tức tỉ lệ tham số trên mẫu vào khoảng 15 trên 1. Quá khớp là hệ quả gần như không tránh khỏi. Đồng thời phân bố lớp cũng bị đảo: sau khi lọc, mẫu dương chiếm khoảng 62–72 % tập huấn luyện thay vì 3 %, nên tầng 2 học trên một bài toán khác hẳn bài toán gốc. Thí nghiệm hiện có không tách riêng được hai nguyên nhân này. Bộ lọc ngưỡng giữ lại nhiều dữ liệu hơn gấp bốn lần và tỉ lệ dương chỉ khoảng 16 %, nên chịu ảnh hưởng nhẹ hơn nhiều.

**Kết luận thiết kế.** Tầng 2 phải được huấn luyện trên toàn bộ dữ liệu, không phải trên phân bố đã lọc. Đây là kết luận trái với trực giác ban đầu và là một trong những phát hiện đáng chú ý của khóa luận. Toàn bộ kết quả trình bày tiếp theo dùng cách huấn luyện này.

### 4.8.3. Sửa chữa phương pháp: chọn điểm làm việc trên tập kiểm định

Thiết kế thí nghiệm ban đầu có một sai sót về phương pháp được phát hiện qua phản biện của giảng viên hướng dẫn. Điểm làm việc của tầng lọc được quét trên tập kiểm tra, sau đó điểm cho kết quả tốt nhất cũng được chọn dựa trên chính kết quả đó. Đây là hình thức chọn siêu tham số trên tập kiểm tra, dẫn tới đánh giá lạc quan — cùng loại lỗi mà giao thức chia dữ liệu đã cẩn thận tránh ở mọi khâu khác.

**Cách khắc phục.** Điểm làm việc không còn được định nghĩa bằng một giá trị ngưỡng cụ thể, mà bằng một **tiêu chí đo trên tập kiểm định**: ngưỡng cao nhất mà tại đó tầng lọc vẫn đạt mức độ nhạy mục tiêu trên dữ liệu kiểm định. Sáu mức mục tiêu được khóa trước khi nhìn vào tập kiểm tra: 0,900 / 0,950 / 0,980 / 0,990 / 0,999 / 0,9999. Ngưỡng cụ thể do đó khác nhau giữa các vòng lặp, nhưng tiêu chí sinh ra nó thì cố định và độc lập với tập kiểm tra.

Kết quả của toàn bộ sáu mức đều được báo cáo, thay vì chỉ nêu một điểm được chọn có lợi.

**Mức độ lạc quan của cách làm cũ.** Đối chiếu tại tỉ lệ kích hoạt tương đương:

| | Cách cũ (chọn trên test) | Cách mới (chọn trên kiểm định) |
|---|---|---|
| Tỉ lệ kích hoạt | 4,9 % | 4,8 % |
| Độ nhạy mức cửa sổ | 0,9694 | 0,9636 |
| Độ nhạy mức sự kiện | 0,9919 | 0,9832 |

Chênh lệch khoảng 0,6–0,9 điểm phần trăm. Mức lạc quan không lớn, nhưng vẫn là sai lệch có hệ thống và đã được loại bỏ. Toàn bộ số liệu từ mục này trở đi dùng cách mới.

> **Lưu ý khi so sánh (đã xác minh 14/11).** Lần chạy cũ (`run_cascade.py`, nhật ký `results/logs/1_phantang_dscnn_nho.log`) tính mức sự kiện bằng hàm `event_metrics`, tức **định nghĩa lỏng**; tệp kết quả của nó không có cột độ chính xác sự kiện và cảnh báo sai. Chênh lệch 0,87 điểm ở mức sự kiện vì vậy gộp hai thay đổi: đổi định nghĩa (khoảng 0,35 điểm, ước theo B1 ở mục 4.2.1) và đổi cách chọn điểm (khoảng 0,5 điểm). Bằng chứng sạch cho kết luận của mục này là **chênh lệch mức cửa sổ 0,58 điểm**, vì độ nhạy cửa sổ không phụ thuộc định nghĩa sự kiện.

### 4.8.4. Định nghĩa chặt hơn cho đánh giá mức sự kiện

Định nghĩa ban đầu coi một lần thử là phát hiện được nếu có bất kỳ cửa sổ nào được dự đoán dương. Định nghĩa này quá lỏng: một cảnh báo phát ra cách thời điểm va chạm vài giây vẫn được tính là đúng, trong khi trên thực tế đó là cảnh báo sai.

Định nghĩa được siết lại theo ba quy tắc:

- **Ràng buộc vị trí.** Một sự kiện chỉ được coi là phát hiện nếu có ít nhất một cửa sổ dương mà tâm nằm trong khoảng ±1,0 giây quanh vùng sự kiện thật. Cảnh báo nằm ngoài khoảng này được tính là cảnh báo sai, không phải phát hiện đúng.
- **Thời gian trơ.** Các cảnh báo sai cách nhau dưới 5 giây được gộp thành một, mô phỏng đúng cách thiết bị thật hoạt động: sau khi phát cảnh báo, hệ thống không phát tiếp ngay.
- **Độ chính xác mức sự kiện.** Bổ sung chỉ số này bên cạnh độ nhạy, tính theo số sự kiện phát hiện đúng trên tổng số lần cảnh báo.

Từ ba quy tắc trên, chỉ số **số cảnh báo sai trên mỗi giờ ghi hình** được tính trực tiếp từ tổng thời lượng dữ liệu kiểm tra, không cần giả định về cơ cấu sinh hoạt một ngày.

### 4.8.5. Kết quả trên 23 vòng LOSO

Tầng lọc là DS-CNN nhỏ (801 tham số), tầng phân loại là B1 lượng tử hóa số nguyên 8 bit, huấn luyện trên toàn bộ dữ liệu theo kết luận ở mục 4.8.2.

| Mục tiêu độ nhạy tầng 1 (trên kiểm định) | Tỉ lệ kích hoạt | Độ nhạy tầng 1 (test) | Độ nhạy cửa sổ | **Độ nhạy sự kiện** | Độ chính xác sự kiện | Cảnh báo sai/giờ | Giảm chi phí |
|---|---|---|---|---|---|---|---|
| 0,900 | 3,6 % | 0,9017 | 0,8903 | 0,9188 | 0,9908 | 0,90 | 15,82× |
| 0,950 | 4,1 % | 0,9557 | 0,9443 | 0,9687 | 0,9892 | 1,14 | 14,70× |
| **0,980** | **4,8 %** | **0,9800** | **0,9636** | **0,9832** | **0,9859** | **1,49** | **13,43×** |
| 0,990 | 6,3 % | 0,9863 | 0,9670 | 0,9867 | 0,9842 | 1,67 | 11,16× |
| 0,999 | 41,1 % | 0,9971 | 0,9734 | 0,9913 | 0,9837 | 1,73 | 2,28× |
| 0,9999 | 41,9 % | 0,9983 | 0,9734 | 0,9913 | 0,9837 | 1,73 | 2,24× |

*Dòng in đậm là cấu hình được chọn làm điểm làm việc chính, lý do trình bày ở mục 4.8.6. Cột "Giảm chi phí" tính theo số phép nhân cộng đã sửa (tầng lọc 28.816); tệp `cascade_v2_*.csv` hiện vẫn lưu cột `cost_avg` theo số cũ, thấp hơn đúng 16.800 phép tính ở mọi dòng của tầng lọc DS-CNN.*

### 4.8.6. Điểm gãy của đường đánh đổi

Số liệu cho thấy một điểm gãy rõ rệt nằm giữa mức mục tiêu 0,990 và 0,999:

| | Mục tiêu 0,990 | Mục tiêu 0,999 | Thay đổi |
|---|---|---|---|
| Tỉ lệ kích hoạt | 6,3 % | 41,1 % | **tăng 6,6 lần** |
| Độ nhạy sự kiện | 0,9867 | 0,9913 | tăng 0,46 điểm |
| Mức giảm chi phí | 11,16× | 2,28× | **sụt 4,9 lần** |

Nới lỏng tầng lọc qua ngưỡng này khiến số cửa sổ phải chạy tầng phân loại tăng hơn sáu lần, trong khi độ nhạy chỉ nhích thêm chưa tới nửa điểm phần trăm. Lợi thế về chi phí của kiến trúc phân tầng gần như biến mất.

Đáng chú ý hơn, so sánh hai mức 0,999 và 0,9999 cho thấy hiện tượng **bão hòa hoàn toàn**: độ nhạy tầng 1 tăng từ 0,9971 lên 0,9983 nhưng độ nhạy hệ thống và mọi chỉ số mức sự kiện **đứng yên không đổi**. Những cửa sổ lọt thêm qua tầng lọc đều bị tầng phân loại loại bỏ.

**Bổ sung cho giả thuyết H2.** H2 phát biểu rằng độ nhạy tầng 1 là cận trên của độ nhạy hệ thống. Kết quả này cho thấy cận trên đó chỉ thực sự ràng buộc trong một khoảng nhất định. Vượt qua điểm bão hòa, nút thắt chuyển từ tầng lọc sang tầng phân loại, và việc nới lỏng tầng lọc chỉ làm tăng chi phí mà không mang lại lợi ích nào.

**Tiêu chí chọn điểm làm việc chính.** Mức mục tiêu 0,980 được chọn theo **chi phí biên** — số phép nhân cộng phải trả thêm cho mỗi điểm phần trăm độ nhạy sự kiện:

| Bước chuyển | Chi phí tăng thêm | Độ nhạy sự kiện tăng thêm | Chi phí cho mỗi điểm |
|---|---|---|---|
| 0,950 → 0,980 | 6.923 | 1,45 điểm | khoảng 4.800 |
| 0,980 → 0,990 | 16.238 | 0,35 điểm | khoảng 46.400 |
| 0,990 → 0,999 | 374.561 | 0,46 điểm | khoảng 814.000 |

Từ 0,980 trở lên, mỗi điểm độ nhạy đắt gần gấp 10 lần bước trước, rồi gấp khoảng 18 lần ở bước tiếp theo. *(Ba cột chi phí là hiệu số giữa hai mức nên không bị ảnh hưởng bởi lỗi đếm số phép tính của tầng lọc.)* Mức 0,980 là điểm cuối cùng mà độ nhạy còn "rẻ". So với mức 0,990, nó có chi phí trung bình thấp hơn 17 % (79.973 so với 96.212 phép nhân cộng) mà chỉ mất 0,35 điểm độ nhạy.

*Lưu ý: bảng dùng số phép nhân cộng vì so sánh trong cùng một phương án tầng lọc, phạm vi mà mục 4.8.1 cho phép. Quy đổi sang độ trễ đo thật không đổi thứ tự.*

### 4.8.7. Kiểm chứng giả thuyết H2

H2 phát biểu rằng độ nhạy toàn hệ thống bị chặn trên bởi độ nhạy của tầng lọc, vì cửa sổ đã bị tầng 1 loại thì tầng 2 không còn cơ hội xem xét.

Để kiểm chứng, toàn dải điểm làm việc được quét trên tập kiểm tra. Việc quét trên tập kiểm tra ở đây **không gây thiên lệch**, vì H2 là một tính chất cấu trúc chứ không phải một tham số cần chọn: mục đích là xác minh quan hệ bất đẳng thức luôn đúng, không phải tìm điểm tốt nhất.

| Phương án tầng 1 | Số điểm làm việc khảo sát | Số điểm vi phạm |
|---|---|---|
| DS-CNN nhỏ | 40 mức × 23 vòng = 920 | **0** |
| Ngưỡng | 60 mức × 23 vòng = 1.380 | **0** |
| *(giai đoạn khảo sát 3 vòng, ba phương án)* | *216* | ***0*** |

Không có bất kỳ điểm nào trong toàn bộ khảo sát mà độ nhạy hệ thống vượt độ nhạy tầng 1. **Phần thứ nhất của H2 được xác nhận.**

**Cần nói rõ khi bảo vệ.** Ở mức cửa sổ, bất đẳng thức này đúng **theo cấu trúc**: một cửa sổ chỉ được hệ thống báo dương khi cả hai tầng cùng báo dương, nên tập dương của hệ thống luôn là tập con của tập dương tầng 1. Việc đếm được 0 vi phạm vì vậy chủ yếu chứng minh **cài đặt đúng**, không phải một phát hiện thực nghiệm. Nếu hội đồng hỏi "tại sao cần kiểm chứng điều hiển nhiên", câu trả lời là: đây là phép kiểm tra tính đúng của mã nguồn, còn phần có giá trị thực nghiệm của H2 là **vế thứ hai** — xác định vùng điểm làm việc mà chi phí giảm nhanh trong khi độ nhạy gần như giữ nguyên. Vế này được trả lời ở mục 4.8.6: vùng đó nằm ở mức mục tiêu 0,95–0,99, tỉ lệ kích hoạt 4–6 %, và cận trên do tầng 1 đặt ra thôi ràng buộc từ khoảng 0,999 trở lên.

Ý nghĩa thực tiễn: khi thiết kế hệ thống phân tầng, việc chọn điểm làm việc của tầng lọc phải xuất phát từ mức độ nhạy tối thiểu mà hệ thống cần đạt. Không có cách nào bù đắp ở tầng sau cho những sự kiện đã bị tầng trước loại bỏ.

### 4.8.8. Kiểm chứng giả thuyết H1

Tại điểm làm việc chính, tức mức mục tiêu độ nhạy tầng lọc 0,980 trên tập kiểm định:

| Chỉ số | Phân tầng | B1 chạy liên tục | Chênh lệch |
|---|---|---|---|
| Tỉ lệ kích hoạt tầng phân loại | 4,76 % | 100 % | — |
| Độ nhạy mức sự kiện | 0,9832 | **0,9861** | −0,29 điểm |
| Độ chính xác mức sự kiện | **0,9859** | 0,9842 | +0,17 điểm |
| Cảnh báo sai mỗi giờ ghi hình | **1,49** | 1,67 | −0,18 |
| Chi phí theo số phép nhân cộng | 79.973 | 1.074.080 | **giảm 13,43×** |
| Độ trễ trung bình mỗi cửa sổ trên ESP32-S3 | **2.208 µs** | 8.537 µs | **giảm 3,87×** |

*Cả hai cột dùng cùng định nghĩa sự kiện chặt, cùng 23 vòng LOSO, cùng tập dữ liệu 16,67 giờ ghi hình — nên so sánh trực tiếp được. Cột "B1 chạy liên tục" là lần chạy baseline ở mục 4.2; tầng 2 của kiến trúc phân tầng là một B1 huấn luyện lại trong lần chạy phân tầng. Độ trễ 2.208 µs của phân tầng **tính từ** số đo từng tầng (1.801 + 8.537 × 0,0476), không phải đo cả chuỗi hai tầng chạy liền.*

**H1 được xác nhận ở phần độ trễ.** Kiến trúc phân tầng giảm số lần chạy tầng phân loại xuống 4,76 % và giảm độ trễ trung bình 3,87 lần, với mức suy giảm độ nhạy mức sự kiện chỉ **0,29 điểm phần trăm** — tương đương khoảng 5 sự kiện trên tổng 1.723. Đây là mức suy giảm không đáng kể theo đúng nghĩa mà giả thuyết nêu ra.

H1 còn một vế chưa kiểm chứng: "kéo theo giảm năng lượng tiêu thụ trung bình". Vế này chờ số đo INA219 (mục 4.9.10).

Đáng chú ý là hai chỉ số còn lại **tốt hơn** phương án chạy liên tục: độ chính xác mức sự kiện cao hơn 0,17 điểm và số cảnh báo sai thấp hơn 11 %. Tầng lọc loại bỏ trước phần lớn cửa sổ nhiễu, nên tầng phân loại ít có cơ hội phát cảnh báo thừa hơn.

**Điều kiện áp dụng của H1** vẫn giữ nguyên như kết luận ở mục 4.8.2: mức tiết kiệm chỉ đi kèm suy giảm chấp nhận được khi tầng phân loại được huấn luyện trên toàn bộ dữ liệu.

> **Lưu ý về đơn vị.** Mức giảm 13,43 lần tính theo số phép nhân cộng. Số đo độ trễ thực tế cho **3,87 lần**. Con số đưa vào kết luận phải là số đo trên thiết bị, phân tích ở mục 4.9.7.

### 4.8.9. Đối chiếu hai phương án tầng lọc

Cả hai chạy 23 vòng LOSO, cùng giao thức chọn điểm làm việc trên tập kiểm định, cùng định nghĩa sự kiện chặt. So sánh tại mức mục tiêu 0,980.

| Chỉ số | Tầng lọc ngưỡng | Tầng lọc DS-CNN nhỏ |
|---|---|---|
| Tham số tầng lọc | 0 | 801 |
| Chi phí tầng lọc theo số phép tính | 300 | 28.816 |
| **Độ trễ tầng lọc đo thật** | **≈ 0 µs** (chưa đo; khoảng 300 phép nhân cộng và 100 phép so sánh, ước tính dưới 0,1 ms) | 1.801 µs |
| Vùng nhớ tầng lọc | ≈ 0 KB | 4,78 KB |
| Tỉ lệ kích hoạt tầng phân loại | 17,36 % | **4,76 %** |
| Độ nhạy tầng lọc trên tập kiểm tra | 0,9639 | **0,9800** |
| **Độ nhạy mức sự kiện** | 0,9571 | **0,9832** |
| Độ chính xác mức sự kiện | **0,9919** | 0,9859 |
| **Cảnh báo sai mỗi giờ** | **0,78** | 1,49 |
| Chi phí theo số phép tính | 186.781 | **79.973** |
| Mức giảm theo số phép tính | 5,75× | **13,43×** |
| **Độ trễ trung bình đo thật** | **1.482 µs** | 2.208 µs |
| **Mức giảm theo độ trễ đo thật** | **5,76×** | 3,87× |

**Đảo chiều thứ hai do ước lượng sai.** Theo số phép nhân cộng, DS-CNN nhỏ vượt trội với 13,43 lần so với 5,75 lần. Theo độ trễ đo thật, thứ tự **đảo ngược**: ngưỡng đạt 5,76 lần còn DS-CNN chỉ 3,87 lần.

Nguyên nhân phân tích ở mục 4.9.5: chi phí thực tế của tầng lọc DS-CNN là 1.801 µs, chiếm 21,1 % chi phí tầng phân loại, trong khi số phép tính gợi ý chỉ 2,7 %. Bộ lọc ngưỡng gần như miễn phí nên dù kích hoạt gấp 3,6 lần vẫn rẻ hơn về tổng.

**Vì sao vẫn chọn DS-CNN nhỏ làm phương án chính.**

- **Độ nhạy mức sự kiện cao hơn 2,61 điểm phần trăm** (0,9832 so với 0,9571). Quy đổi sang số tuyệt đối, ngưỡng bỏ sót thêm khoảng 45 sự kiện trên tổng 1.723. Với bài toán có chi phí lỗi bất đối xứng, đây là chỉ số quyết định.
- **Chênh lệch độ trễ không có ý nghĩa thực tiễn.** Cả hai đều chiếm dưới 0,25 % thời gian CPU. Khoảng cách 726 µs mỗi giây không đáng kể.

*Bản trước có thêm một lý do: "tỉ lệ kích hoạt thấp hơn 3,6 lần có ý nghĩa với năng lượng nhiều hơn với độ trễ". Lý do này **sai** và đã bị bỏ. Năng lượng suy luận tỉ lệ với thời gian CPU bận, tức với độ trễ trung bình — mà độ trễ trung bình đã tính tỉ lệ kích hoạt vào rồi. Theo đúng lập luận đó, tầng lọc ngưỡng (1.482 µs) còn tốn ít năng lượng suy luận hơn DS-CNN nhỏ (2.208 µs). Lý do duy nhất để chọn DS-CNN nhỏ là độ nhạy.*

Đáng chú ý là ngưỡng có **độ chính xác mức sự kiện cao hơn** (0,9919 so với 0,9859) và số cảnh báo sai **chỉ bằng khoảng một nửa** (0,78 so với 1,49 mỗi giờ). Nếu ưu tiên trải nghiệm ít bị làm phiền hơn là bắt hết sự kiện, ngưỡng lại là lựa chọn tốt hơn.

**Kết luận.** Về chất lượng, DS-CNN nhỏ bắt thêm khoảng 45 sự kiện; về độ trễ và năng lượng suy luận, ngưỡng rẻ hơn. Với bài toán có chi phí lỗi bất đối xứng, DS-CNN nhỏ được chọn. Số đo năng lượng (mục 4.9.10) sẽ cho biết chênh lệch 726 µs quy ra bao nhiêu phần trăm thời lượng pin; dự báo ở mục 4.9.8 là rất nhỏ.

### 4.8.10. Bảng xếp hạng cuối cùng

Ba phương án khả thi, cùng 23 vòng LOSO, cùng định nghĩa sự kiện chặt, kèm độ trễ đo thật trên ESP32-S3.

| Phương án | Độ nhạy sự kiện | Độ chính xác sự kiện | Cảnh báo sai/giờ | Sự kiện bỏ sót | Độ trễ | Vùng nhớ |
|---|---|---|---|---|---|---|
| **B2 chạy độc lập** | **0,9925** | 0,9656 | 3,77 | **13** | 3.020 µs | **7,00 KB** |
| B1 chạy liên tục | 0,9861 | 0,9842 | 1,67 | 24 | 8.537 µs | 28,84 KB |
| **Kiến trúc phân tầng** | 0,9832 | **0,9859** | **1,49** | ~29 | **2.208 µs** | 4,78 + 28,84 KB |

*Số sự kiện bỏ sót của phân tầng là ước lượng từ độ nhạy trung bình (1.723 × (1 − 0,9832) ≈ 29), vì lần chạy phân tầng không lưu tổng số tuyệt đối; hai dòng trên là số đếm thật.*

Không có phương án nào thắng tuyệt đối. B2 và kiến trúc phân tầng chia nhau vị trí đứng đầu; B1 không đứng đầu ở chỉ số nào. *(Bảng này chỉ dùng nhóm SA. Trên nhóm cao tuổi, khoảng cách cảnh báo sai giữa B2 và phân tầng tăng lên 12,8 lần — xem mục 4.11.5.)*

- **B2 độc lập** bắt được nhiều sự kiện nhất và tốn ít bộ nhớ nhất, nhưng cảnh báo sai nhiều gấp đôi hai phương án kia.
- **Phân tầng** nhanh nhất, ít cảnh báo sai nhất, nhưng bỏ sót nhiều nhất và phức tạp nhất về cài đặt.
- **B1 độc lập** cân bằng nhưng chậm nhất và tốn bộ nhớ gấp bốn lần B2 — bị loại vì không đứng đầu ở bất kỳ chỉ số nào mà lại đắt nhất.
- Về bộ nhớ, kiến trúc phân tầng cần tổng 33,62 KB nếu cấp hai vùng nhớ riêng, nhiều hơn cả B1 đứng một mình. Hai tầng chạy tuần tự nên về nguyên tắc có thể dùng chung một vùng nhớ cỡ 28,84 KB; cách này chưa được thử.

Với ngân sách tính toán còn rất rộng như đã đo ở mục 4.9 — mọi phương án đều chiếm dưới 0,9 % thời gian CPU — lợi thế về độ trễ của kiến trúc phân tầng không mang tính quyết định. Chương 5 sẽ bàn kỹ về việc độ phức tạp tăng thêm có xứng đáng hay không; số đo năng lượng sẽ bổ sung, nhưng theo dự báo ở mục 4.9.8 nó khó đảo ngược nhận định này.

### 4.8.11. Tầng lọc không cần mạnh

Trong khảo sát trước trên 3 vòng lặp, hai phương án tầng lọc bằng mạng nơ-ron cho kết quả chất lượng giống hệt nhau, nhưng chi phí khác biệt rõ:

| | DS-CNN nhỏ | DS-CNN (B2) |
|---|---|---|
| Số tham số | 801 | 2.369 |
| Số phép nhân cộng | 28.816 | 83.232 |
| Vùng nhớ tensor — đo thật | 4,78 KB | 7,00 KB |
| Độ trễ — đo thật | 1.801 µs | 3.020 µs |
| Tỉ lệ kích hoạt tầng 2 (3 vòng) | 4,9 % | 4,3 % |
| Độ trễ trung bình mỗi cửa sổ, tính từ số đo | khoảng 2.220 µs | khoảng 3.390 µs |
| Độ nhạy hệ thống (3 vòng) | 0,9603 | 0,9603 |
| Độ nhạy sự kiện (3 vòng) | 0,9911 | 0,9911 |

Mô hình nhỏ hơn ba lần về tham số cho kết quả tương đương. Tầng lọc B2 cho qua ít cửa sổ hơn một chút (4,3 % so với 4,9 %), nhưng phần tiết kiệm ở tầng 2 không bù được chi phí của chính nó: tính từ số đo, tổng độ trễ vẫn cao hơn khoảng 1,5 lần.

*Hạn chế của phép so sánh này.* Kết quả trùng nhau đến bốn chữ số — cả độ nhạy tầng 1 (0,9691), độ nhạy hệ thống, precision và độ nhạy sự kiện. Điều này cho thấy tại điểm làm việc được chọn (giữ độ nhạy hệ thống tối đa, phương pháp cũ trên 3 vòng), cả hai tầng lọc đều cho qua mọi cửa sổ mà tầng 2 phân loại dương, và hệ thống thực chất cho kết quả của riêng tầng 2. Phép so sánh vì vậy chỉ chứng minh **tầng lọc nhỏ không làm mất gì** so với tầng lọc lớn; nó chưa đo được khác biệt năng lực giữa hai tầng lọc ở các điểm làm việc chặt hơn. Gợi ý một nguyên lý thiết kế: **tầng lọc chỉ cần đủ khả năng loại bỏ phần dễ, phần khó dành cho tầng sau xử lý.** Đầu tư thêm năng lực cho tầng lọc không mang lại lợi ích tương xứng vì nó phải chạy trên mọi cửa sổ.

Kết hợp với kết quả ở mục 4.7.5 về việc B1 dư thừa 89 % tham số, có thể thấy một mạch nhất quán: với bài toán này, mô hình nhỏ đủ dùng ở cả hai tầng.

### 4.8.12. Giới hạn của kết quả trong mục này

- Hai phương án tầng lọc quan trọng nhất — DS-CNN nhỏ và ngưỡng — **đã được chạy trên đầy đủ 23 vòng LOSO**. Phương án dùng B2 làm tầng lọc chỉ có số liệu 3 vòng của giai đoạn khảo sát; vì nó cho kết quả chất lượng trùng với DS-CNN nhỏ trong khi tốn kém gấp đôi, việc chạy đầy đủ không cần thiết.
- Tỉ lệ chi phí trong mục này tính theo **số phép nhân cộng**. Mức giảm theo độ trễ đo thật là 3,87 lần thay vì 13,43 lần (mục 4.9.7); năng lượng chưa đo.
- Điểm làm việc được khảo sát ở sáu mức mục tiêu 0,900–0,9999. Chưa khảo sát mức trung gian giữa 0,990 và 0,999, nơi có điểm gãy.
- Tầng 2 luôn là B1. Chưa khảo sát phương án dùng mô hình đã tỉa hoặc B2 làm tầng 2, dù kết quả ở mục 4.7 cho thấy mô hình tỉa 0,7 giữ nguyên độ nhạy với chỉ 11 % tham số.
- Mọi kết quả dùng một hạt giống ngẫu nhiên duy nhất.

*(Dữ liệu giai đoạn chính thức: `results/cascade_v2_dscnn_nho_f23_s42.csv`, `results/cascade_v2_nguong_f23_s42.csv` và các tệp `_curve.csv` tương ứng. Giai đoạn khảo sát: `results/cascade_f3_s42_tier2full.csv` kèm `_summary.csv`, `_datainfo.csv`. Tệp `cascade_f3_s42.csv` là lần chạy tầng 2 huấn luyện trên dữ liệu đã lọc. Nhật ký trong `results/logs/`.)*

## 4.9. Số liệu tài nguyên đo trên ESP32-S3

Đây là mục thay thế toàn bộ các con số ước lượng ở những mục trước bằng số đo trực tiếp trên phần cứng đích.

### 4.9.1. Cấu hình đo

| Hạng mục | Giá trị |
|---|---|
| Thiết bị | ESP32-S3, 2 lõi Xtensa LX7, revision v0.2 |
| Tần số CPU | 160 MHz |
| Bộ nhớ chương trình | 16 MB |
| Khung phát triển | ESP-IDF v5.3 |
| Thư viện suy luận | esp-tflite-micro 1.4.0 |
| Thư viện nhân tính toán | esp-nn 1.3.2 |
| Phương pháp đo độ trễ | Bộ đếm thời gian vi giây quanh lời gọi suy luận, 200 lần đo, bỏ 10 lần đầu |
| Mức tối ưu biên dịch | Debug (`-Og`), mặc định của ESP-IDF; thư viện ESP-NN bật (đọc từ `sdkconfig` của `fall_bench`) |
| Nguồn số đo vùng nhớ | Hàm truy vấn vùng nhớ đã sử dụng của trình thông dịch |
| Mô hình nạp lên thiết bị | Huấn luyện một lần trên 20 đối tượng SA, kiểm định trên SA02, SA16, SA18 (`export_models.py`); không phải mô hình của một vòng LOSO cụ thể |

**Ngân sách bộ nhớ thực tế.** Vi điều khiển có 512 KB bộ nhớ trong theo thông số, nhưng sau khi hệ điều hành và các thành phần hệ thống khởi tạo, phần khả dụng thực tế đo được là **266.524 byte**, trong đó khối liền mạch lớn nhất là **204.800 byte**. Con số thứ hai mới là giới hạn thật cho vùng nhớ tensor, vì vùng này cần bộ nhớ liên tục.

Đây là số liệu quan trọng cần nêu sớm: nếu lấy con số danh nghĩa 512 KB làm ngân sách, mọi tính toán sẽ lạc quan hơn thực tế khoảng hai lần. Ngược lại, chính các ước lượng vùng nhớ tensor ở mục 4.6 lại bi quan khoảng ba lần (mục 4.9.4). Hai sai lệch ngược chiều nhau; mục 4.6.4 đã được viết lại theo số đo.

### 4.9.2. Kiểm chứng tính đúng đắn trước khi đo

Trước khi ghi nhận bất kỳ số liệu nào, tám vector kiểm chứng được nhúng sẵn trong phần mềm nạp cho thiết bị. Mỗi vector là một cửa sổ đã lượng tử hóa kèm giá trị đầu ra mong đợi tính trên máy tính. Ngưỡng chấp nhận đặt ở 1,5 bước lượng tử hóa đầu ra, tương đương 0,00586.

| Mô hình | Kết quả |
|---|---|
| Tầng lọc DS-CNN nhỏ | 7/8 đạt |
| Tầng phân loại B1 | **8/8 đạt** |
| B2 độc lập | **8/8 đạt** |
| B1 tỉa không cấu trúc 0,7 | **8/8 đạt** |
| B1 tỉa có cấu trúc 0,7 | **8/8 đạt** |

Bước kiểm chứng này tách biệt hai nguồn lỗi có thể xảy ra khi triển khai: lỗi ở chuỗi nạp mô hình và lượng tử hóa, so với lỗi ở khâu đọc cảm biến. Bốn mô hình B1, B2 và hai bản tỉa khớp toàn bộ; mô hình tầng lọc có một vector lệch, được phân tích ngay dưới đây và không ảnh hưởng tới quyết định phân loại.

**Trường hợp lệch duy nhất.** Ở mô hình tầng lọc, vector số 1 cho giá trị 0,1953 trên thiết bị so với 0,1758 trên máy tính, lệch đúng 5 bước lượng tử hóa. Bảy vector còn lại khớp tuyệt đối đến từng chữ số. Các vector khớp tuyệt đối đều nằm ở vùng bão hòa hoặc gần bão hòa của hàm kích hoạt (0,000; 0,977; 0,996), còn vector lệch nằm ở vùng dốc. Ở B2 cũng vậy: hai vector ở vùng không bão hòa (0,992 và 0,012) lệch một bước, vẫn trong ngưỡng chấp nhận.

Giả thuyết ban đầu cho rằng nguyên nhân là thư viện nhân tính toán tối ưu. Giả thuyết này **đã bị bác bỏ bằng thí nghiệm đối chứng**: khi chuyển sang bản C thuần, chênh lệch vẫn giữ nguyên đúng 0,019532. Nguyên nhân do đó không nằm ở thư viện tối ưu, mà ở khác biệt cài đặt giữa trình thông dịch trên máy tính và thư viện suy luận trên vi điều khiển — chẳng hạn cách làm tròn ở một toán tử nào đó. Toán tử cụ thể chưa được xác định.

Mức lệch này không ảnh hưởng tới quyết định phân loại: cả hai giá trị 0,1758 và 0,1953 đều nằm cùng phía ngưỡng quyết định 0,357 của tầng lọc. *(Đã đối chiếu: 0,357 là trường `nguong_goi_y` trong `deploy/tang1_dscnn_nho_meta.json`, tức ngưỡng của đúng mô hình đã nạp.)*

### 4.9.3. Bảng số liệu tài nguyên đo trên thiết bị

| Mô hình | Tham số | Tệp (KB) | Vùng nhớ tensor (KB) | Độ trễ (µs) | Chiếm CPU (%) |
|---|---|---|---|---|---|
| Tầng lọc DS-CNN nhỏ | 801 | 12,48 | **4,78** | **1.801** | 0,18 |
| B2 độc lập | 2.369 | 15,61 | **7,00** | **3.020** | 0,30 |
| Tầng phân loại B1 | 33.953 | 46,13 | **28,84** | **8.537** | 0,85 |
| B1 tỉa không cấu trúc 0,7 | 33.953 | 46,13 | **28,84** | **8.555** | 0,86 |
| B1 tỉa có cấu trúc 0,7 | 3.770 | 14,20 | **6,15** | **2.485** | 0,25 |

*Cột chiếm CPU tính theo bước nhảy cửa sổ 1,0 giây: mỗi giây hệ thống phải xử lý một cửa sổ mới. Ba dòng đầu đo ngày 11/09, hai dòng tỉa đo ngày 15/11. Đo lặp lại B2 ngày 15/11 cho 2.996,6 µs và 7,00 KB, lệch 0,8 % về độ trễ so với lần đầu.*

Độ tản mát của phép đo độ trễ nằm trong khoảng 0,8–1,8 % giữa lần nhanh nhất và chậm nhất, cho thấy số đo ổn định và không bị nhiễu bởi hoạt động nền của hệ điều hành.

### 4.9.4. Ước lượng vùng nhớ trên máy tính bi quan gần ba lần

| Mô hình | Số tham số | Ước lượng (KB) | Đo thật (KB) | Tỉ lệ |
|---|---|---|---|---|
| Tầng lọc DS-CNN nhỏ | 801 | 12,44 | 4,78 | **2,60** |
| B2 | 2.369 | 23,51 | 7,00 | **3,36** |
| B1 | 33.953 | 85,66 | 28,84 | **2,97** |
| B1 tỉa có cấu trúc 0,7 | 3.770 | 21,20 | 6,15 | **3,45** |

Bốn mô hình chênh nhau tới 42 lần về số tham số nhưng tỉ lệ sai lệch đều nằm trong khoảng 2,6 đến 3,45. Bốn điểm dữ liệu chưa đủ để gọi là quy luật, nhưng đủ cho thấy sai lệch có tính hệ thống chứ không phụ thuộc cỡ mô hình.

**Nguyên nhân.** Phương pháp ước lượng dùng ở mục 4.6 cộng dung lượng của toàn bộ tensor trong mô hình, tức giả định mọi tensor cùng tồn tại một lúc. Trên thực tế, thư viện suy luận phân tích đồ thị tính toán và tái sử dụng bộ đệm giữa các lớp: tensor trung gian của lớp thứ nhất được ghi đè bởi tensor của lớp thứ ba, vì lớp thứ nhất đã không còn cần đến.

Nguyên nhân thứ hai **đã được xác nhận** qua mã nguồn: hàm `arena_size_bytes` cộng kích thước của *mọi* tensor trong mô hình, gồm cả tensor **trọng số**, trong khi trên vi điều khiển trọng số nằm trong bộ nhớ chương trình chứ không nằm trong vùng nhớ tensor. Ước lượng thô: trọng số chiếm khoảng 34 KB trong 85,66 KB ước lượng của B1; trừ phần này còn khoảng 51 KB, vẫn gấp khoảng 1,8 lần số đo thật. Phần chênh còn lại là do không tính việc dùng lại vùng nhớ như mô tả ở trên. Với hai mô hình nhỏ, trọng số chỉ khoảng 1–3 KB nên gần như toàn bộ sai lệch đến từ việc không dùng lại vùng nhớ. *(Các con số trọng số là ước lượng theo số tham số, chưa tách chính xác từ tệp mô hình.)*

**Kết luận thực tiễn.** Cách ước lượng bằng tổng tensor cho con số bi quan khoảng ba lần và chỉ nên dùng làm cận trên khi chọn mô hình sơ bộ. Con số đưa vào đánh giá cuối phải lấy từ thiết bị.

**Hệ quả với mục 4.6.4.** Bản trước của mục 4.6.4 kết luận B1 dấu phẩy động "gần như không thể nạp được" dựa trên ước lượng 393 KB. Với hệ số bi quan khoảng ba lần, con số thực tế vào khoảng 131 KB — **nạp được** vào khối liền mạch 204.800 byte, dù chiếm khoảng hai phần ba khối này. Kết luận cũ vì vậy không đứng vững và mục 4.6.4 đã được viết lại. Con số 131 KB là ngoại suy, chưa đo trực tiếp.

### 4.9.5. Số phép nhân cộng không dự đoán được độ trễ, giữa các họ kiến trúc lẫn trong cùng một họ

Đây là phát hiện quan trọng nhất của phần đo đạc.

| So sánh | Tỉ lệ theo số phép nhân cộng | Tỉ lệ theo độ trễ đo thật | Sai lệch |
|---|---|---|---|
| B1 so với tầng lọc DS-CNN | **37,3 lần** | **4,74 lần** | **7,9 lần** |
| B2 so với tầng lọc DS-CNN | 2,89 lần | 1,68 lần | 1,72 lần |
| B1 so với B1 tỉa có cấu trúc 0,7 *(cùng họ tích chập thường, đo 15/11)* | 9,92 lần | 3,44 lần | 2,89 lần |
| B1 tỉa có cấu trúc 0,7 so với B2 *(khác họ, số phép tính gần nhau)* | 1,30 lần (mô hình tỉa nhiều hơn) | 0,82 lần (mô hình tỉa **nhanh hơn**) | đảo chiều |

*Bản trước ghi 89,4 lần / 18,9 lần và 2,00 lần / 1,19 lần do lỗi đếm số phép tính của lớp tách kênh (xem đầu chương). Số trên đã sửa.*

Ở cả bốn phép so sánh, số phép tính đều **phóng đại** chênh lệch giữa mô hình lớn và mô hình nhỏ, hoặc dự đoán sai cả chiều. Hai điểm đo mới ngày 15/11 cho phép tách hai hiện tượng mà bản trước gộp làm một:

1. **Sai lệch xuất hiện cả trong cùng một họ.** B1 và bản tỉa có cấu trúc của nó cùng là tích chập thường, nhưng số phép tính vẫn phóng đại chênh lệch 2,89 lần. Bản trước viết rằng trong cùng một họ "sai lệch nhỏ hơn hẳn"; nhận định đó chỉ dựa trên cặp B2–tầng lọc, vốn chênh nhau ít về số phép tính (2,89 lần). Sắp theo tỉ lệ số phép tính, sai lệch tăng dần: 1,72 lần ở tỉ lệ 2,89; 2,89 lần ở tỉ lệ 9,92; 7,9 lần ở tỉ lệ 37,3. Quan hệ này phù hợp với giả thuyết **chi phí cố định** cho mỗi lần suy luận, không phụ thuộc số phép tính.
2. **Ở cùng cỡ phép tính, tích chập tách kênh chậm hơn.** Mô hình tỉa có cấu trúc nhiều hơn B2 30 % phép tính nhưng nhanh hơn 18 %. Đây là so sánh khác họ sạch nhất hiện có: hai mô hình gần nhau về số phép tính, nên chênh lệch độ trễ không thể quy cho chênh lệch số phép tính mà phải do cách thực thi của từng loại lớp.

**Ước lượng thô từ hai điểm của mỗi họ — chỉ để định hướng.** Nếu mô hình hóa độ trễ = chi phí cố định + chi phí mỗi phép tính × số phép tính, thì với tích chập thường (B1 và bản tỉa) được khoảng 6,3 ns mỗi phép tính và khoảng 1.810 µs cố định; với tích chập tách kênh (B2 và tầng lọc) được khoảng 22,4 ns mỗi phép tính và khoảng 1.160 µs cố định. Mỗi họ chỉ có hai điểm nên đường thẳng luôn đi qua đúng hai điểm, không kiểm tra được giả định tuyến tính. Dù vậy, hai con số gợi ý: (a) chi phí biên của một phép tính tách kênh cao hơn khoảng 3,6 lần so với tích chập thường, và (b) phần cố định lên tới 1,2–1,8 ms, tức chiếm phần lớn độ trễ của các mô hình nhỏ. Phần cố định khác nhau giữa hai họ cũng cho thấy nó không chỉ là chi phí gọi trình thông dịch, mà có thể gồm các toán tử ngoài phạm vi tối ưu của ESP-NN (gộp cực đại, gộp trung bình toàn cục) và lớp tích chập đầu tiên với chỉ 3 kênh vào, chạy ở mức biên dịch `-Og`.

**Giải thích khả dĩ — chưa kiểm chứng trực tiếp.** Tích chập tách kênh giảm mạnh số phép nhân nhưng làm tăng số lần truy cập bộ nhớ rời rạc và giảm khả năng tận dụng lệnh vector, vì mỗi kênh được xử lý độc lập. Tích chập thường có nhiều phép tính hơn nhưng dữ liệu nằm liền mạch, phù hợp với cơ chế nạp dữ liệu theo khối của thư viện nhân tính toán tối ưu. Nói cách khác, số phép nhân cộng chỉ đếm phần tính toán mà bỏ qua chi phí di chuyển dữ liệu, vốn chiếm tỉ trọng lớn trên vi điều khiển. Ngoài ra, mỗi lời gọi suy luận còn có chi phí cố định (duyệt đồ thị, lượng tử hóa đầu vào, gọi từng toán tử) không phụ thuộc số phép tính, và chi phí này chiếm tỉ trọng lớn hơn ở mô hình nhỏ. Muốn tách bạch các nguyên nhân cần đo thời gian từng lớp trên thiết bị; việc này chưa làm, nên trong bản thảo giải thích này phải được trình bày như giả thuyết. Phép đo bản C thuần cho B1 và B2 (mục 4.9.6, 15/11) đã kiểm chứng một phần: ESP-NN tăng tốc tích chập thường 8,50 lần nhưng tách kênh chỉ 3,13–4,09 lần, và khoảng 2,7 trong 7,9 lần sai lệch giữa B1 và tầng lọc đến từ sự không đồng đều này.

**Hệ quả với thiết kế.** Việc chọn kiến trúc tách kênh để tiết kiệm tài nguyên là hợp lý về mặt bộ nhớ, nhưng lợi ích về tốc độ thấp hơn nhiều so với mức mà số phép tính gợi ý. Kết luận này chỉ rút ra được nhờ đo trên phần cứng thật.

### 4.9.6. Thư viện nhân tính toán tối ưu: tăng tốc 3,1–8,5 lần, không đồng đều giữa hai họ kiến trúc

Thí nghiệm đối chứng trên cùng phần cứng, cùng tệp mô hình, chỉ thay đổi lựa chọn thư viện nhân tính toán trong cấu hình biên dịch (`CONFIG_NN_ANSI_C` hoặc `CONFIG_NN_OPTIMIZED`). Tầng lọc đo ngày 11/09; B1 và B2 đo ngày 15/11.

| Mô hình | Họ kiến trúc | C thuần (µs) | ESP-NN (µs) | **Tăng tốc** | Vùng nhớ C thuần (KB) | Vùng nhớ ESP-NN (KB) | Golden vectors |
|---|---|---|---|---|---|---|---|
| Tầng lọc DS-CNN nhỏ | Tách kênh | 5.630 | 1.801 | **3,13 lần** | 4,56 | 4,78 | 7/8 cả hai |
| B2 | Tách kênh | 12.354 | 3.020 | **4,09 lần** | 6,62 | 7,00 | 8/8 cả hai |
| B1 | Tích chập thường | 72.564 | 8.537 | **8,50 lần** | **9,82** | **28,84** | 8/8 cả hai |

*Bản C thuần có độ tản mát dưới 0,05 %. Lần đo C thuần đầu tiên của B1 bị bộ giám sát thời gian (watchdog 5 giây) chen vào vì 210 lần suy luận liền nhau chiếm CPU quá lâu; số đo đó (73.268 µs, tản mát 64 %) bị loại. Firmware được sửa để nhường CPU một nhịp giữa các lần chạy, ngoài vùng bấm giờ. Nhật ký: `tang2_b1_ansi_c.txt`, `b2_doclap_ansi_c.txt`.*

**Ba phát hiện.**

1. **ESP-NN tăng tốc tích chập thường mạnh hơn hẳn tách kênh.** Mức tăng tốc của B1 (8,50 lần) gấp 2,1–2,7 lần mức của hai mô hình tách kênh (3,13 và 4,09 lần). Đây là bằng chứng trực tiếp cho vế "tận dụng lệnh vector" trong giải thích ở mục 4.9.5: thư viện tối ưu khai thác tích chập thường tốt hơn nhiều.

2. **Phần lớn sai lệch giữa hai họ ở mục 4.9.5 là do thư viện tối ưu.** Với bản C thuần, số phép tính dự đoán độ trễ khá hơn hẳn:

   | So sánh | Tỉ lệ số phép tính | Tỉ lệ độ trễ — C thuần | Sai lệch — C thuần | Sai lệch — ESP-NN |
   |---|---|---|---|---|
   | B1 so với tầng lọc | 37,3 lần | 12,9 lần | **2,89 lần** | 7,9 lần |
   | B2 so với tầng lọc | 2,89 lần | 2,19 lần | 1,32 lần | 1,72 lần |
   | B1 so với B2 | 12,9 lần | 5,87 lần | 2,20 lần | 4,57 lần |

   Sai lệch 7,9 lần giữa B1 và tầng lọc tách được gần đúng thành tích hai phần: khoảng **2,9 lần** có sẵn ngay cả khi chạy C thuần (chi phí cố định và chi phí không phải phép nhân, chiếm tỉ trọng lớn ở mô hình nhỏ), và khoảng **2,7 lần** do ESP-NN tăng tốc không đồng đều (8,50 / 3,13). Tích hai phần là 7,85, khớp với 7,9. Phân tách này là đại số trên ba số đo, không phải đo từng lớp, nhưng nó cho thấy kết luận RQ4 có hai nguồn riêng biệt chứ không chỉ một.

3. **ESP-NN đổi bộ nhớ lấy tốc độ, và cái giá phụ thuộc kiến trúc.** Với B1, vùng nhớ tensor tăng từ 9,82 lên 28,84 KB, tức **gần gấp ba**, do thư viện tối ưu cấp phát bộ đệm phụ cho các lớp tích chập thường. Với hai mô hình tách kênh, phần tăng chỉ 0,22–0,38 KB. Hệ quả: số vùng nhớ đo thật ở mục 4.9.3 là số **của cấu hình ESP-NN**; khi so với công trình khác phải ghi rõ thư viện. Với ngân sách 204.800 byte thì 28,84 KB vẫn rất nhỏ, nên trên ESP32-S3 đánh đổi này rõ ràng có lợi; trên vi điều khiển nhỏ hơn có thể không như vậy.

**Trả lời RQ4.** Tiêu chí của đề cương — so sánh trên mọi cấu hình chính — đã đủ: ba mô hình triển khai đều có số đo ở cả hai thư viện. Mức tăng tốc của thư viện tối ưu không phải một hằng số mà phụ thuộc loại lớp, và chính sự không đồng đều này góp phần lớn vào sai lệch của số phép tính giữa hai họ kiến trúc.

*Kiểm tra firmware (15/11):* firmware sau khi sửa có thêm khoảng nghỉ một nhịp giữa các lần chạy, ngoài vùng bấm giờ; các số ESP-NN ngày 11/09 đo không có khoảng nghỉ này. Đo lại B1 với ESP-NN trên firmware mới cho 8.603 µs (8.564–8.642) so với 8.537 µs (8.472–8.599) trước đây: vùng nhớ trùng khít, độ trễ lệch 0,77 % và hai khoảng nhỏ nhất–lớn nhất chồng lấn. Mức lệch này cùng cỡ với lần đo lặp lại B2 (0,8 %, theo chiều ngược lại), nên khoảng nghỉ không ảnh hưởng đáng kể. Nếu dùng số đo trên cùng firmware, mức tăng tốc của B1 là 8,43 lần thay vì 8,50 lần; kết luận không đổi. *(Nhật ký: `tang2_b1_espnn_kiemtra.txt`.)*

### 4.9.7. Tính lại mức tiết kiệm của kiến trúc phân tầng bằng số đo thật

Mục 4.8.8 kết luận phân tầng giảm chi phí 13,43 lần theo số phép nhân cộng. Với độ trễ đo thật, con số này phải tính lại.

Điểm làm việc chính có tỉ lệ kích hoạt tầng phân loại là **4,76 %**.

| Phương án | Công thức | Độ trễ trung bình mỗi cửa sổ |
|---|---|---|
| B1 chạy liên tục | 8.537 | **8.537 µs** |
| Phân tầng, tầng lọc DS-CNN nhỏ | 1.801 + 8.537 × 0,0476 | **2.208 µs** |
| Phân tầng, tầng lọc ngưỡng, kích hoạt 17,36 % | ≈ 0 + 8.537 × 0,1736 | **1.482 µs** |
| **Mức giảm — DS-CNN nhỏ** | | **3,87 lần** |
| **Mức giảm — ngưỡng** | | **5,76 lần** |

**Mức giảm thật là 3,87 lần, không phải 13,43 lần.** Chênh lệch 3,5 lần so với ước lượng.

**Nguyên nhân** nằm ở phát hiện tại mục 4.9.5: tầng lọc dùng tích chập tách kênh nên chi phí thực tế cao hơn nhiều so với mức số phép tính gợi ý — 1.801 µs, tương đương 21,1 % chi phí tầng phân loại, trong khi số phép tính gợi ý chỉ 2,7 %. Tầng phân loại dùng tích chập thường lại rẻ hơn dự đoán. Hai sai lệch cùng chiều làm giảm mạnh lợi thế của kiến trúc phân tầng.

**Chi phí tầng lọc trở thành yếu tố chi phối.** Ở tỉ lệ kích hoạt 4,76 %, tầng phân loại chỉ đóng góp 406 µs trong tổng 2.208 µs, tức 18,4 %. Phần còn lại **81,6 % là chi phí của chính tầng lọc**, vốn phải chạy trên mọi cửa sổ.

Hệ quả thiết kế: khi tỉ lệ kích hoạt đã đủ thấp, **tối ưu tầng lọc mang lại lợi ích lớn hơn nhiều so với tối ưu tầng phân loại**. Giảm một nửa chi phí tầng lọc rút tổng độ trễ xuống khoảng 1.307 µs; giảm một nửa chi phí tầng phân loại chỉ xuống khoảng 2.004 µs.

Kết hợp với phát hiện ở mục 4.9.5 rằng tích chập thường rẻ hơn tích chập tách kênh trên phần cứng này, một hướng đáng thử là **thay tầng lọc bằng một mạng tích chập thường cỡ nhỏ** thay vì tách kênh. Hướng này chưa được khảo sát. *Lưu ý từ số đo 15/11:* ước lượng thô ở mục 4.9.5 cho thấy họ tích chập thường có phần chi phí cố định khoảng 1,8 ms, xấp xỉ toàn bộ độ trễ hiện tại của tầng lọc (1.801 µs). Nếu ước lượng này đúng, đổi họ kiến trúc cho tầng lọc khó đem lại lợi ích về độ trễ; giảm phần chi phí cố định (đo từng lớp, mức biên dịch `-O2`) mới là hướng đáng thử trước.

**Kết luận về H1 cần điều chỉnh về con số.** Phần độ trễ của giả thuyết vẫn được xác nhận: phân tầng giảm chi phí với mức suy giảm độ nhạy mức sự kiện chỉ 0,29 điểm phần trăm. Nhưng mức giảm phải báo cáo là **3,87 lần** theo số đo thiết bị, không phải 13,43 lần theo ước lượng. Phần năng lượng chờ mục 4.9.10.

**Ý nghĩa phương pháp luận.** Đây là minh chứng rõ nhất cho lập luận trung tâm của khóa luận: ước lượng chi phí bằng số phép tính, dù phổ biến trong nhiều công trình, có thể sai lệch nhiều lần so với thực tế. Với đề tài mà đóng góp chính nằm ở định lượng đánh đổi tài nguyên, đo trên phần cứng thật là điều kiện cần để kết luận có giá trị.

### 4.9.8. Ba phương án đều dư ngân sách tính toán

| Phương án | Độ trễ | Chiếm CPU | Vùng nhớ tensor |
|---|---|---|---|
| Kiến trúc phân tầng | 2.208 µs | 0,22 % | 4,78 + 28,84 KB |
| B2 chạy độc lập | 3.020 µs | 0,30 % | **7,00 KB** |
| B1 chạy liên tục | 8.537 µs | 0,85 % | 28,84 KB |

Với bước nhảy cửa sổ 1,0 giây, phương án tốn kém nhất cũng chỉ chiếm 0,85 % thời gian CPU và 28,84 KB trong ngân sách 204.800 byte bộ nhớ liền mạch.

**Ý nghĩa cho việc lựa chọn.** Khi ngân sách còn rộng như vậy, lợi thế về chi phí tính toán của kiến trúc phân tầng mất phần lớn sức nặng. Phương án B2 chạy độc lập chậm hơn 37 % nhưng đơn giản hơn nhiều về cài đặt: một mô hình duy nhất, không cần quản lý hai trạng thái, không cần hiệu chỉnh điểm làm việc của tầng lọc cho từng lần triển khai, và tốn ít bộ nhớ hơn năm lần.

**Dự báo cho phép đo năng lượng — ghi trước khi đo.** Bản trước viết rằng tỉ lệ kích hoạt thấp "ảnh hưởng tới thời gian chip có thể ở chế độ ngủ, yếu tố mà độ trễ thuần không phản ánh". Lập luận này không chặt: thời gian chip bận chính là độ trễ trung bình, đã tính tỉ lệ kích hoạt vào. Dự báo đúng hơn là:

- CPU chỉ bận 0,22–0,85 % thời gian. Nếu chip **không ngủ** giữa các cửa sổ — như cấu hình hiện tại — thì công suất hệ thống gần như toàn bộ là công suất chờ, và ba phương án sẽ cho thời lượng pin **gần như bằng nhau**, chênh nhau dưới 1 %.
- Mức giảm 3,87 lần của phân tầng sẽ thể hiện ở **năng lượng suy luận** (phần tăng thêm so với nền), không thể hiện ở **năng lượng toàn hệ thống**.
- Kiến trúc phân tầng chỉ kéo dài pin đáng kể khi kết hợp chế độ ngủ nhẹ giữa các cửa sổ, lúc đó công suất nền giảm mạnh và phần suy luận mới chiếm tỉ trọng đáng kể. Chế độ ngủ chưa nằm trong phạm vi đo.

Nếu số đo xác nhận dự báo này, H1 cần phát biểu lại cho chính xác: phân tầng giảm năng lượng **suy luận**, còn năng lượng **toàn hệ thống** do công suất nền quyết định. Đây vẫn là một kết luận có giá trị cho người thiết kế.

### 4.9.9. Kiểm chứng phần cứng ngoại vi

**Cảm biến MPU6050** (firmware `mpu_test`, I2C, dải đo ±16 g, hệ số 1/2048 g mỗi đơn vị). Bo mạch đặt đứng yên, đọc 250 mẫu:

| Đại lượng | Giá trị |
|---|---|
| Gia tốc trung bình theo trục x / y / z | −0,1604 / **+0,9796** / −0,0244 g |
| Gia tốc tổng hợp trung bình | 0,9930 g (sai lệch 0,7 % so với 1 g) |
| Độ lệch chuẩn gia tốc tổng hợp | 0,0042 g |
| Khoảng giá trị | 0,9781 – 1,0060 g |
| Trục hướng theo trọng lực | y |

Kết luận: phép quy đổi đơn vị đúng, nhiễu tĩnh nhỏ (0,0042 g, bằng khoảng 0,1 % đỉnh va chạm trung vị ~5 g), và trục hướng theo trọng lực trùng với trục y của bộ dữ liệu, nên **không cần hoán vị trục**.

*Lần đo đầu tiên không hợp lệ:* độ lệch chuẩn 0,3005 g và đỉnh 4,60 g cho thấy bo mạch bị cầm tay chứ không đứng yên, và trọng lực rơi chủ yếu vào trục x do bo mạch nghiêng. Đo lại khi đặt cố định thì đạt kết quả trên.

> **Còn một điểm chưa kiểm chứng: dấu của trục.** Trong dữ liệu SisFall, trung bình trục y trên toàn tập huấn luyện là **−0,662 g** (tham số chuẩn hóa xuất từ `export_models.py`), tức khi người đứng thẳng, trục y của cảm biến gốc chỉ xuống và đọc giá trị **âm**. MPU6050 trong phép đo trên đọc **+0,98 g**. Nếu đeo cảm biến theo đúng chiều đã đo, đầu vào của mô hình sẽ bị đảo dấu ở trục quan trọng nhất. Trước khi chạy mô hình với cảm biến thật phải: (1) lật cảm biến hoặc đổi dấu trục y trong firmware, (2) xác định chiều của trục x và z (trước–sau, trái–phải) theo hình vẽ vị trí đeo trong bài báo gốc của SisFall, (3) kiểm tra lại bằng cách đeo ở thắt lưng, đứng yên và xác nhận trục y đọc khoảng −1 g sau biến đổi. Kết luận "không cần hoán vị trục" ở trên chỉ đúng về **thứ tự** trục, chưa đúng về **dấu**.

**Giải quyết dấu trục (16/11).** Hệ trục của SisFall được suy ra trực tiếp từ dữ liệu, bằng tư thế ở giây cuối các lần thử (trung bình theo mã hoạt động):

| Tư thế | x | y | z |
|---|---|---|---|
| Đứng hoặc đi (D01, D07, đầu mọi lần thử) | ≈ 0 | **−0,97** | −0,1 |
| Nằm sấp sau ngã về trước (F01, F04) | ≈ 0 | ≈ 0 | **−0,75 đến −0,78** |
| Nằm ngửa sau ngã ra sau (F02, F11, F14) | ≈ 0 | ≈ 0 | **+0,80 đến +0,86** |
| Nằm nghiêng sau ngã sang bên (F03, F12) | ±, độ lệch chuẩn 0,84–0,88 | ≈ 0 | — |

Gia tốc kế đọc +1 g trên trục hướng lên, nên trong SisFall: **y chỉ xuống chân, z chỉ ra phía trước bụng**. Vì ADXL345 là hệ trục thuận, **x chỉ sang phải** người đeo. Với cách đeo MPU6050 áp vào bụng, mặt linh kiện quay ra ngoài, mũi tên Y chỉ lên, phép biến đổi đúng là **đổi dấu cả x và y** (quay 180° quanh trục z). Chỉ đổi dấu riêng y như ghi chú trên sẽ là phép soi gương, không thể tạo ra bằng cách đặt cảm biến. Firmware `fall_demo` dùng phép biến đổi này; việc xác nhận khi đeo thật (đứng yên đọc y ≈ −1 g) còn chờ.

**Chạy thời gian thực (firmware `fall_demo`, 16/11).** Vòng xử lý hoàn chỉnh chạy liên tục trên ESP32-S3: MPU6050 lấy mẫu 200 Hz qua bộ đệm FIFO (nhịp do cảm biến giữ) → đổi trục → lọc FIR 81 hệ số và hạ xuống 50 Hz, kiểm chứng trên máy tính là trùng khít `scipy.signal.decimate` dùng khi dựng dữ liệu → chuẩn hóa, lượng tử hóa → tầng lọc → B1 khi được kích hoạt → cảnh báo với thời gian trơ 5 giây. Lấy mẫu và suy luận chạy ở hai lõi khác nhau. Một phiên 11 phút (761 cửa sổ; nhật ký `results/logs/demo_phien1_16-11.txt`):

| Đại lượng | Giá trị |
|---|---|
| Golden vector của hai mô hình trong firmware | Đạt |
| Tần số lấy mẫu đo được | **200,04 Hz** (đồng hồ cảm biến nhanh 0,02 %) |
| Tràn FIFO / lỗi I2C / cửa sổ bị mất | **0 / 0 / 0** |
| Thời gian đọc FIFO lớn nhất mỗi chu kỳ 20 ms | 1,63 ms |
| Xử lý một cửa sổ, chỉ tầng lọc | **2,89–2,92 ms** thường gặp (2,79–3,59 ms trên cả phiên) |
| Xử lý một cửa sổ, có kích hoạt B1 | **12,55–13,18 ms** |
| Đầu ra tầng lọc khi cảm biến nằm yên | 0,000 |

Thời gian xử lý tính từ lúc cửa sổ đủ mẫu đến lúc có quyết định, nên lớn hơn độ trễ suy luận ở mục 4.9.3 khoảng 1,1 ms (1.801 so với khoảng 2.900 µs); phần chênh gồm chuẩn hóa, lượng tử hóa 300 giá trị và chuyển dữ liệu giữa hai lõi. Ngay cả khi phải chạy B1, toàn bộ xử lý chỉ chiếm khoảng 1,3 % chu kỳ 1 giây.

*Phiên này chưa phải đánh giá chất lượng.* Cảm biến được cầm tay lắc, thả và đập xuống nệm, không theo kịch bản và không ghi lại thời điểm. Tỉ lệ kích hoạt 9,3 % (71/761 cửa sổ) và 15 lần cảnh báo chỉ phản ánh mức vận động mạnh của phiên thử. Quan sát định tính: các cú đập có đỉnh 8–13 g nhưng B1 trả về gần 0 xuất hiện nhiều lần, tức B1 không cảnh báo chỉ vì gia tốc lớn.

**Cảm biến dòng INA219** (firmware `i2c_scan`). Phản hồi tại địa chỉ 0x40; thanh ghi cấu hình đọc về 0x399F đúng giá trị mặc định; thanh ghi hiệu chuẩn đặt 4096 cho điện trở đo 0,1 Ω, tương ứng độ phân giải 0,1 mA. Nhiễu nền khi không có tải khoảng ±0,3 mA.

**Cảm biến ADXL345** — cùng loại với cảm biến của bộ dữ liệu — **chưa được kiểm chứng**.

### 4.9.10. Giới hạn của phần đo đạc

- **Chưa đo năng lượng.** Firmware `power_bench` đã viết xong: bo mạch chạy bằng pin qua mạch tăng áp IP5306, tự đo bảy chế độ × ba lần lặp, lưu vào bộ nhớ Flash và in ra khi cắm lại USB. INA219 đặt giữa ngõ ra 5 V của IP5306 và chân 5V của bo mạch, nên đo **công suất toàn bo ở 5 V**: gồm ổn áp tuyến tính 5 V → 3,3 V trên bo (linh kiện chân SOT-223 thấy trên ảnh bo mạch), các đèn báo và chip chuyển USB–UART, nhưng **không gồm** tổn hao của IP5306 — phần này được tính riêng bằng hiệu suất giả định 0,85 khi ước lượng thời lượng pin. Vì ổn áp tuyến tính, dòng ở 5 V xấp xỉ dòng của phần 3,3 V cộng dòng tĩnh của ổn áp, nên khi so với công trình đo ở chân 3,3 V cần so **dòng (mA)** chứ không so công suất. Cảm biến được tháo ra khi đo, nên chế độ nền không gồm dòng của cảm biến. Dự báo trước khi đo xem mục 4.9.8.
- **Suy luận với cảm biến thật mới kiểm chứng về mặt hệ thống.** Vòng xử lý hoàn chỉnh đã chạy liên tục 11 phút không mất mẫu, đo được chi phí I2C và độ ổn định lấy mẫu (mục 4.9.9). Chưa có phép thử theo kịch bản có đối chiếu thời điểm (ngã mô phỏng và hoạt động thường ngày), nên chưa có bằng chứng định lượng rằng mô hình phân loại đúng trên tín hiệu của MPU6050 — loại cảm biến khác với bộ dữ liệu.
- **Mô hình tỉa có cấu trúc mới có chỉ số mức cửa sổ và độ nhạy sự kiện theo định nghĩa lỏng** (mục 4.7.3). Chưa chạy đánh giá sự kiện theo định nghĩa chặt, nên chưa đặt được lên đường biên đánh đổi cùng ba phương án ở mục 4.10, dù đã có độ trễ đo thật.
- **So sánh thư viện nhân tính toán chưa gồm hai mô hình tỉa** (mục 4.9.6); ba mô hình triển khai đã đủ hai thư viện.
- **Chưa khảo sát ảnh hưởng của tần số CPU và mức tối ưu biên dịch.** Mọi số đo dùng 160 MHz và mức `-Og` mặc định. Các nhân ESP-NN viết bằng hợp ngữ nên ít bị ảnh hưởng, nhưng phần còn lại của thư viện suy luận có thể nhanh hơn ở mức tối ưu hiệu năng (`-O2`). Phép đo năng lượng giữ nguyên cấu hình này để so sánh được với số đo độ trễ. ESP32-S3 chạy được tới 240 MHz, và hạ xuống 80 MHz để tiết kiệm năng lượng cũng là một phương án chưa được thử.
- **Vùng nhớ cấp phát và vùng nhớ sử dụng.** Các số đo là vùng nhớ thực sự được dùng. Khi triển khai, vùng cấp phát phải lớn hơn một biên an toàn để tránh thất bại lúc khởi tạo.

*(Số liệu gốc: nhật ký cổng nối tiếp của các lần nạp `fall_bench` lưu trong `results/esp32_measurements/` — ngày 11/09: ba mô hình với thư viện tối ưu và tầng lọc với bản C thuần; ngày 15/11: hai mô hình tỉa 0,7 và lần đo lặp lại B2 `b2_doclap_espnn_lan2.txt`.)*

## 4.10. Đường biên đánh đổi

*(Mới có bản sơ bộ.)* Hình `h11_bien_danhdoi.png` đặt ba phương án triển khai lên mặt phẳng độ trễ đo thật – độ nhạy mức sự kiện: B1 (8,54 ms; 0,9861), B2 (3,02 ms; 0,9925), phân tầng (2,21 ms; 0,9832). Trong ba điểm này, B1 bị B2 lấn át ở cả hai trục; B2 và phân tầng nằm trên đường biên.

Để có đường biên đầy đủ theo MT7 cần thêm: đánh giá sự kiện theo định nghĩa chặt cho mô hình tỉa có cấu trúc 0,7 (đã có độ trễ đo thật 2.485 µs, mục 4.7.3), các điểm làm việc khác của phân tầng quy đổi sang độ trễ, và trục năng lượng khi đã đo.

## 4.11. Khái quát sang nhóm cao tuổi

Đây là hai thành phần còn lại của giao thức ba phần (đề cương mục 6.3; mục 4.1.2). Chạy ngày 15/11 bằng `run_caotuoi.py`.

### 4.11.1. Thiết kế

- **Mô hình.** Dùng đúng các tệp INT8 đã nạp lên ESP32-S3 (`deploy/*.tflite`). Các mô hình này huấn luyện trên 20 đối tượng SA, dừng sớm theo 3 đối tượng SA (SA02, SA16, SA18). Script kiểm tra trước khi chạy rằng không cửa sổ SE nào nằm trong tập huấn luyện hay kiểm định, nên với các mô hình này **mọi đối tượng SE đều là người lạ**; không cần LOSO.
- **Ngưỡng.** Không ngưỡng nào chọn trên dữ liệu SE: B0 dùng ngưỡng trung bình của LOSO (3,12 g); B1, B2 và mô hình tỉa dùng 0,5; phân tầng dùng ngưỡng tầng lọc đã nạp (0,357) và B1 ở 0,5. Tính lại ngưỡng tầng lọc trên tập kiểm định SA theo đúng quy trình mục 4.8.3 cho 0,367, cao hơn số đã nạp 0,01; ngưỡng đã nạp vì vậy nhạy hơn một chút so với mục tiêu 0,98.
- **Hai tập kiểm tra.**
  1. *Vòng riêng SE06*: toàn bộ 2.466 cửa sổ của SE06 — người cao tuổi duy nhất có dữ liệu ngã — gồm 75 lần ngã (78 cửa sổ dương).
  2. *Hoạt động thường ngày của 15 đối tượng SE*: 17.237 cửa sổ, 893 lần thử, 5,00 giờ, không có cửa sổ dương. Tập này khác tập 18.209 cửa sổ ở mục 4.3.5 ở chỗ bỏ 972 cửa sổ âm nằm trong các lần thử ngã của SE06; cột cuối bảng 4.11.3 vẫn báo cáo trên tập 18.209 để đối chiếu với B0.
- **Chỉ số.** Định nghĩa sự kiện chặt (lệch ±1 giây, thời gian trơ 5 giây), như mọi kết quả chính thức.

*Kiểm tra chéo:* B0 trên tập 18.209 cửa sổ cho đúng 1.989 cửa sổ báo sai, trùng với mục 4.3.5.

### 4.11.2. Vòng riêng SE06: phát hiện ngã ở người cao tuổi

| Phương án | Độ nhạy cửa sổ | Độ nhạy sự kiện (KTC 95 %) | Bỏ sót / 75 | Độ chính xác sự kiện | Cảnh báo sai mỗi giờ |
|---|---|---|---|---|---|
| B0 (ngưỡng 3,12 g) | 0,680 | 0,680 (0,57–0,77) | 24 | 0,785 | 19,2 |
| B1 | 0,872 | 0,920 (0,84–0,96) | 6 | **0,945** | **5,5** |
| B2 | **0,974** | **0,987** (0,93–1,00) | **1** | 0,937 | 6,9 |
| Phân tầng | 0,872 | 0,920 (0,84–0,96) | 6 | **0,945** | **5,5** |
| B1 tỉa có cấu trúc 0,7 | 0,949 | **0,987** (0,93–1,00) | **1** | 0,925 | 8,2 |

*KTC: khoảng tin cậy Wilson cho tỉ lệ. Cảnh báo sai tính trên toàn bộ 0,73 giờ dữ liệu của SE06, gồm cả các lần thử ngã.*

**Nhận xét.**

1. **Độ nhạy của B1 giảm rõ ở người cao tuổi**: 0,920 so với 0,9861 trên nhóm SA (LOSO). Cận trên của khoảng tin cậy (0,96) vẫn dưới 0,9861, nên mức giảm không phải do nhiễu lấy mẫu. B2 và mô hình tỉa giữ được độ nhạy (0,987, chỉ bỏ sót 1 lần).
2. **Phân tầng cho kết quả trùng khít với B1** trên mọi cửa sổ của SE06: tầng lọc không chặn mất lần phát hiện nào của B1. Đây là trường hợp đẳng thức của H2 (độ nhạy phân tầng không vượt độ nhạy tầng 2) và cho thấy **toàn bộ** mức giảm độ nhạy ở người cao tuổi đến từ tầng 2 (B1), không phải từ tầng lọc.
3. **Giới hạn quan trọng.** Toàn bộ 75 lần ngã đến từ **một người**. SE06 cũng là người duy nhất trong nhóm SE thực hiện các mã ngã và bốn mã hoạt động D06, D13, D18, D19, tức có thể lực khác hẳn các đối tượng SE còn lại, nên kết quả này chưa đại diện cho người cao tuổi nói chung. Mỗi kiến trúc cũng chỉ có một mô hình huấn luyện một lần, nên chênh lệch 6 so với 1 lần bỏ sót giữa B1 và B2 có thể một phần do biến thiên giữa các lần huấn luyện (mục 4.2).

### 4.11.3. Cảnh báo sai trên hoạt động thường ngày của nhóm cao tuổi

| Phương án | Cửa sổ báo sai / 17.237 | Cảnh báo sai (sự kiện) | **Cảnh báo sai mỗi giờ** (KTC 95 %) | Đối chiếu: ADL nhóm SA, LOSO | Cửa sổ báo sai / 18.209 (như mục 4.3.5) |
|---|---|---|---|---|---|
| B0 (ngưỡng 3,12 g) | 1.936 | 378 | 75,6 (68–84) | — | 1.989 |
| B1 | 6 | 6 | **1,20** (0,44–2,61) | 2,21 (1,37–3,38) | 20 |
| B2 | 170 | 77 | 15,4 (12,1–19,2) | 5,37 (4,00–7,07) | 214 |
| Phân tầng | 6 | 6 | **1,20** (0,44–2,61) | — | 20 |
| B1 tỉa có cấu trúc 0,7 | 400 | 155 | 31,0 (26,3–36,3) | — | 427 |

*Cột đối chiếu: cảnh báo sai chỉ trên các lần thử hoạt động thường ngày (mã D) của 23 đối tượng SA, từ dự đoán đã lưu của LOSO (mô hình float, ngưỡng 0,5), 9,49 giờ. Con số này khác 1,67 và 3,77 ở bảng 4.2.2 vì bảng đó tính trên cả các lần thử ngã và lấy trung bình theo vòng. KTC: khoảng tin cậy Poisson chính xác.*

**Nhận xét.**

1. **B1 và phân tầng không kém đi ở người cao tuổi.** 6 cảnh báo sai trong 5 giờ (1,20 mỗi giờ), không cao hơn mức của nhóm SA (2,21 mỗi giờ; hai khoảng tin cậy chồng lấn). So với B0, số cảnh báo sai giảm **63 lần**. Ba trong sáu cảnh báo sai đến từ SE06, người vận động mạnh nhất nhóm.
2. **B2 và mô hình tỉa có cấu trúc tăng mạnh cảnh báo sai.** B2 lên 15,4 mỗi giờ, gấp khoảng **2,9 lần** chính nó trên nhóm SA (5,37); hai khoảng tin cậy tách rời. Mô hình tỉa có cấu trúc lên 31,0 mỗi giờ. Cảnh báo sai của B2 tập trung ở một người (SE05: 30/77) và ở hai mã chạy bộ D03, D04 (122/170 cửa sổ báo sai); của mô hình tỉa thì ở D03, D04 (302/400) và D02 (44).
3. **Đánh đổi giữa B1 và B2 bị khuếch đại.** Trên nhóm SA, B2 nhạy hơn B1 0,6 điểm và báo sai nhiều hơn khoảng 2,3 lần. Trên nhóm cao tuổi, B2 nhạy hơn 6,7 điểm (trên SE06) và báo sai nhiều hơn **12,8 lần** (trên ADL). Hai mô hình nhỏ có vẻ đã học một quyết định "rộng tay" hơn, nhạy với mọi chuyển động mạnh; B1 học một quyết định hẹp hơn, ít báo sai nhưng cũng bỏ sót những cú ngã có tín hiệu khác với nhóm SA. *(Đây là cách diễn giải, chưa được kiểm chứng bằng phân tích riêng từng lần bỏ sót.)*
4. **Mô hình tỉa có cấu trúc không thay được B1 trong triển khai thật**, dù nhanh nhất và tốn ít vùng nhớ nhất trong các mô hình đơn (mục 4.7.3): ở người cao tuổi nó báo sai gấp 26 lần B1.

### 4.11.4. Chi phí của phân tầng ở người cao tuổi

Tỉ lệ kích hoạt tầng 2 trên hoạt động thường ngày của nhóm SE chỉ **0,32 %**, so với 4,76 % trên nhóm SA (LOSO) và 4,69 % trên tập kiểm định SA của mô hình đã nạp; trên SE06 là 5,07 %. Quy đổi theo cách tính ở mục 4.9.7: độ trễ trung bình 1.801 + 0,0032 × 8.537 ≈ **1.828 µs**, giảm **4,67 lần** so với chạy B1 liên tục, cao hơn mức 3,87 lần của nhóm SA.

Kết quả này trả lời một phần câu hỏi ở mục 4.3.6 về sự phụ thuộc của mức tiết kiệm vào mức vận động, nhưng theo hướng khác với dự đoán ban đầu. Với tầng lọc **ngưỡng**, tỉ lệ kích hoạt tăng vọt ở các mã chạy bộ (39–82 %, mục 4.3.6). Với tầng lọc **DS-CNN nhỏ**, tỉ lệ kích hoạt ở hai mã chạy bộ của nhóm SE chỉ 0,06–0,07 %; mã cao nhất là D13 (10,9 %, chỉ 55 cửa sổ của SE06), tiếp theo là D14 (1,8 %) và D10 (1,2 %). Tầng lọc học được tách "chuyển động mạnh" khỏi "ngã", nên mức tiết kiệm của nó **ít phụ thuộc vào cường độ vận động** hơn hẳn tầng lọc ngưỡng.

### 4.11.5. Kết luận cho bài toán triển khai

- **Phương án khuyến nghị cho người cao tuổi là phân tầng**, giữ được cảnh báo sai thấp nhất (ngang B1) với chi phí tính toán thấp nhất (1,83 ms trung bình). Cái giá là độ nhạy 0,920 trên SE06, kế thừa nguyên vẹn từ B1.
- **Bảng xếp hạng ở mục 4.8.10 cần bổ sung chiều này.** Trên nhóm SA, B2 và phân tầng chia nhau vị trí đầu, và điểm yếu duy nhất của B2 là cảnh báo sai gấp đôi. Trên nhóm cao tuổi, khoảng cách đó thành **12,8 lần** (15,4 so với 1,20 mỗi giờ), nên B2 khó chấp nhận làm mô hình duy nhất cho đối tượng sử dụng chính của đề tài, dù vẫn nhạy hơn.
- **Hướng cải thiện tự nhiên** là thay tầng 2 bằng một mô hình nhạy hơn B1 mà vẫn giữ được ít cảnh báo sai, hoặc dùng B2 làm tầng 2. Hướng này chưa được thử; nếu làm, điểm làm việc vẫn phải chọn trên tập kiểm định SA.

### 4.11.6. Giới hạn

- **Một người ngã.** Độ nhạy ở người cao tuổi chỉ dựa trên 75 lần ngã của SE06.
- **Một lần huấn luyện.** Mỗi kiến trúc chỉ có một mô hình (bản triển khai); chưa đo được phần biến thiên do khởi tạo ngẫu nhiên trên nhóm SE.
- **Đối chiếu khác điều kiện.** Cột đối chiếu nhóm SA dùng mô hình float qua LOSO, còn nhóm SE dùng mô hình INT8 bản triển khai. Mục 4.6 cho thấy lượng tử hóa ít ảnh hưởng tới độ nhạy, nhưng chưa có số liệu tương ứng cho cảnh báo sai trên nhóm SE.
- **Tính đại diện của hoạt động thường ngày** vẫn như mục 4.3.5: các hoạt động được thực hiện có chủ đích, liên tục, gồm cả chạy bộ, nên số cảnh báo sai mỗi giờ là cận trên bi quan so với sinh hoạt thật.

*(Số liệu gốc: `results/caotuoi_tonghop.csv`, `caotuoi_theo_doituong.csv`, `caotuoi_theo_hoatdong.csv`, `caotuoi_summary.json`; nhật ký `results/logs/caotuoi.log`.)*

---

## Phụ lục — Danh mục hình

**Hình khảo sát dữ liệu và B0** (sinh bởi các script khảo sát riêng):

| Tệp | Nội dung | Dùng cho mục |
|---|---|---|
| `figures/kiem_chung_smv.png` | Dạng sóng F01, D13, D18 kèm đỉnh SMV | 4.1.1 |
| `figures/phan_bo_du_lieu.png` | Phân bố tệp theo đối tượng và mã hoạt động | 4.1 |
| `figures/thoiluong_sukien.png` | Phân bố thời lượng sự kiện ngã | Chương 3 |
| `figures/thoiluong_theo_kieunga.png` | Thời lượng sự kiện theo 15 mã ngã | Chương 3 |
| `figures/khaosat_cauhinh_cuaso.png` | Đánh đổi mất cân bằng và bộ nhớ | Chương 3 |
| `figures/b0_nguong.png` | Đường cong đánh đổi theo ngưỡng của B0 | 4.3 |
| `figures/b0_phantich_loi.png` | Đỉnh SMV theo kiểu ngã và theo đối tượng | 4.3.2, 4.3.4 |

**Hình kết quả** (sinh bởi `make_figures.py`, đọc số liệu từ `results/`):

| Tệp | Nội dung | Dùng cho mục |
|---|---|---|
| `figures/h1_sosanh_mohinh.png` | B1 và B2 trên bốn chỉ số, hai mức đánh giá, kèm độ lệch chuẩn | 4.2.3 |
| `figures/h2_hai_dinh_nghia.png` | Đối chiếu định nghĩa sự kiện lỏng và chặt | 4.2.1 |
| `figures/h3_donhay_theo_doituong.png` | Độ nhạy theo từng đối tượng, làm nổi bật SA23 | 4.3.4 |
| `figures/h4_duongcong_tia.png` | Đường cong đánh đổi khi tỉa theo bộ lọc | 4.7.3, 4.7.4 |
| `figures/h5_doichieu_hai_cach_tia.png` | Hai phương pháp tỉa trên ba chỉ số tài nguyên | 4.7.1 |
| `figures/h6_luongtuhoa.png` | Tỉ lệ giảm tệp và vùng nhớ sau lượng tử hóa | 4.6.4, 4.6.6 |
| `figures/h7_kiemchung_h2.png` | Độ nhạy hệ thống và độ nhạy tầng lọc theo tỉ lệ kích hoạt | 4.8.7 |
| `figures/h8_diem_lam_viec.png` | Sáu điểm làm việc: độ nhạy sự kiện và cảnh báo sai theo tỉ lệ kích hoạt | 4.8.5, 4.8.6 |
| `figures/h9_precision_recall.png` | Đường cong Precision–Recall của B1 và B2 | 4.2 |
| `figures/h10_uocluong_vs_dothat.png` | Ước lượng và đo thật: vùng nhớ, độ trễ | 4.9.4, 4.9.5 |
| `figures/h11_bien_danhdoi.png` | Biên đánh đổi sơ bộ ba phương án | 4.10 |

*Đã xác nhận h7–h11 được sinh trên máy (24/10). **Hình h10 phải sinh lại** sau khi sửa số phép tính trong `make_figures.py` (khung phải đang ghi 89,4× và tiêu đề 18,9 lần). Hai tệp cũ `h7_phantang_quet.png` và `h7_phantang_tier2full.png` thuộc phương pháp cũ, không dùng, nên xóa để tránh chèn nhầm. Hình h8 còn lỗi nhãn chồng nhau ở hai điểm 0,999 và 0,9999: sửa dòng `for _, r_ in g.iterrows():` thành `for _, r_ in g[g.target_sens_val <= 0.99].iterrows():`.*

## Việc còn lại, theo thứ tự ưu tiên

0. ~~Sửa hàm đếm số phép tính~~ — đã sửa trực tiếp trên máy ngày 14/11 (`run_cascade.py`, `run_cascade_v2.py`, `make_figures.py`); lỗi đã xác nhận bằng mã nguồn `src/models/cnn.py`. Còn lại: chạy `python make_figures.py` để sinh lại h8 và h10, và `python check_macs.py` nếu muốn xác nhận thêm.
1. **Đo năng lượng** bằng `power_bench` (mục 4.9.10).
2. ~~Nạp hai mô hình tỉa 0,7 lên `fall_bench`~~ — xong ngày 15/11 (mục 4.7.1, 4.7.3). Còn lại cho đường biên: đánh giá sự kiện chặt của mô hình tỉa có cấu trúc (mục 4.10).
3. ~~Đo bản C thuần cho B1 và B2~~ — xong 15/11 (mục 4.9.6), kèm lần đo kiểm tra firmware mới.
4. ~~Giải quyết dấu trục cảm biến, chạy suy luận thời gian thực~~ — xong phần hệ thống 16/11 (`fall_demo`, mục 4.9.9). Còn: thử theo kịch bản có đánh dấu thời điểm, đeo thật ở thắt lưng.
5. ~~Đánh giá B1, B2, phân tầng trên tập âm nhóm cao tuổi và chạy vòng SE06~~ — xong 15/11 (mục 4.11).
6. **Tỉ lệ kích hoạt theo mức vận động** — đã có cho nhóm cao tuổi (mục 4.11.4); còn thiếu bảng cho nhóm SA từ dự đoán đã lưu (mục 4.3.6).
7. Quyết định với RQ1 (quét tần số lấy mẫu) và nhiều hạt giống: làm, hoặc chính thức chuyển thành giới hạn trong đề cương. Hiện đề cương vẫn cam kết cả hai.

## Ghi chú cho bản thảo cuối

- Mọi con số trong chương này phải khớp với tệp trong `results/`. Trước khi nộp, chạy lại toàn bộ script từ môi trường sạch để đối chiếu.
- **Trạng thái ba giả thuyết.** H3: xác nhận đầy đủ trên thiết bị (15/11) — tỉa không cấu trúc 0,7 cho tệp, vùng nhớ, độ trễ như B1 gốc (8.555 so với 8.537 µs); tỉa có cấu trúc 0,7 giảm độ trễ 3,44 lần và vùng nhớ 4,69 lần. H2: vế bất đẳng thức đúng theo cấu trúc và cài đặt đúng; vế "vùng điểm làm việc" đã xác định. H1: phần độ trễ xác nhận (3,87 lần trên nhóm SA; 4,67 lần trên hoạt động thường ngày nhóm cao tuổi, mục 4.11.4), phần năng lượng chờ đo. Nhóm cao tuổi (mục 4.11): phân tầng trùng khít B1 — 1,20 cảnh báo sai mỗi giờ, độ nhạy SE06 0,920; B2 nhạy hơn (0,987) nhưng báo sai 15,4 mỗi giờ. RQ4: kết luận "số phép tính phóng đại chênh lệch" giữ nguyên, hệ số giữa hai họ sửa từ 18,9 xuống 7,9 lần; số đo 15/11 cho thấy sai lệch có cả trong cùng họ (2,89 lần giữa B1 và bản tỉa) và ở cùng cỡ phép tính thì tách kênh chậm hơn (mục 4.9.5); vế thư viện nhân đã đủ ba mô hình: ESP-NN tăng tốc 3,13 / 4,09 / 8,50 lần (tầng lọc / B2 / B1), đổi lại B1 tốn gần gấp ba vùng nhớ (mục 4.9.6).
- **Cảnh báo khi biên tập bản thảo cuối.** Chương này đã trải qua nhiều lần sửa số liệu. Bảng dưới là con số ĐÚNG, lấy từ `results/tong_hop_so_lieu.txt`:

  | Đại lượng | Con số ĐÚNG | Con số KHÔNG dùng |
  |---|---|---|
  | Mức giảm chi phí của phân tầng | **3,87 lần** (độ trễ đo thật); 13,43 lần nếu theo số phép tính | 17,00 lần (số phép tính đếm sai); 16,52 lần (giao thức cũ); 3,86 lần |
  | Số phép nhân cộng — tầng lọc / B2 / B1 | **28.816 / 83.232 / 1.074.080** | 12.016 / 24.032 (bỏ sót lớp tách kênh) |
  | Sai lệch số phép tính so với độ trễ, giữa hai họ kiến trúc | **7,9 lần** | 18,9 lần |
  | Số phép nhân cộng — B1 tỉa có cấu trúc 0,7 | **108.265** | — |
  | Tăng tốc ESP-NN so với C thuần — tầng lọc / B2 / B1 | **3,13 / 4,09 / 8,50 lần** | 3,13 lần cho mọi mô hình |
  | Độ trễ C thuần — B1 | **72.564 µs** | 73.268 µs (lần đo bị watchdog) |
  | Độ trễ ESP-NN — B1 (số báo cáo) | **8.537 µs** (11/09); 8.603 µs là lần kiểm tra firmware 15/11 | — |
  | Độ trễ — B1 tỉa không cấu trúc / có cấu trúc 0,7 | **8.555 / 2.485 µs** | — |
  | Phần chi phí tầng lọc so với tầng phân loại | **21,1 %** đo thật; 2,7 % theo số phép tính | 1,1 % |
  | Độ trễ trung bình phân tầng | **2.208 µs** | 2.211 µs |
  | Độ nhạy sự kiện — phân tầng | **0,9832** | — |
  | Độ nhạy sự kiện — B1 | **0,9861** | 0,9316 (đọc nhầm); 0,9896 (định nghĩa lỏng) |
  | Độ nhạy sự kiện — B2 | **0,9925** | 0,9698 (đọc nhầm); 0,9954 (định nghĩa lỏng) |
  | Độ chính xác sự kiện — B1 | **0,9842** | 0,9925 |
  | Cảnh báo sai mỗi giờ — B1 / B2 / phân tầng | **1,67 / 3,77 / 1,49** | 1,05 |
  | Tổng thời lượng dữ liệu kiểm tra | **16,67 giờ** | 1.356 giờ (sai) |
  | Tổng số sự kiện | **1.723** | 1.725 (sai) |
  | Mức mục tiêu cao nhất của tầng lọc | **0,9999** | 1,000 |
  | Số đối tượng không bỏ sót (ngưỡng theo vòng) | **11/23** | 9/23 |

  **Quy tắc bắt buộc:** trước khi đưa bất kỳ con số nào vào bản thảo cuối, đối chiếu với `results/tong_hop_so_lieu.txt`. Không lấy số từ đầu ra terminal hay từ trí nhớ — đã có lỗi xảy ra vì lý do này.

- **Lỗi đã xảy ra cần tránh lặp lại:** hai lần chạy phân tầng 23 vòng ban đầu ghi vào cùng một tên tệp kết quả vì tên tệp không chứa tên phương án tầng 1, khiến tệp của lần chạy trước bị ghi đè. Số liệu tổng hợp vẫn còn trong nhật ký `results/logs/` nên không mất, và quy ước đặt tên đã được sửa. Khi chạy thêm thí nghiệm mới, luôn kiểm tra tên tệp đầu ra có phân biệt được mọi tham số quan trọng hay không.
- **Trạng thái số vòng LOSO của từng thí nghiệm:** baseline B0, B1, B2 — 23 vòng. Lượng tử hóa B1 và B2 — 23 vòng. Tỉa tỉ lệ 0,7 — 23 vòng; ba tỉ lệ còn lại — 3 vòng. Phân tầng với tầng lọc DS-CNN nhỏ và ngưỡng — 23 vòng; với B2 — 3 vòng. Đo trên thiết bị — không phụ thuộc số vòng; mô hình tỉa nạp lên thiết bị huấn luyện một lần trên toàn nhóm SA.
- Ba lập luận mạnh nhất hiện có: mục 4.3.3 (giới hạn nguyên lý của ngưỡng), mục 4.3.4 (bằng chứng đối chứng trên SA23), mục 4.9.5 và 4.9.7 (số phép tính sai lệch nhiều lần so với đo thật). Mục 4.4 (ngưỡng cố định) vẫn dùng được nhưng phải kèm lưu ý phương pháp đã thêm vào mục đó.
- Dự đoán đã ghi trước, cần kiểm chứng ở bước phân tích lỗi của mô hình học sâu: nhóm F13–F15 (ngã từ tư thế ngồi) có tiếp tục là nhóm khó nhất không, hay mạng nơ-ron xử lý được nhờ nhìn được hình dạng chuỗi thay vì chỉ giá trị đỉnh. Dự đoán về F05 trong đề cương đã bị bác bỏ ở B0 (mục 4.3.2).
- Cần kiểm tra riêng đối tượng SA11: ở lần chạy đầu, B2 sinh 65 cửa sổ cảnh báo sai trên đối tượng này, gấp hơn hai lần mức trung bình 30, trong khi B1 chỉ sinh 25.
- Vùng kích thước giữa B1 và B2 chưa được thăm dò. Mô hình tỉa có cấu trúc 0,7 (3.770 tham số) và DS-CNN nhỏ (801 tham số) là hai điểm đã có; nếu còn thời gian, một mạng tích chập thường cỡ nhỏ làm tầng lọc là hướng đáng thử nhất (mục 4.9.7).
