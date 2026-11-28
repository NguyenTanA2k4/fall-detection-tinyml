# KẾT QUẢ THỰC NGHIỆM VÀ THẢO LUẬN

## Môi trường thực nghiệm

Cấu hình thực nghiệm chung được tóm tắt trong {tab:moitruong}; {fig:smv} kiểm chứng lại phép quy đổi đơn vị trên dữ liệu. Mọi số liệu trong chương lấy từ các tệp kết quả và nhật ký sinh tự động bởi mã nguồn ({tab:pl_ma}, Phụ lục B), không chép tay từ màn hình, nhằm tránh lỗi đọc nhầm cột. Trừ khi ghi chú khác, kết quả chất lượng là trung bình 23 vòng LOSO trên nhóm SA, đánh giá mức sự kiện theo định nghĩa chặt; tổng thời lượng dữ liệu kiểm tra là 16,67 giờ ghi hình, gồm 1.723 sự kiện ngã.

@table Cấu hình thực nghiệm {#tab:moitruong}
| Hạng mục | Giá trị |
| Dữ liệu | SisFall, 50 Hz (quét thêm 10–100 Hz ở {sec:tanso}), cửa sổ 2 s, bước nhảy 1 s, 74.775 cửa sổ, 2,46 % dương |
| Giao thức | LOSO 23 vòng nhóm SA; kiểm định 3 đối tượng SA mỗi vòng |
| Huấn luyện | TensorFlow 2.15.0, TF Model Optimization 0.7.5, Python 3.10; lô 256; hạt giống 42 |
| Ngưỡng quyết định | Cố định 0,5 cho B1, B2 |
| Thiết bị | ESP32-S3 rev. 0.2, 160 MHz, ESP-IDF v5.3, esp-tflite-micro 1.4.0, esp-nn 1.3.2, mức tối ưu biên dịch `-Og` |
| Bộ nhớ heap còn trống trên thiết bị | 266.524 byte, khối liền mạch lớn nhất 204.800 byte (sau khi đã dành tĩnh 120 KB cho vùng nhớ tensor) |

!fig G:smv.png | Kiểm chứng phép quy đổi đơn vị trên dữ liệu: SMV ở trạng thái tĩnh xấp xỉ 1 g; đỉnh va chạm của một cú ngã (F01) so với hai hoạt động thường ngày | 12 {#fig:smv}

## Kết quả ba mô hình đối chứng

### Bảng kết quả chính

{tab:baseline} trình bày kết quả của ba mô hình đối chứng.

@table Kết quả ba mô hình đối chứng, LOSO 23 vòng nhóm SA {#tab:baseline}
| Chỉ số | B0 – ngưỡng | B1 – CNN 1D | B2 – CNN tách kênh |
| Số tham số | — | 33.953 | **2.369** |
| Độ nhạy mức sự kiện | 0,919* | 0,9861 ± 0,0218 | **0,9925 ± 0,0126** |
| Độ chính xác mức sự kiện | — | **0,9842 ± 0,0203** | 0,9656 ± 0,0352 |
| F1 mức sự kiện | — | **0,9849** | 0,9786 |
| Cảnh báo sai mỗi giờ | — | **1,67** | 3,77 |
| Sự kiện bỏ sót / 1.723 | — | 24 | **13** |
| Độ nhạy mức cửa sổ | 0,919 ± 0,092 | 0,9676 ± 0,0303 | **0,9814 ± 0,0236** |
| Độ đặc hiệu | 0,888 ± 0,026 | **0,9952 ± 0,0021** | 0,9872 ± 0,0040 |
| Precision mức cửa sổ | 0,216 ± 0,047 | **0,8700 ± 0,0498** | 0,7161 ± 0,0568 |
| F1 mức cửa sổ | 0,347 ± 0,062 | **0,9150 ± 0,0285** | 0,8266 ± 0,0400 |
| MCC | 0,413 ± 0,063 | **0,9141** | 0,8318 |
@note (*) B0 được chạy trước khi xây dựng định nghĩa chặt, nên độ nhạy mức sự kiện của B0 tính theo định nghĩa lỏng; theo định nghĩa lỏng, B1 đạt 0,9896 và B2 đạt 0,9954. Giá trị sau dấu ± là độ lệch chuẩn giữa 23 đối tượng.

Ba nhận xét chính rút ra từ bảng:

- **Học sâu vượt xa bộ phát hiện ngưỡng.** Precision mức cửa sổ tăng từ 0,216 lên 0,870 (B1) và 0,716 (B2); độ đặc hiệu tăng từ 0,888 lên trên 0,987. MCC tăng từ 0,413 lên 0,914.
- **Mô hình nhỏ hơn 14 lần không kém về độ nhạy.** B2 có 2.369 tham số so với 33.953 của B1 nhưng độ nhạy cao hơn ở cả hai mức; cái giá nằm ở precision và số cảnh báo sai.
- **Hai mức đánh giá xếp hạng hai mô hình ngược nhau** ({fig:h1}), phân tích ở mục kế tiếp.

!fig U:h1_sosanh_mohinh.png | So sánh B1 và B2 qua 23 vòng LOSO ở mức sự kiện và mức cửa sổ; thanh lỗi là độ lệch chuẩn giữa các đối tượng | 13 {#fig:h1}

### Hai mức đánh giá cho hai bức tranh khác nhau

Ở mức cửa sổ, B1 vượt B2 rõ rệt: precision cao hơn 15,4 điểm phần trăm, và đường cong precision–recall gộp 23 vòng của B1 nằm trên của B2 gần như trên toàn dải, với AP lần lượt 0,9727 và 0,9242 ({fig:pr}). Nếu chỉ nhìn mức cửa sổ, B2 sẽ bị loại. Ở mức sự kiện, B2 bỏ sót 13 sự kiện so với 24 của B1, đổi lại số cảnh báo sai mỗi giờ cao hơn gấp đôi (3,77 so với 1,67). Vì thiết bị thật hoạt động theo sự kiện, mức sự kiện mới là mức đánh giá phản ánh trải nghiệm sử dụng; đồng thời đây là một đánh đổi thật sự giữa hai loại lỗi, không phải một lựa chọn hiển nhiên.

!fig G:h9_sa.png | Đường cong precision–recall mức cửa sổ, gộp 23 vòng LOSO nhóm SA; đường chấm là mốc ngẫu nhiên bằng tỉ lệ lớp dương 3,11 % | 9 {#fig:pr}

Chênh lệch giữa hai định nghĩa sự kiện là nhỏ: 0,35 điểm với B1 (0,9896 so với 0,9861) và 0,29 điểm với B2 ({fig:h2}). Điều này cho thấy các cảnh báo của mô hình hầu hết nằm đúng vùng sự kiện. Định nghĩa chặt được chọn làm chỉ số chính không phải vì nó cho con số thấp hơn, mà vì nó tính được hai chỉ số mà định nghĩa lỏng không tính được: độ chính xác mức sự kiện và số cảnh báo sai mỗi giờ.

!fig U:h2_hai_dinh_nghia.png | Độ nhạy mức sự kiện của B1 và B2 theo hai định nghĩa | 10 {#fig:h2}

### Phân tích lỗi của bộ phát hiện ngưỡng

Ngưỡng làm việc trung bình của B0 qua 23 vòng là 3,12 g, độ lệch chuẩn 0,07 g. Phân tích dưới đây áp ngưỡng trung bình này lên toàn bộ cửa sổ của nhóm SA. {tab:b0fa} liệt kê các mã hoạt động thường ngày sinh nhiều cửa sổ vượt ngưỡng nhất.

@table Tỉ lệ cửa sổ vượt ngưỡng 3,12 g theo mã hoạt động thường ngày, nhóm SA {#tab:b0fa}
| Mã | Hoạt động | Cửa sổ vượt ngưỡng / tổng | Tỉ lệ |
| D04 | Chạy bộ nhanh | 1.917 / 2.277 | **84,2 %** |
| D19 | Nhảy với lấy vật trên cao | 456 / 1.265 | 36,0 % |
| D03 | Chạy bộ chậm | 726 / 2.277 | 31,9 % |
| D06 | Lên xuống cầu thang nhanh | 661 / 2.712 | 24,4 % |
| D18 | Bước hụt khi đi bộ | 211 / 1.264 | 16,7 % |
| D11 | Đang ngồi, đổ người vào ghế | 158 / 1.265 | 12,5 % |

Nguồn cảnh báo sai chính không phải các động tác đơn lẻ có đỉnh cao mà là **vận động cường độ trung bình lặp lại**: chạy bộ nhanh tạo hàng trăm cú tiếp đất trong mỗi lần thử, mỗi cú là một đỉnh cục bộ vượt ngưỡng. Về phía bỏ sót, tỉ lệ cửa sổ dương nằm dưới ngưỡng tăng khi tư thế trước khi ngã thấp dần: 0 % khi đang chạy bộ, 4,0 % khi đang đi bộ, 7,3 % khi đang đứng dậy, 10,3 % khi đang ngồi xuống và 18,5 % khi đang ngồi. Dự đoán trong đề cương rằng kiểu ngã khi chạy bộ (F05) là khó nhất bị bác bỏ: F05 không bị bỏ sót lần nào, cái khó của nó nằm ở 21,4 % cửa sổ nền vượt ngưỡng trong phần chạy bộ trước cú ngã.

!fig G:b0_sa.png | Đỉnh SMV của cửa sổ dương theo kiểu ngã (trái) và đỉnh SMV trung vị theo đối tượng (phải) so với ngưỡng 3,12 g của B0, nhóm SA | 15 {#fig:b0}

Đỉnh SMV trung vị của chạy bộ nhanh (3,79 g) cao hơn đỉnh của kiểu ngã khó nhất là ngã về trước khi đang ngồi (3,53 g). Hai phân bố ({fig:b0}) không chỉ chồng lấn mà đảo ngược ở vùng khó, nên **không tồn tại ngưỡng đơn nào** cho kết quả chấp nhận được trên đặc trưng một chiều này. Đây là căn cứ trực tiếp cho sự cần thiết của tầng phân loại phía sau trong kiến trúc phân tầng.

### Biến thiên giữa các đối tượng

Đỉnh SMV trung vị của cửa sổ dương dao động từ 3,24 g (SA23) đến 7,27 g (SA17), chênh hơn hai lần. SA23 là ngoại lệ rõ rệt với 44,9 % cửa sổ dương nằm dưới ngưỡng của B0. Giả thuyết rằng nguyên nhân là khối lượng cơ thể bị bác bỏ: SA08 nhẹ hơn SA23 6,5 kg nhưng có đỉnh trung vị 7,09 g. Nguyên nhân hợp lý hơn là khác biệt trong cách thực hiện động tác ngã mô phỏng hoặc độ chặt của dây đeo. Trên chính đối tượng này, B0 chỉ đạt độ nhạy cửa sổ 0,551, còn B1 và B2 cùng đạt 0,897 ({fig:h3}). Biến thiên mang bản chất hành vi như vậy chỉ được phơi bày khi chia dữ liệu theo đối tượng; nếu chia ngẫu nhiên theo cửa sổ, các cửa sổ của SA23 sẽ có mặt trong tập huấn luyện và che giấu khó khăn này.

!fig U:h3_donhay_theo_doituong.png | Độ nhạy mức cửa sổ theo từng đối tượng của ba mô hình đối chứng | 15 {#fig:h3}

### Cách chọn ngưỡng quyết định {#sec:nguong}

{tab:nguong} so sánh hai cách chọn ngưỡng trên cùng B1. Ngưỡng cố định 0,5 cho độ nhạy cao hơn ở cả hai mức và số đối tượng không bỏ sót sự kiện nào nhiều hơn (14 so với 11), đổi lại precision thấp hơn 3,5 điểm. Nguyên nhân nằm ở tiêu chí của cách chọn theo vòng: luôn lấy ngưỡng cao nhất còn thỏa ràng buộc khiến ngưỡng bị đẩy sát mép, tối ưu cho tập kiểm định nhưng khái quát kém sang đối tượng mới. Kết quả này còn cho thấy một ngưỡng cố định hoạt động tốt trên 23 đối tượng chưa từng thấy, điều kiện cần để triển khai.

@table So sánh hai cách chọn ngưỡng quyết định trên B1 {#tab:nguong}
| Chỉ số | Theo từng vòng | Cố định 0,5 |
| Ngưỡng | 0,40 – 0,91 | 0,5 |
| Độ nhạy mức cửa sổ | 0,956 | **0,969** |
| Độ nhạy mức sự kiện (lỏng) | 0,984 | **0,991** |
| Độ đặc hiệu | **0,997** | 0,995 |
| Precision mức cửa sổ | **0,904** | 0,869 |
| Đối tượng không bỏ sót sự kiện nào | 11/23 | **14/23** |
@note Số liệu từ lần chạy B1 đầu tiên, trước khi có định nghĩa chặt; vì là một lần huấn luyện khác, độ nhạy cửa sổ 0,969 lệch nhẹ so với 0,9676 ở {tab:baseline}.

## Ảnh hưởng của tần số lấy mẫu {#sec:tanso}

{tab:tanso} trình bày kết quả của B1 và B2 khi lặp lại toàn bộ quy trình ở năm tần số lấy mẫu từ 10 đến 100 Hz; mọi thiết lập khác giữ nguyên như mô tả ở Chương 3, và dòng 50 Hz là kết quả chính ở {tab:baseline}. Cột cuối là độ trễ suy luận đo trên ESP32-S3. Số mẫu mỗi cửa sổ thay đổi từ 20 (10 Hz) đến 200 (100 Hz). Cảnh báo sai mỗi giờ là trung bình theo vòng như các bảng khác; số trong ngoặc là tổng số lần cảnh báo sai trên 16,67 giờ; cột bỏ sót tính trên 1.723 sự kiện.

@table B1 và B2 theo tần số lấy mẫu, LOSO 23 vòng nhóm SA, ngưỡng 0,5 {#tab:tanso}
| Mô hình | Tần số (Hz) | Phép nhân cộng | Độ nhạy cửa sổ | Precision cửa sổ | Độ nhạy sự kiện | Bỏ sót | Cảnh báo sai mỗi giờ | Độ trễ INT8 (µs) |
| B1 | 10 | 216.480 | 0,9727 | **0,9537** | 0,9901 | 17 | **0,90** (15) | **3.177** |
| B1 | 20 | 430.880 | 0,9744 | 0,9518 | 0,9901 | 17 | 1,49 (25) | 4.586 |
| B1 | 25 | 527.840 | 0,9722 | 0,9331 | 0,9843 | 27 | 1,55 (26) | 5.197 |
| B1 | 50 | 1.074.080 | 0,9676 | 0,8700 | 0,9861 | 24 | 1,67 (28) | 8.580 |
| B1 | 100 | 2.146.080 | 0,9695 | 0,8101 | **0,9930** | 12 | 1,25 (21) | 15.264 |
| B2 | 10 | 16.672 | 0,9772 | 0,8729 | 0,9919 | 14 | **2,63** (44) | **1.188** |
| B2 | 20 | 33.312 | 0,9755 | 0,8793 | 0,9872 | 22 | 2,81 (47) | 1.654 |
| B2 | 25 | 41.040 | 0,9773 | **0,8846** | 0,9878 | 21 | **2,63** (44) | 1.885 |
| B2 | 50 | 83.232 | 0,9814 | 0,7161 | **0,9925** | 13 | 3,77 (63) | 3.027 |
| B2 | 100 | 166.432 | 0,9769 | 0,6058 | 0,9884 | 20 | 4,66 (78) | 5.495 |
@note Các cột chất lượng là mô hình dấu phẩy động của từng vòng LOSO. Cột độ trễ đo trên ESP32-S3 (160 MHz, ESP-NN) với bản INT8 huấn luyện trên toàn nhóm SA; cả mười mô hình được đo trong cùng một firmware, ba lượt, mỗi lượt 200 lần, chênh lệch giữa các lượt dưới 0,2 %. Dòng 50 Hz đo lại trong cùng lần nạp (8.580 và 3.027 µs), lệch khoảng 0,5 % và 0,2 % so với số đo dùng ở các phần khác (8.537 và 3.020 µs).

!fig G:tanso.png | B1 và B2 theo tần số lấy mẫu: độ nhạy mức sự kiện (a), cảnh báo sai mỗi giờ tính gộp kèm khoảng tin cậy 95 % (b) và precision mức cửa sổ (c); đường chấm đánh dấu 50 Hz | 15.5 {#fig:tanso}

Ba nhận xét rút ra từ {tab:tanso} và {fig:tanso}:

- **Độ nhạy mức sự kiện không phụ thuộc rõ vào tần số trong dải 10–100 Hz.** B1 dao động 0,984–0,993, B2 dao động 0,987–0,993, không có xu hướng đơn điệu và chênh lệch cùng cỡ với dao động giữa các lần huấn luyện. Không tìm thấy điểm gãy: hạ xuống 10 Hz không làm mất độ nhạy. Kết quả phù hợp với nhận định của Villa và Casilari {ref:villa2026} rằng tần số khoảng 20 Hz, thậm chí 10 Hz, đã đủ độ phân giải thời gian cho bài toán phát hiện té ngã.
- **Precision mức cửa sổ và cảnh báo sai có xu hướng tốt hơn ở tần số thấp.** Precision của B1 tăng từ 0,81 ở 100 Hz lên 0,95 ở 10 Hz; của B2 từ 0,61 lên 0,87. Cảnh báo sai của B2 giảm từ 78 lần ở 100 Hz xuống 44 lần ở 10 Hz, chênh lệch có ý nghĩa thống kê (kiểm định nhị thức chính xác hai phía, có điều kiện trên tổng số cảnh báo, p = 0,003; chưa hiệu chỉnh cho nhiều phép so sánh và chưa tính đến việc dữ liệu là ghép cặp); so với 50 Hz, mức giảm của B2 (63 xuống 44 lần, p = 0,08) và của B1 (28 xuống 15 lần, p = 0,07) mới ở ngưỡng gợi ý, chưa đủ để khẳng định. Trên nhóm cao tuổi, xu hướng này rõ hơn nhiều ({sec:caotuoitanso}).
- **Độ trễ đo trên thiết bị giảm chậm hơn số phép tính.** Số phép nhân cộng giảm tỉ lệ thuận với tần số: ở 10 Hz, B1 cần 216.480 và B2 cần 16.672, bằng một phần năm so với 50 Hz. Độ trễ đo được chỉ giảm 2,70 lần với B1 (3.177 so với 8.580 µs) và 2,55 lần với B2 (1.188 so với 3.027 µs). Trong mỗi mô hình, độ trễ tuyến tính gần như hoàn toàn theo số phép tính (R² ≥ 0,9996, sai lệch lớn nhất 1,9 %), khoảng 1,87 ms cộng 6,2 ns mỗi phép tính với B1 và 0,69 ms cộng 28,7 ns với B2 ({fig:tanso_dotre}). Hệ số chặn là phần chi phí không tỉ lệ với số phép tính: ở 10 Hz phần này chiếm khoảng 59 % độ trễ của cả hai mô hình, so với 22–23 % ở 50 Hz, nên hạ tần số thêm nữa sẽ cho lợi ích ngày càng nhỏ. Vùng nhớ tensor đo được giảm từ 28,84 xuống 25,09 KB với B1 và từ 7,00 xuống 4,62 KB với B2; kích thước tệp không đổi (47.240 và 15.984 byte) vì lớp gộp trung bình toàn cục làm số tham số không phụ thuộc độ dài cửa sổ.

!fig G:tanso_dotre.png | Độ trễ suy luận INT8 đo trên ESP32-S3 (160 MHz, ESP-NN) theo tần số lấy mẫu (a) và theo số phép nhân cộng, kèm đường hồi quy tuyến tính, của B1 (b) và B2 (c) | 15.5 {#fig:tanso_dotre}

Cần lưu ý hai yếu tố gây nhiễu khi diễn giải. Thứ nhất, kiến trúc giữ nguyên kích thước bộ lọc 5 mẫu, nên mỗi lớp tích chập nhìn 0,5 giây ở 10 Hz nhưng chỉ 0,1 giây ở 50 Hz; thí nghiệm này không tách được ảnh hưởng của tần số khỏi ảnh hưởng của trường nhìn, và kết luận chính xác là “kiến trúc hiện tại chạy ở tần số thấp hơn” cho kết quả không kém. Thứ hai, quy tắc gán nhãn tính theo mẫu làm tỉ lệ cửa sổ dương thay đổi nhẹ theo tần số (2,65 % ở 10 Hz, 2,46 % ở 50 Hz, 2,40 % ở 25 Hz): ở tần số thấp, đỉnh SMV dễ rơi đúng giữa hai tâm cửa sổ hơn nên cả hai cửa sổ cùng mang nhãn dương. Yếu tố này chỉ ảnh hưởng chỉ số mức cửa sổ ở mức vài phần trăm, hầu như không ảnh hưởng chỉ số mức sự kiện, và không giải thích được mức tăng precision ở trên vì 25 Hz có ít cửa sổ dương hơn 50 Hz nhưng precision vẫn cao hơn rõ.

**Lặp lại với nhiều hạt giống.** Vì B1 ở 10 Hz được đề xuất ở {sec:xephang}, toàn bộ 23 vòng LOSO của B1 ở 10 Hz và ở 50 Hz được chạy lại với ba hạt giống huấn luyện khác, giữ nguyên cách chia dữ liệu, để so sánh ghép cặp theo từng hạt giống ({tab:hatgiongloso}).

@table B1 ở 10 Hz và 50 Hz với bốn hạt giống huấn luyện, LOSO 23 vòng nhóm SA, mô hình dấu phẩy động, ngưỡng 0,5 {#tab:hatgiongloso}
| Hạt giống | 10 Hz: độ nhạy sự kiện | 10 Hz: bỏ sót | 10 Hz: cảnh báo sai | 50 Hz: độ nhạy sự kiện | 50 Hz: bỏ sót | 50 Hz: cảnh báo sai |
| 42 | 0,9901 | 17 | 15 (0,90/giờ) | 0,9861 | 24 | 28 (1,67/giờ) |
| 1 | **0,9953** | **8** | 18 (1,08/giờ) | 0,9849 | 26 | 23 (1,37/giờ) |
| 2 | 0,9924 | 13 | 20 (1,20/giờ) | 0,9849 | 26 | 27 (1,61/giờ) |
| 3 | 0,9924 | 13 | 15 (0,90/giờ) | 0,9872 | 22 | 19 (1,14/giờ) |
| Trung bình | **0,9926** | **12,75** | **17,0 (1,02/giờ)** | 0,9858 | 24,50 | 24,25 (1,45/giờ) |
@note Bỏ sót tính trên 1.723 cú ngã. Hạt giống 42 là dòng 10 Hz và 50 Hz của {tab:tanso}. Trung bình độ nhạy cửa sổ 0,9750 ở 10 Hz và 0,9674 ở 50 Hz; precision cửa sổ 0,9539 và 0,8778. Phân tầng ở 50 Hz (một lần chạy): 0,9872, bỏ sót 22, 25 cảnh báo sai.

Ở cả bốn hạt giống, B1 ở 10 Hz vừa bỏ sót ít hơn vừa báo sai ít hơn B1 ở 50 Hz. Dải độ nhạy mức sự kiện của hai tần số không chồng lấn nhau (0,9901–0,9953 so với 0,9849–0,9872): trung bình 10 Hz bỏ sót 12,75 cú ngã so với 24,50, tức giảm khoảng một nửa, và báo sai 17,0 so với 24,25 lần. Với bốn cặp, kiểm định dấu chỉ đạt p = 0,125 (giá trị nhỏ nhất có thể với bốn cặp), nên kết quả được diễn đạt là “nhất quán qua mọi lần lặp” thay vì “có ý nghĩa thống kê”. Như vậy, trên nhóm SA, hạ tần số xuống 10 Hz không chỉ giữ được mà còn cải thiện nhẹ độ nhạy so với 50 Hz, rõ hơn nhận định “độ nhạy không phụ thuộc rõ vào tần số” rút ra từ một lần chạy ở trên: với B1, chênh lệch giữa 10 Hz và 50 Hz lớn hơn mức dao động giữa các hạt giống. Nguyên nhân có thể là trường nhìn dài hơn của bộ lọc ở tần số thấp, chưa được tách riêng.

## Kết quả nén mô hình

### Lượng tử hóa

{tab:quant} và {fig:quant} trình bày kết quả bốn biến thể lượng tử hóa trên 23 vòng.

@table Kết quả lượng tử hóa, LOSO 23 vòng; vùng nhớ là ước lượng bằng tổng kích thước tensor {#tab:quant}
| Mô hình | Biến thể | Tệp (KB) | Vùng nhớ ước lượng (KB) | Độ nhạy cửa sổ | Precision | Độ nhạy sự kiện (lỏng) |
| B1 | FP32 TFLite | 138,84 | 392,93 | 0,9694 | 0,8691 | 0,9913 |
| B1 | INT8 động | 44,46 (32,0 %) | 215,84 (54,9 %) | 0,9699 | 0,8686 | 0,9925 |
| B1 | INT8 toàn phần | 46,13 (33,2 %) | 85,66 (21,8 %) | **0,9716** | 0,8659 | **0,9936** |
| B2 | FP32 TFLite | 17,44 | 92,99 | 0,9814 | 0,7161 | 0,9954 |
| B2 | INT8 động | 14,87 (85,3 %) | 90,22 (97,0 %) | 0,9814 | 0,7157 | 0,9954 |
| B2 | INT8 toàn phần | 15,61 (89,5 %) | 23,51 (25,3 %) | **0,9837** | 0,7030 | **0,9965** |

!fig U:h6_luongtuhoa.png | Kích thước tệp và vùng nhớ tensor của các biến thể lượng tử hóa so với mốc FP32 | 13 {#fig:quant}

Bốn kết luận rút ra:

- **Lượng tử hóa toàn phần không làm suy giảm độ nhạy.** Lưu ý rằng mọi vùng nhớ trong {tab:quant} là ước lượng; bản dấu phẩy động chưa được đo trên thiết bị. Độ nhạy tăng nhẹ khoảng 0,002 ở cả hai mô hình, nằm trong phạm vi nhiễu; precision giảm 0,3 điểm với B1 và 1,3 điểm với B2. Điều kiện để đạt kết quả này là tập dữ liệu đại diện chứa đủ mẫu của cả hai lớp.
- **Lợi ích nằm ở vùng nhớ tensor, không phải dung lượng tệp.** Với B2, lượng tử hóa toàn phần chỉ làm tệp nhỏ đi 10,5 % nhưng cắt vùng nhớ tensor còn một phần tư. Vì vùng nhớ mới là ràng buộc thật trên vi điều khiển, đây mới là lợi ích đáng kể.
- **Lượng tử hóa động là lựa chọn kém nhất cho vi điều khiển.** Kích hoạt vẫn ở dạng dấu phẩy động nên vùng nhớ của B2 gần như không giảm (97,0 %).
- **Hiệu quả nén tệp phụ thuộc kích thước mô hình.** Tệp TensorFlow Lite có phần mô tả cấu trúc gần như cố định khoảng 13 KB. Trọng số INT8 chiếm 71,9 % tệp của B1 nhưng chỉ 14,8 % tệp của B2, nên cùng mức nén trọng số bốn lần, tệp của B1 giảm ba lần còn tệp của B2 gần như không đổi.

### Tỉa không cấu trúc và kiểm chứng giả thuyết H3

{tab:tiakct} cho thấy bốn tỉ lệ tỉa không cấu trúc, từ 30 % đến 85 % trọng số bị đưa về 0, cho ba chỉ số tài nguyên tĩnh **giống hệt mô hình gốc**; {fig:haicachtia} đặt kết quả này cạnh tỉa có cấu trúc. Kết quả giữ nguyên khi chạy lại tỉ lệ 0,70 trên đủ 23 vòng.

@table Tài nguyên tĩnh của B1 sau tỉa không cấu trúc (INT8 toàn phần) {#tab:tiakct}
| Tỉ lệ tỉa | Độ thưa đạt được | Số tham số | Tệp (KB) | Vùng nhớ ước lượng (KB) |
| Gốc | 0 | 33.953 | 46,13 | 85,66 |
| 0,30 | 0,30 | 33.953 | 46,13 | 85,66 |
| 0,50 | 0,50 | 33.953 | 46,13 | 85,66 |
| 0,70 | 0,70 | 33.953 | 46,13 | 85,66 |
| 0,85 | 0,85 | 33.953 | 46,13 | 85,66 |

Để kiểm chứng vế thời gian chạy, mô hình tỉa không cấu trúc 0,70 được nạp lên ESP32-S3 ({tab:tiakctdev}). Tệp mô hình dài đúng 47.240 byte như B1 gốc, vùng nhớ đo thật trùng khít 28,84 KB, và độ trễ chênh 0,2 %, nhỏ hơn độ tản mát của chính phép đo (1,3 %); so với B1 đo trên cùng phiên bản firmware (8.603 µs), mô hình tỉa còn nhanh hơn 0,6 %. Như vậy **giả thuyết H3 được xác nhận ở cả ba đại lượng (tệp, vùng nhớ, độ trễ)**: đưa 70 % trọng số về 0 không đem lại lợi ích tài nguyên nào, vì thư viện suy luận lưu và nhân tensor dày, kể cả các phần tử bằng 0.

@table B1 gốc và B1 tỉa không cấu trúc 0,70 đo trên ESP32-S3 {#tab:tiakctdev}
| Đại lượng | B1 gốc | B1 tỉa không cấu trúc 0,70 |
| Trọng số bằng 0 | ≈ 0 % | 70,0 % |
| Kích thước tệp | 47.240 byte | 47.240 byte |
| Vùng nhớ tensor đo thật | 28,84 KB | 28,84 KB |
| Độ trễ | 8.537 µs | 8.555 µs (+0,2 %) |
| Golden vectors | 8/8 đạt | 8/8 đạt |

!fig U:h5_doichieu_hai_cach_tia.png | Số tham số, kích thước tệp và vùng nhớ tensor của hai cách tỉa theo tỉ lệ tỉa | 15 {#fig:haicachtia}

Về chất lượng, ở ba tỉ lệ đầu F1 gần như không đổi; ở tỉ lệ 0,85, precision tụt từ 0,880 xuống 0,802 và F1 giảm 3,96 điểm. Dấu hiệu này chỉ dựa trên một điểm dữ liệu chạy 3 vòng nên được ghi nhận là xu hướng, không phải kết luận.

### Tỉa có cấu trúc

{tab:tiacct} và {fig:tiacct} trình bày tài nguyên và chất lượng của tỉa theo bộ lọc. Do mô hình gốc dao động giữa các lần chạy, chất lượng chỉ được so sánh với mô hình gốc huấn luyện trong cùng lần chạy.

@table Tỉa có cấu trúc B1: tài nguyên và chất lượng so với mô hình gốc cùng lần chạy {#tab:tiacct}
| Tỉ lệ | Số vòng | Tham số | Tệp (KB) | Độ nhạy cửa sổ (tỉa / gốc) | Precision (tỉa / gốc) | F1 (tỉa / gốc) |
| 0,30 | 3 | 17.358 | 28,96 | 0,943 / 0,951 | 0,830 / 0,855 | 0,881 / 0,900 |
| 0,50 | 3 | 9.329 | 20,38 | 0,938 / 0,947 | 0,810 / 0,855 | 0,868 / 0,898 |
| 0,70 | 3 | 3.770 | 14,20 | 0,947 / 0,947 | 0,795 / 0,845 | 0,864 / 0,893 |
| **0,70** | **23** | **3.770** | **14,20** | **0,977 / 0,972** | **0,780 / 0,866** | **0,866 / 0,915** |
| 0,85 | 3 | 1.310 | 11,26 | 0,965 / 0,947 | 0,682 / 0,880 | 0,798 / 0,911 |

!fig U:h4_duongcong_tia.png | Độ nhạy, precision và vùng nhớ tensor ước lượng theo tỉ lệ tỉa có cấu trúc | 12 {#fig:tiacct}

Phát hiện chính là **độ nhạy không suy giảm có hệ thống, trong khi precision thì có**: trên 23 vòng, mô hình tỉa 0,70 có độ nhạy cửa sổ 0,977 so với 0,972 của mô hình gốc, nhưng precision giảm 8,6 điểm. Mức giảm precision tăng dần theo tỉ lệ tỉa, từ 2,5 điểm ở 0,30 tới 19,8 điểm ở 0,85. Xu hướng mô hình nhỏ hơn giữ độ nhạy nhưng báo động rộng tay hơn lặp lại đúng quan sát khi so sánh B2 với B1. Tỉ lệ 0,70 được chọn làm cấu hình đại diện vì là tỉ lệ cao nhất trước điểm gãy của precision; lựa chọn này dựa trên kết quả 3 vòng, chỉ quyết định cấu hình nào được khảo sát sâu hơn chứ không dùng để báo cáo con số tốt nhất.

Mô hình tỉa có cấu trúc 0,70 còn [10, 19, 19] bộ lọc và 108.265 phép nhân cộng. Đo trên ESP32-S3 ({tab:tiacctdev}), tỉa theo bộ lọc tạo ra **mức giảm thật**: độ trễ giảm 3,44 lần và vùng nhớ giảm 4,69 lần, đúng như phần sau của H3. Tuy nhiên mức giảm độ trễ chỉ bằng khoảng một phần ba mức giảm số phép tính (9,92 lần), dù hai mô hình cùng họ tích chập thường; hiện tượng này được phân tích ở {sec:mac}.

@table B1 gốc và B1 tỉa có cấu trúc 0,70 đo trên ESP32-S3 {#tab:tiacctdev}
| Đại lượng | B1 gốc | B1 tỉa có cấu trúc 0,70 | Giảm |
| Số tham số | 33.953 | 3.770 | 9,01 lần |
| Số phép nhân cộng | 1.074.080 | 108.265 | 9,92 lần |
| Kích thước tệp | 47.240 byte | 14.536 byte | 3,25 lần |
| Vùng nhớ tensor đo thật | 28,84 KB | 6,15 KB | 4,69 lần |
| Độ trễ | 8.537 µs | 2.485 µs | 3,44 lần |

**So với một mô hình nhỏ thiết kế từ đầu.** Mô hình tỉa 0,70 có nhiều hơn B2 59 % tham số và 30 % phép tính, nhưng trên thiết bị lại nhanh hơn B2 18 % (2.485 so với 3.020 µs) và dùng ít vùng nhớ hơn (6,15 so với 7,00 KB); trên 23 vòng, precision của nó cao hơn khoảng 8 điểm (0,780 so với 0,703, hai số lấy từ hai lượt chạy khác nhau) với độ nhạy tương đương. Vì vậy không thể kết luận rằng thiết kế nhỏ từ đầu tốt hơn nén dần một mô hình lớn. Tuy nhiên, như sẽ thấy ở {sec:caotuoi}, trên nhóm cao tuổi mô hình tỉa này báo sai nhiều hơn hẳn, nên lợi thế trên nhóm SA không mang sang được.

## Kết quả kiến trúc suy luận phân tầng

### Cách huấn luyện tầng phân loại

Giả thiết ban đầu cho rằng tầng phân loại nên được huấn luyện trên đúng phân bố đã lọc qua tầng 1. {tab:tier2} cho thấy giả thiết này sai với mức rất lớn.

@table Độ nhạy mức cửa sổ của hệ thống theo cách huấn luyện tầng phân loại (giai đoạn khảo sát, 3 vòng) {#tab:tier2}
| Tầng lọc | Cửa sổ còn lại sau lọc | Mẫu dương trong tập còn lại | Tầng 2 huấn luyện trên dữ liệu đã lọc | Tầng 2 huấn luyện trên toàn bộ | Chênh lệch |
| Ngưỡng | 9.010 (19,3 %) | khoảng 16 % | 0,916 | **0,938** | +2,2 điểm |
| DS-CNN nhỏ | 2.335 (5,0 %) | khoảng 62 % | 0,732 | **0,960** | **+22,9 điểm** |
| DS-CNN (B2) | 2.015 (4,3 %) | khoảng 72 % | 0,779 | **0,960** | **+18,1 điểm** |
@note Số liệu giai đoạn khảo sát, trước khi sửa phương pháp chọn điểm làm việc: điểm làm việc của tầng lọc được chọn trên tập kiểm tra, và hai cột độ nhạy không ở cùng một điểm làm việc (tỉ lệ kích hoạt khi đánh giá lần lượt 24,0 % và 24,0 %; 4,4 % và 4,9 %; 4,8 % và 4,3 %). Hai cột đầu là số cửa sổ huấn luyện còn lại sau khi lọc tại điểm hiệu chuẩn dùng để dựng tập huấn luyện cho tầng phân loại, nên tỉ lệ ở đây khác tỉ lệ kích hoạt khi đánh giá. Mức chênh 18–23 điểm lớn hơn nhiều so với sai lệch do cách chọn điểm (dưới 1 điểm), nên kết luận định tính không đổi.

Khi tầng lọc là mạng nơ-ron, tập huấn luyện của tầng phân loại chỉ còn khoảng 2.000 cửa sổ cho một mô hình 33.953 tham số, đồng thời tỉ lệ mẫu dương bị đẩy lên 62–72 % thay vì khoảng 3 % của tập huấn luyện nhóm SA. Quá khớp và phân bố lớp bị đảo khiến độ nhạy giảm tới 22,9 điểm; thí nghiệm hiện có không tách riêng được hai nguyên nhân này. **Kết luận thiết kế:** tầng phân loại phải được huấn luyện trên toàn bộ dữ liệu. Mọi kết quả tiếp theo dùng cách huấn luyện này.

### Kết quả theo điểm làm việc

{tab:cascade} trình bày kết quả phân tầng với tầng lọc DS-CNN nhỏ tại sáu mức mục tiêu chọn trên tập kiểm định. Số liệu lấy từ lượt chạy thứ hai, lượt có ghi kèm mốc B1 chạy liên tục trên cùng các mô hình (xem {tab:h1}). So với cách làm cũ chọn điểm làm việc trên tập kiểm tra, ở tỉ lệ kích hoạt gần nhau (4,8 % và 4,9 %), độ nhạy cửa sổ của cách làm mới (0,9688) chỉ thấp hơn cách làm cũ (0,9694) 0,06 điểm. Lượt chạy đầu cho chênh lệch 0,58 điểm, nhưng phần lớn đến từ tầng lọc của riêng vòng SA01, vòng duy nhất cho kết quả khác giữa hai lượt chạy. Mức lạc quan của cách làm cũ vì vậy nhỏ hơn dao động giữa các lượt chạy; giá trị của việc sửa phương pháp nằm ở tính đúng đắn của quy trình hơn là ở con số.

@table Kiến trúc phân tầng với tầng lọc DS-CNN nhỏ, LOSO 23 vòng {#tab:cascade}
| Mục tiêu độ nhạy tầng lọc (kiểm định) | Tỉ lệ kích hoạt | Độ nhạy tầng lọc (kiểm tra) | Độ nhạy sự kiện | Độ chính xác sự kiện | Cảnh báo sai mỗi giờ |
| 0,900 | 3,67 % | 0,9127 | 0,9287 | 0,9908 | 0,90 |
| 0,950 | 4,16 % | 0,9627 | 0,9751 | 0,9892 | 1,14 |
| **0,980** | **4,81 %** | **0,9858** | **0,9872** | **0,9859** | **1,49** |
| 0,990 | 6,32 % | 0,9904 | 0,9884 | 0,9842 | 1,67 |
| 0,999 | 41,18 % | 0,9971 | 0,9913 | 0,9837 | 1,73 |
| 0,9999 | 41,92 % | 0,9983 | 0,9913 | 0,9837 | 1,73 |
| *B1 chạy liên tục (cùng lượt)* | *100 %* | — | *0,9913* | *0,9837* | *1,73* |

!fig G:h8_lan2.png | Độ nhạy mức sự kiện (trái) và cảnh báo sai mỗi giờ (phải) theo tỉ lệ kích hoạt tầng phân loại, hai phương án tầng lọc (DS-CNN nhỏ: lượt chạy thứ hai; tầng lọc ngưỡng: lượt chạy riêng) | 15 {#fig:diemlamviec}

Số liệu ({fig:diemlamviec}) cho thấy một **điểm gãy** giữa mức 0,990 và 0,999: tỉ lệ kích hoạt tăng 6,5 lần (6,32 % lên 41,18 %) trong khi độ nhạy sự kiện chỉ tăng 0,29 điểm. So sánh hai mức 0,999 và 0,9999 cho thấy hiện tượng bão hòa: độ nhạy tầng lọc tăng nhưng mọi chỉ số của hệ thống đứng yên và trùng với B1 chạy liên tục, tức những cửa sổ lọt thêm đều bị tầng phân loại loại bỏ. Mức 0,980 được chọn làm điểm làm việc chính theo chi phí biên: từ 0,950 lên 0,980, mỗi điểm phần trăm độ nhạy sự kiện tốn khoảng 5.700 phép nhân cộng trung bình mỗi cửa sổ; từ 0,980 lên 0,990 tốn khoảng 140.000, gấp khoảng 24 lần.

### Kiểm chứng giả thuyết H2

Toàn dải điểm làm việc được quét để kiểm tra bất đẳng thức của H2: 40 mức × 23 vòng = 920 điểm với tầng lọc DS-CNN nhỏ và 60 mức × 23 vòng = 1.380 điểm với tầng lọc ngưỡng. **Không có điểm nào** mà độ nhạy hệ thống vượt độ nhạy của tầng lọc ({fig:h2check}). Cần nói rõ rằng ở mức cửa sổ, bất đẳng thức này đúng theo cấu trúc, vì hệ thống chỉ báo dương khi cả hai tầng cùng báo dương; phép đếm 0 vi phạm vì vậy chủ yếu kiểm chứng tính đúng của cài đặt. Phần có giá trị thực nghiệm của H2 là vùng điểm làm việc mà chi phí giảm nhanh trong khi độ nhạy gần như giữ nguyên: vùng này nằm ở mức mục tiêu 0,95–0,99, tỉ lệ kích hoạt 4–6 %, và cận trên do tầng lọc đặt ra thôi ràng buộc từ khoảng mức 0,999 trở lên.

!fig G:h7_lan2.png | Độ nhạy của toàn hệ thống (nét liền) luôn nằm dưới độ nhạy của riêng tầng lọc (nét đứt) | 12 {#fig:h2check}

### Kiểm chứng giả thuyết H1

Đề cương phát biểu H1 với tầng lọc là một điều kiện ngưỡng, và đại lượng kiểm chứng là số lần chạy mạng nơ-ron. Thiết kế chính đã chuyển sang tầng lọc DS-CNN nhỏ sau khi so sánh hai phương án ({tab:tanglocss}); với tầng lọc này, mỗi cửa sổ vẫn chạy một mạng nơ-ron nhỏ, nên số lần chạy mạng nơ-ron không giảm mà chỉ số lần chạy **tầng phân loại** giảm, còn 4,81 %. Vì vậy H1 được kiểm chứng theo đại lượng thay thế là độ trễ suy luận trung bình (và năng lượng suy luận, {sec:nangluong}); chỉ phương án tầng lọc ngưỡng mới thỏa đúng vế giảm số lần chạy mạng nơ-ron (tỉ lệ kích hoạt 17,36 %; kết quả đầy đủ ở {tab:pl_nguong}, Phụ lục A). {tab:h1} so sánh phân tầng tại điểm làm việc chính với chính tầng phân loại của từng vòng chạy trên mọi cửa sổ, trong cùng lượt huấn luyện, cùng mô hình INT8, cùng định nghĩa sự kiện chặt và cùng 16,67 giờ dữ liệu. Đây là mốc so sánh đúng: chênh lệch giữa hai cột chỉ do tầng lọc gây ra.

@table Phân tầng tại điểm làm việc chính so với tầng phân loại B1 chạy liên tục trong cùng lượt {#tab:h1}
| Chỉ số | Phân tầng | B1 chạy liên tục | Chênh lệch |
| Tỉ lệ kích hoạt tầng phân loại | 4,81 % | 100 % | — |
| Độ nhạy mức sự kiện | 0,9872 | **0,9913** | −0,41 điểm |
| Số sự kiện bỏ sót (trên 1.723) | 22 | **15** | +7 |
| Độ chính xác mức sự kiện | **0,9859** | 0,9837 | +0,22 điểm |
| Cảnh báo sai mỗi giờ | **1,49** | 1,73 | −0,24 |
| Số phép nhân cộng trung bình mỗi cửa sổ | 80.447 | 1.074.080 | giảm 13,35 lần |
| Độ trễ trung bình mỗi cửa sổ trên ESP32-S3 | **2.211 µs** | 8.537 µs | **giảm 3,86 lần** |
@note Độ trễ của phân tầng tính theo {eq:latcascade} từ số đo của từng tầng. So với B1 đối chứng dấu phẩy động ở {tab:baseline} (0,9861, một lần huấn luyện khác), phân tầng cao hơn 0,11 điểm; chênh lệch này nằm trong dao động giữa các lần huấn luyện nên không dùng để kết luận.

**H1 được xác nhận theo đại lượng độ trễ.** Ở lượt chạy trong {tab:h1}, phân tầng giảm độ trễ trung bình 3,86 lần với độ nhạy mức sự kiện giảm 0,41 điểm (bỏ sót 22 so với 15, thêm 7 sự kiện), còn độ chính xác sự kiện và cảnh báo sai tốt hơn nhẹ vì tầng lọc loại trước phần lớn cửa sổ nhiễu. Để biết mức giảm này có ổn định không, phân tầng được chạy lại với ba hạt giống huấn luyện khác, giữ nguyên cách chia dữ liệu; mỗi lần chạy có mốc B1 INT8 chạy liên tục của chính lần đó ({tab:hatgiongphantang}).

@table Phân tầng tại mức 0,980 so với B1 INT8 chạy liên tục cùng lượt, bốn hạt giống huấn luyện {#tab:hatgiongphantang}
| Hạt giống | Tỉ lệ kích hoạt | Độ trễ ước lượng | Độ nhạy sự kiện (PT / B1) | Bỏ sót (PT / B1) | Bỏ sót thêm | Cảnh báo sai (PT / B1) |
| 42 | 4,81 % | 2.211 µs | 0,9872 / 0,9913 | 22 / 15 | **7** | 25 / 29 |
| 1 | 4,75 % | 2.206 µs | 0,9768 / 0,9820 | 40 / 31 | 9 | 21 / 27 |
| 2 | 4,63 % | 2.196 µs | 0,9791 / 0,9867 | 36 / 23 | 13 | 26 / 29 |
| 3 | 5,00 % | 2.228 µs | 0,9797 / 0,9878 | 35 / 21 | 14 | 18 / 20 |
| Trung bình | 4,80 % | 2.210 µs | 0,9807 / 0,9870 | 33,25 / 22,50 | 10,75 | 22,5 / 26,25 |
@note PT: phân tầng. Ngưỡng tầng lọc được chọn lại trên tập kiểm định ở mỗi lần chạy; độ trễ ước lượng theo {eq:latcascade} từ số đo của từng tầng. Bỏ sót tính trên 1.723 sự kiện. Hạt giống 42 là lượt chạy ở {tab:h1}.

Qua bốn hạt giống, tỉ lệ kích hoạt (4,63–5,00 %) và độ trễ ước lượng (2.196–2.228 µs, tức giảm 3,83–3,89 lần) gần như không đổi, và phân tầng luôn báo sai ít hơn B1 cùng lượt. Mức giảm độ nhạy lặp lại ở cả bốn lần nhưng lớn hơn lượt chạy chính: thêm 7 đến 14 sự kiện bị bỏ sót, tức 0,41–0,81 điểm, trung bình 0,62 điểm; lượt chạy ở {tab:h1} là trường hợp thuận lợi nhất. Chiều của chênh lệch là hệ quả cấu trúc: vì hai cột dùng cùng mô hình, mọi cửa sổ phân tầng báo dương thì B1 cũng báo dương, nên phân tầng không thể phát hiện sự kiện mà B1 bỏ sót (trên 92 cặp vòng và hạt giống, không cặp nào phân tầng bỏ sót ít hơn, 25 cặp bỏ sót nhiều hơn). Câu hỏi thực sự là độ lớn. Việc mức 0,4–0,8 điểm có "không đáng kể" theo phát biểu của H1 hay không là đánh giá thực tiễn: khóa luận coi đây là cái giá chấp nhận được để đổi lấy độ trễ giảm 3,86 lần, nhưng nêu rõ để người triển khai tự cân nhắc. Nếu cần giữ độ nhạy, mức mục tiêu 0,99 cho mất mát nhỏ hơn rõ (thêm 1–5 sự kiện, trung bình 0,16 điểm) với độ trễ ước lượng trung bình 2.318 µs (giảm 3,68 lần); điểm làm việc chính vẫn giữ 0,98 vì đã được chốt trước trên tập kiểm định, còn so sánh này đọc trên tập kiểm tra nên chỉ để tham khảo. Con số đưa vào kết luận là 3,86 lần theo độ trễ suy luận ghép từ số đo từng tầng, không phải 13,35 lần theo số phép tính; nguyên nhân của chênh lệch được phân tích ở {sec:tietkiem}. Vế năng lượng của H1 được kiểm chứng ở {sec:nangluong}: năng lượng suy luận trung bình giảm 4,31 lần, nhưng năng lượng toàn hệ thống gần như không đổi vì công suất nền của bo chiếm trên 99 %.

### Đối chiếu hai phương án tầng lọc

@table Hai phương án tầng lọc tại mức mục tiêu 0,980 {#tab:tanglocss}
| Chỉ số | Tầng lọc ngưỡng | Tầng lọc DS-CNN nhỏ |
| Tham số / vùng nhớ tầng lọc | 0 / ≈ 0 KB | 801 / 4,78 KB |
| Độ trễ tầng lọc | ≈ 0 (khoảng 300 phép tính) | 1.801 µs |
| Tỉ lệ kích hoạt | 17,36 % | **4,81 %** |
| Độ nhạy mức sự kiện | 0,9571 | **0,9872** |
| Độ chính xác mức sự kiện | **0,9919** | 0,9859 |
| Cảnh báo sai mỗi giờ | **0,78** | 1,49 |
| Độ trễ trung bình mỗi cửa sổ | **1.482 µs** | 2.211 µs |
| Mức giảm so với B1 liên tục | **5,76 lần** | 3,86 lần |
@note Hai phương án lấy từ hai lượt chạy riêng; tầng lọc ngưỡng chưa được chạy lại cùng lượt với tầng lọc DS-CNN.

Theo số phép tính, tầng lọc DS-CNN vượt trội (giảm 13,35 lần so với 5,75 lần); theo độ trễ đo thật, thứ tự đảo ngược vì tầng lọc ngưỡng gần như miễn phí ({tab:tanglocss}). Tầng lọc DS-CNN nhỏ vẫn được chọn làm phương án chính vì một lý do duy nhất: độ nhạy mức sự kiện cao hơn 3,01 điểm, tương đương khoảng 52 sự kiện được phát hiện thêm trên 1.723. Nếu ưu tiên ít bị làm phiền hơn là bắt hết sự kiện, tầng lọc ngưỡng lại là lựa chọn tốt hơn.
