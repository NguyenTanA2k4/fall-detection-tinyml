@@ABSTRACT
Most fall-related deaths worldwide occur among older adults. This thesis builds a fall detector running entirely on an ESP32-S3 microcontroller and measures on real hardware what each optimization gains and costs.
On the SisFall dataset we use Leave-One-Subject-Out over the 23 young subjects and hold out all 15 elderly subjects as an independent test set. We compare a threshold detector, a 1D CNN (B1) and a depthwise-separable CNN (B2), apply INT8 quantization and pruning, and propose a two-stage cascade in which an 801-parameter network screens every window and the classifier runs only when triggered.
INT8 quantization keeps sensitivity and cuts estimated tensor memory about fourfold; only structured pruning helps on the device (3.44 times lower latency). Multiply-accumulate counts exaggerate latency differences by up to 7.9 times. Lowering the sampling rate from 50 Hz to 10 Hz keeps event-level sensitivity and cuts latency 2.5–2.7 times. The cascade cuts average inference latency 3.86 times and inference energy per window 4.31 times, losing 0.4–0.8 percentage points of event-level sensitivity (four training seeds) against the same classifier run continuously. Yet at one window per second inference is under 0.7 % of board power, so without sleep modes every configuration lasts about 34 hours on an estimated battery. Balancing both groups, we recommend B1 at 10 Hz for further validation: its INT8 version misses on average 14.0 of 1,723 falls against 33.25 for the cascade, at 1.44 times the cascade's latency. On the waist-worn prototype, B1 at 10 Hz runs in about 4–5 ms per window; in a preliminary body-worn test with one subject it flagged all 6 simulated falls onto a mattress and raised no alarm while walking, jumping, jogging in place, sitting or lying down.
@@KEYWORDS
Keywords: TinyML, fall detection, ESP32-S3, cascaded inference, INT8 quantization, pruning, wearable sensor.
@@TOMTAT
Phần lớn ca tử vong do ngã trên thế giới rơi vào người cao tuổi. Khóa luận xây dựng hệ thống phát hiện té ngã chạy trọn vẹn trên vi điều khiển ESP32-S3 và đo trên phần cứng thật lợi ích, cái giá của từng kỹ thuật tối ưu.
Trên bộ dữ liệu SisFall, khóa luận dùng giao thức giữ lại một đối tượng trên 23 người trẻ và tách riêng toàn bộ 15 người cao tuổi làm tập đánh giá độc lập. Khóa luận so sánh bộ phát hiện ngưỡng, mạng tích chập một chiều (B1) và mạng tích chập tách kênh (B2), áp dụng lượng tử hóa 8 bit và tỉa mô hình, và đề xuất kiến trúc hai tầng: một mạng 801 tham số lọc mọi cửa sổ, tầng phân loại chỉ chạy khi được kích hoạt.
Lượng tử hóa INT8 giữ nguyên độ nhạy và giảm vùng nhớ tensor ước lượng khoảng bốn lần; chỉ tỉa theo bộ lọc có lợi trên thiết bị (giảm độ trễ 3,44 lần). Số phép nhân cộng phóng đại chênh lệch độ trễ tới 7,9 lần. Hạ tần số lấy mẫu từ 50 Hz xuống 10 Hz không làm giảm độ nhạy mức sự kiện và giảm độ trễ 2,5–2,7 lần. Phân tầng giảm độ trễ suy luận trung bình 3,86 lần và năng lượng suy luận mỗi cửa sổ 4,31 lần, đổi lại độ nhạy mức sự kiện giảm 0,4–0,8 điểm phần trăm (bốn lần huấn luyện) so với chính tầng phân loại chạy liên tục. Tuy vậy, ở nhịp một cửa sổ mỗi giây phần suy luận chiếm dưới 0,7 % công suất bo, nên khi chưa dùng chế độ ngủ mọi phương án đều cho thời lượng pin ước tính khoảng 34 giờ. Cân nhắc cả hai nhóm, khóa luận khuyến nghị kiểm chứng tiếp B1 ở 10 Hz: bản INT8 bỏ sót trung bình 14,0 trên 1.723 cú ngã so với 33,25 của phân tầng, đổi lại chậm hơn 1,44 lần. Trên thiết bị nguyên mẫu đeo ở thắt lưng, B1 ở 10 Hz xử lý mỗi cửa sổ trong khoảng 4–5 ms; trong phép thử đeo sơ bộ trên một người, thiết bị cảnh báo cả 6 lần ngã mô phỏng xuống nệm và không cảnh báo khi đi lại, nhảy, chạy tại chỗ, ngồi hay nằm xuống.
@@TUKHOA
Từ khóa: TinyML, phát hiện té ngã, ESP32-S3, suy luận phân tầng, lượng tử hóa INT8, tỉa mô hình, cảm biến đeo.
@@CAMON
Trước hết, chúng em xin gửi lời cảm ơn chân thành đến ThS. Võ Quang Hoàng Khang, giảng viên hướng dẫn, đã tận tình định hướng, góp ý và phản biện trong suốt quá trình thực hiện khóa luận. Những nhận xét của thầy, đặc biệt về phương pháp chọn điểm làm việc và cách đánh giá chống rò rỉ dữ liệu, đã giúp khóa luận chặt chẽ hơn rất nhiều.
Chúng em xin cảm ơn quý thầy cô Khoa Công nghệ Thông tin, Trường Đại học Công nghiệp Thành phố Hồ Chí Minh đã truyền đạt kiến thức nền tảng trong suốt những năm học vừa qua.
Chúng em cũng xin cảm ơn nhóm tác giả bộ dữ liệu SisFall đã công bố dữ liệu cho cộng đồng nghiên cứu, và gia đình, bạn bè đã luôn động viên, hỗ trợ chúng em.
Do thời gian và kiến thức còn hạn chế, khóa luận không tránh khỏi thiếu sót. Chúng em rất mong nhận được ý kiến đóng góp của quý thầy cô để hoàn thiện hơn.
@@VIETTAT
ADL|Activities of Daily Living|Hoạt động thường ngày
AP|Average Precision|Độ chính xác trung bình (diện tích dưới đường cong precision–recall)
AUPRC|Area Under the Precision–Recall Curve|Diện tích dưới đường cong precision–recall
CNN|Convolutional Neural Network|Mạng nơ-ron tích chập
CPU|Central Processing Unit|Bộ xử lý trung tâm
DS-CNN|Depthwise Separable CNN|Mạng tích chập tách kênh theo chiều sâu
ESP-IDF|Espressif IoT Development Framework|Khung phát triển phần mềm của Espressif
ESP-NN|Espressif Neural Network library|Thư viện nhân tính toán mạng nơ-ron tối ưu của Espressif
FA|False Alarm|Cảnh báo sai
FIFO|First In, First Out|Bộ đệm vào trước ra trước
FIR|Finite Impulse Response|Bộ lọc đáp ứng xung hữu hạn
FP32|32-bit Floating Point|Số thực dấu phẩy động 32 bit
GPIO|General-Purpose Input/Output|Chân vào/ra đa dụng
I2C|Inter-Integrated Circuit|Chuẩn giao tiếp nối tiếp hai dây
INT8|8-bit Integer|Số nguyên 8 bit
k-NN|k-Nearest Neighbors|Thuật toán k láng giềng gần nhất
LiPo|Lithium Polymer|Pin lithium polymer
KTC|—|Khoảng tin cậy
LOSO|Leave-One-Subject-Out|Giao thức giữ lại một đối tượng
LSTM|Long Short-Term Memory|Mạng bộ nhớ dài–ngắn hạn
MAC|Multiply-Accumulate|Phép nhân cộng
MCC|Matthews Correlation Coefficient|Hệ số tương quan Matthews
MCU|Microcontroller Unit|Vi điều khiển
RAM|Random-Access Memory|Bộ nhớ truy cập ngẫu nhiên
RGB|Red, Green, Blue|Đèn ba màu đỏ, lục, lam
RQ|Research Question|Câu hỏi nghiên cứu
SA / SE|SisFall Adult / SisFall Elderly|Nhóm người trẻ / nhóm người cao tuổi trong SisFall
SMV|Signal Magnitude Vector|Gia tốc tổng hợp
SRAM|Static Random-Access Memory|Bộ nhớ truy cập ngẫu nhiên tĩnh
SVM|Support Vector Machine|Máy vectơ hỗ trợ
TFLM|TensorFlow Lite Micro|Thư viện suy luận TensorFlow cho vi điều khiển
TinyML|Tiny Machine Learning|Học máy nhúng trên vi điều khiển
USB|Universal Serial Bus|Chuẩn kết nối nối tiếp đa năng
