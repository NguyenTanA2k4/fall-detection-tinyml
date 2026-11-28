# CƠ SỞ LÝ THUYẾT VÀ CÁC NGHIÊN CỨU LIÊN QUAN

## Phát hiện té ngã bằng cảm biến đeo

### Động học của sự kiện ngã

Becker và cộng sự đề xuất mô tả cú ngã qua năm pha: trước ngã, rơi, va chạm, nằm yên và hồi phục {ref:becker2012}. Với bài toán phát hiện bằng gia tốc kế, ba pha giữa mang thông tin rõ nhất. Pha rơi là giai đoạn mất thăng bằng, khi cơ thể rơi gần như tự do và gia tốc đo được giảm xuống dưới mức gia tốc trọng trường. Pha va chạm kéo dài vài trăm mili giây, khi gia tốc tăng vọt thành một đỉnh nhọn. Pha nằm yên là giai đoạn bất động hoặc vận động yếu sau va chạm, khi tư thế của cơ thể đã thay đổi so với lúc đứng {ref:igual2013}. Các bộ phát hiện theo ngưỡng cổ điển khai thác chính đỉnh va chạm này {ref:bourke2007}.

Đại lượng thường dùng để mô tả cường độ vận động là gia tốc tổng hợp (Signal Magnitude Vector, SMV), tính từ ba trục gia tốc a~x~, a~y~, a~z~:

=EQ SMV = √( a~x~^2^ + a~y~^2^ + a~z~^2^ ) {#eq:smv}

Khi cảm biến đứng yên, SMV xấp xỉ 1 g bất kể hướng đặt. Trong pha va chạm của một cú ngã từ tư thế đứng, đỉnh SMV thường vượt 3 g; trên bộ dữ liệu SisFall, một cú ngã về phía trước khi đang đi bộ có thể đạt khoảng 13,8 g. Tuy vậy, như sẽ thấy ở Chương 4, một số hoạt động thường ngày như chạy bộ cũng tạo ra đỉnh SMV cao, còn cú ngã từ tư thế ngồi có đỉnh thấp, nên chỉ riêng độ lớn của đỉnh không đủ để phân biệt.

### Phương pháp dựa trên ngưỡng và đặc trưng thủ công

Cách tiếp cận sớm nhất là so sánh SMV với một hoặc vài ngưỡng cố định. Bourke và cộng sự {ref:bourke2007} đánh giá các ngưỡng trên và ngưỡng dưới của gia tốc tổng hợp đo ở thân và đùi, cho thấy có thể đạt độ đặc hiệu cao trên tập hoạt động thường ngày của người cao tuổi. Ưu điểm của phương pháp ngưỡng là chi phí tính toán gần như bằng không và dễ giải thích. Nhược điểm là nhạy với các hoạt động mạnh và với khác biệt giữa người dùng: một ngưỡng đủ thấp để bắt cú ngã nhẹ sẽ báo động sai khi người dùng chạy bộ.

Saleh và Le Bouquin Jeannès {ref:saleh2019} đề xuất trích đặc trưng thủ công kết hợp bộ phân loại học máy với chi phí thấp, đánh giá trên SisFall và nhấn mạnh khả năng cài đặt trên thiết bị giá rẻ. Hướng này cho thấy ngay cả với phương pháp truyền thống, việc thiết kế cho phần cứng hạn chế đã được quan tâm từ sớm.

### Phương pháp học máy và học sâu

Các phương pháp học sâu học trực tiếp từ chuỗi tín hiệu thô, không cần thiết kế đặc trưng. Santos và cộng sự {ref:santos2019} dùng mạng nơ-ron tích chập trên tín hiệu gia tốc, đánh giá trên ba bộ dữ liệu công khai (URFD, SmartWatch, Notch) và cho kết quả tốt hơn mô hình LSTM trước đó trên URFD. Musci và cộng sự {ref:musci2021} dùng mạng hồi tiếp trên SisFall, chia dữ liệu theo đối tượng và triển khai lên vi điều khiển Cortex-M4 của thiết bị SensorTile. Kraft và cộng sự {ref:kraft2020} so sánh các thuật toán học sâu cho hệ thống nhúng, đồng hồ thông minh và thiết bị IoT; trong thiết bị nguyên mẫu, nhóm tác giả đặt một thuật toán kích hoạt đơn giản phía trước để loại bỏ các giai đoạn không vận động, nên mạng học sâu chỉ chạy trong các giai đoạn có vận động.

Một điểm chung của nhiều công trình là khác biệt về giao thức đánh giá. Casilari và cộng sự {ref:casilari2017} phân tích các bộ dữ liệu công khai và chỉ ra sự không đồng nhất về cách thu thập và đánh giá, khiến kết quả giữa các công trình khó so sánh trực tiếp. Vấn đề này được bàn kỹ ở {sec:roiri}.

## Mạng nơ-ron tích chập một chiều

### Tích chập một chiều

Với chuỗi tín hiệu đa kênh, lớp tích chập một chiều trượt một bộ lọc có độ dài k dọc theo trục thời gian. Với đầu vào gồm C~in~ kênh và đầu ra gồm C~out~ kênh, số tham số trọng số và số phép nhân cộng (multiply-accumulate, MAC) của lớp được tính bởi:

=EQ P~conv~ = k · C~in~ · C~out~ ;   MAC~conv~ = L~out~ · k · C~in~ · C~out~ {#eq:conv}

trong đó L~out~ là độ dài chuỗi đầu ra. Mạng tích chập một chiều thường xếp chồng nhiều lớp tích chập xen kẽ lớp gộp cực đại để giảm độ dài chuỗi, rồi dùng lớp gộp trung bình toàn cục và lớp kết nối đầy đủ để đưa ra xác suất.

### Tích chập tách kênh theo chiều sâu

Tích chập tách kênh theo chiều sâu (depthwise separable convolution) tách một lớp tích chập thường thành hai bước: tích chập theo chiều sâu, mỗi kênh đầu vào được lọc độc lập bởi một bộ lọc riêng; và tích chập điểm với bộ lọc độ dài 1 để trộn các kênh {ref:howard2017}{ref:chollet2017}. Số phép nhân cộng trở thành:

=EQ MAC~sep~ = L~out~ · ( k · C~in~ + C~in~ · C~out~ ) {#eq:sep}

So với {eq:conv}, mức giảm xấp xỉ 1/C~out~ + 1/k. Với k = 5 và C~out~ = 32, số phép tính giảm khoảng bốn lần. Đây là lý do kiến trúc tách kênh được dùng rộng rãi trong các mô hình cho thiết bị di động và vi điều khiển {ref:howard2017}{ref:lin2020}. Tuy nhiên, số phép nhân cộng chỉ là đại lượng đếm số phép tính; nó không tính đến chi phí truy cập bộ nhớ và mức độ tận dụng lệnh vector của phần cứng. Mức độ sai lệch của đại lượng này so với thời gian chạy thực tế là một trong những câu hỏi của khóa luận (RQ4).

## Học máy nhúng trên vi điều khiển

### Ràng buộc tài nguyên

Vi điều khiển khác máy tính ở ba ràng buộc chính {ref:warden2019}{ref:banbury2021}. Thứ nhất, bộ nhớ trong (SRAM) chỉ vài trăm kilobyte, phải dùng chung cho hệ điều hành thời gian thực, ngăn xếp các tác vụ, bộ đệm dữ liệu và vùng nhớ cho mô hình. Thứ hai, bộ nhớ chương trình (Flash) lớn hơn, thường vài megabyte, nơi lưu trọng số mô hình ở dạng hằng số. Thứ ba, thiết bị chạy bằng pin, nên năng lượng tiêu thụ quyết định thời gian sử dụng.

ESP32-S3 là vi điều khiển hai lõi Xtensa LX7, tần số tối đa 240 MHz, có 512 KB SRAM trong và tập lệnh mở rộng xử lý vector phục vụ các phép toán xử lý tín hiệu và mạng nơ-ron {ref:esps3}. Trên thực tế, sau khi hệ điều hành và các thành phần hệ thống khởi tạo, bộ nhớ khả dụng ít hơn đáng kể so với con số danh nghĩa; số đo cụ thể được trình bày ở Chương 4.

### TensorFlow Lite Micro

TensorFlow Lite Micro (TFLM) là thư viện suy luận cho vi điều khiển, được thiết kế theo hướng trình thông dịch: mô hình được lưu dưới dạng tệp FlatBuffer chứa đồ thị toán tử và trọng số, và được thực thi bởi một trình thông dịch gọn nhẹ {ref:david2021}. Ba đặc điểm của TFLM ảnh hưởng trực tiếp tới kết quả của khóa luận:

- **Vùng nhớ tensor cấp phát tĩnh.** Toàn bộ tensor trung gian được đặt trong một vùng nhớ liền mạch (arena) cấp phát một lần khi khởi tạo. Trình thông dịch phân tích thời gian sống của từng tensor để tái sử dụng bộ đệm giữa các lớp, nên vùng nhớ thực dùng nhỏ hơn tổng kích thước mọi tensor.
- **Tập toán tử được đăng ký tường minh.** Chỉ những toán tử được khai báo trong bộ phân giải mới được liên kết vào chương trình, giúp tiết kiệm bộ nhớ chương trình.
- **Nhân tính toán cho tensor dày.** Các toán tử tích chập và kết nối đầy đủ được cài đặt cho tensor dày; thư viện không có nhân tính toán khai thác ma trận thưa. Đặc điểm này là cơ sở của giả thuyết H3.

### Thư viện nhân tính toán tối ưu ESP-NN

Trên ESP32-S3, Espressif cung cấp thư viện ESP-NN thay thế các nhân tính toán tham chiếu của TFLM bằng phiên bản tối ưu cho tập lệnh vector của chip {ref:espnn}. Việc chọn giữa nhân tối ưu và nhân viết bằng C thuần được quyết định lúc biên dịch qua cấu hình của khung phát triển ESP-IDF {ref:espidf}. Mức tăng tốc của thư viện này phụ thuộc loại toán tử, và đây là một yếu tố được khảo sát trong RQ4.

## Các kỹ thuật nén mô hình

### Lượng tử hóa

Lượng tử hóa biểu diễn số thực bằng số nguyên ít bit hơn. Với lượng tử hóa tuyến tính bất đối xứng, một giá trị thực r được biểu diễn qua số nguyên q theo hệ số tỉ lệ S và điểm không Z {ref:jacob2018}:

=EQ r = S · ( q − Z ) {#eq:quant}

Có hai cách lượng tử hóa sau huấn luyện phổ biến {ref:krishnamoorthi2018}. **Lượng tử hóa động** (TensorFlow Lite gọi là lượng tử hóa dải động; Krishnamoorthi gọi là lượng tử hóa chỉ trọng số) chỉ chuyển trọng số sang số nguyên 8 bit, còn các tensor kích hoạt vẫn ở dạng dấu phẩy động và được lượng tử hóa tạm thời khi chạy. **Lượng tử hóa toàn phần** chuyển cả trọng số lẫn kích hoạt sang số nguyên 8 bit; dải giá trị của kích hoạt được xác định từ một tập dữ liệu đại diện cho đi qua mô hình trước khi chuyển đổi. Chỉ lượng tử hóa toàn phần cho phép toàn bộ phép tính diễn ra bằng số học số nguyên, phù hợp với vi điều khiển {ref:jacob2018}{ref:david2021}.

### Tỉa mô hình

Tỉa mô hình loại bỏ các tham số ít quan trọng. Có hai dạng chính:

- **Tỉa không cấu trúc (theo phần tử).** Các trọng số có độ lớn nhỏ nhất được đưa về 0, tỉ lệ tăng dần trong quá trình huấn luyện tinh chỉnh {ref:han2015}{ref:zhu2018}. Mô hình giữ nguyên hình dạng tensor; lợi ích về bộ nhớ hay tốc độ chỉ có khi định dạng lưu trữ và nhân tính toán khai thác được cấu trúc thưa.
- **Tỉa có cấu trúc (theo bộ lọc).** Toàn bộ bộ lọc có chuẩn L1 nhỏ nhất bị loại bỏ, mô hình được dựng lại với số kênh ít hơn rồi tinh chỉnh {ref:li2017}. Mô hình thu được là một mạng dày nhỏ hơn thật sự, nên lợi ích tài nguyên không phụ thuộc vào khả năng của thư viện suy luận.

## Suy luận phân tầng

Ý tưởng dùng một chuỗi bộ phân loại có chi phí tăng dần, trong đó bộ phân loại rẻ loại bỏ sớm phần lớn mẫu dễ và chỉ mẫu khó mới được chuyển tới bộ phân loại đắt, đã được Viola và Jones áp dụng thành công trong phát hiện khuôn mặt {ref:viola2001}. Với thiết bị đeo, tín hiệu phần lớn thời gian chỉ ghi nhận sinh hoạt bình thường, nên một tầng lọc rẻ có thể quyết định phần lớn cửa sổ mà không cần chạy mạng nơ-ron đầy đủ.

Chi phí trung bình của hệ thống hai tầng phụ thuộc chi phí của từng tầng và tỉ lệ kích hoạt r của tầng thứ hai:

=EQ C~phân tầng~ = C~tầng 1~ + r · C~tầng 2~ {#eq:cascade}

Công thức {eq:cascade} cho thấy hai điều kiện để phân tầng có lợi: tầng lọc phải rẻ hơn nhiều so với tầng phân loại, và tỉ lệ kích hoạt phải thấp. Đồng thời, cửa sổ đã bị tầng lọc loại bỏ thì tầng phân loại không còn cơ hội xem xét, nên độ nhạy của tầng lọc là cận trên của độ nhạy hệ thống. Đây là nội dung của giả thuyết H2.

## Phương pháp luận đánh giá

### Chỉ số cho dữ liệu lệch lớp

Gọi TP, TN, FP, FN lần lượt là số mẫu dương đúng, âm đúng, dương sai và âm sai. Các chỉ số được dùng trong khóa luận:

=EQ Độ nhạy = TP / (TP + FN) ;   Độ đặc hiệu = TN / (TN + FP) {#eq:sens}

=EQ Precision = TP / (TP + FP) ;   F1 = 2 · Precision · Độ nhạy / (Precision + Độ nhạy) {#eq:prec}

=EQ MCC = (TP·TN − FP·FN) / √( (TP+FP)(TP+FN)(TN+FP)(TN+FN) ) {#eq:mcc}

Khi lớp dương chỉ chiếm khoảng 2,5 % số cửa sổ, một bộ phân loại luôn trả về nhãn âm vẫn đạt độ chính xác tổng thể khoảng 97,5 %. Vì vậy độ chính xác tổng thể không được dùng làm chỉ số chính; thay vào đó là độ nhạy, precision, F1 và hệ số tương quan Matthews (MCC), là những chỉ số phản ánh được hiệu năng trên lớp hiếm.

### Đánh giá mức cửa sổ và mức sự kiện

Mô hình phân loại từng cửa sổ, nhưng thiết bị phát cảnh báo theo sự kiện. Một cú ngã kéo dài khoảng một giây có thể nằm trong nhiều cửa sổ chồng lấn; mô hình chỉ cần phát hiện đúng một trong số đó là đủ. Ngược lại, nhiều cửa sổ dương liên tiếp ngoài vùng sự kiện chỉ nên tính là một cảnh báo sai nếu thiết bị có thời gian trơ sau mỗi lần cảnh báo. Do đó cần đánh giá thêm ở mức sự kiện, với độ nhạy sự kiện, độ chính xác sự kiện và số cảnh báo sai trên mỗi giờ ghi hình. Định nghĩa cụ thể được trình bày ở {sec:sukien}.

### Rò rỉ dữ liệu và giao thức chia theo đối tượng {#sec:roiri}

Tín hiệu được cắt thành các cửa sổ chồng lấn, nên hai cửa sổ liên tiếp của cùng một lần thử gần như trùng nhau. Nếu chia dữ liệu ngẫu nhiên theo cửa sổ, những cửa sổ gần trùng nhau này sẽ đồng thời xuất hiện ở tập huấn luyện và tập kiểm tra; mô hình khi đó học được đặc điểm vận động riêng của từng người, và chỉ số đo được cao một cách giả tạo. Saeb và cộng sự {ref:saeb2017} chỉ ra rằng trong các bài toán dữ liệu sức khỏe, chia theo bản ghi thay vì theo đối tượng khiến ước lượng sai số lạc quan đáng kể so với tình huống sử dụng thật, nơi mô hình gặp người dùng chưa từng thấy.

Giao thức giữ lại một đối tượng (LOSO) khắc phục vấn đề này: mỗi vòng lặp dùng toàn bộ dữ liệu của một đối tượng làm tập kiểm tra và các đối tượng còn lại để huấn luyện. Giá trị báo cáo là trung bình qua các vòng lặp. Cách chia này phản ánh đúng tình huống triển khai, nhưng có chi phí tính toán cao vì phải huấn luyện lại mô hình ở mỗi vòng.

## Các nghiên cứu liên quan

### Bảng đối chiếu

{tab:related} tóm tắt các công trình liên quan trực tiếp nhất tới khóa luận, tập trung vào ba khía cạnh: bộ dữ liệu, cách chia dữ liệu, và việc có triển khai và đo tài nguyên trên vi điều khiển hay không. Dấu gạch ngang nghĩa là trong phần tài liệu đã khảo sát, công trình không nêu rõ cách chia dữ liệu.

@table Đối chiếu các công trình liên quan {#tab:related}
| Công trình | Dữ liệu | Cách chia | Phương pháp | Trên MCU | Ghi chú |
| Sucerquia và cs. 2017 {ref:sucerquia2017} | SisFall | Kiểm định chéo 10 phần, không nêu theo đối tượng; thêm phép thử huấn luyện trên người trẻ, kiểm tra trên người cao tuổi | Ngưỡng trên đặc trưng | Không | Công bố gốc của bộ dữ liệu |
| Bourke và cs. 2007 {ref:bourke2007} | Tự thu | Không áp dụng | Ngưỡng SMV | Không | Mốc cổ điển cho phương pháp ngưỡng |
| Saleh, Le Bouquin Jeannès 2019 {ref:saleh2019} | SisFall | — | Đặc trưng thủ công và học máy | Hướng tới thiết bị giá rẻ | Chi phí tính toán thấp |
| Musci và cs. 2021 {ref:musci2021} | SisFall | Theo đối tượng (30 huấn luyện / 8 kiểm tra) | Mạng hồi tiếp | SensorTile, Cortex-M4 | Dưới 18,5 KB bộ nhớ; 51 ms mỗi cửa sổ |
| Villa, Casilari 2026 {ref:villa2026} | SisFall; kiểm chứng ngoài trên FARSEEING và Free From Falls | Theo đối tượng (6 huấn luyện / 2 kiểm định / 2 kiểm tra), có kiểm chứng trên ngã thật | CNN-LSTM, LSTM, CNN, k-NN, SVM | Có nguyên mẫu trên Arduino Nano 33 BLE Sense | Khoảng 20 Hz, thậm chí 10 Hz, đủ độ phân giải thời gian |
| Duan và cs. 2026 {ref:duan2026} | KFall; SisFall chỉ để kiểm tra chéo bộ dữ liệu | LOSO trên KFall | CNN-LSTM dấu phẩy động, cửa sổ 4 s | ESP32-S3, 240 MHz | 113,6 ms mỗi cửa sổ; dòng trung bình 5,78 mA khi suy luận mỗi 2 s xen ngủ nhẹ |
| Malche và cs. 2026 {ref:malche2026} | Tự thu, 20 người | Theo cửa sổ (70:15:15) | Mạng kết nối đầy đủ, INT8 | Arduino Nicla Sense ME | 7 ms; khoảng 5 KB RAM; tự nêu chưa đánh giá độc lập đối tượng |

### Khoảng trống nghiên cứu {#sec:khoangtrong}

Từ bảng đối chiếu có thể rút ra ba nhận xét. Thứ nhất, việc triển khai mô hình phát hiện té ngã lên vi điều khiển và đo tài nguyên thật đã có người làm, đáng chú ý là công trình của Duan và cộng sự trên đúng ESP32-S3 với giao thức LOSO và có đo dòng tiêu thụ {ref:duan2026}. Vì vậy khoảng trống của khóa luận không còn là "chưa ai đo trên phần cứng thật".

Thứ hai, các công trình đo trên thiết bị thường báo cáo tài nguyên của một cấu hình cuối cùng, nhưng không đối chiếu số đo với các đại lượng ước lượng gián tiếp như số phép nhân cộng hay tổng kích thước tensor, vốn được dùng phổ biến để chọn mô hình trong giai đoạn thiết kế. Mức sai lệch của các đại lượng này và nguyên nhân của nó chưa được định lượng.

Thứ ba, ý tưởng dùng một cổng lọc rẻ trước mạng nơ-ron đã xuất hiện, như thuật toán kích hoạt đơn giản của Kraft và cộng sự {ref:kraft2020} hay việc nguyên mẫu của Villa và Casilari chỉ lưu lại để phân tích các cửa sổ có đỉnh gia tốc vượt 2 g {ref:villa2026}; nhưng chưa thấy công trình nào trong nhóm khảo sát định lượng đánh đổi của kiến trúc phân tầng với giả thuyết được đăng ký trước và kiểm chứng trên thiết bị, và cũng ít công trình xử lý tường minh đặc thù của SisFall, nơi 14 đối tượng cao tuổi không có dữ liệu ngã, khiến LOSO thông thường cho kết quả sai lệch. Ba điểm này là vị trí đóng góp của khóa luận, như đã nêu ở {sec:donggop}.
