# PHƯƠNG PHÁP ĐỀ XUẤT

## Tổng quan hệ thống

Hệ thống được xây dựng theo hai nhánh như {fig:tongquan}. Nhánh trên máy tính gồm xử lý dữ liệu, huấn luyện với giao thức chia theo đối tượng, nén mô hình và thiết kế kiến trúc phân tầng. Nhánh trên thiết bị gồm ba chương trình nhúng viết trên khung ESP-IDF v5.3 {ref:espidf}: chương trình đo độ trễ và vùng nhớ, chương trình đo năng lượng, và chương trình suy luận thời gian thực với cảm biến thật. Điểm giao giữa hai nhánh là tệp mô hình TensorFlow Lite đã lượng tử hóa, được chuyển thành mảng hằng số trong mã C, cùng các tham số chuẩn hóa và lượng tử hóa đầu vào.

!fig G:tongquan.png | Sơ đồ tổng quan hệ thống và quy trình thực hiện | 15.5 {#fig:tongquan}

## Phát biểu bài toán

Tín hiệu gia tốc thu liên tục được cắt thành các cửa sổ chồng lấn. Mỗi cửa sổ là một ma trận thực gồm T mẫu và C kênh:

=EQ x ∈ ℝ^T×C^ {#eq:x}

Cần tìm bộ phân loại nhị phân trả về 1 khi cửa sổ chứa sự kiện ngã:

=EQ f~θ~ : ℝ^T×C^ → {0, 1} {#eq:f}

trong đó θ là tập tham số của mô hình; với khóa luận này T = 100 và C = 3. Khác với bài toán phân loại thông thường, tham số θ phải nằm trong miền khả thi do phần cứng quy định, nên bài toán được đặt ở dạng tối ưu có ràng buộc:

=EQ max~θ~ EventRecall(f~θ~)   với   FA~h~ ≤ A,  Arena ≤ R,  Flash ≤ F,  Latency ≤ L {#eq:bt}

trong đó EventRecall là độ nhạy mức sự kiện, FA~h~ là số cảnh báo sai trên mỗi giờ ghi hình, Arena là vùng nhớ tensor cần cấp phát, Flash là dung lượng chương trình mà mô hình chiếm và Latency là độ trễ một lần suy luận. Ngân sách R là khối bộ nhớ liền mạch lớn nhất khả dụng trên thiết bị, còn L là bước nhảy cửa sổ để bảo đảm xử lý kịp theo luồng. Việc đặt độ nhạy làm hàm mục tiêu và số cảnh báo sai làm ràng buộc, thay vì tối ưu một chỉ số tổng hợp, xuất phát từ chi phí lỗi bất đối xứng: bỏ sót một cú ngã nguy hiểm hơn nhiều so với một cảnh báo thừa.

## Dữ liệu và tiền xử lý

### Bộ dữ liệu SisFall

Bộ dữ liệu SisFall {ref:sucerquia2017} được chọn làm nguồn chính. Bộ này gồm 38 tình nguyện viên thuộc hai nhóm tuổi: 23 người trẻ (ký hiệu SA) và 15 người cao tuổi (SE), thực hiện 15 kiểu ngã (mã F01–F15) và 19 hoạt động thường ngày (mã D01–D19). Tín hiệu được thu ở 200 Hz bằng thiết bị gắn ở thắt lưng; cảm biến gia tốc chính ADXL345 đặt ở dải đo ±16 g. Bốn căn cứ lựa chọn là: mỗi bản ghi có nhãn định danh người thực hiện, điều kiện bắt buộc để chia theo đối tượng; danh mục hoạt động thường ngày có các chuyển động dễ gây nhầm; dải đo đủ rộng để không cắt đỉnh va chạm; và bộ dữ liệu được dùng rộng rãi nên có kết quả tham chiếu.

Địa chỉ tải chính thức của nhóm tác giả hiện không còn truy cập được. Dữ liệu được lấy từ một bản sao công khai và được kiểm chứng bằng cách đối chiếu tệp mô tả kèm theo với bản gốc lưu trong kho lưu trữ web: thứ tự cột và công thức quy đổi đơn vị trùng khớp. Bộ dữ liệu được phát hành theo giấy phép Creative Commons Attribution 4.0.

Khảo sát toàn bộ dữ liệu cho kết quả trong {tab:sisfall} và {fig:phanbo}. Phép quy đổi đơn vị được kiểm chứng bằng cách tính SMV trên đoạn tĩnh của nhiều tệp và nhiều đối tượng: giá trị nằm trong khoảng 0,988–1,004 g, sai lệch không quá 1,2 % so với gia tốc trọng trường.

@table Thống kê bộ dữ liệu SisFall sau khi khảo sát {#tab:sisfall}
| Chỉ số | Giá trị |
| Số tệp hợp lệ | 4.505 (1.798 tệp ngã, 2.707 tệp hoạt động thường ngày); 5 tệp ngắn hơn 1 giây không sinh cửa sổ |
| Số đối tượng | 38 (23 SA, 15 SE) |
| Đối tượng có dữ liệu ngã | 24 (23 SA và SE06) |
| Đối tượng không có mẫu dương | 14 (toàn bộ nhóm SE trừ SE06) |
| Số cửa sổ sau phân đoạn | 74.775 |
| Cửa sổ dương | 1.836 (2,46 %), mức mất cân bằng khoảng 1 : 40 |

!fig U:phan_bo_du_lieu.png | Phân bố số tệp theo đối tượng (trên) và số đối tượng thực hiện từng mã hoạt động (dưới) | 14 {#fig:phanbo}

### Hạ tần số và phân đoạn cửa sổ

Tín hiệu ba trục gia tốc được hạ từ 200 Hz xuống 50 Hz bằng hàm `decimate` của thư viện SciPy {ref:virtanen2020} với bộ lọc FIR chống chồng phổ. Các tham số phân đoạn được chốt dựa trên khảo sát dữ liệu, trình bày trong {tab:cuaso}. Đo thời lượng sự kiện trên 400 tệp ngã lấy ngẫu nhiên cho thấy sự kiện kéo dài khoảng 0,5–1,3 giây ở 14 trên 15 kiểu ngã ({fig:thoiluong}); riêng F05 (ngã khi đang chạy bộ) dài hơn do vận động nền lớn.

@table Tham số phân đoạn cửa sổ {#tab:cuaso}
| Tham số | Giá trị | Căn cứ |
| Tần số lấy mẫu | 50 Hz | Đủ giữ đặc trưng va chạm, giảm bốn lần lượng dữ liệu so với 200 Hz; được chọn trước khi quét tần số ở {sec:tanso} |
| Độ dài cửa sổ | 2,0 giây (100 mẫu) | Chứa trọn sự kiện dài nhất trong nhóm phổ biến, cộng ngữ cảnh hai bên |
| Độ chồng lấn | 50 % (bước nhảy 1,0 giây) | Mức thông dụng; mỗi giây thiết bị xử lý một cửa sổ mới |
| Biên gán nhãn dương | ±0,5 giây quanh đỉnh SMV | Bảo đảm mọi cửa sổ dương chứa trọn sự kiện |
| Kênh đầu vào | 3 trục gia tốc | Cùng loại cảm biến với thiết bị triển khai |

!fig U:thoiluong_theo_kieunga.png | Thời lượng sự kiện theo từng kiểu ngã, đo trên 400 tệp | 14 {#fig:thoiluong}

**Quy tắc gán nhãn.** Một bản ghi ngã dài khoảng 15 giây nhưng sự kiện chỉ chiếm khoảng một giây. Gán nhãn dương cho mọi cửa sổ trong bản ghi sẽ dạy mô hình sai. Cửa sổ chỉ nhận nhãn dương khi tâm của nó nằm trong khoảng ±0,5 giây quanh thời điểm SMV đạt cực đại. Giá trị biên được chọn theo ràng buộc: biên không vượt quá hiệu giữa nửa độ dài cửa sổ và nửa thời lượng sự kiện. Với cửa sổ 2,0 giây và sự kiện khoảng 1,0 giây, ràng buộc cho 0,5 giây. Nếu nới biên lên 1,0 giây, đỉnh va chạm có thể rơi sát mép cửa sổ mà cửa sổ vẫn mang nhãn dương, tạo ra nhãn nhiễu.

**Quét tần số lấy mẫu.** Để trả lời RQ1, toàn bộ quy trình được lặp lại ở 10, 20, 25 và 100 Hz (hệ số hạ 20, 10, 8 và 2 từ tín hiệu gốc 200 Hz), cùng hàm hạ tần số có lọc chống chồng phổ. Độ dài cửa sổ, bước nhảy và biên gán nhãn giữ nguyên tính theo giây (ở 25 Hz, biên ±0,5 s tương đương ±12 mẫu vì khoảng cách giữa tâm cửa sổ và đỉnh luôn là số nguyên mẫu), nên số mẫu mỗi cửa sổ thay đổi từ 20 (10 Hz) đến 200 (100 Hz). Kiến trúc B1, B2 giữ nguyên, kể cả kích thước bộ lọc k = 5 mẫu; ngưỡng quyết định 0,5, giao thức LOSO 23 vòng và định nghĩa sự kiện chặt cũng giữ nguyên. Kết quả 50 Hz là kết quả chính của B1, B2. Để đo tài nguyên, B1 và B2 ở mỗi tần số được huấn luyện lại trên toàn nhóm SA theo đúng cách tạo mô hình triển khai, lượng tử hóa INT8 toàn phần và nạp cùng lúc vào firmware đo; firmware đo lần lượt cả mười mô hình (kèm tầng lọc làm mốc) trong một lần nạp, lặp ba lượt, và kiểm chứng mỗi mô hình mới bằng bốn golden vector.

### Chuẩn hóa

Mỗi kênh được chuẩn hóa về trung bình 0 và độ lệch chuẩn 1, với trung bình và độ lệch chuẩn tính **chỉ trên phần dữ liệu huấn luyện** của từng vòng lặp rồi áp lên tập kiểm định và tập kiểm tra. Với mô hình triển khai, bộ tham số chuẩn hóa được xuất kèm mô hình và nhúng vào firmware. Trung bình trục y trên tập huấn luyện bằng −0,662 g, phản ánh việc trục y của cảm biến gốc hướng xuống khi người đứng thẳng; chi tiết này quyết định cách đổi trục khi dùng cảm biến khác (xem {sec:demo}).

## Giao thức đánh giá chống rò rỉ

### Đặc thù của bộ dữ liệu

Trong 15 đối tượng cao tuổi, chỉ SE06 thực hiện các kiểu ngã. Nếu áp dụng LOSO trên toàn bộ 38 đối tượng, 14 vòng lặp sẽ có tập kiểm tra hoàn toàn không chứa mẫu dương, khiến độ nhạy không xác định và giá trị trung bình bị bóp méo. Ngoài ra, bốn hoạt động D06, D13, D18 và D19 chỉ có SE06 thực hiện trong nhóm cao tuổi. Đây lại là nhóm hoạt động có động học gần với ngã nhất, nên tập âm của nhóm cao tuổi thiếu phần lớn các kịch bản gây nhầm khó nhất.

### Giao thức ba phần

Giao thức đánh giá được chia thành ba phần, mỗi phần trả lời một câu hỏi khác nhau:

- **Kết quả chính:** LOSO trên 23 đối tượng nhóm SA, là nhóm có đủ cả hai lớp. Trong mỗi vòng, 3 đối tượng SA khác được tách theo đối tượng làm tập kiểm định cho dừng sớm và chọn ngưỡng. Đây là số liệu dùng để so sánh giữa các cấu hình.
- **Khái quát sang người cao tuổi:** một vòng riêng lấy toàn bộ dữ liệu SE06 làm tập kiểm tra (2.466 cửa sổ, 78 dương, 75 lần ngã). Kết quả báo cáo tách riêng vì chỉ dựa trên một đối tượng.
- **Cảnh báo sai trên nhóm người dùng đích:** toàn bộ lần thử hoạt động thường ngày của 15 đối tượng SE (17.237 cửa sổ, khoảng 5 giờ) dùng làm tập chỉ chứa mẫu âm.

**Nguyên tắc cách ly nhóm cao tuổi.** Toàn bộ dữ liệu của 15 đối tượng SE nằm ngoài quá trình huấn luyện, kể cả tập kiểm định dùng cho dừng sớm và chọn ngưỡng. Nguyên tắc này được bảo đảm bằng cài đặt: hàm sinh vòng lặp chỉ nhận đối tượng có tiền tố SA.

### Kiểm tra rò rỉ tự động

Một hàm kiểm tra được gọi tự động trước mỗi lần huấn luyện, xác minh bốn điều kiện: không đối tượng nào xuất hiện ở cả hai tập, không lần thử nào bị chia đôi, không cửa sổ nào thuộc cả hai tập, và không tập nào rỗng. Bản thân hàm này được kiểm chứng ngược bằng cách cố tình chia ngẫu nhiên theo cửa sổ; hàm phát hiện đúng vi phạm.

**Lặp lại và hạt giống ngẫu nhiên.** Các kết quả chính chạy đủ 23 vòng LOSO với hạt giống 42. Giai đoạn sàng lọc dùng LOSO rút gọn trên 3 hoặc 5 đối tượng đầu, vẫn chia theo đối tượng để không nhiễm thông tin rò rỉ vào việc chọn cấu hình. Do chi phí tính toán (khoảng 42–45 phút cho mỗi lần chạy 23 vòng của một mô hình), phần lớn kết quả dùng một lần huấn luyện; độ lệch chuẩn báo cáo là độ lệch giữa các đối tượng, không phải giữa các lần huấn luyện. Các so sánh dẫn tới khuyến nghị cuối cùng (B1 ở 10 và 50 Hz trên nhóm SA, kiến trúc phân tầng, B1 và B2 ở 10 và 50 Hz trên nhóm cao tuổi) được lặp thêm với ba hạt giống huấn luyện 1, 2 và 3, giữ nguyên cách chia dữ liệu, tức chỉ thay đổi khởi tạo trọng số và thứ tự xáo trộn khi huấn luyện.

## Các mô hình

### Mô hình đối chứng B0: bộ phát hiện theo ngưỡng

B0 dùng một đặc trưng duy nhất là đỉnh SMV trong cửa sổ. Ở mỗi vòng LOSO, ngưỡng được chọn trên tập kiểm định là giá trị cao nhất còn giữ độ nhạy cửa sổ tối thiểu 0,95. B0 đóng vai trò mốc dưới về chi phí tính toán, cho biết học sâu đem lại thêm bao nhiêu so với một luật đơn giản.

### Mô hình đối chứng B1: mạng tích chập một chiều

B1 gồm ba khối tích chập một chiều, mỗi khối là lớp tích chập không dùng độ lệch, chuẩn hóa theo lô, hàm kích hoạt ReLU và lớp gộp cực đại kích thước 2. Phần đầu ra gồm gộp trung bình toàn cục, một lớp kết nối đầy đủ 32 nơ-ron và lớp đầu ra sigmoid. Cấu trúc chi tiết được trình bày trong {tab:kientruc}. B1 đóng vai trò mốc trên về chất lượng và về mức tiêu tốn tài nguyên.

### Mô hình đối chứng B2 và tầng lọc DS-CNN nhỏ

B2 giữ lớp tích chập thường ở đầu, hai khối sau thay bằng tích chập tách kênh theo chiều sâu, và bỏ lớp kết nối đầy đủ trung gian. B2 là kiến trúc gọn nhưng chưa nén, giúp tách đóng góp của thiết kế kiến trúc khỏi đóng góp của kỹ thuật nén. Tầng lọc của kiến trúc phân tầng có cùng cấu trúc với B2 nhưng số bộ lọc giảm một nửa.

@table Cấu trúc ba mạng nơ-ron; kích thước bộ lọc k = 5 cho mọi lớp tích chập {#tab:kientruc}
| Thành phần | B1 | B2 | Tầng lọc DS-CNN nhỏ |
| Khối 1 (độ dài 100) | Tích chập 32 | Tích chập 16 | Tích chập 8 |
| Khối 2 (độ dài 50) | Tích chập 64 | Tách kênh 32 | Tách kênh 16 |
| Khối 3 (độ dài 25) | Tích chập 64 | Tách kênh 32 | Tách kênh 16 |
| Phần đầu ra | Gộp toàn cục, kết nối đầy đủ 32, sigmoid | Gộp toàn cục, sigmoid | Gộp toàn cục, sigmoid |
| Số tham số | 33.953 | 2.369 | 801 |
| Số phép nhân cộng | 1.074.080 | 83.232 | 28.816 |

Số phép nhân cộng được tính theo {eq:conv} và {eq:sep}. Ví dụ với tầng lọc: lớp đầu 100 × 5 × 3 × 8 = 12.000; lớp tách kênh thứ nhất 50 × (5 × 8 + 8 × 16) = 8.400; lớp tách kênh thứ hai 25 × (5 × 16 + 16 × 16) = 8.400; lớp đầu ra 16; tổng 28.816. Trong quá trình thực hiện, nhóm phát hiện hàm đếm ban đầu bỏ sót các lớp tách kênh vì trong Keras lớp `SeparableConv1D` không kế thừa lớp `Conv1D`; mọi số liệu trong khóa luận đã được tính lại sau khi sửa lỗi này.

### Cấu hình huấn luyện

Các mạng nơ-ron được huấn luyện bằng thuật toán Adam {ref:kingma2015} trên TensorFlow 2.15, kích thước lô 256, tối đa 60 epoch, với trọng số lớp tỉ lệ nghịch tần suất để bù mất cân bằng. Dừng sớm dựa trên diện tích dưới đường cong precision–recall (AUPRC) trên tập kiểm định với độ kiên nhẫn 10 epoch; tốc độ học giảm một nửa khi AUPRC không cải thiện sau 5 epoch. Độ chính xác tổng thể không dùng được làm tiêu chí dừng vì gần như không biến thiên khi lớp dương chỉ chiếm khoảng 3 %. Kích thước lô 256 được chọn sau khi so sánh với 64 và 512 trên hai đối tượng đầu: so với 64, thời gian mỗi vòng giảm 1,7 lần mà chất lượng không giảm.

**Ngưỡng quyết định.** Hai cách được so sánh: chọn ngưỡng theo từng vòng trên tập kiểm định và dùng ngưỡng cố định 0,5. Ngưỡng cố định cho độ nhạy cao hơn ở cả mức cửa sổ và mức sự kiện (kết quả ở {sec:nguong}), đồng thời là điều kiện cần cho triển khai vì thiết bị chỉ nạp một ngưỡng dùng chung cho mọi người dùng. Cần nêu rõ rằng quyết định này được đưa ra sau khi so sánh hai phương án trên kết quả LOSO; mức thiên lệch nhỏ vì chỉ có hai phương án và 0,5 là giá trị mặc định không tinh chỉnh.

## Nén mô hình

### Lượng tử hóa số nguyên 8 bit

Bốn biến thể được so sánh: mô hình Keras dấu phẩy động, mô hình TensorFlow Lite dấu phẩy động, lượng tử hóa động và lượng tử hóa toàn phần. Với lượng tử hóa toàn phần, tập dữ liệu đại diện được lấy **50 % mẫu dương và 50 % mẫu âm** từ phần huấn luyện của từng vòng lặp. Nếu lấy theo phân bố tự nhiên, 300 mẫu chỉ chứa khoảng 9 mẫu dương, và dải lượng tử hóa sẽ không bao phủ vùng gia tốc cao của cú va chạm.

### Tỉa mô hình

Hai cách tỉa được áp dụng lên B1, cả hai đều qua lượng tử hóa toàn phần trước khi đánh giá để so sánh đúng dạng sẽ triển khai:

- **Tỉa không cấu trúc:** dùng thư viện TensorFlow Model Optimization đưa dần một tỉ lệ trọng số có độ lớn nhỏ nhất về 0 trong 20 epoch tinh chỉnh {ref:zhu2018}, rồi gỡ lớp bao tỉa.
- **Tỉa có cấu trúc:** xếp hạng bộ lọc của từng lớp theo chuẩn L1, giữ lại các bộ lọc có chuẩn lớn nhất theo cùng một tỉ lệ cho mọi lớp, dựng lại mô hình với số kênh nhỏ hơn, sao chép trọng số của các bộ lọc được giữ và tinh chỉnh 20 epoch với tốc độ học 5·10^−4^ {ref:li2017}.

Bốn tỉ lệ 0,30; 0,50; 0,70 và 0,85 được khảo sát trên 3 vòng LOSO; tỉ lệ 0,70 được chạy lại đủ 23 vòng và được xuất để đo trên thiết bị.

## Kiến trúc suy luận phân tầng

### Nguyên lý hoạt động

Kiến trúc phân tầng gồm hai tầng nối tiếp ({fig:phantang}). Tầng lọc chạy trên mọi cửa sổ nên phải rẻ; điểm làm việc của nó đặt lệch hẳn về phía độ nhạy, chấp nhận cho lọt nhiều cửa sổ vô hại miễn là không bỏ sót sự kiện ngã. Tầng phân loại là B1 đã lượng tử hóa, chỉ chạy khi tầng lọc báo hiệu, có nhiệm vụ tách ngã thật khỏi các hoạt động gây nhầm đã vượt qua tầng lọc. Hai phương án tầng lọc được so sánh: bộ phát hiện ngưỡng trên đỉnh SMV và mạng DS-CNN nhỏ 801 tham số.

!fig G:phantang.png | Lưu đồ xử lý một cửa sổ của kiến trúc phân tầng trên thiết bị | 7.5 {#fig:phantang}

Chi phí trung bình mỗi cửa sổ được tính theo {eq:cascade}. Với tỉ lệ kích hoạt r = 4,81 % ở điểm làm việc chính và độ trễ đo trên thiết bị, độ trễ trung bình của phân tầng là:

=EQ L~phân tầng~ = L~tầng lọc~ + r · L~B1~ = 1.801 + 0,0481 × 8.537 ≈ 2.211 µs {#eq:latcascade}

### Chọn điểm làm việc trên tập kiểm định

Điểm làm việc của tầng lọc không được định nghĩa bằng một giá trị ngưỡng cụ thể mà bằng một **tiêu chí đo trên tập kiểm định**: ngưỡng cao nhất mà tại đó tầng lọc vẫn đạt mức độ nhạy mục tiêu trên dữ liệu kiểm định. Sáu mức mục tiêu được khóa trước khi nhìn tập kiểm tra: 0,900; 0,950; 0,980; 0,990; 0,999 và 0,9999. Ngưỡng cụ thể vì vậy khác nhau giữa các vòng, nhưng tiêu chí sinh ra nó cố định và độc lập với tập kiểm tra. Kết quả của cả sáu mức đều được báo cáo.

Thiết kế ban đầu quét điểm làm việc rồi chọn điểm tốt nhất trên chính tập kiểm tra. Sai sót phương pháp này được phát hiện qua phản biện của giảng viên hướng dẫn và đã được sửa; mức lạc quan của cách làm cũ được định lượng ở Chương 4.

### Huấn luyện tầng phân loại

Vì tầng phân loại chỉ nhận các cửa sổ đã lọt qua tầng lọc, giả thiết ban đầu là nên huấn luyện nó trên đúng phân bố đó. Thí nghiệm đối chứng ở Chương 4 bác bỏ giả thiết này, nên trong thiết kế cuối cùng tầng phân loại được huấn luyện trên toàn bộ dữ liệu huấn luyện, giống B1 độc lập.

## Chỉ số đánh giá và phương pháp đo

### Định nghĩa đánh giá mức sự kiện {#sec:sukien}

Định nghĩa **chặt** dùng cho mọi kết quả chính gồm ba quy tắc:

- **Ràng buộc vị trí.** Một sự kiện được coi là phát hiện khi có ít nhất một cửa sổ dương mà tâm nằm trong khoảng ±1,0 giây quanh vùng sự kiện thật. Cửa sổ dương nằm ngoài khoảng này tính là cảnh báo sai.
- **Thời gian trơ.** Các cảnh báo sai cách nhau dưới 5 giây được gộp thành một, mô phỏng cách thiết bị hoạt động: sau khi cảnh báo, hệ thống không cảnh báo tiếp ngay.
- **Đơn vị quy đổi.** Số cảnh báo sai được chia cho tổng thời lượng dữ liệu ghi hình của tập đánh giá, cho ra số cảnh báo sai mỗi giờ.

Một định nghĩa **lỏng**, chỉ yêu cầu có bất kỳ cửa sổ dương nào trong lần thử, cũng được tính song song để đối chiếu với các công trình dùng cách đánh giá này. Định nghĩa lỏng không tính được độ chính xác mức sự kiện và cảnh báo sai mỗi giờ.

Đơn vị cảnh báo sai mỗi giờ được chọn thay cho đơn vị mỗi ngày vì tập âm gồm các hoạt động thực hiện có chủ đích và liên tục, trong đó chạy bộ và lên xuống cầu thang chiếm tỉ trọng lớn hơn nhiều so với sinh hoạt thật; quy đổi sang ngày sẽ ngầm giả định một cơ cấu sinh hoạt không đúng. Độ phân giải của phép đo bị chặn bởi thời lượng dữ liệu: một cảnh báo sai tương ứng 0,06 lần mỗi giờ trên 16,67 giờ của nhóm SA và 0,2 lần mỗi giờ trên khoảng 5 giờ của nhóm SE. Khoảng tin cậy 95 % cho tỉ lệ được tính bằng phương pháp Wilson {ref:wilson1927}, cho số cảnh báo sai mỗi giờ bằng phân phối Poisson chính xác.

### Chỉ số tài nguyên và cách đo trên thiết bị

Mọi chỉ số tài nguyên đưa vào kết luận đều được đo trên ESP32-S3 bằng chương trình `fall_bench`. Mô hình nạp lên thiết bị được huấn luyện một lần trên 20 đối tượng SA, kiểm định trên SA02, SA16 và SA18; chất lượng của nó không dùng để báo cáo vì kết quả chất lượng lấy từ LOSO.

- **Kiểm chứng trước khi đo.** Tám vector kiểm chứng (golden vectors) được nhúng sẵn trong firmware, mỗi vector là một cửa sổ đã lượng tử hóa kèm đầu ra mong đợi tính bằng trình thông dịch TensorFlow Lite trên máy tính. Ngưỡng chấp nhận là 1,5 bước lượng tử hóa đầu ra.
- **Độ trễ.** Bộ đếm thời gian vi giây quanh lời gọi suy luận, 200 lần đo sau khi bỏ 10 lần chạy làm nóng.
- **Vùng nhớ tensor.** Truy vấn dung lượng vùng nhớ thực sự được trình thông dịch sử dụng sau khi cấp phát.
- **Thư viện nhân tính toán.** Đo cả hai cấu hình ESP-NN và C thuần bằng cách đổi lựa chọn trong cấu hình biên dịch, giữ nguyên tệp mô hình.

Các đại lượng ước lượng trên máy tính dùng để đối chiếu cho RQ4 gồm số phép nhân cộng ({tab:kientruc}) và vùng nhớ tensor ước lượng bằng tổng kích thước mọi tensor trong tệp mô hình.

### Giao thức đo năng lượng {#sec:gtnangluong}

Năng lượng được đo bằng cảm biến dòng INA219 {ref:ti2015} mắc nối tiếp giữa nguồn 5 V và chân 5 V của bo mạch. Trong lần đo, nguồn 5 V lấy từ bộ đổi nguồn điện thoại thay cho mô-đun tăng áp IP5306, vì IP5306 tự ngắt khi tải nhẹ, mức gần với tiêu thụ của bo khi không suy luận; cổng USB của bo để trống. Vì cảm biến dòng nằm sau nguồn, số đo không phụ thuộc loại nguồn: đó là công suất toàn bo ở 5 V, gồm ổn áp tuyến tính 3,3 V, các đèn báo và chính INA219, không gồm cảm biến quán tính (được tháo ra khi đo) và tổn hao của mạch tăng áp. Thời lượng pin được quy đổi từ công suất đo với pin 2.000 mAh, 3,7 V và hiệu suất tăng áp giả định 0,85. Cảm biến dòng được đặt ở chế độ trung bình phần cứng 128 mẫu (chu kỳ chuyển đổi khoảng 68 ms), độ phân giải 0,1 mA; một tác vụ riêng đọc dòng và điện áp khoảng mỗi 70 ms, công suất tính bằng tích hai đại lượng. Chế độ nền chạy cùng chương trình nhưng không suy luận, dùng làm mức chuẩn để tách phần công suất do suy luận. Chương trình `power_bench` tự chạy mười một chế độ (nền không suy luận; tầng lọc, B2, B1 chạy liên tục; phân tầng, B2, B1 ở nhịp một cửa sổ mỗi giây; và B1, B2 ở 10 Hz theo cả hai cách chạy), mỗi chế độ 60 giây sau 5 giây ổn định, lặp ba lần xen kẽ, lưu kết quả vào bộ nhớ Flash để đọc ra sau khi cắm lại USB; chương trình nhận biết đang chạy bằng USB khi dòng qua INA219 dưới 5 mA và khi đó chỉ in kết quả, không đo. Năng lượng mỗi lần suy luận và năng lượng trung bình của phân tầng được tính theo:

=EQ E~suy luận~ = ( P~suy luận~ − P~nền~ ) × t~suy luận~ ;   E~phân tầng~ = E~tầng lọc~ + r · E~B1~ {#eq:energy}

## Triển khai trên ESP32-S3

### Phần cứng

Cấu hình phần cứng được trình bày trong {tab:phancung} và {fig:phancung}. Bo mạch ESP32-S3 có ổn áp tuyến tính 5 V xuống 3,3 V nên được cấp nguồn qua chân 5 V. Cảm biến quán tính MPU6050 giao tiếp qua I2C ở 400 kHz, đặt ở dải đo ±16 g để không cắt đỉnh va chạm, khớp với dải đo của bộ dữ liệu.

@table Cấu hình phần cứng {#tab:phancung}
| Thành phần | Vai trò |
| Bo mạch ESP32-S3 (N16R8) | Vi điều khiển đích, 160 MHz, ESP-IDF v5.3, esp-tflite-micro 1.4.0, esp-nn 1.3.2 |
| MPU6050 | Cảm biến gia tốc ba trục, ±16 g, I2C (SDA GPIO8, SCL GPIO9) |
| INA219 | Cảm biến dòng cho phép đo năng lượng, địa chỉ 0x40 |
| Pin LiPo 3,7 V 2.000 mAh và mô-đun IP5306 | Nguồn cấp độc lập 5 V cho thiết bị đeo |
| Đèn RGB trên bo (GPIO48) | Cảnh báo tối giản phục vụ trình diễn |
| Công tắc bập bênh, cổng sạc USB-C, hộp ABS 100 × 60 × 25 mm, dây đai | Đóng gói thiết bị đeo ở thắt lưng ({sec:giamsat}) |

!fig G:phancung.png | Sơ đồ khối phần cứng của thiết bị | 15.5 {#fig:phancung}

### Chương trình đo tài nguyên

Chương trình `fall_bench` nhúng mô hình dưới dạng mảng hằng số căn lề 16 byte, khai báo đúng 14 toán tử mà các mô hình sử dụng, cấp phát vùng nhớ tensor 120 KB (lần đo B1 đầu tiên dùng 180 KB; kích thước cấp phát không ảnh hưởng vùng nhớ thực dùng), chạy kiểm chứng golden vectors rồi đo độ trễ và vùng nhớ. Mô hình cần đo được chọn bằng một macro duy nhất; tên mô hình, dữ liệu và golden vectors đều suy ra từ macro này để tránh nhầm lẫn giữa các lần nạp. Giữa các lần đo, chương trình nhường CPU một nhịp ngoài vùng bấm giờ để tác vụ nền kịp phản hồi bộ giám sát thời gian (watchdog).

### Chương trình suy luận thời gian thực {#sec:demo}

Chương trình `fall_demo` ghép toàn bộ chuỗi xử lý với cảm biến thật, giữ nguyên các bước tiền xử lý như khi dựng dữ liệu huấn luyện:

- **Lấy mẫu.** MPU6050 lấy mẫu 200 Hz với bộ lọc trong cảm biến khoảng 94 Hz, gần với cấu hình của ADXL345 trong SisFall. Mẫu được đưa vào bộ đệm FIFO của cảm biến; tác vụ lấy mẫu đọc FIFO mỗi 20 ms, nên nhịp lấy mẫu do đồng hồ của cảm biến quyết định chứ không phụ thuộc lịch của hệ điều hành {ref:invensense2013}.
- **Hạ tần số.** Bộ lọc FIR 81 hệ số tạo bởi `firwin(81, 1/4, window='hamming')`, lấy một mẫu trong mỗi bốn mẫu. Đây đúng là bộ lọc mà `scipy.signal.decimate` sử dụng; khi mẫu được lấy đúng pha, phép thử trên máy tính cho sai số bằng 0 so với hàm của SciPy, chỉ khác độ trễ 40 mẫu (0,2 giây) do bộ lọc nhân quả. Bản firmware dùng trong phiên thử thời gian thực lấy mẫu lệch pha một mẫu 200 Hz (5 ms) so với lúc huấn luyện; lỗi này được phát hiện khi chuyển firmware sang 10 Hz và đã được sửa, còn ảnh hưởng của nó lên phiên thử đã ghi chưa được đo riêng.
- **Đổi trục.** Từ tư thế cuối của các lần thử trong SisFall, hệ trục của bộ dữ liệu được xác định là x hướng sang phải, y hướng xuống chân và z hướng ra phía trước người đeo (chi tiết ở Chương 4). Với cách đeo MPU6050 áp vào bụng, mặt linh kiện quay ra ngoài, trục Y chỉ lên, phép biến đổi là đổi dấu cả x và y, tương đương quay 180° quanh trục z. Đổi dấu riêng một trục sẽ tạo ra hệ trục trái, không thể có được bằng cách đặt cảm biến.
- **Suy luận phân tầng.** Mỗi khi đủ 50 mẫu mới, cửa sổ 100 mẫu gần nhất được chuẩn hóa, lượng tử hóa và đưa qua tầng lọc; nếu p1 ≥ 0,357 thì chạy B1; nếu p2 ≥ 0,5 và đã qua 5 giây kể từ cảnh báo trước thì phát cảnh báo.
- **Chế độ B1 ở 10 Hz.** Một cờ biên dịch chuyển chương trình sang cấu hình đề xuất: bộ lọc FIR 401 hệ số `firwin(401, 1/20)` hạ xuống 10 Hz (trễ 200 mẫu, tức 1 giây), cửa sổ 20 mẫu, bước nhảy 10 mẫu, B1 ở 10 Hz chạy trên mọi cửa sổ, không có tầng lọc.
- **Phân chia lõi.** Tác vụ lấy mẫu chạy ở lõi 1, tác vụ suy luận ở lõi 0, trao đổi qua hàng đợi, nên thời gian suy luận không làm lỡ nhịp lấy mẫu. Nút BOOT trên bo được dùng để đánh dấu thời điểm thực hiện cú ngã mô phỏng trong nhật ký, phục vụ đối chiếu sau thử nghiệm.

### Thiết bị đeo và khối giám sát {#sec:giamsat}

Để thử nghiệm khi đeo trên người, toàn bộ phần cứng được lắp vào một hộp nhựa ABS 100 × 60 × 25 mm, đeo ở thắt lưng bằng dây đai ({fig:sodothietbi} và {fig:thietbi}). Pin LiPo 2.000 mAh nối với mô-đun MH-CD42 (vi mạch IP5306); mô-đun này vừa sạc pin qua một cổng USB-C riêng vừa tăng áp lên 5 V, cấp cho chân 5 V của bo qua một công tắc. Cổng USB của bo chỉ dùng để nạp chương trình và ghi nhật ký; khi đó công tắc phải ở vị trí tắt để hai nguồn 5 V không cùng cấp. MPU6050 được dán cứng vào đáy hộp theo đúng hướng ở {sec:demo}, và hướng đeo được kiểm tra mỗi lần khởi động: khi người đeo đứng yên, gia tốc trung bình trên trục y phải xấp xỉ −1 g.

!fig G:so_do_thietbi.png | Sơ đồ đấu nối thiết bị đeo | 15.5 {#fig:sodothietbi}

!fig G:thietbi_hop.jpg | Thiết bị đeo hoàn chỉnh | 14 {#fig:thietbi}

IP5306 tự ngắt đầu ra khi dòng tải nhỏ để tiết kiệm pin. Khi bo chỉ lấy mẫu và chạy mô hình (khoảng 36 mA), mạch tăng áp ngắt sau khoảng 30 giây; khi bật WiFi, dòng tiêu thụ đủ lớn nên mạch không tự ngắt. Vì vậy cấu hình trình diễn luôn bật WiFi. Hệ quả là số đo năng lượng ở Chương 4, thực hiện khi tắt WiFi, không áp dụng cho cấu hình trình diễn.

Khối giám sát ({fig:giamsatsodo}) chạy ngay trên ESP32-S3, đáp ứng mục tiêu giao diện giám sát của đề cương ở mức đủ để trình diễn:

- **Giám sát tại chỗ, không cần Internet.** Thiết bị luôn phát một mạng WiFi riêng và phục vụ một trang web nhúng trong chương trình tại địa chỉ 192.168.4.1. Trang lấy trạng thái mỗi giây và hiển thị độ lớn gia tốc 30 giây gần nhất, xác suất ngã của 60 cửa sổ gần nhất, tần số lấy mẫu đo được, thời gian xử lý mỗi cửa sổ, hướng đeo và nhật ký cảnh báo.
- **Giám sát từ xa.** Thiết bị đồng thời nối vào một WiFi có Internet. Danh sách tối đa bốn mạng được lưu trong bộ nhớ, nhập ngay trên trang tại chỗ, không cần biên dịch lại; khi mất mạng, thiết bị lần lượt thử các mạng đã lưu. Khi có Internet, mỗi giây thiết bị gửi cùng dữ liệu đó lên một máy chủ MQTT công cộng; một trang tĩnh đặt trên GitHub Pages nhận dữ liệu qua WebSocket nên xem được ở bất cứ đâu có Internet.
- **Cảnh báo qua Telegram.** Khi phát hiện ngã, thiết bị gửi một tin nhắn qua giao diện lập trình của Telegram bằng HTTPS, kèm giờ (đồng bộ qua NTP), đỉnh gia tốc và xác suất. Nếu lúc đó mất mạng, tin được giữ lại và gửi bù khi có mạng.
- **Không ảnh hưởng chuỗi phát hiện.** Tác vụ lấy mẫu ở lõi 1 giữ nguyên. Ở lõi 0, máy chủ web và tác vụ mạng chạy với mức ưu tiên thấp hơn tác vụ suy luận (lần lượt 3, 2 và 4). Khi mất mạng, thiết bị vẫn phát hiện ngã và cảnh báo bằng đèn.

!fig G:giamsat_sodo.png | Kiến trúc khối giám sát | 15.5 {#fig:giamsatsodo}
