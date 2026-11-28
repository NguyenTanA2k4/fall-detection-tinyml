# GIỚI THIỆU

## Đặt vấn đề {#sec:datvande}

Theo ước tính của Tổ chức Y tế Thế giới, năm 2023 thế giới có khoảng 842.000 ca tử vong do ngã, và khoảng 71 % số ca này là người từ 60 tuổi trở lên {ref:who2026}. Với người cao tuổi, mức độ nghiêm trọng của hậu quả thường không chỉ do bản thân cú ngã mà còn do khoảng thời gian nạn nhân nằm bất động trước khi được phát hiện và hỗ trợ. Một thiết bị nhận ra sự kiện ngã và phát cảnh báo trong vài giây vì vậy có giá trị thực tiễn rõ rệt {ref:igual2013}.

Các hệ thống phát hiện té ngã thường được chia thành hai nhóm: hệ thống nhận biết ngữ cảnh, dùng camera hoặc cảm biến đặt trong môi trường như ra-đa, cảm biến áp lực sàn, và hệ thống dùng thiết bị đeo trên người {ref:igual2013}. Nhóm thứ hai có ưu điểm không phụ thuộc vào không gian lắp đặt, không ghi hình người dùng và có chi phí thấp, nên phù hợp với việc theo dõi liên tục trong sinh hoạt hằng ngày. Khóa luận này tập trung vào nhóm thiết bị đeo dùng cảm biến gia tốc.

Với thiết bị đeo, có hai cách tổ chức phần xử lý. Cách thứ nhất truyền tín hiệu cảm biến về điện thoại hoặc máy chủ để xử lý; cách này cho phép dùng mô hình lớn nhưng phụ thuộc kết nối mạng, tiêu tốn năng lượng cho truyền dẫn và gửi dữ liệu chuyển động của người dùng ra ngoài thiết bị. Cách thứ hai thực hiện toàn bộ quá trình suy luận ngay trên vi điều khiển của thiết bị, gọi là học máy nhúng hay TinyML {ref:warden2019}. Cách thứ hai là đối tượng của khóa luận.

Đưa mạng nơ-ron vào vi điều khiển không đơn thuần là thu nhỏ mô hình. Bộ nhớ khả dụng chỉ ở mức vài trăm kilobyte, thư viện suy luận chỉ hỗ trợ một tập toán tử hạn chế và thiết bị phải hoạt động bằng pin trong thời gian dài {ref:david2021}{ref:banbury2021}. Mỗi quyết định thiết kế, từ chọn kiến trúc, nén mô hình đến cách tổ chức suy luận, kéo theo một đánh đổi giữa chất lượng nhận dạng và chi phí tài nguyên. Nhiều công trình đánh giá chi phí này gián tiếp qua số tham số hoặc số phép nhân cộng tính trên máy tính. Khóa luận đặt câu hỏi liệu các đại lượng gián tiếp đó có phản ánh đúng chi phí thực tế trên phần cứng hay không, và trả lời bằng số đo trực tiếp trên vi điều khiển ESP32-S3.

Bên cạnh đó, bài toán phát hiện té ngã có ba đặc thù chi phối toàn bộ cách đánh giá: lớp dương (cửa sổ chứa sự kiện ngã) xuất hiện rất thưa, hai loại lỗi có chi phí chênh lệch lớn, và tồn tại nhiều hoạt động thường ngày có đặc trưng động học gần với ngã như buông người xuống ghế hay bước hụt. Một quy trình đánh giá không tính đến các đặc thù này, chẳng hạn chia dữ liệu ngẫu nhiên theo cửa sổ hoặc chỉ báo cáo độ chính xác tổng thể, sẽ cho con số cao nhưng không phản ánh năng lực thật của hệ thống {ref:saeb2017}.

## Mục tiêu đề tài {#sec:muctieu}

Mục tiêu bao trùm của khóa luận là xây dựng một hệ thống phát hiện té ngã chạy trọn vẹn trên vi điều khiển ESP32-S3, đồng thời định lượng được mỗi kỹ thuật tối ưu mang lại lợi ích gì và phải trả giá bằng cái gì, dựa trên số liệu đo trên phần cứng thật. Các mục tiêu cụ thể gồm:

- Tổng hợp cơ sở lý thuyết về suy luận trên vi điều khiển và các kỹ thuật nén mô hình; đối chiếu các công trình cùng hướng để xác định khoảng trống nghiên cứu.
- Thiết lập quy trình xử lý dữ liệu và giao thức đánh giá chống rò rỉ theo đối tượng trên bộ dữ liệu SisFall {ref:sucerquia2017}.
- Cài đặt ba mô hình đối chứng ở các mức chi phí khác nhau: bộ phát hiện theo ngưỡng, mạng tích chập một chiều và mạng tích chập tách kênh.
- Áp dụng và đối chiếu hai kỹ thuật nén: lượng tử hóa số nguyên 8 bit và tỉa mô hình theo hai cách (theo phần tử và theo bộ lọc).
- Thiết kế và kiểm chứng kiến trúc suy luận phân tầng nhằm giảm chi phí tính toán trung bình.
- Nạp mô hình lên ESP32-S3 và đo trực tiếp độ trễ, vùng nhớ, dung lượng chương trình; đo năng lượng tiêu thụ bằng cảm biến dòng.
- Đánh giá khả năng khái quát sang nhóm người cao tuổi, là nhóm người dùng đích của bài toán.
- Hoàn thiện thiết bị nguyên mẫu đeo ở thắt lưng, chạy suy luận thời gian thực với cảm biến thật, kèm giao diện giám sát phục vụ trình diễn.

## Câu hỏi nghiên cứu và giả thuyết {#sec:rq}

Bốn câu hỏi nghiên cứu định hướng phần thực nghiệm được trình bày trong {tab:rq}, giữ nguyên như đề cương đã chỉnh sửa theo góp ý của giảng viên hướng dẫn. Mỗi câu hỏi gắn với một điều kiện xác định khi nào coi là đã được trả lời.

@table Bốn câu hỏi nghiên cứu của khóa luận {#tab:rq}
| Mã | Câu hỏi | Điều kiện coi là đã trả lời |
| RQ1 | Hạ tần số lấy mẫu xuống mức mà cảm biến giao tiếp I2C đáp ứng ổn định ảnh hưởng thế nào đến độ nhạy? | Có đường cong độ nhạy theo tần số lấy mẫu và số đo độ ổn định chu kỳ lấy mẫu trên thiết bị |
| RQ2 | Lượng tử hóa số nguyên 8 bit kết hợp tỉa theo bộ lọc tạo ra đánh đổi ra sao giữa độ nhạy, độ trễ và bộ nhớ, so với từng kỹ thuật áp dụng riêng lẻ? | Có bảng đầy đủ các tổ hợp, mỗi dòng có cả chỉ số chất lượng và chỉ số tài nguyên đo trên thiết bị |
| RQ3 | Suy luận phân tầng cắt giảm được bao nhiêu chi phí tính toán trung bình, và độ nhạy toàn hệ thống suy giảm bao nhiêu? | Có kết quả quét điểm làm việc của tầng lọc, kèm bảng so sánh năng lượng giữa phương án phân tầng và phương án chạy liên tục |
| RQ4 | Độ trễ đo trên vi điều khiển chênh lệch bao nhiêu so với ước lượng dựa trên số phép tính, và thư viện nhân tính toán tối ưu tác động thế nào đến khoảng chênh đó? | Có bảng đối chiếu ước lượng và đo thật cho mọi cấu hình chính, kèm phân tích nguyên nhân |

Ba giả thuyết được đăng ký trước khi tiến hành thực nghiệm phân tầng và tỉa mô hình, trình bày trong {tab:gt}.

@table Ba giả thuyết kiểm chứng {#tab:gt}
| Mã | Nội dung giả thuyết |
| H1 | Bố trí phân tầng làm giảm rõ rệt số lần chạy mạng nơ-ron trong một đơn vị thời gian, kéo theo giảm năng lượng tiêu thụ trung bình, trong khi độ nhạy của toàn hệ thống chỉ suy giảm không đáng kể so với phương án chạy liên tục. |
| H2 | Độ nhạy toàn hệ thống không vượt quá độ nhạy của tầng lọc. Do đó tồn tại một vùng điểm làm việc mà tại đó chi phí giảm nhanh trong khi độ nhạy gần như giữ nguyên. |
| H3 | Tỉa theo từng phần tử trọng số không đem lại lợi ích đo được trên vi điều khiển vì thư viện suy luận không có nhân tính toán cho ma trận thưa; chỉ tỉa theo bộ lọc mới tạo ra mức giảm thật. |

## Phạm vi và giới hạn {#sec:phamvi}

Phạm vi của khóa luận được xác định trong {tab:phamvi}. Việc thu hẹp phạm vi nhằm bảo đảm mọi cấu hình được giữ lại đều có số liệu đo trên phần cứng thật, thay vì trải rộng trên nhiều kỹ thuật.

@table Ranh giới phạm vi của khóa luận {#tab:phamvi}
| Thuộc phạm vi | Không thuộc phạm vi |
| Phân loại hai lớp: có hoặc không có sự kiện ngã | Nhận dạng kiểu ngã, nhận dạng tư thế sau ngã |
| Cảm biến gắn ở vùng thắt lưng | Cảm biến đeo cổ tay, đeo cổ, để trong túi |
| Một nền tảng vi điều khiển: ESP32-S3 | Đối chiếu nhiều dòng vi điều khiển |
| Ba trục gia tốc | Camera, ra-đa, cảm biến áp lực, khí áp |
| Lượng tử hóa số nguyên 8 bit; tỉa theo phần tử và theo bộ lọc | Chưng cất tri thức, tìm kiếm kiến trúc tự động, học trên thiết bị |
| Cảnh báo tại chỗ trên thiết bị, giao diện giám sát tối giản | Ứng dụng di động riêng, máy chủ riêng, cảnh báo qua mạng viễn thông (tin nhắn SMS, cuộc gọi) |
| Đo đạc trong điều kiện phòng thí nghiệm | Thử nghiệm dài ngày trên người dùng thật |

Hai giới hạn cần nêu rõ ngay từ đầu. Thứ nhất, các cú ngã trong bộ dữ liệu SisFall do tình nguyện viên thực hiện có chủ đích, có phương tiện bảo hộ; đặc trưng của một cú ngã ngoài đời có thể khác biệt, nên kết luận không được suy rộng ra ngoài phạm vi này. Thứ hai, thiết bị được xác định là công cụ hỗ trợ cảnh báo; khóa luận không đưa ra khẳng định mang tính chẩn đoán y khoa.

## Phương pháp thực hiện {#sec:phuongphap}

Khóa luận được thực hiện theo bốn bước nối tiếp:

- **Xây dựng nền tảng dữ liệu và giao thức đánh giá.** Dữ liệu SisFall được hạ tần số, phân đoạn cửa sổ và chia theo đối tượng; giao thức chia được cố định và kiểm tra rò rỉ tự động trước khi huấn luyện bất kỳ mô hình nào.
- **Huấn luyện mô hình đối chứng và nén mô hình.** Ba mô hình đối chứng được đánh giá bằng giao thức giữ lại một đối tượng (Leave-One-Subject-Out, LOSO) trên 23 đối tượng và B1, B2 được lặp lại ở năm tần số lấy mẫu từ 10 đến 100 Hz; sau đó áp dụng lượng tử hóa và tỉa trong cùng điều kiện đối chiếu.
- **Thiết kế kiến trúc phân tầng.** Tầng lọc nhỏ chạy trên mọi cửa sổ, tầng phân loại chỉ chạy khi được kích hoạt; điểm làm việc được chọn trên tập kiểm định theo các mức mục tiêu định trước.
- **Triển khai và đo trên thiết bị.** Mô hình được chuyển sang dạng TensorFlow Lite Micro {ref:david2021}, nạp lên ESP32-S3 và đo độ trễ, vùng nhớ; cuối cùng ghép với cảm biến MPU6050 thành vòng xử lý thời gian thực.

## Đóng góp của khóa luận {#sec:donggop}

Khóa luận không đề xuất một kiến trúc mạng nơ-ron mới. Khảo sát tài liệu ở {sec:khoangtrong} cho thấy đã có công trình triển khai mô hình phát hiện té ngã lên vi điều khiển và đo tài nguyên thật {ref:duan2026}{ref:malche2026}; do đó đóng góp được định vị cụ thể hơn như sau:

- **Định lượng sai lệch của các đại lượng ước lượng gián tiếp.** Số phép nhân cộng phóng đại chênh lệch độ trễ giữa hai họ kiến trúc tới 7,9 lần; sai lệch này được tách thành hai nguồn đo được là chi phí cố định của mỗi lần suy luận và mức tăng tốc không đồng đều của thư viện nhân tính toán tối ưu. Ước lượng vùng nhớ tensor bằng tổng kích thước tensor bi quan 2,6 đến 3,45 lần so với số đo.
- **Kiến trúc suy luận phân tầng kèm giả thuyết kiểm chứng.** Phân tầng giảm độ trễ trung bình 3,86 lần (năng lượng suy luận 4,31 lần) trên nhóm người trẻ và 4,67 lần trên hoạt động thường ngày của nhóm cao tuổi, với độ nhạy mức sự kiện giảm 0,41–0,81 điểm phần trăm so với chính tầng phân loại chạy liên tục (trung bình 0,62, tức thêm 7–14 trên 1.723 sự kiện bị bỏ sót qua bốn lần huấn luyện). Thực nghiệm còn chỉ ra điều kiện bắt buộc để phân tầng hoạt động: tầng phân loại phải được huấn luyện trên toàn bộ dữ liệu.
- **Quy trình đánh giá chống rò rỉ dành riêng cho SisFall.** Khóa luận chỉ ra rằng 14 trên 38 đối tượng không có dữ liệu ngã, khiến LOSO thông thường cho kết quả sai lệch, và đề xuất giao thức ba phần tách riêng nhóm cao tuổi làm tập đánh giá độc lập.
- **Bằng chứng trên thiết bị cho giả thuyết về tỉa mô hình.** Đưa 70 % trọng số về 0 không thay đổi kích thước tệp, vùng nhớ hay độ trễ; tỉa theo bộ lọc ở cùng tỉ lệ giảm độ trễ 3,44 lần.
- **Tần số lấy mẫu và năng lượng đo trên thiết bị.** Hạ từ 50 xuống 10 Hz giảm độ trễ 2,5–2,7 lần và năng lượng suy luận 2,5–2,9 lần mà không giảm độ nhạy; B1 ở 10 Hz bỏ sót ít hơn phân tầng ở cả bốn lần huấn luyện và được khuyến nghị kiểm chứng tiếp. Phép đo bằng INA219 cho thấy trên bo phát triển chưa dùng chế độ ngủ, phần suy luận chỉ chiếm dưới 0,7 % công suất, nên mức tiết kiệm của phân tầng chưa chuyển thành thời lượng pin.

## Bố cục khóa luận {#sec:bocuc}

Ngoài chương mở đầu này, khóa luận gồm bốn chương:

- **Chương 2** trình bày cơ sở lý thuyết về phát hiện té ngã bằng cảm biến đeo, mạng tích chập, học máy nhúng, các kỹ thuật nén mô hình, phương pháp luận đánh giá, và đối chiếu các công trình liên quan.
- **Chương 3** trình bày phương pháp đề xuất: phát biểu bài toán, dữ liệu và tiền xử lý, giao thức đánh giá, các mô hình, kỹ thuật nén, kiến trúc phân tầng, phương pháp đo và cách triển khai trên ESP32-S3.
- **Chương 4** trình bày kết quả thực nghiệm, kiểm chứng ba giả thuyết, trả lời các câu hỏi nghiên cứu và thảo luận.
- **Chương 5** tổng kết kết quả đạt được, hạn chế và hướng phát triển.
