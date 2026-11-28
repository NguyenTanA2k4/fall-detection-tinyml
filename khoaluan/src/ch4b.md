## Số liệu tài nguyên đo trên ESP32-S3

### Kiểm chứng trước khi đo

Trước khi ghi nhận số liệu, mỗi mô hình được kiểm chứng bằng tám golden vectors. B1, B2 và hai mô hình tỉa đạt 8/8. Tầng lọc DS-CNN nhỏ đạt 7/8: vector số 1 cho 0,1953 trên thiết bị so với 0,1758 trên máy tính, lệch 5 bước lượng tử hóa. Các vector khớp tuyệt đối đều nằm ở vùng bão hòa của hàm sigmoid, còn vector lệch nằm ở vùng dốc. Giả thuyết rằng thư viện ESP-NN gây ra sai lệch bị bác bỏ bằng thí nghiệm đối chứng: với bản C thuần, chênh lệch vẫn giữ nguyên. Nguyên nhân vì vậy nằm ở khác biệt cài đặt giữa trình thông dịch trên máy tính và TFLM, chẳng hạn cách làm tròn ở một toán tử, chưa xác định được toán tử cụ thể. Mức lệch không ảnh hưởng tới quyết định vì cả hai giá trị đều nằm cùng phía ngưỡng 0,357 của tầng lọc.

### Bảng tài nguyên

@table Tài nguyên đo trên ESP32-S3 với thư viện ESP-NN {#tab:tainguyen}
| Mô hình | Tham số | Tệp (KB) | Vùng nhớ tensor (KB) | Độ trễ (µs) | Chiếm CPU |
| Tầng lọc DS-CNN nhỏ | 801 | 12,48 | 4,78 | 1.801 | 0,18 % |
| B2 | 2.369 | 15,61 | 7,00 | 3.020 | 0,30 % |
| B1 (tầng phân loại) | 33.953 | 46,13 | 28,84 | 8.537 | 0,85 % |
| B1 tỉa không cấu trúc 0,70 | 33.953 | 46,13 | 28,84 | 8.555 | 0,86 % |
| B1 tỉa có cấu trúc 0,70 | 3.770 | 14,20 | 6,15 | 2.485 | 0,25 % |
@note Chiếm CPU tính theo bước nhảy cửa sổ 1,0 giây. Độ tản mát giữa lần đo nhanh nhất và chậm nhất 0,8–1,8 %. Đo lặp lại B2 sau hai tháng cho 2.997 µs và 7,00 KB, lệch 0,8 % về độ trễ.

Mọi mô hình đều nằm rất xa giới hạn phần cứng: mô hình lớn nhất dùng 28,84 KB trong vùng nhớ tensor 120 KB đã dành sẵn và chiếm dưới 1 % thời gian CPU. Bộ nhớ trong dành cho ứng dụng thấp hơn con số danh nghĩa 512 KB: sau khi dành tĩnh 120 KB cho vùng nhớ tensor, heap còn 266.524 byte (khối liền mạch lớn nhất 204.800 byte), tức tổng cộng khoảng 380 KB, bằng khoảng 74 % con số danh nghĩa; phần còn lại do hệ điều hành và các thành phần hệ thống chiếm. Lần đo B1 với vùng nhớ tensor 180 KB cho heap còn 205.084 byte, ít hơn đúng 60 KB, xác nhận vùng nhớ tensor cấp phát tĩnh được trừ thẳng vào heap.

### Sai lệch của ước lượng vùng nhớ

@table Vùng nhớ tensor ước lượng trên máy tính so với đo thật {#tab:vungnho}
| Mô hình | Ước lượng (KB) | Đo thật (KB) | Tỉ lệ |
| Tầng lọc DS-CNN nhỏ | 12,44 | 4,78 | 2,60 |
| B2 | 23,51 | 7,00 | 3,36 |
| B1 | 85,66 | 28,84 | 2,97 |
| B1 tỉa có cấu trúc 0,70 | 21,20 | 6,15 | 3,45 |

Bốn mô hình chênh nhau tới 42 lần về số tham số nhưng tỉ lệ giữa ước lượng và đo thật đều nằm trong khoảng 2,6–3,45 ({tab:vungnho}). Có hai nguyên nhân. Thứ nhất, cách ước lượng cộng kích thước mọi tensor, gồm cả tensor trọng số, trong khi trên vi điều khiển trọng số nằm trong bộ nhớ chương trình. Thứ hai, TFLM tái sử dụng bộ đệm giữa các lớp, nên các tensor trung gian không cùng tồn tại. Hệ quả: một kết luận ban đầu rằng B1 dấu phẩy động (ước lượng 393 KB) không nạp được là không đứng vững; với hệ số khoảng ba lần, nhu cầu thật vào khoảng 131 KB, vẫn nằm trong khoảng 380 KB bộ nhớ trong khả dụng nếu tăng vùng nhớ tensor cấp phát tĩnh. Con số này là ngoại suy, chưa đo trực tiếp.

### Số phép nhân cộng và độ trễ thực tế {#sec:mac}

{tab:mac} đối chiếu tỉ lệ số phép nhân cộng với tỉ lệ độ trễ đo thật giữa các cặp mô hình; {fig:h10} so sánh trực tiếp ước lượng trên máy tính với số đo trên thiết bị.

@table Tỉ lệ số phép nhân cộng so với tỉ lệ độ trễ đo thật {#tab:mac}
| Cặp so sánh | Tỉ lệ số phép tính | Tỉ lệ độ trễ | Sai lệch |
| B1 so với tầng lọc (khác họ) | 37,3 lần | 4,74 lần | **7,9 lần** |
| B1 so với B1 tỉa có cấu trúc (cùng họ tích chập thường) | 9,92 lần | 3,44 lần | 2,89 lần |
| B2 so với tầng lọc (cùng họ tách kênh) | 2,89 lần | 1,68 lần | 1,72 lần |
| B1 tỉa có cấu trúc so với B2 (khác họ, số phép tính gần nhau) | 1,30 lần | 0,82 lần | đảo chiều |

!fig U:h10_uocluong_vs_dothat.png | Ước lượng trên máy tính so với đo trên ESP32-S3 cho ba mô hình triển khai: vùng nhớ tensor (trái) và chi phí tương đối theo số phép tính và theo độ trễ (phải) | 15 {#fig:h10}

Ở cả bốn cặp, số phép tính phóng đại chênh lệch giữa mô hình lớn và mô hình nhỏ, hoặc dự đoán sai cả chiều. Hai hiện tượng được tách ra:

- **Sai lệch có cả trong cùng một họ kiến trúc, và tăng theo cỡ chênh lệch số phép tính**: 1,72 lần ở tỉ lệ 2,89 (họ tách kênh) và 2,89 lần ở tỉ lệ 9,92 (họ tích chập thường); cặp khác họ có tỉ lệ 37,3 cho sai lệch lớn nhất, 7,9 lần. Quan hệ này phù hợp với giả thuyết mỗi lần suy luận có một **phần chi phí cố định** không phụ thuộc số phép tính, chiếm tỉ trọng lớn ở mô hình nhỏ. Phép quét tần số ở {sec:tanso} kiểm chứng trực tiếp giả thuyết này với ESP-NN: qua năm điểm đo của cùng một mô hình, độ trễ tuyến tính theo số phép tính với hệ số chặn khoảng 1,87 ms ở B1 và 0,69 ms ở B2.
- **Ở cùng cỡ phép tính, tích chập tách kênh chậm hơn tích chập thường.** Mô hình tỉa có cấu trúc nhiều hơn B2 30 % phép tính nhưng nhanh hơn 18 %. Đây là so sánh khác họ sạch nhất hiện có vì hai mô hình gần nhau về số phép tính.

### Ảnh hưởng của thư viện nhân tính toán

Để tìm nguyên nhân của hiện tượng thứ hai, ba mô hình triển khai được đo ở cả hai cấu hình thư viện, giữ nguyên tệp mô hình ({tab:espnn}, {fig:espnn}).

@table Độ trễ và vùng nhớ với thư viện C thuần và ESP-NN {#tab:espnn}
| Mô hình | Họ kiến trúc | C thuần (µs) | ESP-NN (µs) | Tăng tốc | Vùng nhớ C thuần (KB) | Vùng nhớ ESP-NN (KB) |
| Tầng lọc DS-CNN nhỏ | Tách kênh | 5.630 | 1.801 | 3,13 lần | 4,56 | 4,78 |
| B2 | Tách kênh | 12.354 | 3.020 | 4,09 lần | 6,62 | 7,00 |
| B1 | Tích chập thường | 72.564 | 8.537 | **8,50 lần** | **9,82** | **28,84** |
@note Nếu dùng số đo ESP-NN của B1 trên cùng firmware với bản C thuần (8.603 µs), mức tăng tốc là 8,43 lần. Bản C thuần của B1 và B2 có độ tản mát dưới 0,05 %; bản C thuần của tầng lọc, đo trên firmware cũ, tản mát 0,8 %. Lần đo C thuần đầu tiên của B1 bị bộ giám sát thời gian chen vào (tản mát 64 %) và bị loại; firmware được sửa để nhường CPU giữa các lần chạy, ngoài vùng bấm giờ. Đo lại B1 với ESP-NN trên firmware đã sửa cho 8.603 µs (lệch 0,77 %), xác nhận việc sửa không ảnh hưởng số đo.

!fig G:espnn.png | Độ trễ của ba mô hình với hai thư viện nhân tính toán (a) và mức tăng tốc của ESP-NN (b) | 15 {#fig:espnn}

Ba phát hiện:

- **ESP-NN tăng tốc tích chập thường mạnh hơn hẳn tích chập tách kênh**: 8,50 lần với B1 so với 3,13–4,09 lần với hai mô hình tách kênh. Kết quả này phù hợp với giải thích rằng thư viện tối ưu khai thác lệnh vector trên tích chập thường tốt hơn nhiều.
- **Sai lệch 7,9 lần giữa B1 và tầng lọc phân rã được thành hai thừa số.** Theo định nghĩa, sai lệch bằng tích của sai lệch ở bản C thuần và tỉ số mức tăng tốc của ESP-NN giữa hai mô hình. Với bản C thuần, tỉ lệ độ trễ giữa B1 và tầng lọc là 12,9 lần, nên số phép tính (37,3 lần) vẫn phóng đại khoảng 2,9 lần; thừa số còn lại, khoảng 2,7 lần (8,50 / 3,13), là do ESP-NN tăng tốc không đồng đều. Phép phân rã này là hằng đẳng thức, không phải một xác nhận độc lập; việc quy thừa số 2,9 lần cho chi phí cố định của mỗi lần suy luận là giả thuyết, vì nhân C thuần của tích chập tách kênh cũng có thể kém hiệu quả hơn theo số phép tính. Phép quét tần số xác nhận phần chi phí cố định có thật và lớn khi dùng ESP-NN ({sec:tanso}), nhưng chưa được đo ở bản C thuần; cần đo thời gian từng lớp để kiểm chứng.
- **ESP-NN đổi bộ nhớ lấy tốc độ, và cái giá phụ thuộc kiến trúc.** Với B1, vùng nhớ tăng từ 9,82 lên 28,84 KB, gần gấp ba, do thư viện cấp phát bộ đệm phụ cho các lớp tích chập thường; với hai mô hình tách kênh, phần tăng chỉ 0,22–0,38 KB. Số vùng nhớ khi báo cáo vì vậy phải kèm thông tin thư viện.

### Mức tiết kiệm thật của kiến trúc phân tầng {#sec:tietkiem}

Theo số phép tính, phân tầng giảm chi phí 13,35 lần; theo số đo chỉ còn 3,86 lần. Nguyên nhân là tầng lọc tách kênh chạy chậm hơn nhiều so với số phép tính gợi ý: 1.801 µs, bằng 21,1 % độ trễ của tầng phân loại, trong khi số phép tính chỉ bằng 2,7 %. Ở tỉ lệ kích hoạt 4,81 %, tầng phân loại chỉ đóng góp 410 µs trong tổng 2.211 µs; **81,4 % tổng độ trễ trung bình là của tầng lọc**. Hệ quả thiết kế là khi tỉ lệ kích hoạt đã thấp, tối ưu tầng lọc có lợi hơn nhiều so với tối ưu tầng phân loại: giảm một nửa độ trễ tầng lọc đưa tổng xuống khoảng 1.311 µs, còn giảm một nửa độ trễ tầng phân loại chỉ đưa xuống khoảng 2.006 µs.

Kết quả này cũng cho thấy giá trị của việc đo trên phần cứng: nếu chỉ dựa trên số phép tính, khóa luận sẽ báo cáo mức tiết kiệm phóng đại 3,5 lần, và sẽ xếp hạng sai hai phương án tầng lọc. Cần lưu ý 3,86 lần là mức giảm của độ trễ suy luận, ghép từ độ trễ đo riêng từng mô hình với tỉ lệ kích hoạt tính trên máy tính. Thử nghiệm thời gian thực cho thấy mỗi cửa sổ còn tốn thêm khoảng 1,1 ms cho chuẩn hóa, lượng tử hóa và chuyển dữ liệu, chung cho mọi phương án. Ước lượng thô nếu tính cả phần này: phân tầng khoảng 2,90 + 0,0481 × (12,6 − 2,90) ≈ 3,4 ms mỗi cửa sổ, B1 chạy liên tục khoảng 8,54 + 1,1 ≈ 9,6 ms, tức mức giảm đầu–cuối vào khoảng 2,8 lần. Con số này chưa được đo trực tiếp.

## Khái quát sang nhóm cao tuổi {#sec:caotuoi}

Phần này dùng đúng các mô hình INT8 đã nạp lên thiết bị, huấn luyện chỉ trên nhóm SA. Mã nguồn kiểm tra trước khi chạy rằng không cửa sổ SE nào nằm trong tập huấn luyện hay kiểm định, nên mọi đối tượng SE đều là người lạ với mô hình. Không ngưỡng nào được chọn trên dữ liệu SE. Ngưỡng tầng lọc 0,357 đã nạp lên thiết bị được chốt ở giai đoạn khảo sát, trước khi quy trình chọn điểm làm việc được sửa; tính lại trên tập kiểm định SA theo đúng quy trình ở mức 0,980 cho 0,367. Ngưỡng đã nạp thấp hơn một chút nên cho lọt nhiều cửa sổ hơn, tức nghiêng về phía an toàn cho độ nhạy; kết quả nhóm cao tuổi và thử nghiệm thời gian thực đều dùng 0,357.

### Vòng riêng SE06

@table Kết quả trên SE06, đối tượng cao tuổi duy nhất có dữ liệu ngã (75 lần ngã) {#tab:se06}
| Phương án | Độ nhạy cửa sổ | Độ nhạy sự kiện (KTC 95 %) | Bỏ sót | Độ chính xác sự kiện | Cảnh báo sai mỗi giờ |
| B0 (ngưỡng 3,12 g) | 0,680 | 0,680 (0,57–0,77) | 24 | 0,785 | 19,2 |
| B1 | 0,872 | 0,920 (0,84–0,96) | 6 | **0,945** | **5,5** |
| B2 | **0,974** | **0,987** (0,93–1,00) | **1** | 0,937 | 6,9 |
| Phân tầng | 0,872 | 0,920 (0,84–0,96) | 6 | **0,945** | **5,5** |
| B1 tỉa có cấu trúc 0,70 | 0,949 | **0,987** (0,93–1,00) | **1** | 0,925 | 8,2 |
@note KTC: khoảng tin cậy Wilson. Cảnh báo sai tính trên 0,73 giờ dữ liệu của SE06, gồm cả các lần thử ngã.

Trên SE06, B1 đạt 0,920. Giá trị này nằm trong dải biến thiên giữa các đối tượng trẻ (thấp nhất 0,920 ở SA01, 0,933 ở SA23), nên với một đối tượng duy nhất chưa thể kết luận độ nhạy của B1 giảm ở người cao tuổi. Khoảng tin cậy Wilson coi 75 cú ngã của cùng một người là độc lập nên hẹp hơn thực tế, và mô hình dùng ở đây là bản triển khai, không phải mô hình LOSO. B2 và mô hình tỉa giữ được độ nhạy, chỉ bỏ sót 1 lần. **Phân tầng cho kết quả trùng khít B1** trên mọi cửa sổ của SE06: tầng lọc không chặn mất lần phát hiện nào của B1, nên toàn bộ mức giảm độ nhạy đến từ tầng phân loại. Nói cách khác, ở đây độ nhạy hệ thống bị chặn bởi tầng phân loại chứ không phải bởi tầng lọc. Cần lưu ý cả 75 lần ngã đến từ một người, có thể lực khác hẳn các đối tượng SE còn lại (người duy nhất trong nhóm thực hiện các mã ngã và bốn mã D06, D13, D18, D19), nên kết quả chưa đại diện cho người cao tuổi nói chung.

### Cảnh báo sai trên hoạt động thường ngày

@table Cảnh báo sai trên hoạt động thường ngày của 15 đối tượng cao tuổi (5,00 giờ) {#tab:seadl}
| Phương án | Cửa sổ báo sai / 17.237 | Cảnh báo sai | Mỗi giờ (KTC 95 %) | Đối chiếu nhóm SA |
| B0 (ngưỡng 3,12 g) | 1.936 | 378 | 75,6 (68–84) | — |
| B1 | 6 | 6 | **1,20** (0,44–2,61) | 2,21 (1,37–3,38) |
| B2 | 170 | 77 | 15,4 (12,1–19,2) | 5,37 (4,00–7,06) |
| Phân tầng | 6 | 6 | **1,20** (0,44–2,61) | — |
| B1 tỉa có cấu trúc 0,70 | 400 | 155 | 31,0 (26,3–36,3) | — |
@note Cột đối chiếu: cảnh báo sai chỉ trên các lần thử hoạt động thường ngày của 23 đối tượng SA, từ dự đoán đã lưu của LOSO (mô hình dấu phẩy động, ngưỡng 0,5), 9,49 giờ. KTC theo phân phối Poisson chính xác. Trên tập 18.209 cửa sổ âm của nhóm SE (gồm cả phần âm trong các lần thử ngã của SE06), B0 có 1.989 cửa sổ báo sai.

!fig G:caotuoi.png | Kết quả trên nhóm cao tuổi: độ nhạy sự kiện trên SE06 (a) và cảnh báo sai mỗi giờ trên hoạt động thường ngày (b) | 15 {#fig:caotuoi}

B1 và phân tầng không kém đi ở người cao tuổi ({tab:seadl}, {fig:caotuoi}): 6 cảnh báo sai trong 5 giờ, ít hơn B0 63 lần, và không cao hơn mức của nhóm SA. Ngược lại, B2 tăng lên 15,4 cảnh báo sai mỗi giờ, gấp khoảng 2,9 lần chính nó trên nhóm SA với hai khoảng tin cậy tách rời; mô hình tỉa có cấu trúc lên 31,0. Cảnh báo sai của B2 tập trung ở một người (SE05, 30/77) và ở hai mã chạy bộ D03, D04 (122/170 cửa sổ). **Đánh đổi giữa B1 và B2 bị khuếch đại ở người cao tuổi**: trên nhóm SA, B2 nhạy hơn B1 0,64 điểm và báo sai nhiều hơn khoảng 2,3 lần; trên nhóm cao tuổi, B2 nhạy hơn 6,7 điểm trên SE06 nhưng báo sai nhiều hơn 12,8 lần. Một cách diễn giải, chưa được kiểm chứng riêng, là các mô hình nhỏ học một quyết định "rộng tay" nhạy với mọi chuyển động mạnh, còn B1 học một quyết định hẹp hơn.

### Chi phí của phân tầng ở người cao tuổi

Trên hoạt động thường ngày của nhóm cao tuổi, tầng phân loại chỉ được kích hoạt ở **0,32 %** số cửa sổ, so với 4,81 % trên nhóm SA. Độ trễ suy luận trung bình vì vậy còn 1.801 + 0,0032 × 8.537 ≈ 1.828 µs, giảm **4,67 lần** so với B1 chạy liên tục. Hai tỉ lệ kích hoạt không cùng điều kiện: 0,32 % tính trên riêng hoạt động thường ngày với mô hình triển khai, còn 4,81 % tính trên toàn bộ dữ liệu SA, gồm cả các lần thử ngã, với mô hình LOSO; vì vậy 4,67 lần không phải bằng chứng phân tầng hiệu quả hơn ở người cao tuổi, mà chỉ cho thấy mức tiết kiệm khi người dùng chủ yếu sinh hoạt bình thường. Ở hai mã chạy bộ D03, D04, tầng lọc DS-CNN chỉ kích hoạt 0,06–0,07 % số cửa sổ, trong khi bộ phát hiện ngưỡng B0 vượt ngưỡng ở 32–84 % số cửa sổ chạy bộ của nhóm SA ({tab:b0fa}). Hai con số thuộc hai nhóm đối tượng khác nhau và tầng lọc ngưỡng trong phân tầng dùng ngưỡng khác B0, nên phép so sánh chỉ có ý nghĩa định hướng; dù vậy chênh lệch tới ba bậc độ lớn cho thấy tầng lọc học được tách chuyển động mạnh khỏi ngã, nên mức tiết kiệm của nó ít phụ thuộc vào cường độ vận động hơn hẳn tầng lọc ngưỡng.

### Theo tần số lấy mẫu {#sec:caotuoitanso}

Các mô hình B1, B2 ở năm tần số đã đo độ trễ trên thiết bị ({sec:tanso}) được đánh giá trên nhóm cao tuổi theo đúng quy trình trên: bản INT8, huấn luyện chỉ trên nhóm SA, ngưỡng 0,5, không chọn tham số nào trên dữ liệu SE ({tab:caotuoitanso}, {fig:caotuoitanso}). Dòng 50 Hz trùng khớp {tab:se06} và {tab:seadl}.

@table B1 và B2 trên nhóm cao tuổi theo tần số lấy mẫu {#tab:caotuoitanso}
| Mô hình | Tần số (Hz) | SE06: phát hiện / 75 | SE06: độ chính xác sự kiện | ADL: cảnh báo sai (5,00 giờ) | ADL: mỗi giờ | Độ trễ (µs) |
| B1 | 10 | **75** | 0,962 | 10 | 2,00 | 3.177 |
| B1 | 20 | 69 | 0,972 | 5 | 1,00 | 4.586 |
| B1 | 25 | 72 | **0,986** | 4 | 0,80 | 5.197 |
| B1 | 50 | 69 | 0,945 | 6 | 1,20 | 8.580 |
| B1 | 100 | 74 | 0,961 | 28 | 5,60 | 15.264 |
| B2 | 10 | 67 | 0,971 | **3** | **0,60** | **1.188** |
| B2 | 20 | 74 | 0,925 | 17 | 3,40 | 1.654 |
| B2 | 25 | 73 | 0,948 | 32 | 6,39 | 1.885 |
| B2 | 50 | 74 | 0,937 | 77 | 15,39 | 3.027 |
| B2 | 100 | 74 | 0,822 | 143 | 28,59 | 5.495 |
@note Mỗi dòng là một mô hình triển khai, tức một lần huấn luyện. Số cửa sổ dương của SE06 thay đổi từ 75 đến 85 theo tần số do quy tắc gán nhãn tính theo mẫu, nhưng số sự kiện ngã luôn là 75. Độ trễ lấy từ {tab:tanso}.

!fig G:caotuoi_tanso.png | Nhóm cao tuổi theo tần số lấy mẫu: số cú ngã phát hiện trên SE06 (a) và cảnh báo sai mỗi giờ trên hoạt động thường ngày, thang log, số ghi cạnh điểm là số lần cảnh báo (b) | 15 {#fig:caotuoitanso}

Ba nhận xét:

- **Cảnh báo sai của B2 giảm đơn điệu khi hạ tần số**: 143, 77, 32, 17 rồi 3 lần trong 5 giờ khi đi từ 100 xuống 10 Hz. Với lần huấn luyện này, mức giảm từ 50 xuống 10 Hz là 25 lần và xuống 20 Hz là 4,5 lần; phần lặp lại với nhiều hạt giống bên dưới cho thấy mức giảm điển hình nhỏ hơn nhiều. Xu hướng cùng chiều với nhóm SA ({sec:tanso}). B1 cũng tệ nhất ở 100 Hz (28 lần), còn trong dải 10–50 Hz chỉ dao động 4–10 lần, không có xu hướng rõ (10 so với 6, p = 0,45).
- **Độ nhạy trên SE06 không theo xu hướng đơn điệu.** B2 giữ 73–74 trên 75 từ 20 đến 100 Hz nhưng giảm còn 67 ở 10 Hz; B1 dao động 69–75 và đạt 75/75 ở 10 Hz. Phép so sánh 67 với 74 của B2 cho p ≈ 0,03 (Fisher), nhưng phép thử này coi các cú ngã của cùng một người là độc lập và không ghép cặp, nên chỉ có giá trị tham khảo. Với một đối tượng và một lần huấn luyện cho mỗi cấu hình, chênh lệch vài sự kiện nằm trong mức biến thiên giữa các lần huấn luyện; phần lặp lại bên dưới xác nhận điều này.
- **Một cách giải thích, chưa được kiểm chứng riêng**, là ở tần số thấp mỗi bộ lọc 5 mẫu bao phủ khoảng thời gian dài hơn (0,5 giây ở 10 Hz so với 0,1 giây ở 50 Hz) và bộ lọc chống chồng phổ khi hạ tần số làm mềm các đỉnh ngắn, nên mô hình khó dựa vào biên độ đỉnh, đặc trưng vốn làm B0 và B2 báo sai ở các hoạt động mạnh như chạy bộ.

**Lặp lại với nhiều hạt giống.** Vì mỗi dòng của {tab:caotuoitanso} chỉ là một lần huấn luyện, B1 và B2 ở 10 Hz và 50 Hz được huấn luyện lại với ba hạt giống khác (1, 2, 3), giữ nguyên cách chia dữ liệu, nên mọi khác biệt giữa các lần chạy chỉ đến từ quá trình huấn luyện ({tab:hatgiong}).

@table Nhóm cao tuổi với bốn hạt giống huấn luyện (42, 1, 2, 3), bản INT8, ngưỡng 0,5 {#tab:hatgiong}
| Mô hình | Hz | SE06 / 75 | SE06 TB | Cảnh báo sai ADL | ADL TB | TB mỗi giờ |
| B1 | 10 | 75, 74, 72, 75 | **74,0** | 10, 7, 2, 14 | 8,25 | 1,65 |
| B1 | 50 | 69, 69, 72, 72 | 70,5 | 6, 5, 7, 8 | **6,50** | **1,30** |
| B2 | 10 | 67, 75, 74, 75 | 72,75 | 3, 32, 23, 32 | 22,5 | 4,50 |
| B2 | 50 | 74, 68, 74, 74 | 72,5 | 77, 35, 50, 74 | 59,0 | 11,79 |
@note Các cột SE06 và cảnh báo sai liệt kê theo thứ tự hạt giống 42, 1, 2, 3; cảnh báo sai tính trên 5 giờ hoạt động thường ngày. TB: trung bình bốn hạt giống. Hạt giống 42 là các mô hình ở {tab:caotuoitanso}. Cách chia tập kiểm định giữ cố định (SA02, SA16, SA18).

Kết quả lặp lại làm rõ ba điều. Thứ nhất, **ưu thế về độ nhạy của B1 ở 10 Hz lặp lại**: ở cả bốn hạt giống, B1 ở 10 Hz bắt bằng hoặc nhiều hơn B1 ở 50 Hz (72–75 so với 69–72 trên 75), với số cảnh báo sai trung bình gần tương đương (8,25 so với 6,50 lần trong 5 giờ). Thứ hai, **mức giảm cảnh báo sai của B2 có lặp lại nhưng nhỏ hơn nhiều so với một lần chạy**: B2 ở 10 Hz báo sai ít hơn 50 Hz ở cả bốn hạt giống, trung bình 22,5 so với 59,0 lần, tức khoảng 2,6 lần; mức giảm 25 lần của hạt giống 42 là trường hợp cực trị, và việc B2 ở 10 Hz bỏ sót 8 cú ngã ở hạt giống 42 cũng không lặp lại (74–75 ở ba hạt giống còn lại). Thứ ba, **biến thiên giữa các lần huấn luyện rất lớn trên nhóm cao tuổi**: cùng cấu hình B2 ở 50 Hz cho từ 35 đến 77 cảnh báo sai. Các con số một lần chạy ở phần trên và ở {sec:caotuoi} vì vậy cần được đọc kèm dải này; chẳng hạn, tỉ số cảnh báo sai giữa B2 và B1 ở 50 Hz là 12,8 lần với hạt giống 42 nhưng khoảng 9 lần khi lấy trung bình bốn hạt giống.

## Năng lượng tiêu thụ {#sec:nangluong}

Phép đo dùng chương trình `power_bench` theo giao thức ở {sec:gtnangluong}: mười một chế độ, mỗi chế độ ba lần lặp xen kẽ, tổng cộng 33 bản ghi, mỗi bản ghi khoảng 857 mẫu dòng và điện áp. Cảm biến quán tính được tháo ra, nên số đo là công suất của bo ESP32-S3 (kèm INA219) ở phía 5 V. {tab:nangluong} trình bày các chế độ chạy liên tục, dùng để tính năng lượng mỗi lần suy luận; {tab:nangluongtt} trình bày nhịp vận hành thật, một cửa sổ mỗi giây; {fig:nangluong} tóm tắt hai bảng trên hình.

@table Công suất khi chạy liên tục và năng lượng mỗi lần suy luận, đo ở phía 5 V {#tab:nangluong}
| Mô hình | Công suất trung bình (mW) | Công suất tăng thêm khi CPU bận (mW) | Thời gian mỗi lần (µs) | Năng lượng mỗi lần (µJ) |
| Nền, không suy luận | 183,97 | – | – | – |
| Tầng lọc 50 Hz | 289,59 | 116,2 | 1.922 | 223,3 |
| B2 50 Hz | 292,58 | 119,0 | 3.137 | 373,3 |
| B1 50 Hz | 316,47 | 138,7 | 8.758 | 1.214,4 |
| B1 10 Hz | 299,00 | 124,1 | 3.397 | 421,7 |
| B2 10 Hz | 290,68 | 118,1 | 1.266 | **149,6** |
| Phân tầng 50 Hz (r = 4,81 %) | – | – | – | 281,7 |
@note Trung bình ba lần lặp; ba lần lặp của mỗi chế độ chạy liên tục lệch nhau dưới 0,8 mW. Năng lượng mỗi lần bằng phần công suất vượt nền nhân thời gian đo rồi chia cho số lần suy luận, tương đương {eq:energy}. Dòng phân tầng tính theo {eq:energy} với tỉ lệ kích hoạt của {tab:h1}. Thời gian mỗi lần lấy từ chính chương trình đo năng lượng, gồm cả chép dữ liệu đầu vào, nên dài hơn số đo ở {tab:tainguyen} và {tab:tanso} 2,6–6,9 %; năng lượng không phụ thuộc vào cách bấm giờ này.

@table Nhịp vận hành thật, một cửa sổ mỗi giây {#tab:nangluongtt}
| Phương án | Công suất đo ba lần (mW) | Công suất suy luận ước tính (mW) | Tỉ lệ trong tổng | Thời lượng pin ước tính (giờ) |
| Nền, không suy luận | 182,58 / 184,72 / 184,60 | 0 | 0 | 34,2 |
| Phân tầng 50 Hz | 186,02 / 185,52 / 185,42 | 0,28 | 0,15 % | 33,9 |
| B2 50 Hz | 185,51 / 185,26 / 185,06 | 0,37 | 0,20 % | 33,9 |
| B1 50 Hz | 186,08 / 185,90 / 185,79 | 1,21 | 0,65 % | 33,8 |
| B1 10 Hz | 185,52 / 185,47 / 185,44 | 0,42 | 0,23 % | 33,9 |
| B2 10 Hz | 184,98 / 184,87 / 184,86 | 0,15 | 0,08 % | 34,0 |
@note Công suất suy luận ước tính bằng năng lượng mỗi cửa sổ ở {tab:nangluong} nhân một cửa sổ mỗi giây. Thời lượng pin quy đổi với pin 2.000 mAh, 3,7 V và hiệu suất tăng áp giả định 0,85, tính từ công suất đo trung bình; chưa gồm cảm biến quán tính.

!fig G:nangluong.png | Năng lượng suy luận mỗi cửa sổ của từng phương án (a) và công suất suy luận ở nhịp một cửa sổ mỗi giây so với công suất nền của bo và dòng tiêu thụ của MPU6050 theo datasheet, thang log (b) | 15 {#fig:nangluong}

Bốn nhận xét:

- **Năng lượng suy luận theo đúng thứ tự của độ trễ, nhưng chênh lệch lớn hơn.** B1 ở 50 Hz tốn 1.214,4 µJ mỗi lần, B2 373,3 µJ, tầng lọc 223,3 µJ. Phân tầng tốn trung bình 281,7 µJ mỗi cửa sổ, **giảm 4,31 lần so với B1 chạy trên mọi cửa sổ** (4,28–4,34 lần với tỉ lệ kích hoạt 4,63–5,00 % của bốn hạt giống), lớn hơn mức giảm 3,86 lần theo độ trễ. Lý do là công suất tăng thêm khi CPU bận không như nhau: 138,7 mW với B1 so với 116–124 mW với các mô hình nhỏ hơn. Nguyên nhân của chênh lệch công suất này (chẳng hạn mức truy cập bộ nhớ của B1 cao hơn) chưa được kiểm chứng riêng.
- **Hạ tần số lấy mẫu giảm năng lượng suy luận gần như tương ứng với độ trễ.** Từ 50 xuống 10 Hz, năng lượng mỗi lần giảm 2,88 lần với B1 (421,7 µJ) và 2,50 lần với B2 (149,6 µJ). B1 ở 10 Hz tốn nhiều hơn phân tầng ở 50 Hz 1,50 lần mỗi cửa sổ, tức 0,14 mW ở nhịp vận hành thật.
- **Ở nhịp vận hành thật, công suất nền quyết định.** Bo tiêu thụ 183,97 mW (36,3 mA ở 5,07 V) khi không suy luận, vì CPU không ngủ, ổn áp tuyến tính và đèn báo luôn hoạt động. Phần suy luận ở mọi phương án chỉ chiếm 0,08–0,65 % tổng công suất, nên thời lượng pin ước tính chỉ nằm trong khoảng 33,8–34,0 giờ. Quy ra một ngày, phần suy luận của B1 ở 50 Hz tốn khoảng 29 mWh (0,46 % dung lượng pin quy đổi 6,29 Wh), phân tầng khoảng 6,8 mWh, trong khi công suất nền tốn khoảng 4,4 Wh. Ngay cả gia tốc kế của MPU6050, theo datasheet khoảng 0,5 mA ở chế độ thường {ref:invensense2013ps} (khoảng 2,5 mW ở phía 5 V qua ổn áp tuyến tính), đã tốn hơn phần suy luận của mọi phương án.
- **Đo trực tiếp ở nhịp vận hành thật không phân biệt được các phương án.** Hiệu công suất giữa chế độ một cửa sổ mỗi giây và chế độ nền ở lần lặp thứ hai và thứ ba lệch khỏi giá trị ước tính không quá 0,55 mW, tức khoảng một bước phân giải của INA219 (0,1 mA, khoảng 0,5 mW ở 5 V). Ở lần lặp đầu, chế độ nền (chế độ đầu tiên sau khi khởi động) thấp hơn hai lần sau 2,1 mW trong khi các chế độ khác của lần lặp này khớp với hai lần sau trong khoảng 0,6 mW; nguyên nhân chưa xác định, và nhật ký đo ghi một lần chương trình khởi động lại giữa chừng nhưng vẫn đủ 33 bản ghi. Vì vậy tỉ số "giảm 1,16 lần" mà chương trình tự tính bằng phép trừ trực tiếp ở nhịp vận hành thật không được dùng; mọi so sánh dựa trên năng lượng mỗi lần suy luận, đo ở chế độ chạy liên tục với phần tăng thêm 106–133 mW, lớn hơn nhiều so với độ phân giải. Bỏ lần đo nền đầu tiên làm năng lượng mỗi lần thay đổi dưới 0,7 %.

Các dự báo được ghi lại trước khi đo ở bản thảo trước đều được xác nhận: công suất hệ thống gần như toàn bộ là công suất nền; mức giảm của phân tầng thể hiện ở năng lượng suy luận chứ không ở năng lượng toàn hệ thống; và phân tầng chỉ có thể kéo dài thời lượng pin đáng kể khi công suất nền được hạ xuống, chẳng hạn bằng chế độ ngủ nhẹ giữa các lần lấy mẫu. **Vế năng lượng của H1 vì vậy được phát biểu tách hai phần: phân tầng giảm năng lượng suy luận trung bình 4,31 lần (xác nhận), nhưng không làm thay đổi đáng kể năng lượng toàn hệ thống trên bo phát triển chưa dùng chế độ ngủ (thời lượng pin 33,9 so với 33,8 giờ).** Lưu ý thêm, chế độ phân tầng trong `power_bench` kích hoạt tầng phân loại cố định 1 trên 21 cửa sổ (4,76 %); vì năng lượng phân tầng được tính từ năng lượng của từng tầng, cách kích hoạt này chỉ ảnh hưởng đến số đo trực tiếp ở {tab:nangluongtt}.

## Thử nghiệm thời gian thực trên thiết bị

### Xác định hệ trục của bộ dữ liệu

MPU6050 đặt đứng yên cho gia tốc tổng hợp 0,993 g (sai lệch 0,7 %, độ lệch chuẩn 0,004 g) và trọng lực rơi vào trục y, nên thứ tự trục khớp với bộ dữ liệu. Tuy nhiên trục y của MPU6050 đọc +0,98 g, trong khi trung bình trục y của SisFall là −0,662 g, nên cần xác định cả dấu của các trục. {tab:truc} trình bày gia tốc trung bình ở giây cuối của các lần thử trong SisFall, theo nhóm tư thế.

@table Gia tốc trung bình (g) ở giây cuối các lần thử SisFall theo tư thế {#tab:truc}
| Tư thế | x | y | z |
| Đứng hoặc đi (D01, D07) | ≈ 0 | −0,97 | −0,1 |
| Nằm sấp sau ngã về trước (F01, F04) | ≈ 0 | ≈ 0 | −0,75 đến −0,78 |
| Nằm ngửa sau ngã ra sau (F02, F11, F14) | ≈ 0 | ≈ 0 | +0,80 đến +0,86 |
| Nằm nghiêng sau ngã sang bên (F03, F12) | ± (độ lệch chuẩn 0,84–0,88) | ≈ 0 | — |

Gia tốc kế đọc +1 g trên trục hướng lên, nên trong SisFall trục y hướng xuống chân và trục z hướng ra phía trước bụng; vì cảm biến dùng hệ trục thuận, trục x hướng sang phải người đeo. Từ đó phép biến đổi từ MPU6050 sang hệ trục của bộ dữ liệu là đổi dấu x và y như mô tả ở {sec:demo}.

### Vận hành thời gian thực

Chương trình `fall_demo` được chạy với cảm biến cầm tay di chuyển, lắc, thả và đập xuống nệm ({fig:anhdemo}). Nhật ký ghi hai phiên. Phiên đầu dài khoảng 108 giây (105 cửa sổ): có 1 lần tràn FIFO trong 30 cửa sổ đầu, sau đó kết nối USB bị gián đoạn và bộ phát hiện sụt áp (brownout) khởi động lại chip. Phiên thứ hai chạy liên tục khoảng 11 phút (656 cửa sổ) đến khi dừng chủ động. Số liệu trong {tab:demo} lấy từ phiên thứ hai.

@table Kết quả vận hành thời gian thực của chương trình fall_demo {#tab:demo}
| Đại lượng | Giá trị |
| Golden vectors trong firmware (1 vector mỗi mô hình, kiểm khi khởi động) | Đạt |
| Tần số lấy mẫu đo được | 200,04 Hz (đồng hồ cảm biến nhanh 0,02 %) |
| Tràn FIFO / lỗi I2C / cửa sổ bị mất (phiên 11 phút) | 0 / 0 / 0 |
| Thời gian đọc FIFO lớn nhất mỗi chu kỳ 20 ms | 1,63 ms |
| Xử lý một cửa sổ, chỉ tầng lọc | 2,89–2,92 ms thường gặp (2,79–3,59 ms trên cả phiên) |
| Xử lý một cửa sổ, có chạy B1 | 12,52–13,18 ms |
| Đầu ra tầng lọc khi cảm biến nằm yên | 0,000 |

!fig G:anhdemo.jpg | Thiết bị nguyên mẫu khi thử nghiệm: đèn trên bo chuyển màu xanh dương khi tầng phân loại được kích hoạt | 8 {#fig:anhdemo}

Thời gian xử lý tính từ lúc cửa sổ đủ mẫu đến lúc có quyết định. Khi chỉ chạy tầng lọc, con số này lớn hơn độ trễ suy luận ở {tab:tainguyen} khoảng 1,1 ms, gồm chuẩn hóa, lượng tử hóa 300 giá trị và chuyển dữ liệu giữa hai lõi. Khi chạy thêm B1, phần chênh so với tổng độ trễ hai mô hình (10,34 ms) tăng lên khoảng 2,2–2,8 ms; nguyên nhân chưa được đo tách, có thể gồm việc chép đầu vào cho tầng thứ hai và khác biệt bố trí bộ nhớ giữa hai chương trình. Ngay cả khi chạy B1, toàn bộ xử lý chỉ chiếm khoảng 1,3 % chu kỳ một giây. Kết quả này trả lời phần đo độ ổn định chu kỳ lấy mẫu của RQ1: trong phiên 11 phút, với FIFO của cảm biến, nhịp lấy mẫu không bị ảnh hưởng bởi lịch của hệ điều hành và không có mẫu nào bị mất. Lần tràn FIFO duy nhất và sự cố sụt áp đều xảy ra ở phiên đầu, khi thiết bị được cấp nguồn qua dây USB trong lúc bị lắc mạnh; sự cố sụt áp cho thấy nguồn cấp là điểm cần kiểm tra lại khi chạy bằng pin.

Phiên thử này chưa phải đánh giá chất lượng: cảm biến được cầm tay, không theo kịch bản và không ghi thời điểm, nên 15 lần cảnh báo và tỉ lệ kích hoạt 10,7 % (70 trên 656 cửa sổ) chỉ phản ánh mức vận động mạnh của phiên thử. Quan sát định tính là nhiều cú đập có đỉnh 8–12 g bị B1 trả về xác suất gần 0, tức B1 không cảnh báo chỉ vì gia tốc lớn.

### Thử nghiệm thả rơi với B1 ở 10 Hz {#sec:demo10}

Sau khi chọn B1 ở 10 Hz làm cấu hình đề xuất, chương trình `fall_demo` được chuyển sang chế độ này: bộ lọc FIR 401 hệ số `firwin(401, 1/20)` hạ từ 200 Hz xuống 10 Hz (đã sửa pha lấy mẫu), cửa sổ 20 mẫu, bước nhảy 10 mẫu, B1 chạy trên mọi cửa sổ, ngưỡng 0,5 và thời gian trơ 5 giây như các phần trước. Vì dây USB nối máy tính ngắn, trong phiên này cảm biến chưa được đeo trên người (phép thử khi đeo ở {sec:thudeo}): cảm biến cùng bo mạch được cầm tay và thả xuống nệm từ các độ cao khác nhau, 14 lần trong một phiên 5 phút, mỗi lần bấm nút BOOT ngay sau khi chạm nệm. Một phiên chạy thử trước đó (5 phút, không theo kịch bản) chỉ được dùng để kiểm tra độ ổn định. Kết quả trình bày ở {tab:demo10}. Nhật ký được phân tích bằng `phan_tich_demo.py`, coi một cảnh báo trong khoảng từ 1 giây trước đến 4 giây sau mốc là phát hiện đúng (bộ lọc 401 hệ số trễ 1 giây, nên cảnh báo đến muộn hơn ở 50 Hz).

@table Thử nghiệm thả rơi với B1 ở 10 Hz trên thiết bị {#tab:demo10}
| Đại lượng | Giá trị |
| Kiểm chứng golden vector của B1 ở 10 Hz | Đạt (mong đợi 0,9961, thiết bị 0,9961) |
| Tần số lấy mẫu, tràn FIFO, lỗi I2C, cửa sổ bị mất (300 cửa sổ) | 200,01 Hz; 1 (lúc khởi động); 0; 0 |
| Xử lý một cửa sổ (lọc, chuẩn hóa, B1) | trung bình 4,16 ms (4,07–4,66 ms) |
| Lần thả có cảnh báo | **10/14** |
| Thời gian từ lúc bấm nút đến cảnh báo | 0,9–2,2 s |
| Cảnh báo ngoài các lần thả | 0 |
| Đỉnh gia tốc trong cửa sổ, lần thả được cảnh báo / bị bỏ qua | 1,72–2,12 g / 1,31–1,59 g |
| Xác suất của B1, lần thả được cảnh báo / bị bỏ qua | 0,93–1,00 / 0,06–0,43 |
@note Đỉnh gia tốc tính trên tín hiệu đã lọc và hạ về 10 Hz (tần số cắt khoảng 5 Hz) nên thấp hơn nhiều so với đỉnh va chạm thô. Phiên chạy thử cho cùng kết quả về độ ổn định: 200,02 Hz, không tràn FIFO, không lỗi I2C, xử lý trung bình 4,16 ms.

Ba nhận xét:

- **Chuỗi xử lý 10 Hz chạy ổn định trên thiết bị.** Thời gian xử lý mỗi cửa sổ 4,16 ms, lớn hơn độ trễ suy luận của B1 ở 10 Hz (3.177 µs) khoảng 1 ms do các bước trước suy luận. So với phân tầng ở 50 Hz trên cùng thiết bị ({tab:demo}), con số này chậm hơn khoảng 1,3 ms ở các cửa sổ chỉ chạy tầng lọc (2,9 ms) nhưng nhanh hơn khoảng ba lần ở các cửa sổ phải chạy thêm B1 (12,5–13,2 ms); thời gian xử lý của B1 ở 10 Hz gần như không đổi giữa các cửa sổ vì không có tầng thứ hai.
- **Cảnh báo phụ thuộc rõ vào cường độ va chạm.** Mười lần thả được cảnh báo đều có đỉnh từ 1,72 g trở lên và xác suất gần 1; bốn lần bị bỏ qua đều có đỉnh không quá 1,59 g, theo ước lượng của người thử là các lần thả từ độ cao thấp hơn (độ cao không được đo), và một lần có xác suất sát ngưỡng (0,43). Hai nhóm không chồng lấn nhau.
- **Thời gian cảnh báo phù hợp thiết kế**: cảnh báo đến trong khoảng 1–2 giây sau khi bấm nút, trong giới hạn khoảng 3 giây do bước nhảy 1 giây cộng độ trễ 1 giây của bộ lọc.

Thử nghiệm thả rơi kiểm chứng phần vận hành, không đánh giá được chất lượng phát hiện. Một vật bị thả không có các pha của một cú ngã người thật (mất thăng bằng, xoay người, nằm yên ở tư thế mới), phiên thử không có hoạt động thường ngày nên chưa ước lượng được cảnh báo sai, và 14 lần thả trên một người thử quá ít để so với độ nhạy trên SisFall. Thử nghiệm đeo ở thắt lưng với ngã mô phỏng xuống nệm và hoạt động thường ngày được trình bày ở {sec:thudeo}, dùng khối giám sát ở {sec:giamsat} làm kênh ghi nhật ký không dây.

### Vận hành của thiết bị đeo khi bật khối giám sát {#sec:giamsatkq}

Sau khi đóng hộp và bật khối giám sát, chương trình được chạy lại với cùng cấu hình B1 ở 10 Hz. {tab:giamsatkq} tóm tắt nhật ký 30 cửa sổ đầu của một lần khởi động khi thiết bị nối WiFi phòng, và các phép thử chức năng.

@table Vận hành của thiết bị đeo khi bật khối giám sát {#tab:giamsatkq}
| Đại lượng | Giá trị |
| Tần số lấy mẫu đo được | 199,85 Hz |
| Tràn FIFO / lỗi I2C / cửa sổ bị mất | 1 (lúc khởi động) / 0 / 0 |
| Xử lý một cửa sổ | trung bình 4,50 ms, lớn nhất 5,94 ms |
| Thời gian đọc FIFO lớn nhất mỗi chu kỳ 20 ms | 3,90 ms |
| Từ lúc khởi động đến khi có địa chỉ IP / nối máy chủ MQTT / gửi xong tin Telegram | khoảng 6 s / 7 s / 8,5 s |
| Chạy bằng pin, mạch tăng áp không tự ngắt | Đạt |
| Thả thiết bị xuống nệm: tin cảnh báo đến Telegram, trang chuyển sang trạng thái cảnh báo | Đạt |
| Nhập WiFi mới (điểm phát của điện thoại) trên trang tại chỗ, thiết bị tự chuyển mạng | Đạt |

So với khi tắt mạng ({tab:demo10}: trung bình 4,16 ms), thời gian xử lý trung bình tăng khoảng 0,3 ms và có lúc gần 6 ms khi tác vụ mạng đang gửi dữ liệu; con số này vẫn dưới 1 % chu kỳ một giây. Thời gian đọc FIFO lớn nhất tăng lên 3,90 ms nhưng vẫn rất nhỏ so với dung lượng FIFO của cảm biến (1.024 byte, khoảng 0,85 giây mẫu gia tốc ở 200 Hz), nên không có cửa sổ nào bị mất. Lần tràn FIFO duy nhất xảy ra lúc khởi động, giống phiên thả rơi khi tắt mạng.

!fig G:giamsat_trang.jpg | Trang giám sát tại chỗ trên điện thoại khi thiết bị đeo ở thắt lưng và nối qua điểm phát WiFi của điện thoại | 13 {#fig:giamsattrang}

{fig:giamsattrang} là trang giám sát chụp trong một lần thử giao diện, không theo kịch bản; cảnh báo trong ảnh không được dùng để đánh giá chất lượng phát hiện. Phép thử khi đeo trên người được trình bày ở mục tiếp theo.

### Thử đeo sơ bộ trên người {#sec:thudeo}

Thiết bị được đeo ở thắt lưng phía trước bụng của một thành viên nhóm (nam, trẻ tuổi), chạy bằng pin với cấu hình B1 ở 10 Hz, ngưỡng 0,5 và thời gian trơ 5 giây như {sec:demo10}. Thiết bị nối WiFi có Internet; trang xem từ xa trên máy tính được ghi màn hình liên tục, đồng thời một điện thoại quay video người thử. Người thử lần lượt thực hiện các hoạt động thường ngày rồi ngã mô phỏng xuống nệm đặt trên sàn. Bộ đếm số lần cảnh báo nằm trên thiết bị và được hiển thị trên trang, nên mọi cảnh báo trong phiên đều được ghi lại kể cả khi không có trong video. Nhóm đã lặp lại phép thử này nhiều lần với kết quả tương tự; chỉ phiên được ghi màn hình đầy đủ dưới đây được dùng làm số liệu. Kết quả ở {tab:thudeo} và {fig:thudeo}.

@table Kết quả thử đeo sơ bộ (một người thử, B1 ở 10 Hz) {#tab:thudeo}
| Nội dung | Kết quả |
| Thời gian ghi màn hình liên tục | 4 phút 25 giây (thời gian chạy của thiết bị từ 9 phút 46 giây đến 14 phút 11 giây) |
| Hoạt động thường ngày: đi lại, nhảy tại chỗ, chạy bộ tại chỗ, ngồi xổm và cúi người, ngồi xuống nệm, ngả lưng nằm ngửa xuống nệm, đứng dậy sau khi ngã | 0 cảnh báo |
| Ngã mô phỏng xuống nệm: 5 lần ngã nghiêng sang bên, 1 lần ngã úp về phía trước | 6 trên 6 lần được cảnh báo |
| Tổng số cảnh báo trong phiên (bộ đếm trên thiết bị) | 6, trùng với 6 lần ngã |
| Đỉnh độ lớn gia tốc của 6 cửa sổ cảnh báo | 1,44–2,26 g |
| Đỉnh độ lớn gia tốc khi nhảy và chạy tại chỗ | khoảng 2,6 g |
| Xác suất ngã cao nhất của các cửa sổ không phải ngã | khoảng 0,46 |
| Tần số lấy mẫu đo được / xử lý mỗi cửa sổ | 199,93–199,98 Hz / 4,35–5,20 ms (một lần 6,45 ms) |
@note Độ lớn gia tốc ở đây tính trên tín hiệu đã lọc và hạ xuống 10 Hz, tức đầu vào của mô hình, nên thấp hơn đỉnh của tín hiệu 200 Hz gốc và không so trực tiếp được với ngưỡng của B0. Đỉnh khi nhảy, chạy và xác suất cao nhất của cửa sổ không phải ngã được đọc trên đồ thị của trang giám sát.

!fig G:thudeo.jpg | Thử đeo sơ bộ: nhảy tại chỗ, không cảnh báo (a); nằm trên nệm sau một lần ngã nghiêng (b); trang xem từ xa qua Internet ngay sau một lần cảnh báo, gồm độ lớn gia tốc 30 giây gần nhất và xác suất ngã của 60 cửa sổ gần nhất (c) | 15.5 {#fig:thudeo}

Hai quan sát định tính đáng chú ý. Thứ nhất, trên cùng thang đo, đỉnh gia tốc của các cú ngã (1,44–2,26 g) thấp hơn đỉnh khi nhảy và chạy tại chỗ (khoảng 2,6 g), nhưng chỉ các cú ngã gây cảnh báo. Điều này phù hợp với kết quả trên SisFall rằng một ngưỡng trên độ lớn gia tốc không đủ để tách ngã khỏi vận động mạnh ({tab:baseline}), và B1 dựa vào diễn biến của cả cửa sổ 2 giây (va chạm, đổi tư thế, nằm yên) hơn là vào độ lớn đỉnh. Thứ hai, ngả lưng nằm ngửa xuống nệm, một hoạt động cũng kết thúc ở tư thế nằm, không gây cảnh báo. Trên đồ thị của trang, vạch cảnh báo nằm sau đỉnh va chạm khoảng 1 giây, phù hợp với độ trễ 1 giây của bộ lọc 401 hệ số.

Phép thử này có các giới hạn rõ ràng: một người thử trẻ tuổi, một phiên được ghi đầy đủ, ngã có chủ đích xuống nệm, và các hoạt động thường ngày kéo dài vài phút. Vì vậy kết quả chỉ xác nhận thiết bị hoạt động đúng khi đeo trên người, không thay thế được độ nhạy và tỉ lệ cảnh báo sai đo trên SisFall. Ngoài ra, xác suất ngã của một vài cửa sổ khi nhảy và chạy lên tới khoảng 0,46, sát ngưỡng 0,5, cho thấy biên an toàn với vận động mạnh chưa lớn. Thời gian từ lúc ngã đến lúc điện thoại phát cảnh báo chưa được đo chính xác vì video điện thoại đã được cắt ghép và màn hình ghi không hiển thị đồng hồ.

## Thảo luận

### Đường biên đánh đổi và khuyến nghị cấu hình {#sec:xephang}

@table Xếp hạng các phương án triển khai trên cả hai nhóm đối tượng {#tab:xephang}
| Phương án | Độ nhạy sự kiện (SA) | Cảnh báo sai mỗi giờ (SA) | Độ nhạy sự kiện (SE06) | Cảnh báo sai mỗi giờ (ADL người cao tuổi) | Độ trễ trung bình | Vùng nhớ |
| B1 chạy liên tục | 0,9861 (0,9858) | 1,67 (1,45) | 0,920 (0,940) | 1,20 (1,30) | 8.537 µs | 28,84 KB |
| B2 chạy độc lập | **0,9925** | 3,77 | 0,987 | 15,4 | 3.020 µs | 7,00 KB |
| Phân tầng | 0,9872 (0,9807) | 1,49 (1,34) | 0,920 | 1,20 | 2.211 µs | 4,78 + 28,84 KB |
| B1 ở 10 Hz | 0,9901 (0,9926) | **0,90** (1,02) | **1,000** (0,987) | 2,00 (1,65) | 3.177 µs | 25,09 KB |
| B2 ở 10 Hz | 0,9919 | 2,63 | 0,893 (0,970) | **0,60** (4,50) | **1.188 µs** | **4,62 KB** |
| B2 ở 20 Hz | 0,9872 | 2,81 | 0,987 | 3,40 | 1.654 µs | 5,12 KB |
@note Ba dòng đầu ở 50 Hz. B1 là mô hình đối chứng dấu phẩy động ({tab:baseline}); tầng phân loại B1 INT8 chạy liên tục trong cùng lượt với phân tầng đạt 0,9913 và 1,73 cảnh báo sai mỗi giờ ({tab:h1}). Ba dòng cuối: chỉ số nhóm SA của mô hình dấu phẩy động LOSO ({tab:tanso}), chỉ số nhóm cao tuổi và độ trễ của bản INT8 ({tab:caotuoitanso}); số trong ngoặc là trung bình bốn hạt giống ({tab:hatgiongloso}, {tab:hatgiongphantang}, {tab:hatgiong}). Trung bình bốn hạt giống của B2 ở 50 Hz trên nhóm cao tuổi là 0,967 trên SE06 và 11,79 cảnh báo sai mỗi giờ.

!fig G:h11_lan2.png | Các phương án trên mặt phẳng độ trễ đo thật và độ nhạy mức sự kiện (nhóm SA); điểm rỗng là B1, B2 ở 10 Hz | 10 {#fig:bien}

{tab:xephang} xếp các phương án theo cả hai nhóm đối tượng. Ở tần số 50 Hz, không phương án nào thắng tuyệt đối trên nhóm SA: B2 bắt được nhiều sự kiện nhất, phân tầng nhanh nhất và có số cảnh báo sai không cao hơn B1 (25 so với 29 lần trong cùng lượt; chênh lệch không có ý nghĩa thống kê), còn B1 không đứng đầu ở chỉ số nào ({fig:bien}). Khi tính thêm nhóm cao tuổi, khoảng cách cảnh báo sai giữa B2 và phân tầng tăng từ khoảng 2,5 lần lên 12,8 lần (khoảng 9 lần khi lấy trung bình bốn hạt giống, {tab:hatgiong}), nên **trong các phương án ở 50 Hz, phân tầng là lựa chọn tốt nhất cho đối tượng người dùng chính của đề tài**, với lưu ý rằng trên SE06 phân tầng chỉ đạt 0,920 như B1, thấp hơn B2 (0,987).

**Số cú ngã bị bỏ sót: B1 ở 10 Hz so với phân tầng.** {tab:bosot} và {fig:bosot} đặt cạnh nhau ba cấu hình trên nhóm SA, cả ba đều là bản INT8 sẽ chạy trên thiết bị, mỗi cấu hình bốn hạt giống với cùng cách chia dữ liệu.

@table Số cú ngã bị bỏ sót và số cảnh báo sai trên nhóm SA của B1 ở 10 Hz, B1 ở 50 Hz và phân tầng, bản INT8, bốn hạt giống {#tab:bosot}
| Hạt giống | B1 ở 10 Hz (INT8) | B1 ở 50 Hz (INT8, cùng lượt phân tầng) | Phân tầng 50 Hz (INT8) |
| 42 | 19 / 17 | 15 / 29 | 22 / 25 |
| 1 | 12 / 18 | 31 / 27 | 40 / 21 |
| 2 | 12 / 20 | 23 / 29 | 36 / 26 |
| 3 | 13 / 15 | 21 / 20 | 35 / 18 |
| Trung bình | **14,00 / 17,50** | 22,50 / 26,25 | 33,25 / 22,50 |
| Độ nhạy sự kiện trung bình | **0,9919** | 0,9870 | 0,9807 |
| Độ trễ mỗi cửa sổ | 3.177 µs | 8.537 µs | **2.210 µs** |
| Vùng nhớ tensor | **25,09 KB** | 28,84 KB | 4,78 + 28,84 KB |
@note Mỗi ô ghi số cú ngã bị bỏ sót (trên 1.723) / số cảnh báo sai (trong 16,67 giờ). Cùng số hạt giống nghĩa là cùng cách chia dữ liệu và cùng khởi tạo ngẫu nhiên, nhưng mỗi cột là một lần huấn luyện riêng. Cột B1 ở 10 Hz là lượt huấn luyện đánh giá đồng thời bản dấu phẩy động và INT8 của cùng mô hình; độ trễ của phân tầng là trung bình độ trễ ước lượng của bốn lần chạy ({tab:hatgiongphantang}).

!fig G:bosot.png | So sánh B1 ở 10 Hz, B1 ở 50 Hz và phân tầng (đều là bản INT8) trên nhóm SA qua bốn hạt giống: số cú ngã bị bỏ sót (a), số cảnh báo sai (b), và chênh lệch số cú ngã bị bỏ sót giữa phân tầng và B1 ở 10 Hz theo từng đối tượng, cộng bốn hạt giống (c) | 15.5 {#fig:bosot}

Ở cả bốn hạt giống, B1 ở 10 Hz vừa bỏ sót ít hơn phân tầng (12–19 so với 22–40 cú ngã) vừa báo sai ít hơn (15–20 so với 18–26 lần). Trung bình, phân tầng bỏ sót thêm 19,25 trên 1.723 cú ngã, tức độ nhạy mức sự kiện thấp hơn 1,12 điểm (0,9807 so với 0,9919). Khoảng cách này gồm hai phần gần bằng nhau: khoảng 10,75 cú ngã do tầng lọc chặn (so với chính B1 INT8 cùng lượt, {tab:hatgiongphantang}) và khoảng 8,5 cú ngã do B1 ở 50 Hz vốn bỏ sót nhiều hơn B1 ở 10 Hz (22,50 so với 14,00). Gộp theo đối tượng (cộng bốn hạt giống), phân tầng bỏ sót nhiều hơn ở 14 trên 23 đối tượng, ít hơn ở 5 và bằng ở 4 (kiểm định Wilcoxon ghép cặp theo đối tượng, p ≈ 0,015). Chênh lệch tập trung ở một số người: riêng SA01, SA02, SA18 và SA15 chiếm 51 trên 77 cú ngã chênh lệch ({fig:bosot}c). Đổi lại, phân tầng nhanh hơn 1,44 lần (2.210 so với 3.177 µs), nhưng cần nhiều vùng nhớ hơn (33,62 so với 25,09 KB) vì phải giữ cả hai mô hình.

Lượng tử hóa gần như không ảnh hưởng đến B1 ở 10 Hz. Trong cùng lượt huấn luyện, bản INT8 và bản dấu phẩy động của cùng mô hình bỏ sót bằng nhau tính trung bình (14,0 cú ngã), lệch nhau không quá một cú ngã ở mỗi hạt giống, còn cảnh báo sai là 17,50 so với 16,75. Lượt này cho bản dấu phẩy động bỏ sót 11–19 cú ngã, hơi khác lượt ở {tab:hatgiongloso} (8–17) dù cùng hạt giống và cùng cách chia, thêm một minh họa cho biến thiên giữa các lần huấn luyện. Độ trễ của phân tầng là ước lượng ghép từ số đo từng tầng, còn của B1 ở 10 Hz là số đo trực tiếp trên thiết bị.

Khi cho phép hạ tần số lấy mẫu, bức tranh thay đổi. **B1 ở 10 Hz là phương án cân bằng nhất trong số liệu hiện có**: độ nhạy mức sự kiện cao ở cả hai nhóm và cao hơn B1 ở 50 Hz ở mọi lần lặp (nhóm SA: 0,9901–0,9953 so với 0,9849–0,9872, bỏ sót trung bình 12,75 so với 24,50 cú ngã; SE06: trung bình 74,0 so với 70,5 trên 75; cả hai đều qua bốn hạt giống), ít cảnh báo sai nhất trên nhóm SA (0,90–1,20 mỗi giờ) và thấp trên nhóm cao tuổi (trung bình 1,65 mỗi giờ, gần mức 1,30 của B1 ở 50 Hz), độ trễ 3.177 µs, chỉ cần một mô hình và không phải chịu mức giảm 0,4–0,8 điểm độ nhạy của phân tầng (qua bốn hạt giống, bản INT8 của B1 ở 10 Hz bỏ sót trung bình 14,0 cú ngã trên nhóm SA, phân tầng ở 50 Hz bỏ sót 33,25; {tab:bosot}). B2 ở tần số thấp nhanh nhất và báo sai trên người cao tuổi ít hơn B2 ở 50 Hz khoảng 2,6 lần, nhưng vẫn khoảng 4,5 lần mỗi giờ, cao gấp đôi B1. Các so sánh này dựa trên một người cao tuổi duy nhất có dữ liệu ngã, nên **khóa luận đề xuất B1 ở 10 Hz là cấu hình cần kiểm chứng tiếp** (đã chạy thời gian thực trên thiết bị ở mức thử thả rơi, {sec:demo10}, và thử đeo sơ bộ trên một người, {sec:thudeo}, còn thiếu thử đeo có kịch bản trên nhiều người; về năng lượng, B1 ở 10 Hz tốn 421,7 µJ mỗi cửa sổ, ít hơn B1 ở 50 Hz 2,88 lần và nhiều hơn phân tầng 1,50 lần, nhưng chênh lệch so với phân tầng chỉ 0,14 mW ở nhịp vận hành thật, {sec:nangluong}) thay vì kết luận cuối cùng. Phân tầng và hạ tần số không loại trừ nhau: chạy cả hai tầng ở 10 Hz là bước kế tiếp tự nhiên, dù mức lợi bị giới hạn bởi phần chi phí cố định của tầng lọc. Về bộ nhớ, phân tầng cần tổng 33,62 KB nếu cấp hai vùng nhớ riêng; vì hai tầng chạy tuần tự, về nguyên tắc có thể dùng chung một vùng nhớ cỡ 28,84 KB, cách này chưa được thử.

Cũng cần nhìn nhận rằng với ngân sách tính toán còn rất rộng (mọi phương án chiếm dưới 1 % CPU), lợi thế về độ trễ của phân tầng không mang tính quyết định trên ESP32-S3. Số đo năng lượng xác nhận điều này: ở nhịp một cửa sổ mỗi giây, phần suy luận chiếm dưới 0,7 % công suất bo ở mọi phương án, nên mức giảm 4,31 lần năng lượng suy luận của phân tầng chưa chuyển thành thời lượng pin dài hơn khi chip không ngủ ({sec:nangluong}).

### Trả lời các câu hỏi nghiên cứu

- **RQ1 – tần số lấy mẫu.** Đã trả lời trên cả hai nhóm. Hạ từ 100 Hz xuống 10 Hz không làm giảm độ nhạy mức sự kiện của B1 và B2 (0,984–0,993 trong toàn dải), không có điểm gãy, trong khi số phép nhân cộng giảm tỉ lệ thuận với tần số; precision mức cửa sổ và cảnh báo sai có xu hướng tốt hơn ở tần số thấp ({sec:tanso}). Kết quả phù hợp với Villa và Casilari {ref:villa2026}. Trên thiết bị, độ trễ suy luận INT8 ở 10 Hz là 3.177 µs với B1 và 1.188 µs với B2, nhanh hơn ở 50 Hz 2,70 và 2,55 lần; mức giảm nhỏ hơn mức giảm năm lần của số phép tính vì phần chi phí cố định khoảng 1,9 ms và 0,7 ms. Cảm biến lấy mẫu ổn định 200,04 Hz, không mất mẫu trong 11 phút. Trên nhóm cao tuổi, qua bốn hạt giống, hạ từ 50 xuống 10 Hz giảm cảnh báo sai của B2 khoảng 2,6 lần (trung bình 59,0 xuống 22,5 lần trong 5 giờ) và tăng số cú ngã B1 bắt được trên SE06 (trung bình 70,5 lên 74,0 trên 75) ({sec:caotuoitanso}). Trên nhóm SA, ở cả bốn hạt giống B1 ở 10 Hz bỏ sót ít hơn và báo sai ít hơn B1 ở 50 Hz (trung bình 12,75 so với 24,50 cú ngã bị bỏ sót, 17,0 so với 24,25 cảnh báo sai, {tab:hatgiongloso}). Năng lượng mỗi lần suy luận ở 10 Hz giảm 2,88 lần với B1 và 2,50 lần với B2 so với 50 Hz ({tab:nangluong}), nhưng ở nhịp một cửa sổ mỗi giây phần chênh lệch này dưới 0,5 % công suất bo. Chưa chạy phân tầng ở tần số khác 50 Hz.
- **RQ2 – lượng tử hóa kết hợp tỉa.** Trả lời phần lớn. Tổ hợp lượng tử hóa INT8 toàn phần với hai cách tỉa và lượng tử hóa riêng lẻ đều có chỉ số chất lượng (LOSO) và tài nguyên đo trên thiết bị; tỉa riêng lẻ ở dạng dấu phẩy động chưa được đo trên thiết bị vì dạng này không dùng để triển khai. Lượng tử hóa toàn phần không làm giảm độ nhạy và giảm vùng nhớ tensor ước lượng khoảng bốn lần (bản dấu phẩy động chưa được đo trên thiết bị); tỉa không cấu trúc không đem lại lợi ích tài nguyên nào; tỉa có cấu trúc 0,70 giảm độ trễ 3,44 lần, giữ độ nhạy nhưng giảm precision, và báo sai nhiều trên nhóm cao tuổi.
- **RQ3 – phân tầng.** Đã trả lời. Về chi phí tính toán và độ trễ suy luận: giảm 3,86 lần trên nhóm SA (4,67 lần trên hoạt động thường ngày của nhóm cao tuổi), với độ nhạy giảm 0,41–0,81 điểm so với chính tầng phân loại chạy liên tục (trung bình 0,62; thêm 7–14 trên 1.723 sự kiện bị bỏ sót qua bốn hạt giống). Về năng lượng ({tab:nangluong}, {tab:nangluongtt}): năng lượng suy luận trung bình mỗi cửa sổ giảm 4,31 lần (281,7 so với 1.214,4 µJ), lớn hơn mức giảm độ trễ vì B1 tiêu thụ công suất cao hơn tầng lọc khi CPU bận; nhưng ở nhịp vận hành thật, công suất nền của bo chiếm trên 99 %, nên thời lượng pin ước tính gần như không đổi (33,9 so với 33,8 giờ). Mức giảm chi phí suy luận chỉ thành lợi ích về pin khi công suất nền được hạ xuống.
- **RQ4 – ước lượng so với đo thật.** Đã trả lời cho mọi cấu hình chính. Số phép nhân cộng phóng đại chênh lệch độ trễ tới 7,9 lần, do hai nguồn: chi phí cố định (khoảng 2,9 lần) và mức tăng tốc không đồng đều của ESP-NN (khoảng 2,7 lần); phép quét tần số cho thấy độ trễ tuyến tính theo số phép tính trong cùng một mô hình nhưng có hệ số chặn lớn (0,7–1,9 ms). Ước lượng vùng nhớ bi quan 2,6–3,45 lần.

### So sánh với các nghiên cứu liên quan

Công trình gần nhất là của Duan và cộng sự {ref:duan2026}, cùng ESP32-S3 và giao thức LOSO, báo cáo độ trễ 113,6 ms cho mỗi cửa sổ 4 giây với mô hình CNN-LSTM và dòng trung bình 5,78 mA. Độ trễ trung bình 2,2 ms của kiến trúc phân tầng trong khóa luận thấp hơn khoảng 51 lần, nhưng hai con số không so sánh trực tiếp được vì khác độ dài cửa sổ, kiến trúc, bộ dữ liệu huấn luyện (KFall so với SisFall), tần số CPU (240 MHz so với 160 MHz) và dạng số (mô hình của Duan ở dạng dấu phẩy động, không lượng tử hóa). Con số 5,78 mA là dòng trung bình khi suy luận mỗi 2 giây xen chế độ ngủ nhẹ, đo ở khoảng 3,3 V; trong khi khóa luận đo công suất toàn bo ở 5 V và không dùng chế độ ngủ, nên chỉ dùng làm mốc đối chiếu kèm các lưu ý này. Malche và cộng sự {ref:malche2026} đạt 7 ms với khoảng 5 KB RAM, nhưng đánh giá theo cửa sổ với cùng người xuất hiện ở cả tập huấn luyện và kiểm tra, nên chỉ số chất lượng không so sánh được với kết quả LOSO.

### Các yếu tố ảnh hưởng đến tính hợp lệ

- **Biến thiên giữa các lần huấn luyện.** Phần lớn kết quả dùng một hạt giống; riêng B1 ở 10 và 50 Hz (cả hai nhóm), phân tầng (nhóm SA) và B2 ở 10, 50 Hz trên nhóm cao tuổi được lặp bốn hạt giống; mức giảm độ nhạy của phân tầng dao động 0,41–0,81 điểm giữa các hạt giống; trên nhóm SA, độ nhạy sự kiện của B1 ở 50 Hz dao động 0,9849–0,9872 giữa các hạt giống. B1 không lặp lại tuyệt đối giữa các lần huấn luyện (độ nhạy cửa sổ 0,9676 đến 0,9722 giữa các lần chạy), nên các chênh lệch nhỏ hơn khoảng 0,5 điểm cần được diễn giải thận trọng. Trên nhóm cao tuổi, lặp lại bốn hạt giống cho thấy biến thiên còn lớn hơn (cảnh báo sai của B2 ở 50 Hz từ 35 đến 77 lần trong 5 giờ), nên các con số nhóm cao tuổi của một lần chạy chỉ nên đọc theo chiều hướng. Chạy lại phân tầng cho kết quả trùng khớp ở 22 trên 23 vòng, nhưng tầng lọc của vòng SA01 khác hẳn (độ nhạy tầng lọc trên tập kiểm tra 0,83 so với 0,96 ở mức 0,980), làm độ nhạy sự kiện trung bình thay đổi 0,40 điểm; số liệu phân tầng trong khóa luận lấy từ lượt chạy thứ hai.
- **Một số lựa chọn được đưa ra sau khi xem kết quả LOSO**: ngưỡng cố định 0,5 và tỉ lệ tỉa 0,70. Mức thiên lệch được đánh giá là nhỏ vì số phương án ít và không phải giá trị tinh chỉnh, nhưng được nêu rõ.
- **Golden vectors kiểm chứng còn yếu.** Cả tám vector của B1 và một nửa số vector của tầng lọc, B2 cho đầu ra bão hòa (gần 0 hoặc gần 1), là vùng khó phát hiện sai số số học; nên bổ sung vector có đầu ra ở vùng xác suất trung gian.
- **Mô hình trên thiết bị khác mô hình của từng vòng LOSO.** Số đo tài nguyên không phụ thuộc trọng số cụ thể, nhưng kết quả trên nhóm cao tuổi dùng mô hình INT8 bản triển khai, còn trên nhóm SA, B1 và B2 đối chứng dùng mô hình dấu phẩy động của từng vòng LOSO và phân tầng dùng mô hình INT8 của từng vòng.
- **Cấu hình đo.** Mọi số đo ở 160 MHz và mức biên dịch `-Og`; phần thư viện ngoài nhân ESP-NN có thể nhanh hơn ở mức tối ưu hiệu năng, làm thay đổi phần chi phí cố định.
- **Dữ liệu ngã mô phỏng.** Toàn bộ cú ngã do tình nguyện viên thực hiện có chủ đích; kết quả trên nhóm cao tuổi chỉ dựa trên một người ngã.
