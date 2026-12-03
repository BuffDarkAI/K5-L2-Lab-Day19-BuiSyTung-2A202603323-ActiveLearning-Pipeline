# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt`
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh; `car` 76, `truck` 15, `pedestrian` 12
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng danh sách 20 ảnh do `al.py init --seed 42` gợi ý, trải đều các đoạn ghi. Dùng seed cố định để lựa chọn có thể lặp lại và tránh tự chọn theo cảm tính.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) N/A — không ghi nhận quy ước riêng; áp dụng hướng dẫn trong `docs/GUIDELINE.md` nhất quán cho các vòng.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.798 | 0.857 | 0.816 | 0.836 | 0.943 | 0.768 | 0.682 |
| round0 | 20 | 0.736 | 0.857 | 0.816 | 0.836 | 0.933 | 0.614 | 0.661 |
| round1 | 35 | 0.812 | 0.884 | 0.816 | 0.848 | 0.924 | 0.751 | 0.761 |
| round2 | 50 | 0.786 | 0.843 | 0.835 | 0.839 | 0.928 | 0.746 | 0.683 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 46 / 11 / 1 / 9 / 12 | `d19_124` (điểm bất định 0,8778; 4 box có conf > 0,05), `d19_153` (0,8702; 7 box): điểm bất định cao nên model ưu tiên chọn để kiểm tra, thay vì chọn ngẫu nhiên. |
| round2 | 15 / 15 | 33 / 4 / 1 / 5 / 6 | `d19_199` (0,7109; 3 box có conf > 0,05), `d19_129` (0,6846; 11 box): vẫn nằm trong nhóm model chọn do điểm bất định; số box có conf > 0,05 khác nhau cho thấy số box phát hiện không đồng nghĩa trực tiếp với độ chắc chắn. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) Baseline đạt mAP50 0,798. Round1 đạt cao nhất 0,812, nhưng round2 giảm còn 0,786. So với baseline, round1 có AP50 `car` 0,924 (giảm từ 0,943), `truck` 0,751 (giảm từ 0,768) và `pedestrian` 0,761 (tăng từ 0,682). Ở round2, các AP50 lần lượt là 0,928, 0,746 và 0,683; vì vậy thêm dữ liệu không làm mọi chỉ số tăng đều.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? `pedestrian` cải thiện nhiều nhất ở round1 (+0,079 AP50 so với baseline), nhưng round2 trở về gần mức baseline (+0,001). `truck` có AP50 thấp nhất ở round2 (0,746). Số box test của pedestrian và truck ít (12 và 15), nên từng dự đoán ảnh hưởng đáng kể; đối tượng nhỏ/xa và nhầm lớp có thể góp phần, nhưng tập test này chưa đủ để kết luận nguyên nhân chắc chắn.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) Ở round2, ảnh `d19_042` bị bỏ sót một `truck` nhỏ ở xa và một `pedestrian`; có thể do kích thước nhỏ và độ tương phản thấp. Ở `d19_024`, model dự đoán thêm `truck` chồng lên một xe được gán nhãn `car`; có thể model nhầm lớp giữa các xe có hình dáng gần nhau trong cụm xe. Đây là giả thuyết từ ảnh và dự đoán, không phải nguyên nhân đã được kiểm chứng.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 dùng danh sách có seed 42, phân bố qua các đoạn ghi; các vòng sau model xếp ảnh theo độ bất định và chọn tối đa 15 ảnh mỗi vòng. Vì vậy ảnh các vòng sau tập trung vào những dự đoán model chưa chắc chắn, không phải một mẫu chọn ngẫu nhiên giống vòng 0.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Đây là một tập nhỏ, chỉ có 103 box và số box giữa các lớp không cân bằng; các ảnh cùng đoạn ghi cũng có thể tương quan. Vì vậy kết quả chỉ phản ánh bộ test/cảnh này, chưa đủ để khẳng định model tổng quát tốt trên cảnh hoặc dữ liệu khác; chênh lệch nhỏ giữa các vòng có thể do số mẫu hạn chế.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Dừng ở round2 sau khi hoàn thành hai vòng active learning chính; round3 mới có danh sách 15 ảnh được chọn, chưa có nhãn và kết quả train. Nếu có thêm hai giờ, tôi sẽ soát và gán nhãn danh sách round3, train/đo theo cùng cấu hình và so sánh AP50 trên cùng bộ test cố định.
