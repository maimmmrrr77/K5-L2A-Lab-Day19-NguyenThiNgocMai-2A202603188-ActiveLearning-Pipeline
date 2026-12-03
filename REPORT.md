# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** yolo26n.pt
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh, 98 bounding box:
    - car: 78 box.
    - truck: 8 box.
    - pedestrian: 12 box.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: Sử dụng tools/al.py init, seed 42 để tạo danh sách 20 ảnh từ pool
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có): không có

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.574 | 0.786 | 0.786 | 0.786 | 0.863 | 0.178 | 0.682 |
| round0 | 20 | 0.569 | 0.804 | 0.837 | 0.820 | 0.903 | 0.253 | 0.550 |
| round1 | 35 | 0.622 | 0.770 | 0.786 | 0.778 | 0.892 | 0.275 | 0.699 |
| round2 | 50 | 0.579 | 0.774 | 0.837 | 0.804 | 0.918 | 0.214 | 0.604 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 60/1/1/8/10 | d19_029.jpg: uncertainty = 0.9531 có 6 box dự đoán trong quá trình tính điểm. Điểm bất định cao cho thấy các box được dùng tính điểm có confidence gần 0,5. |
| round2 | 15/15 | 44/2/0/2/1 | d19_107.jpg: uncertainty = 0.7818, có 6 box dự đoán trong quá trình tính điểm. Model vẫn chưa chắc chắn với một số đối tượng trong ảnh. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có):
    - Baseline đạt mAP50 là 0.574. Sau Round 0, mAP50 giảm xuống 0.569, nhưng F1 tăng từ 0.786 lên 0.820.
    - Sau round 1, mAP50 tăng lên 0.622, cao nhất trong các vòng thực nghiệm. Kết quả này cho thấy việc bổ sung ảnh được lựa chọn bằng Active Learning có thể giúp cải thiện khả năng phát hiện của model.
    - Sau round 2, mAP50 giảm xuống 0.579 dù số ảnh train tăng lên 50. Điều này cho thấy tăng số lượng dữ liệu không đảm bảo mọi chỉ số đánh giá đều tăng.
    - So với baseline, model cuối cải thiện mAP50 khoảng 0,44 điểm phần trăm, Recall khoảng 5,10 điểm phần trăm và F1 khoảng 1,82 điểm phần trăm. Precision giảm khoảng 1,21 điểm phần trăm.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? 
    - Car là lớp có AP50 cao nhất. AP50 tăng từ 0.863 ở baseline lên 0.918 tại round 2. Vì lớp này chiếm phần lớn dữ liệu huấn luyện.
    - Truck là lớp có kết quả thấp nhất. AP50 tăng từ 0.178 lên 0.214. Vì tập train chỉ có 9 box truck nên model có thể chưa học được đầy đủ sự đa dạng về hình dạng và kích thước của xe tải; sự tương đồng giữa pickup, van và truck cũng có thể gây nhầm lẫn.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) 
    - d19_024.jpg: omdel nhận nhầm xe tải thành xe con. Giả thuyết: Phương tiện nằm khá xa camera, chiều cao box ground truth chỉ 19 px, cộng với vùng ảnh tối khiến model khó phân biệt hình dạng xe tải và xe con.
    - d19_035.jpg: model bỏ sót hoàn toàn một xe con. Giả thuyết: Đối tượng có kích thước rất nhỏ, chiều cao vừa bằng ngưỡng gán nhãn 16 px. Các đặc trưng hình ảnh có thể không đủ rõ để model phát hiện ở ngưỡng confidence 0,25
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? 
    - Round 0 sử dụng danh sách 20 ảnh được tạo bằng seed cố định, chưa dựa trên kết quả dự đoán của model. Ở round 1 và round 2, model lựa chọn ảnh dựa trên độ bất định của các bounding box.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? 
    - Bộ test có kích thước nhỏ và chỉ được lấy từ ba đoạn ghi, do đó chưa đại diện đầy đủ cho các điều kiện giao thông thực tế như thời tiết, ánh sáng, mật độ phương tiện và góc nhìn khác nhau.
    - Số lượng đối tượng giữa các lớp cũng không cân bằng: 78 car, 8 truck và 12 pedestrian. Với các lớp có ít đối tượng, một vài dự đoán sai có thể ảnh hưởng đáng kể đến chỉ số đánh giá.
    - Vì vậy, kết quả chỉ phản ánh hiệu năng của model trên bộ test cố định của bài lab, chưa đủ để kết luận model có khả năng tổng quát hóa tốt trong môi trường thực tế.
    - Ngoài ra, thí nghiệm chưa có phương pháp chọn ảnh ngẫu nhiên đối chứng với cùng ngân sách gán nhãn, nên chưa thể khẳng định mức cải thiện hoàn toàn đến từ Active Learning.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?
    - Tôi dừng ở Round 2 vì đã hoàn thành đầy đủ hai vòng Active Learning bắt buộc.
    - Nếu có thêm hai giờ, tôi sẽ:
        - Thực hiện round 3.
        - Tiếp tục kiểm tra chất lượng pre-label và bổ sung các đối tượng bị bỏ sót.
        - So sánh Active Learning với phương pháp chọn ảnh ngẫu nhiên trên cùng ngân sách gán nhãn.