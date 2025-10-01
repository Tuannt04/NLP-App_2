# Lab 17 – Spark NLP Pipeline

## 1. Các bước triển khai
- **Đọc dữ liệu**: Sử dụng Spark để đọc file `c4-train.00000-of-01024-30K.json.gz` (giới hạn 1000 bản ghi để xử lý nhanh hơn).  
- **Xây dựng pipeline**:
  1. **RegexTokenizer**: tách văn bản thành token.  
  2. **StopWordsRemover**: loại bỏ stop words.  
  3. **HashingTF**: chuyển token thành vector tần suất.  
  4. **IDF**: tính trọng số TF-IDF.  
- **Huấn luyện & biến đổi dữ liệu**: Fit pipeline trên DataFrame và transform để thu được đặc trưng TF-IDF.  
- **Xuất kết quả**:  
  - Kết quả 20 mẫu được ghi vào `../results/lab17_pipeline_output.txt`.  
  - Các log hiệu năng và thông số được ghi vào `../log/lab17_metrics.log`.

## 2. Cách chạy mã và ghi lại kết quả
- Trong thư mục project, chạy lệnh `sbt run`.  
- Kết quả được lưu tự động:  
  - **Log**: `../log/lab17_metrics.log`  
  - **Output**: `../results/lab17_pipeline_output.txt`  

## 3. Giải thích kết quả thu được
- **File log (`lab17_metrics.log`)**:  
  Ghi lại thông tin hiệu năng và cấu hình pipeline. Ví dụ:  
  - Pipeline fitting duration: **5.86s** (thời gian huấn luyện pipeline).  
  - Data transformation duration: **1.76s** (thời gian áp dụng pipeline lên dữ liệu).  
  - Actual vocabulary size: **31.355 từ** (sau tokenization + loại stop words).  
  - HashingTF numFeatures = **20.000** (số chiều vector đặc trưng).  

- **File output (`lab17_pipeline_output.txt`)**:  
  Hiển thị 20 bản ghi mẫu gồm:  
  - **Original Text**: đoạn văn bản gốc (cắt ngắn 100 ký tự đầu để đọc dễ hơn).  
  - **TF-IDF Vector**: vector đặc trưng sau khi qua pipeline.  

  Kết quả chứng minh pipeline hoạt động đúng: văn bản được biến đổi thành vector số học, có thể dùng cho các bài toán học máy tiếp theo

- **So sánh trước và sau khi thực hiện exercise**:  
  - **Trước**: code ban đầu chỉ chạy pipeline cơ bản, chưa ghi log chi tiết, chưa xuất kết quả có chọn lọc.  
  - **Sau khi sửa theo exercise**:  
    - Đã bổ sung log hiệu năng vào `lab17_metrics.log`.  
    - Xuất 20 kết quả mẫu ra file `lab17_pipeline_output.txt`.  
    - Tính thêm chỉ số vocabulary size để đánh giá chất lượng tiền xử lý.  
    - Cấu trúc pipeline rõ ràng hơn, tuân thủ yêu cầu đề bài.  

## 4. Khó khăn và cách giải quyết
- **Khó khăn**:
  - Thiếu dữ liệu đầu vào (C4 dataset) → cần tải và đặt đúng thư mục `../data/`.  
  - Lỗi version Scala không khớp (2.13.12 vs 2.13.16) → chỉnh lại `build.sbt` để đồng bộ.  
  - Lỗi Java module (`IllegalAccessError`) → cấu hình lại sbt fork hoặc dùng Java 17.  

- **Giải quyết**:
  - Tạo thư mục `data/`, `log/`, `results/` để tránh lỗi đường dẫn.  
  - Cập nhật `build.sbt` dùng Scala 2.13.16 và Spark 3.5.1.  
  - Chạy với Java 17 thay vì 19 để tương thích Spark.
