# Lab 17 – Spark NLP Pipeline

## 1. Các bước triển khai
- **Exercise 1–4 (theo yêu cầu gốc)**:
  1. **So sánh Tokenizer**: sử dụng cả RegexTokenizer và Tokenizer cơ bản để quan sát sự khác biệt.  
  2. **Điều chỉnh numFeatures**: thay đổi giá trị HashingTF numFeatures (10.000, 20.000, 50.000) để so sánh ảnh hưởng.  
  3. **Đếm số stopwords bị loại bỏ**: tính số token trước và sau khi dùng StopWordsRemover.  
  4. **Top-N TF-IDF terms**: tìm các term có trọng số TF-IDF cao nhất trong mỗi văn bản.  

- **Exercise Update 1–4 (yêu cầu bổ sung)**:
  5. **Thêm biến limitDocuments**: cho phép tùy chỉnh số văn bản đọc vào thay vì giá trị cố định.  
  6. **Đo chi tiết hiệu năng**: log thời gian từng giai đoạn (đọc dữ liệu, fit pipeline, transform, normalize).  
  7. **Thêm Normalizer**: chuẩn hóa vector TF-IDF theo chuẩn L2.  
  8. **Tìm văn bản tương tự**: tính cosine similarity giữa một văn bản mẫu và toàn bộ các văn bản khác, in Top-K kết quả.  

- **Xuất kết quả**:  
  - 20 mẫu được ghi vào `../results/lab17_pipeline_output.txt`.  
  - Các log hiệu năng và thông số được ghi vào `../log/lab17_metrics.log`.  
  - Kết quả tìm kiếm Top-K similar documents được append cuối file output.  

## 2. Cách chạy và log kết quả
- Khi chạy chương trình, các file được sinh ra tự động:  
  - **Log**: `../log/lab17_metrics.log`  
  - **Output**: `../results/lab17_pipeline_output.txt`  

**Kết quả thực tế (log):**
- Data read duration: **~9.44s**  
- Pipeline fitting duration: **~8.12s**  
- Data transformation duration: **~1.86s**  
- Normalization duration: **~0.48s**  
- Actual vocabulary size: **31,355 từ**  
- HashingTF numFeatures = **20,000**  

## 3. Giải thích kết quả thu được
- **File log (`lab17_metrics.log`)**:  
  Ghi lại thông tin hiệu năng và cấu hình pipeline.  

- **File output (`lab17_pipeline_output.txt`)**:  
  Hiển thị 20 bản ghi mẫu gồm:  
  - **Original Text**: đoạn văn bản gốc (cắt ngắn 100 ký tự đầu).  
  - **TF-IDF Vector**: vector đặc trưng sau khi qua pipeline.  
  - Cuối file có thêm mục **Top-K Similar Documents** với 5 văn bản giống nhau nhất theo cosine similarity.  

- **So sánh trước và sau khi thực hiện exercise**:  
  - **Trước**: code ban đầu chỉ chạy pipeline cơ bản, chưa log chi tiết, chưa chuẩn hóa vector, chưa tìm tương đồng.  
  - **Sau**: đã bổ sung log chi tiết, normalization, giới hạn số document, và kết quả Top-K similarity.  

## 4. Khó khăn và cách giải quyết
- **Khó khăn**:
  - Đọc file `.gz` lớn mất nhiều thời gian.  
  - Lỗi version Scala/Java gây không chạy được Spark.  
  - Cần thêm bước chuẩn hóa để similarity meaningful.  

- **Giải quyết**:
  - Dùng biến `limitDocuments` để giới hạn số bản ghi.  
  - Đồng bộ `build.sbt` với Scala 2.13.16 và Spark 3.5.1, chạy bằng Java 17.  
  - Thêm `Normalizer` vào pipeline và implement cosine similarity để tìm Top-K.  
