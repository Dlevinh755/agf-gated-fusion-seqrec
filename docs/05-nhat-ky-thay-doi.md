# Nhật ký thay đổi thiết kế

| Ngày | Thay đổi | Lý do |
|---|---|---|
| 2026-11-03 | Bàn giao sang pipeline là **phương pháp** (code `agf_core.py` + `trainer.py` + `features.py` thuần torch, cấu hình đã chốt), không phải checkpoint. Bỏ gói export trọng số; artifact theo lần train do job train của pipeline sinh. Test S6 đổi thành: train lại không RecBole tái tạo được NDCG@10 validation, và bảng `H` tính trước khớp điểm trực tiếp. Sửa `03-tich-hop-mlops.md`, S6 trong `CLAUDE.md`, `README.md`. | User làm rõ: pipeline MLOps phải tự động train và serve. Pipeline train trên GPU, dataset nhỏ, nên thời gian train chỉ báo cáo, không phải ràng buộc chọn. |
| 2026-11-04 | Mục 7 (ngân sách): thêm thời gian thật đo ở S2, ước lượng lại tổng còn ~15–20 GPU-giờ. Train trên server vast (RTX 3060) thay vì chỉ Kaggle; Kaggle giữ làm dự phòng. | DoD S2 yêu cầu cập nhật thời gian thật; user thuê server để chạy và test trực tiếp. |
| 2026-11-03 | GRU4Rec và GRU4RecF dùng `hidden_size = 64` (mặc định RecBole là 128). | Thiết kế chỉ ghi "embedding 64 cho mọi model"; user chốt 64 để mọi model có cùng kích thước biểu diễn. |
