# Bàn giao phương pháp sang pipeline MLOps

Thứ được bàn giao là **phương pháp** (kiến trúc + công thức train + cấu hình
đã chọn), không phải checkpoint train trên Kaggle. Pipeline tự train lại trên
dữ liệu của nó (GPU, dataset nhỏ) và tự serve model vừa train.

## Chọn phương pháp (chỉ dùng VALIDATION)

1. Lấy NDCG@10 validation (trung bình 3 seed) của từng model, chuẩn hóa theo
   SASRec trên mỗi dataset, rồi lấy trung bình giữa 2 dataset. Chọn model cao
   nhất.
2. Phương pháp được chọn phải thỏa: latency CPU p95 ≤ 50 ms (chấm toàn bộ item
   cho 1 user) và train lại được bằng PyTorch thuần, không cần RecBole.
3. Nếu hai model chênh nhau dưới 1 std thì chọn model đơn giản hơn.
4. Ghi biên bản quyết định vào `results/model_selection.md`, kèm cấu hình đã
   chốt (dropout, độ dài chuỗi) và thời gian train đo được.

## Gói bàn giao

Gói chứa code và quy tắc, không chứa trọng số:

- `agf_core.py` — model, PyTorch thuần.
- `trainer.py` — vòng train thuần PyTorch: tạo chuỗi từ tương tác, CE trên
  toàn bộ item, Adam, early stopping theo NDCG@10 validation, full ranking.
- `features.py` — quy tắc tạo thuộc tính giống mục 3.3 của thiết kế (ngưỡng
  `[UNK]`, `[MISSING]`, bucket giá theo quantile, model text, độ phổ biến chỉ
  đếm trên train). Vocab và biên bucket được **fit lại mỗi lần train**.
- `method_config.yaml` — siêu tham số đã chốt.
- `export_manifest.json` — commit SHA của repo thực nghiệm, dataset và metric
  validation dùng để chọn.

Các artifact theo từng lần train (`model_state.pt`, `item_table.npy` là bảng
`H` tính trước, `item_vocab.json`, `feature_vocab.json`,
`price_bucket_edges.json`) do **job train của pipeline** sinh ra, không lấy từ
thực nghiệm.

## Kiểm chứng (S6)

- **Tái tạo:** chạy `trainer.py` trên `scientific` với cấu hình đã chốt, 3 seed;
  NDCG@10 validation phải nằm trong mean ± 2 std của run RecBole tương ứng.
- **Nhất quán train/serve:** sau khi train, điểm tính từ `item_table.npy` tính
  trước phải khớp điểm tính trực tiếp từ model, sai số dưới 1e-5.
- Cả hai chạy trong môi trường không cài RecBole.

## Thay đổi phía pipeline (chỉ làm khi user yêu cầu)

- Viết ADR 0008 thay GRU4Rec, dẫn chứng từ `results/`.
- Chép `agf_core.py`, `trainer.py`, `features.py` vào `libs/` (ghi nguồn và
  commit SHA ở đầu file), tăng version `libs`. Giữ nguyên interface
  `predict(user_id, candidate_items)`.
- Thêm `categories`, `store`, `price_bucket` vào `gold.item_features`. Text
  embedding tính trong job train, không tính trong `serving`.
- Chỉnh độ dài chuỗi theo kết quả so sánh 10 với 50.
- Job train của pipeline chạy trên GPU với dữ liệu Cell Phones. Kết quả trên
  dữ liệu này không dùng để chọn phương pháp hay đưa vào paper.
- Không cài RecBole vào image nào của pipeline.
