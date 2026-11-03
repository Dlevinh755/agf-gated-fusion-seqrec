# Trạng thái

Cập nhật: 2026-11-03 — S0 dựng khung (chưa xác minh môi trường), đang làm S1.

| Bước | Nội dung | Trạng thái |
|---|---|---|
| S0 | Khung dự án và môi trường | 🟡 Khung xong; **chưa** cài RecBole, chưa chạy `pytest`, chưa có `requirements.lock.txt` (user cho bỏ qua, làm khi lên Kaggle) |
| S1 | Dữ liệu và thuộc tính | 🟡 Code + 12 test (dữ liệu giả) pass; **chưa chạy trên dữ liệu thật** (meta Scientific 1,13 GB, text embed cần GPU) → chưa có bảng thống kê |
| S2 | Sanity và đo thời gian | ⬜ |
| S3 | Baseline | ⬜ |
| S4 | AGF | ⬜ |
| S5 | Ablation, phân tích, bảng và hình | ⬜ |
| S6 | Chọn model và export | ⬜ |

## Quyết định đã chốt
- 2026-11-03: `experiment/` là **git repo riêng**, tách khỏi
  `recommendation-mlops/`. Hai repo chỉ nối với nhau qua `agf_core.py` (chép
  sang `libs/`, ghi nguồn và commit SHA ở đầu file) và gói export
  (`export_manifest.json` lưu commit SHA của repo thực nghiệm). Không dùng
  submodule.
- 2026-11-03: bàn giao **phương pháp**, không bàn giao checkpoint. Pipeline
  tự train lại (GPU, dataset nhỏ) và serve; S6 viết trainer thuần torch. Chi
  tiết ở `docs/05-nhat-ky-thay-doi.md`.

## Ghi chú kỹ thuật
- URL dữ liệu: dùng Hugging Face `McAuley-Lab/Amazon-Reviews-2023`
  (`datarepo.eng.ucsd.edu` trả 404 ngày 2026-11-03). Xem `configs/datasets/`.
- S2 phải kiểm tra RecBole sort ổn định theo timestamp (tương tác cùng
  timestamp giữ thứ tự dòng trong `.inter`).

Câu hỏi còn mở: hội nghị mục tiêu và deadline.
