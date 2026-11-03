# Trạng thái

Cập nhật: 2026-11-03 — S0 dựng khung (chưa xác minh môi trường), đang làm S1.

| Bước | Nội dung | Trạng thái |
|---|---|---|
| S0 | Khung dự án và môi trường | 🟡 Khung xong; **chưa** cài RecBole, chưa chạy `pytest`, chưa có `requirements.lock.txt` (user cho bỏ qua, làm khi lên Kaggle) |
| S1 | Dữ liệu và thuộc tính | 🟡 Code + 12 test (dữ liệu giả) pass; **chưa chạy trên dữ liệu thật** (meta Scientific 1,13 GB, text embed cần GPU) → chưa có bảng thống kê |
| S2 | Sanity và đo thời gian | 🟡 `train.py`, `run_plan.py`, config base/model/plan `s2` + test (không cần RecBole) pass; **chưa chạy thật** (cần dữ liệu S1 + GPU Kaggle) |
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

**Việc kế tiếp:** user chạy `notebooks/kaggle_s0_s2.ipynb` trên Kaggle, gửi lại
`s0_s2_results.zip` → hoàn tất DoD S0 (lock), S1 (bảng thống kê), S2 (sanity +
thời gian thật vào mục 7 thiết kế).

## Ghi chú kỹ thuật
- URL dữ liệu: dùng Hugging Face `McAuley-Lab/Amazon-Reviews-2023`
  (`datarepo.eng.ucsd.edu` trả 404 ngày 2026-11-03). Xem `configs/datasets/`.
- Đã đọc mã nguồn RecBole 1.2.1 (2026-11-03):
  - `Interaction.sort` dùng `np.argsort(kind="stable")` → tương tác cùng
    timestamp giữ thứ tự dòng trong `.inter`.
  - `recbole/quick_start` import `ray` ở đầu file → `compat.py` đăng ký module
    `ray` giả khi không cài ray.
  - `Config` tự đặt `CUDA_VISIBLE_DEVICES = gpu_id` → chọn GPU bằng `--gpu`,
    không đặt biến môi trường.
  - `configurator.compatibility_settings` dùng `np.float_` → bắt buộc
    `numpy<2`.

Câu hỏi còn mở: hội nghị mục tiêu và deadline.
