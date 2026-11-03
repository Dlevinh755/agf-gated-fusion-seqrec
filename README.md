# experiment/ — Thực nghiệm cho paper

Tách riêng khỏi `recommendation-mlops/`. Thư mục này benchmark các model gợi ý
tuần tự trên 2 bộ Amazon Reviews 2023 5-core (**Industrial_and_Scientific** —
nhỏ, **Video_Games** — vừa) và đề xuất **AGF** (Adaptive Gated Fusion): trộn
embedding ID với thuộc tính item bằng một cổng có nhận tín hiệu độ phổ biến,
dùng ở cả đầu vào lẫn lớp chấm điểm. Phương pháp tốt nhất (chọn theo
validation) được bàn giao dưới dạng code + cấu hình; pipeline MLOps tự train lại
và serve.

| File | Nội dung |
|---|---|
| `docs/01-thiet-ke-thuc-nghiem.md` | Thiết kế: dữ liệu, model, giao thức, ablation, ngân sách, lịch |
| `docs/02-mo-hinh-de-xuat.md` | Đặc tả AGF |
| `docs/03-tich-hop-mlops.md` | Chọn model và bàn giao sang pipeline |
| `docs/04-tai-lieu-tham-khao.md` | Tài liệu tham khảo |
| `notebooks/kaggle_s0_s2.ipynb` | Chạy S0–S2 trên Kaggle (T4 ×2); hướng dẫn upload repo ở ô đầu |
| `CLAUDE.md` | Hướng dẫn coding theo từng bước S0–S6 |
| `STATUS.md` | Tiến độ |

Quy mô: 11 model, 2 dataset, 3 seed, khoảng 100 run, khoảng 25 GPU-giờ.
