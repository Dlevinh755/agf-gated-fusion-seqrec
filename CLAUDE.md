# CLAUDE.md — Hướng dẫn coding cho `experiment/`

Đây là thực nghiệm cho paper, độc lập với `recommendation-mlops/`. **Không sửa
`recommendation-mlops/`** khi làm việc trong thư mục này.

## Đọc trước
1. `STATUS.md` — đang ở bước nào (đọc đầu tiên trong mọi phiên).
2. `docs/01-thiet-ke-thuc-nghiem.md` — nguồn sự thật cho dữ liệu, giao thức,
   danh sách model, lưới tuning, seed. **Không tự ý đổi.** Nếu buộc phải đổi,
   ghi vào `docs/05-nhat-ky-thay-doi.md` và báo user.
3. `docs/02-mo-hinh-de-xuat.md` (từ S4) và `docs/03-tich-hop-mlops.md` (ở S6).

## Nguyên tắc
1. **Không dùng test để chọn bất cứ thứ gì.** `select_best.py` không được đọc
   trường `test`; có unit test kiểm tra điều này.
2. **Công bằng:** mọi model dùng chung dữ liệu, cùng embedding 64, cùng độ dài
   chuỗi 50, cùng loss CE, cùng lưới tuning, cùng seed.
3. **Không rò rỉ:** không đọc `average_rating`, `rating_number`,
   `bought_together`; độ phổ biến của item chỉ đếm trên train.
4. **Tái lập và resume được:** mỗi run lưu config, phiên bản thư viện, kết quả.
   Runner bỏ qua run đã xong.
5. **Số liệu trong paper sinh bằng script** từ `results/`.
6. `agf_core.py` là PyTorch thuần, không import RecBole.

## Cấu trúc
```
experiment/
├── CLAUDE.md  README.md  STATUS.md  pyproject.toml  requirements.txt  .gitignore
├── docs/
├── configs/      base.yaml · datasets/<ds>.yaml · models/<Model>.yaml · plans/<step>.yaml
├── src/expkit/
│   ├── compat.py                     # vá tương thích, import đầu tiên ở mọi entrypoint
│   ├── data/prepare.py               # tải, tiền xử lý, thuộc tính, popularity, stats
│   ├── data/text_embed.py
│   ├── models/agf_core.py · models/recbole_agf.py
│   ├── run/train.py · run/run_plan.py · run/select_best.py
│   ├── analysis/per_user.py · analysis/stats.py · analysis/report.py
│   └── handoff/trainer.py · handoff/features.py   # thuần torch, bàn giao cho pipeline
├── tests/
├── data/         # không commit: raw/, processed/<ds>/
└── results/      runs/<ds>/<model>/<cfg>/seed<k>/{config.yaml, metrics.json, per_user.parquet}
                  tables/ · figures/ · model_selection.md
```

## Môi trường
- Python 3.10/3.11, `recbole==1.2.1` (cài `--no-deps`, bỏ `ray`), `numpy<2`,
  `pandas`, `pyarrow`, `scipy`, `sentence-transformers`, `pyyaml`, `pytest`,
  `matplotlib`, cùng các phụ thuộc mà `import recbole.quick_start` yêu cầu.
- Nếu torch ≥ 2.6: trong `compat.py`, patch `torch.load` để mặc định
  `weights_only=False` (chỉ khi lời gọi không truyền tham số này).
- Sau S0, ghi `requirements.lock.txt`.
- Train trên GPU Kaggle (T4 ×2: chạy 2 run song song bằng
  `CUDA_VISIBLE_DEVICES`). Đo latency trên CPU local.

## Các bước (cập nhật `STATUS.md` sau mỗi bước; commit `S<n>: ...`)

**S0 — Khung.** Tạo cấu trúc, `pyproject.toml`, `compat.py`.
DoD: `pip install -e .` chạy được, import RecBole thành công, `pytest` pass.

**S1 — Dữ liệu.** `prepare.py` làm mục 3.1–3.3 của thiết kế cho `scientific`
và `games`: tải dữ liệu (kiểm tra URL thật trước khi hard-code), ghi SHA-256;
bỏ trùng; lặp 5-core; xuất `.inter`/`.item`; `item_popularity.json`;
`stats.json`. `text_embed.py` xuất `text_emb.npy` và `text_emb_index.json`.
Test: mọi user và item ≥ 5 interaction; không trùng; timestamp không giảm theo
user; không có cột cấm; số hàng `text_emb` bằng số item.
DoD: báo user bảng thống kê.

**S2 — Sanity.** `train.py` chạy một run (dataset, model, params, seed), ghi
`metrics.json` (valid, test, best epoch, thời gian) và `per_user.parquet`
(rank của item đúng ở test, tính lại từ `full_sort_predict`; assert khớp
NDCG@10 của RecBole sai số dưới 1e-4). `run_plan.py` chạy theo plan, bỏ qua
run đã xong, có `--max-hours`. Chạy Pop, BPR, GRU4Rec, SASRec trên
`scientific`, seed 2023.
DoD: SASRec có NDCG@10 ≥ 0,01 và vượt xa Pop; cập nhật thời gian thật vào mục
7 của thiết kế; báo user.

**S3 — Baseline.** Tuning 2 cấu hình rồi chạy thêm 2 seed cho 8 baseline × 2
dataset (cộng Pop 1 run/dataset). Port DIF-SR (tối đa 1 ngày, không được thì ghi lý do).
DoD: `summary.csv` có mean ± std.

**S4 — AGF.** Cài theo `02-mo-hinh-de-xuat.md`. Test trước khi chạy GPU:
shape; căn hàng text với ID (so 20 item ngẫu nhiên); `g ∈ (0,1)`; item lạnh
cho `h` hữu hạn; `agf_core` không import RecBole; overfit thử trên 200 user;
`fusion=id_only` khớp SASRec. Sau đó tuning và seed giống S3.
DoD: báo user kết quả **validation**.

**S5 — Ablation, phân tích, báo cáo.** Các biến thể ablation là cờ config,
không tạo class mới. Chạy độ dài chuỗi 10. `stats.py`: Wilcoxon theo user và
Holm. `per_user.py`: các nhóm độ phổ biến, giá trị cổng. Đo latency CPU.
`report.py` sinh Table 1–4 và Fig. 2–3 (Markdown và LaTeX).
DoD: đủ bảng và hình ở mục 8 của thiết kế.

**S6 — Chọn và bàn giao phương pháp.** Làm theo `03-tich-hop-mlops.md`. Bàn
giao code + cấu hình, không phải checkpoint: pipeline tự train lại và serve.
Viết `handoff/trainer.py` và `handoff/features.py` thuần PyTorch (không
RecBole). Test, chạy trong môi trường không có RecBole: train lại trên
`scientific` 3 seed cho NDCG@10 validation trong mean ± 2 std của run RecBole;
điểm từ `item_table.npy` khớp điểm tính trực tiếp, sai số dưới 1e-5.
DoD: có `model_selection.md` và gói bàn giao. **Dừng tại đây**, không sửa
pipeline khi user chưa yêu cầu.

## Không làm
- Không dùng sampled metrics, không chọn cấu hình theo test, không xoá run có
  kết quả xấu.
- Không thêm model, thuộc tính hay cấu hình ngoài thiết kế.
