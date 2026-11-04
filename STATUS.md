# Trạng thái

Cập nhật: 2026-11-05 — S4: code + config + plan AGF xong; chờ thuê máy để chạy test wrapper (cần RecBole) rồi `s4_tune`.

| Bước | Nội dung | Trạng thái |
|---|---|---|
| S0 | Khung dự án và môi trường | ✅ Trên server vast: venv Python 3.11, RecBole import được, `pytest` 26/26 pass, có `requirements.lock.txt`; chạy thử Pop/BPR/GRU4Rec/SASRec trên dữ liệu giả qua `train.py` thành công |
| S1 | Dữ liệu và thuộc tính | ✅ Chạy trên vast 2026-11-04 (~1 phút cả 2 dataset); kiểm tra trên dữ liệu thật đạt; stats ở `results/data_stats/` |
| S2 | Sanity và đo thời gian | ✅ 4 run trên vast 2026-11-04 (~20 phút thực); SASRec test NDCG@10 = 0,0195 (≥ 0,01; gấp 2,4 lần Pop); thời gian thật đã ghi vào mục 7 thiết kế |
| S3 | Baseline | ✅ 66 run (34 tune + 32 seed) trên RTX 5090, 09:53–17:49 UTC 2026-11-04, không lỗi; `results/tables/summary.{csv,md}` có mean ± std (3 seed; Pop 1 run) |
| S4 | AGF | 🟡 Code xong (`agf_core.py`, `recbole_agf.py`, config, `s4_tune`/`s4_seeds`); local chỉ chạy test thuần torch (75 pass, 23 test cần RecBole bị skip); chưa chạy trên server |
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

**Việc kế tiếp:** S3 — chạy theo thứ tự:
1. ✅ `s3_tune` (34 run, seed 2023): xong 14:56 UTC, không lỗi.
2. ✅ `select_best` → `results/tables/best_configs.json`. Chọn: scientific BPR lr5e-4, GRU4Rec d0.5, SASRec d0.2, BERT4Rec d0.2, GRU4RecF d0.2, SASRecF d0.2, FDSA d0.5, DIFSR d0.5; games giống vậy trừ SASRec d0.5, SASRecF d0.5. Nhiều cặp sát nhau (games DIFSR 0,05080 / 0,05084).
3. ✅ `run_plan configs/plans/s3_seeds.yaml` (32 run, seed 2024/2025) — xong 17:49 UTC: `--shard 0/2` (BERT4Rec + 4 run games, 8 run) và `--shard 1/2` (24 run). Log `~/experiment/logs/s3_seeds_shard{0,1}.log`, PID ở `.pid`. Kiểm tra: `ssh vast 'grep -hE "^\[|→" ~/experiment/logs/s3_seeds_shard*.log'`. Khi xong: commit `results/` trên server, `git pull vast main`.
4. ✅ `python -m expkit.analysis.summary` → `results/tables/summary.csv` (DoD)

Kết quả S3 (test N@10, mean ± std 3 seed): scientific FDSA 0,0238 > SASRecF 0,0227 > DIFSR 0,0206 ≈ GRU4RecF 0,0203 > SASRec 0,0195 > GRU4Rec 0,0169 > BPR 0,0131 > BERT4Rec 0,0123 > Pop 0,0081; games FDSA 0,0472 > SASRecF 0,0459 > DIFSR 0,0446 > SASRec 0,0431 > GRU4RecF 0,0426 > GRU4Rec 0,0408 > BERT4Rec 0,0350 > BPR 0,0260 > Pop 0,0107. Model có thuộc tính đều hơn bản chỉ ID; FDSA là baseline mạnh nhất cả 2 dataset → AGF ở S4 cần so trực tiếp với FDSA. BERT4Rec yếu (dưới cả GRU4Rec), std mọi model ≤ 0,0005.

**Việc kế tiếp:** S4 trên máy mới (cần user đồng ý thuê máy):
1. Dựng server theo mục Server (venv theo lock, `prepare` + so SHA-256, `text_embed`).
2. `pytest` — toàn bộ, kể cả 23 test wrapper trong `tests/test_agf.py` (căn hàng text 20 item trên dữ liệu giả và thật, id_only khớp SASRec/GRU4Rec khi chép trọng số, overfit 200 user). Chưa từng chạy, có thể phải sửa.
3. Kiểm tra máy mới: SASRec scientific seed 2023 so với `s3_tune`.
4. Kiểm tra tương đương bằng GPU (thiết kế 02): `python -m expkit.run.train --dataset scientific --model AGF-SASRec --cfg d0.2 --seed 2023 --set fusion=id_only --out-root results/runs_check/id_only` → valid/test NDCG@10 nằm trong std của SASRec d0.2. Lưu ý: `--set` không đổi tên thư mục run, nên luôn dùng `--out-root` riêng cho biến thể cờ.
5. `run_plan configs/plans/s4_tune.yaml` (8 run) → `select_best --plan configs/plans/s4_tune.yaml` (gộp vào `best_configs.json`, giữ baseline) → `run_plan configs/plans/s4_seeds.yaml` (8 run) → `summary`. DoD: báo user kết quả **validation**.

Ghi chú S4: AGF tính `H` cho toàn bộ item ở mỗi bước (cả train và eval); thuộc tính, text, π là buffer không lưu vào checkpoint. `gate_table()` trả g của mọi item cho phân tích S5. Item lạnh: e^id = 0, π = 0 (nhật ký 2026-11-05).

Đã sửa (2026-11-04, commit 99a0c50): BPR/Pop đánh giá 1 user/batch do RecBole tính `eval_batch_size` theo user×item → đặt `eval_batch_size: 6553600` cho 2 model này, áp dụng từ `s3_seeds`; đánh giá 38 s → 0,7 s, metric gần như không đổi (xem nhật ký thay đổi). 13:57 UTC: dừng shard 1 giữa run games BPR lr5e-4 (đang epoch 68, eval cũ), chuyển run dở sang `~/aborted_runs/` trên server (không có kết quả), khởi động lại shard 1 → run này chạy với eval mới. Đối chiếu 65 epoch đầu: train loss giống hệt, valid lệch ≤ 4e-6 ở 3 epoch. Vậy trong `s3_tune`, BPR lr1e-3 (2 dataset) và scientific lr5e-4 dùng eval cũ, games lr5e-4 dùng eval mới.

Quan sát lúc khởi chạy trên 5090: BERT4Rec train 14 s/epoch (máy cũ 43 s),
đánh giá ~8,5 s/epoch (không đổi → phụ thuộc CPU); BPR đánh giá ~39 s/epoch khi
chạy cùng BERT4Rec (14 s khi chạy một mình trên máy cũ). Pop valid NDCG@10 khớp
máy cũ từng chữ số.

Việc treo: (a) `per_user.parquet` ~2–4 MB/run → ~250 MB cho ~100 run, cân nhắc
lưu gọn hơn trước khi commit nhiều; (b) chưa push lên GitHub (chờ user tạo repo
private); (c) có thể viết script trên server tự nối tune → select_best → seeds
(user chưa quyết); (d) Modal: đã cân nhắc, để sau — nếu dùng thì chạy toàn bộ
trên Modal, không trộn phần cứng. Giữ số dư vast ≥ $10 (hết tiền → instance bị
dừng, run dở bị ngắt).

DIF-SR: port xong trong ngày (từ AIM-SE/DIF-SR commit b600052, Apache-2.0);
`lamdas = [10, 10, 10]` vì cấu hình gốc chỉ có 1 thuộc tính (ghi trong nhật ký).

## Kết quả S2 (scientific, seed 2023, cấu hình đầu của lưới — máy cũ RTX 3060, đã lưu ở `results/runs_archive/s2_rtx3060/`, chạy lại trên máy mới trong `s3_tune`)

| Model | valid N@10 | test N@10 | test R@10 | test N@20 | test R@20 | best/chạy | Tổng |
|---|---|---|---|---|---|---|---|
| Pop | 0,0096 | 0,0081 | 0,0152 | 0,0107 | 0,0251 | 0/1 | 3,1 ph |
| BPR (lr 1e-3) | 0,0188 | 0,0126 | 0,0237 | 0,0157 | 0,0362 | 27/39 | 15,1 ph |
| GRU4Rec (d 0,2) | 0,0205 | 0,0160 | 0,0312 | 0,0207 | 0,0496 | 16/28 | 2,1 ph |
| SASRec (d 0,2) | 0,0245 | 0,0195 | 0,0387 | 0,0243 | 0,0579 | 5/17 | 4,6 ph |

Thứ tự SASRec > GRU4Rec > BPR > Pop đúng kỳ vọng. SASRec đạt đỉnh sớm (epoch 5)
với dropout 0,2, nhiều khả năng dropout 0,5 sẽ tốt hơn — S3 sẽ cho biết (chọn
theo validation). `per_user.parquet` ~1,9 MB/run (scientific).

## Kết quả S1 (2026-11-04)

| | scientific | games |
|---|---|---|
| #user / #item / #inter | 50.985 / 25.848 / 412.947 | 94.762 / 25.612 / 814.586 |
| Mật độ | 0,031% | 0,034% |
| Độ dài chuỗi TB / trung vị / max | 8,10 / 6 / 204 | 8,60 / 6 / 473 |
| Bỏ trùng / bỏ do 5-core | 0 / 0 | 0 / 0 |
| Thiếu: meta / categories / store / price / title | 0% / 0% / 0,10% / 25,3% / 0,004% | 0% / 0% / 0,47% / 33,1% / 0,004% |
| `[UNK]`: store / item có category `[UNK]` | 42,2% / 0,75% | 19,3% / 0,18% |
| Vocab categories / store / price_bucket | 217 / 1.093 / 11 | 48 / 663 / 11 |
| Item không xuất hiện trong train | 94 | 85 |

Ghi nhận: số liệu khớp đúng trang dataset; metadata không thưa nên **giữ
Scientific** (không đổi sang Musical_Instruments). Cấp category đầu gần như
hằng (`Industrial_&_Scientific` 99,9%, `Video_Games` 99,96%) nên thực chất chỉ
2 cấp mang thông tin; giữ nguyên theo thiết kế "tối đa 3 cấp".

## Server
**2026-11-04: instance RTX 5090 dưới đây đã/sẽ bị xoá sau S3** (xem nhật ký thay đổi). Khi thuê máy mới cho S4: clone repo từ local (`git push <remote> main`), tạo venv theo `requirements.lock.txt`, chạy `prepare` cho 2 dataset và so SHA-256 với `results/data_stats/`, chạy lại SASRec scientific seed 2023 so với `s3_tune`, rồi sửa mục `Host vast` trong `~/.ssh/config` và mục này.

- vast.ai **RTX 5090 32 GB**, i9-12900K 12 nhân, 46 GB RAM (từ 2026-11-04;
  máy cũ RTX 3060 Laptop đã bỏ). `ssh vast` (mục `Host vast` trong
  `~/.ssh/config`, key `id_ed25519_vast`).
- Repo ở `~/experiment`, venv `~/experiment/.venv` (Python 3.11, torch
  2.11.0+cu128). Đẩy code: `git push vast main` (server bật
  `receive.denyCurrentBranch updateInstead`). Không để file chưa theo dõi
  trùng tên file trong repo trên server, nếu không push bị từ chối.
- Kết quả: **commit trên server** (`git add results && git commit` sau mỗi đợt
  run; `*.pth` đã bị `.gitignore`), local lấy về bằng `git pull vast main`.
  Không chép kết quả về local rồi commit (file chưa theo dõi trên server sẽ
  chặn lần push sau). Dữ liệu và checkpoint chỉ để trên server.
- Đã ghim theo môi trường thật: `numpy<2` (RecBole dùng `np.float_`),
  `pyarrow<21` (bản mới đòi numpy ≥ 2), `pandas<3` (pandas 3 làm
  `fillna(inplace=True)` trong `Dataset._fill_nan` của RecBole mất tác dụng).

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
