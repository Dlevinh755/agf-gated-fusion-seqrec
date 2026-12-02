# Trạng thái

Cập nhật: 2026-11-14 — S0–S6 xong; paper đã viết xong (6 trang), chờ TS. Bùi Thanh Hùng duyệt bản cuối rồi nộp SSRC-II'2026 (hạn 15/11/2026). Pipeline chưa sửa (chỉ làm khi user yêu cầu).

## Paper (2026-11-14)
- Hội nghị: **SSRC-II'2026** (Student Scientific Research Communication, Volume II), template IEEEtran, viết tiếng Việt; tác giả Đỗ Lê Vinh (liên hệ), TS. Bùi Thanh Hùng.
- File: `paper/main.tex` (6 trang); Fig. 1 đã vẽ (`paper/fig1_agf.{pdf,png}`), Fig. 2–3 bản tiếng Việt sinh bởi `paper/make_figs_vi.py`; bản cũ ở `paper/backup/`.
- Đã làm theo góp ý của thầy: rút còn 6 trang, sắp lại Kết quả/Hạn chế, rút gọn Kết luận (thầy đồng ý 14/11).
- 14/11: rà toàn bộ số liệu với `results/tables/` (khớp); sửa Holm `p ≥ 0.39` → `0.38` (min thực tế 0,3857); TASIF cập nhật thành WSDM 2026; thêm số trang DIF-SR, RecBole. Cần biên dịch lại trên máy local (VM không có `IEEEtran.cls`, `vietnam.sty`).
- Việc tiếp: biên dịch → gửi thầy duyệt → nộp hệ thống trước 15/11.

| Bước | Nội dung | Trạng thái |
|---|---|---|
| S0 | Khung dự án và môi trường | ✅ Trên server vast: venv Python 3.11, RecBole import được, `pytest` 26/26 pass, có `requirements.lock.txt`; chạy thử Pop/BPR/GRU4Rec/SASRec trên dữ liệu giả qua `train.py` thành công |
| S1 | Dữ liệu và thuộc tính | ✅ Chạy trên vast 2026-11-04 (~1 phút cả 2 dataset); kiểm tra trên dữ liệu thật đạt; stats ở `results/data_stats/` |
| S2 | Sanity và đo thời gian | ✅ 4 run trên vast 2026-11-04 (~20 phút thực); SASRec test NDCG@10 = 0,0195 (≥ 0,01; gấp 2,4 lần Pop); thời gian thật đã ghi vào mục 7 thiết kế |
| S3 | Baseline | ✅ 66 run (34 tune + 32 seed) trên RTX 5090, 09:53–17:49 UTC 2026-11-04, không lỗi; `results/tables/summary.{csv,md}` có mean ± std (3 seed; Pop 1 run) |
| S4 | AGF | ✅ 98/98 test pass trên server; `s4_tune` 03:19–03:56 UTC, `s4_seeds` 04:00–04:33 UTC 2026-11-05, không lỗi; summary có AGF (3 seed) |
| S5 | Ablation, phân tích, bảng và hình | ✅ 27 run GPU (ablation 12 + 3 id_only từ S4, SASRecF+text 3, len10 12) 04:58–05:58 UTC 2026-11-05; Table 1–4, Fig. 2–3 ở `results/tables/paper/`, `results/figures/` |
| S6 | Chọn model và bàn giao | ✅ Chọn AGF-GRU4Rec, L = 10 (`results/model_selection.md`); gói bàn giao thuần torch kiểm chứng trong venv không RecBole: tái tạo đạt, item_table khớp 0,0 |

## Quyết định đã chốt
- 2026-11-03: `experiment/` là **git repo riêng**, tách khỏi
  `recommendation-mlops/`. Hai repo chỉ nối với nhau qua `agf_core.py` (chép
  sang `libs/`, ghi nguồn và commit SHA ở đầu file) và gói export
  (`export_manifest.json` lưu commit SHA của repo thực nghiệm). Không dùng
  submodule.
- 2026-11-03: bàn giao **phương pháp**, không bàn giao checkpoint. Pipeline
  tự train lại (GPU, dataset nhỏ) và serve; S6 viết trainer thuần torch. Chi
  tiết ở `docs/05-nhat-ky-thay-doi.md`.

**Lịch sử S3** (đã xong) — chạy theo thứ tự:
1. ✅ `s3_tune` (34 run, seed 2023): xong 14:56 UTC, không lỗi.
2. ✅ `select_best` → `results/tables/best_configs.json`. Chọn: scientific BPR lr5e-4, GRU4Rec d0.5, SASRec d0.2, BERT4Rec d0.2, GRU4RecF d0.2, SASRecF d0.2, FDSA d0.5, DIFSR d0.5; games giống vậy trừ SASRec d0.5, SASRecF d0.5. Nhiều cặp sát nhau (games DIFSR 0,05080 / 0,05084).
3. ✅ `run_plan configs/plans/s3_seeds.yaml` (32 run, seed 2024/2025) — xong 17:49 UTC: `--shard 0/2` (BERT4Rec + 4 run games, 8 run) và `--shard 1/2` (24 run). Log `~/experiment/logs/s3_seeds_shard{0,1}.log`, PID ở `.pid`. Kiểm tra: `ssh vast 'grep -hE "^\[|→" ~/experiment/logs/s3_seeds_shard*.log'`. Khi xong: commit `results/` trên server, `git pull vast main`.
4. ✅ `python -m expkit.analysis.summary` → `results/tables/summary.csv` (DoD)

Kết quả S3 (test N@10, mean ± std 3 seed): scientific FDSA 0,0238 > SASRecF 0,0227 > DIFSR 0,0206 ≈ GRU4RecF 0,0203 > SASRec 0,0195 > GRU4Rec 0,0169 > BPR 0,0131 > BERT4Rec 0,0123 > Pop 0,0081; games FDSA 0,0472 > SASRecF 0,0459 > DIFSR 0,0446 > SASRec 0,0431 > GRU4RecF 0,0426 > GRU4Rec 0,0408 > BERT4Rec 0,0350 > BPR 0,0260 > Pop 0,0107. Model có thuộc tính đều hơn bản chỉ ID; FDSA là baseline mạnh nhất cả 2 dataset → AGF ở S4 cần so trực tiếp với FDSA. BERT4Rec yếu (dưới cả GRU4Rec), std mọi model ≤ 0,0005.

**Đã làm S4 (2026-11-05, vast RTX 5090 Taiwan #48591139, i9-12900K — cùng cấu hình máy S3):**
1. ✅ Dựng máy: venv theo lock (torch 2.11.0+cu128); `prepare` khớp SHA-256 và toàn bộ stats của S1, edges price giống; `text_embed` 2 dataset.
2. ✅ `pytest` 98/98 pass (không skip), gồm test wrapper và căn hàng text trên dữ liệu thật.
3. ✅ Máy mới: SASRec scientific d0.2 seed 2023 khớp `s3_tune` đúng 6 chữ số (valid 0,024620, test 0,019504). Lưu ở `results/runs_check/machine_5090_20261105/`.
4. ✅ Tương đương `fusion=id_only` (3 seed, `results/runs_check/id_only/`): valid 0,024500 ± 0,000300, test 0,019580 ± 0,000391 so với SASRec 0,024816 ± 0,000172 / 0,019528 ± 0,000194 → trong std.
5. ✅ `s4_tune` → `select_best` (d0.2 cho cả 4 cặp, cách d0.5 rõ) → `s4_seeds` → `summary`.

Kết quả S4 (mean ± std 3 seed, cấu hình d0.2):

| | valid N@10 sci | test N@10 sci | valid N@10 games | test N@10 games |
|---|---|---|---|---|
| AGF-SASRec | 0,03254 ± 0,00035 | 0,02700 ± 0,00026 | 0,05429 ± 0,00025 | 0,04814 ± 0,00028 |
| AGF-GRU4Rec | 0,03214 ± 0,00034 | 0,02632 ± 0,00011 | 0,05432 ± 0,00050 | 0,04826 ± 0,00023 |
| FDSA (S3) | 0,03021 ± 0,00048 | 0,02378 ± 0,00015 | 0,05382 ± 0,00023 | 0,04717 ± 0,00032 |
| SASRec (S3) | 0,02482 ± 0,00017 | 0,01953 ± 0,00019 | 0,04988 ± 0,00014 | 0,04313 ± 0,00017 |

Thời gian: AGF chậm hơn bản F tương ứng ~1,5–2,5 lần (scientific 5–7 phút/run, games 9–15 phút/run khi chạy 2 run song song) do tính lại H cho toàn bộ item mỗi bước.

## S5 (2026-11-05)

Ablation (scientific, AGF-SASRec d0.2, test N@10, 3 seed; † Wilcoxon + Holm p < 0,05): đầy đủ 0,0270; − output fusion 0,0247 (−8,5%†); − gate 0,0269 (−0,3%); − popularity 0,0272 (+0,7%); − text 0,0267 (−1,0%); − thuộc tính (id_only) 0,0196 (−27,5%†); SASRecF 0,0227 → + text 0,0231 (+1,4%, không ý nghĩa). → Đóng góp đến từ **thuộc tính** và **trộn ở đầu ra**; cổng, π và text không có ý nghĩa thống kê (RQ3 chỉ đúng một nửa: output fusion có, text không).

Kiểm định chính (Holm trên 6 so sánh): AGF-X > X ở cả 2 dataset (p ≤ 1e-71); AGF-SASRec > FDSA (baseline mạnh nhất theo valid): scientific +13,5% (p 5e-21), games +2,1% (p 3e-4).

Theo độ phổ biến (Fig. 2): lợi ích tương đối của AGF lớn ở nhóm giữa (G2–G4); nhóm hiếm nhất (G1) mọi model gần 0 và FDSA tốt hơn AGF-SASRec trên scientific. Cổng (Fig. 3): g ≈ 0,76–0,87 nghiêng về ID ở mọi nhóm; AGF-GRU4Rec và games tăng nhẹ theo độ phổ biến, AGF-SASRec scientific giảm nhẹ → RQ4 ("cổng nghiêng về ID khi item phổ biến") chỉ đúng một phần. Lưu ý khi viết: g là trọng số theo chiều, e_id và f có độ lớn khác nhau (f qua LayerNorm) nên g không phải tỉ lệ đóng góp.

Độ dài chuỗi 10 so với 50: không giảm metric với cả 4 model (vd AGF-GRU4Rec valid 0,03207 vs 0,03214), train nhanh hơn ~2 lần. Latency CPU (i9-12900K, 1 luồng, chấm 25,8K item + top-10): mọi model p95 ≤ 0,7 ms.

## S6 (2026-11-05)

- Chọn theo `docs/03` (chỉ valid): AGF-SASRec 1,1998 ± 0,0076, AGF-GRU4Rec 1,1920 ± 0,0086 → chênh < 1 std của hiệu → **AGF-GRU4Rec** (ít tham số hơn; user chọn định nghĩa std). Độ dài chuỗi **L = 10**. Chi tiết: `results/model_selection.md`.
- Gói bàn giao: `src/expkit/models/agf_core.py` (thêm `AGFSequentialModel` thuần torch), `src/expkit/handoff/{features,trainer}.py`, `configs/handoff/method_config.yaml`, `configs/handoff/export_manifest.json`.
- Kiểm chứng (`results/handoff/verify.json`, venv `.venv-handoff` không có RecBole): valid N@10 thuần torch 0,03232 ± 0,00038 vs RecBole 0,03207 ± 0,00036 (dải ± 2 std [0,03134; 0,03279]) → đạt; item_table.npy khớp điểm trực tiếp, sai số 0,0 → đạt. Train thuần torch ~21 s/seed (RecBole ~2,5 phút).
- Test: bản thuần torch nạp được state_dict của wrapper RecBole, cho cùng điểm, loss và metric valid; tạo mẫu train trùng RecBole; features.py tái tạo đúng `.item`, `item_popularity.json` và chuỗi text của S1 trên dữ liệu thật.
- **Dừng tại đây** (CLAUDE.md S6): phần pipeline (ADR 0008, chép vào `libs/`, gold.item_features, độ dài chuỗi) chỉ làm khi user yêu cầu.

**Viết paper:** đọc `docs/06-ban-giao-paper.md` trước (phạm vi phần deep learning, nguồn số liệu, thiết lập, kết luận được phép viết, điểm phải nêu, hạn chế).

Ghi chú: latency SASRec/GRU4Rec L = 50 đo trên model khởi tạo mới vì checkpoint S3 đã mất (ghi trong caption Table 4). Paper và Fig. 1 đã xong (xem mục Paper ở đầu file).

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

- vast.ai **RTX 5090 32 GB**, i9-12900K 12 nhân, 46 GB RAM (instance #48591139 từ 2026-11-05, `ssh9.vast.ai:22075`; máy S3 cùng cấu hình đã xoá; từ 2026-11-04;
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

Hội nghị và deadline: đã chốt — SSRC-II'2026, nộp trước 15/11/2026.

## Sửa theo phản biện (2026-12-02)
- Hạn gửi bản sửa: 03/12/2026. Bản gốc `paper/main.tex` lưu ở `paper/backup/main_before_review_20261202.tex`; cần biên dịch lại trên máy local (VM không có `IEEEtran.cls`, `vietnam.sty`).
- Đã sửa văn bản: tiêu đề/tóm tắt/kết luận, "chín mô hình đối chứng và hai biến thể AGF", chú thích mức 2,1% (giá trị chưa làm tròn), việt hóa thuật ngữ, thời gian huấn luyện khi chạy song song, "Tài liệu tham khảo".
- Phân tích mới từ `per_user.parquet` có sẵn (không train thêm): `results/tables/stats_extra.csv` (AGF-SASRec vs SASRecF: +18,7% Scientific, p_Holm 7,8e-36; +5,0% Games, p_Holm 1,2e-13) và `results/tables/cold_start_n0.csv` (nhóm n_i=0: R@10 = 0 ở mọi mô hình; hạng trung vị AGF-SASRec ≈ 5.000/3.900 so với FDSA ≈ 21.600/23.400). Script ở `tools_review/` (đọc parquet bằng `miniparquet.py` vì môi trường thiếu pyarrow).
- Chưa làm (cần thực nghiệm hoặc xác nhận): ablation `−output fusion`/`−attributes` trên Games, ví dụ người dùng thực, chia theo mốc thời gian toàn cục, số trang/tập/số cho tài liệu tham khảo, link mã nguồn, bảng đối chiếu với công trình liên quan, định dạng số theo template.
