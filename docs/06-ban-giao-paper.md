# Bàn giao để viết paper (phần deep learning)

Tài liệu cho người viết paper, kể cả Claude ở phiên khác. Đọc file này trước,
rồi mở các file nguồn nó trỏ tới. Thực nghiệm đã xong (S0–S6, 2026-11-05);
**không cần chạy thêm gì để viết paper**.

## 1. Phạm vi

- **Viết:** benchmark có kiểm soát các model đề xuất tuần tự (chỉ ID và có thuộc
  tính) trên Amazon Reviews 2023, mô hình đề xuất **AGF**, ablation, phân tích
  theo độ phổ biến, chi phí (tham số, thời gian train, latency).
- **Không viết:** pipeline MLOps (`recommendation-mlops/`), gói bàn giao S6
  (`docs/03`, `src/expkit/handoff/`), việc chọn AGF-GRU4Rec cho pipeline
  (`results/model_selection.md`). Có thể nhắc một câu ở Conclusion rằng phương
  pháp được bàn giao và tái tạo được bằng PyTorch thuần, không hơn.

## 2. Nguồn sự thật

Số liệu trong paper **phải lấy từ các file dưới đây** (sinh bằng script từ
`results/runs/`). Không chép số từ tài liệu này hay từ `STATUS.md`. Bảng LaTeX
đã sinh sẵn và dùng trực tiếp được.

| Nội dung paper | File | Sinh bởi |
|---|---|---|
| Table 1: thống kê dataset, tỉ lệ thiếu thuộc tính | `results/tables/paper/table1.{md,tex}`; gốc `results/data_stats/<ds>.json` | `expkit.analysis.report` |
| Table 2: kết quả chính (test, mean ± std 3 seed, †/‡, % cải thiện) | `results/tables/paper/table2.{md,tex}`; gốc `results/tables/summary.csv` | `report`, `summary` |
| Kiểm định cho Table 2 | `results/tables/stats_main.csv` (p, p_holm, số user thắng/thua) | `expkit.analysis.stats` |
| Table 3: ablation | `results/tables/paper/table3.{md,tex}`; kiểm định `results/tables/stats_ablation.csv` | `report`, `stats` |
| Table 4: độ dài chuỗi, tham số, thời gian train, latency | `results/tables/paper/table4.{md,tex}`; gốc `results/tables/latency.csv` | `report`, `expkit.analysis.latency` |
| Fig. 2: NDCG@10 theo nhóm độ phổ biến | `results/figures/fig2_popularity.{pdf,png}`; số `results/tables/popularity_groups.csv` | `expkit.analysis.per_user groups` |
| Fig. 3: giá trị cổng theo nhóm | `results/figures/fig3_gate.{pdf,png}`; số `results/tables/gate_groups.csv` | `per_user gates`, `groups` |
| Cấu hình đã chọn (theo valid) | `results/tables/best_configs.json` | `expkit.run.select_best` |
| Valid/test từng run, epoch, thời gian, môi trường | `results/runs/<ds>/<model>/<cfg>/seed<k>/metrics.json`, `config.yaml` | `expkit.run.train` |

Thiết kế gốc: `docs/01-thiet-ke-thuc-nghiem.md` (RQ ở mục 2, giao thức mục 5).
Công thức AGF: `docs/02-mo-hinh-de-xuat.md`. Tài liệu tham khảo:
`docs/04-tai-lieu-tham-khao.md` (phải kiểm tra lại từng trích dẫn). Mọi chỗ lệch
khỏi thiết kế: `docs/05-nhat-ky-thay-doi.md`.

## 3. Thiết lập thực nghiệm (cho mục Experimental Setup)

**Dữ liệu** (thiết kế mục 3). Amazon Reviews 2023, bản 5-core chính thức
(Hugging Face `McAuley-Lab/Amazon-Reviews-2023`), Industrial_and_Scientific
("Scientific") và Video_Games ("Games"). Bỏ trùng (user, item) giữ lần sớm nhất,
lọc 5-core lặp (thực tế không bỏ dòng nào), sắp theo (user, timestamp, thứ tự
dòng), coi mọi review là tương tác ngầm. SHA-256 file gốc ở `data_stats`.

**Thuộc tính item** (mọi model có thuộc tính dùng chung): `categories` (tối đa 3
cấp, token < 5 item → `[UNK]`), `store` (store < 5 item → `[UNK]`, thiếu →
`[MISSING]`), `price_bucket` (10 bucket theo quantile, thiếu → `[MISSING]`).
Chỉ AGF (và biến thể SASRecF + text) dùng thêm **text** = title + categories,
encode bằng `all-MiniLM-L6-v2` (384 chiều, đóng băng, chuẩn hoá L2). Không dùng
`average_rating`, `rating_number`, `bought_together` (rò rỉ). Cấp category đầu
gần như hằng (≥ 99,9% item), nên thực chất chỉ 2 cấp mang thông tin.

**Chia dữ liệu và đánh giá.** Leave-one-out theo thời gian (item cuối → test,
kế cuối → valid). Full ranking trên toàn bộ item (không sampled metrics), chỉ
che `[PAD]`, không che item đã tương tác (như RecBole với model tuần tự; dữ liệu
đã bỏ trùng). Recall và NDCG @10, @20; **metric chính NDCG@10**.

**Model** (thiết kế mục 4). Pop, BPR; GRU4Rec, SASRec, BERT4Rec; GRU4RecF,
SASRecF, FDSA, DIF-SR; AGF-GRU4Rec, AGF-SASRec. Tất cả chạy trên RecBole 1.2.1;
DIF-SR port từ `AIM-SE/DIF-SR` (commit b600052). Đã bỏ khỏi kế hoạch: Caser, NARM,
S3-Rec (lý do ở thiết kế mục 4).

**Giao thức chung** (thiết kế mục 5; cấu hình ở `configs/base.yaml`,
`configs/models/*.yaml`):

| Hạng mục | Giá trị |
|---|---|
| Kích thước embedding / hidden | 64 cho mọi model (GRU4Rec, GRU4RecF: hidden 64 thay mặc định 128 của RecBole) |
| Độ dài chuỗi tối đa | 50 |
| Loss | Cross-entropy trên toàn bộ item (BPR: loss BPR, 1 negative ngẫu nhiên) |
| Optimizer | Adam, lr 1e-3, weight decay 0; batch 2048 |
| Kiến trúc | Transformer 2 lớp, 2 head, FFN 256, GELU; GRU 1 lớp; BERT4Rec mask 0,2 |
| Early stopping | NDCG@10 valid, patience 10, tối đa 200 epoch (BERT4Rec: 20 và 300) |
| Tuning | Đúng 2 cấu hình mỗi model, cùng lưới cho mọi model: dropout ∈ {0,2; 0,5} (BPR: lr ∈ {1e-3, 5e-4}); chọn theo NDCG@10 valid, seed 2023 |
| Seed | 2023, 2024, 2025 cho cấu hình đã chọn; báo cáo mean ± std (Pop tất định: 1 run) |
| Kiểm định | Wilcoxon signed-rank hai phía trên NDCG@10 theo user (trung bình 3 seed), hiệu chỉnh Holm trong từng họ so sánh, α = 0,05 |
| Thuộc tính riêng của baseline | SASRecF, GRU4RecF: pooling sum; FDSA: pooling mean; DIF-SR: fusion gate, attribute predictor linear, pooling sum, λ = 10 cho mỗi thuộc tính |

AGF dùng **đúng lưới như baseline**, không có cấu hình riêng. Cấu hình được chọn
cho mọi AGF là dropout 0,2.

**Phần cứng và phần mềm.** Một RTX 5090 32 GB, CPU i9-12900K, 2 run chạy song
song trên cùng GPU; Python 3.11, PyTorch 2.11.0+cu128, RecBole 1.2.1, numpy 1.26.
Thời gian train trong Table 4 đo trong điều kiện 2 run/GPU đó. Latency đo trên
CPU i9-12900K, 1 luồng: chấm toàn bộ item + top-10 cho 1 user, bảng item tính
trước (như lúc phục vụ), p50/p95 trên 500 user test.

## 4. AGF: chi tiết cài đặt cần nêu

Công thức ở `docs/02`. Những điểm cài đặt nên viết rõ trong mục Method:

- `f_i` gồm mean-pool embedding categories, embedding store, embedding price
  bucket và `W_t · text_i` (384 → 64), nối lại, qua `W_f` rồi LayerNorm.
- Cổng `g_i` theo từng chiều (vector `d`), đầu vào `[e_id; f; π]`, bias khởi tạo 0.
- **Cùng biểu diễn `h` dùng ở cả chuỗi đầu vào lẫn lớp chấm điểm đầu ra.** Đây
  là điểm khác SASRecF và FDSA (hai model này chỉ trộn ở đầu vào, chấm điểm bằng
  bảng ID; đã kiểm tra mã nguồn RecBole).
- **Item lạnh** (không xuất hiện trong train: 94 item ở Scientific, 85 ở Games):
  dùng `e_id = 0`, `π = 0` cả lúc train lẫn đánh giá, nên `h` chỉ đến từ thuộc tính.
- Hàng `[PAD]` của bảng `H` luôn bằng 0.
- Backbone giữ nguyên SASRec / GRU4Rec của RecBole (cùng lớp, cùng khởi tạo).
- Số tham số (Scientific): SASRec 1,76M → AGF-SASRec 1,89M; GRU4Rec 1,68M →
  AGF-GRU4Rec 1,82M (lấy số chính xác từ Table 4 / `metrics.json`).
- Lúc phục vụ, `H` chỉ phụ thuộc item nên tính trước một lần; chi phí online
  bằng backbone (Table 4: latency gần bằng backbone).
- Code: `src/expkit/models/agf_core.py` (PyTorch thuần),
  `src/expkit/models/recbole_agf.py` (wrapper RecBole).

## 5. Kết quả và cách diễn giải (đối chiếu với RQ ở thiết kế mục 2)

Số chính xác lấy từ các bảng ở mục 2. Dưới đây là kết luận **được phép** viết.

**RQ1 — xếp hạng baseline.** Model có thuộc tính đều hơn bản chỉ-ID tương ứng
trên cả 2 dataset; FDSA là baseline mạnh nhất cả hai (theo cả valid lẫn test).
Trong nhóm chỉ-ID, SASRec mạnh nhất; BERT4Rec yếu bất thường (dưới cả GRU4Rec,
xem mục 6). Giả thuyết RQ1 đúng.

**RQ2 — AGF so với backbone và baseline.** AGF-SASRec > SASRec và AGF-GRU4Rec >
GRU4Rec có ý nghĩa thống kê trên cả 2 dataset. AGF-SASRec > FDSA có ý nghĩa trên
cả 2 dataset, nhưng mức chênh rất khác nhau: lớn trên Scientific, nhỏ trên Games
(Table 2, `stats_main.csv`). Trên Games, AGF-GRU4Rec và AGF-SASRec gần như bằng
nhau. Giả thuyết RQ2 đúng ở cả 2 dataset. Lưu ý: kiểm định chỉ so với SASRec và với
baseline mạnh nhất theo valid (FDSA), không so riêng với SASRecF.
Gợi ý diễn giải: lợi ích lớn hơn trên dataset thưa hơn (Scientific có ít tương
tác/item hơn Games, xem Table 1); chỉ nêu là quan sát, chưa có thí nghiệm kiểm
chứng nhân quả.

**RQ3 — ablation (Scientific, AGF-SASRec).** Chỉ hai thành phần có ý nghĩa
thống kê: **bỏ thuộc tính** (`id_only`, về gần SASRec) và **bỏ trộn ở đầu ra**.
Bỏ cổng (thay bằng tổng), bỏ π, bỏ text: chênh nhỏ, **không có ý nghĩa**. Thêm
text vào SASRecF cũng không có ý nghĩa. Giả thuyết RQ3 ("output fusion và text
đóng góp nhiều nhất") **chỉ đúng một nửa**: output fusion đúng, text sai. Phải
viết thẳng như vậy; không được trình bày cổng hay π là thành phần then chốt.

**RQ4 — theo độ phổ biến.**
- Fig. 2: nhóm theo ngũ phân vị tần suất train của item đúng (mỗi nhóm ~20% user
  test). Mọi model gần 0 ở nhóm hiếm nhất. AGF-X ≥ X ở mọi nhóm của cả 2
  dataset; lợi ích tương đối lớn nhất ở các nhóm giữa (G2–G4). Ở nhóm hiếm nhất của Scientific,
  FDSA tốt hơn AGF-SASRec; ở nhóm phổ biến nhất của Games, AGF-SASRec dưới FDSA và
  AGF-GRU4Rec. Giả thuyết "lợi ích tập trung ở item hiếm" **không được ủng hộ**
  theo nghĩa hẹp; viết là lợi ích trải trên nhiều nhóm, không tập trung ở nhóm hiếm nhất.
- Fig. 3: cổng trung bình 0,76–0,87, nghiêng về phía ID ở mọi nhóm và cả item
  lạnh. Tăng nhẹ theo độ phổ biến ở Games (cả 2 model) và AGF-GRU4Rec Scientific;
  AGF-SASRec Scientific giảm nhẹ. Giả thuyết "cổng nghiêng về ID khi item càng
  phổ biến" **chỉ đúng một phần**.
- **Cảnh báo diễn giải:** `g` là trọng số theo chiều. `e_id` và `f` có thể có độ
  lớn rất khác nhau (`f` qua LayerNorm nên mỗi chiều có phương sai ~1; `e_id`
  khởi tạo N(0, 0,02); độ lớn sau khi train **chưa đo**), nên `g ≈ 0,8` **không**
  có nghĩa 80% biểu diễn đến từ ID. Không viết "model dựa chủ yếu vào
  ID". Kết hợp với ablation (`id_only` giảm mạnh), có thể nói phần thuộc tính
  vẫn đóng góp lớn dù g cao.

**Chi phí (Table 4).** AGF tăng ~0,13M tham số so với backbone; train lâu hơn
backbone nhưng nhanh hơn nhiều so với FDSA (xem `summary.csv`, cột
`train_min_mean`: FDSA cần nhiều epoch hơn hẳn). Latency CPU p95 dưới 1 ms cho
mọi model. Độ dài chuỗi 10 không làm giảm metric so với 50 (chuỗi trung bình chỉ
~8 item, Table 1) và train nhanh hơn.

## 6. Phải nêu trong paper (minh bạch)

Từ `docs/05-nhat-ky-thay-doi.md`, các điểm ảnh hưởng tới cách đọc kết quả:

- **DIF-SR:** port từ code gốc; cấu hình gốc chỉ có 1 thuộc tính với λ = 10, ở
  đây dùng λ = 10 cho cả 3 thuộc tính (tác giả không công bố cho nhiều thuộc tính).
  Bỏ nhánh attribute predictor MLP (code gốc không chạy được).
- **BERT4Rec yếu:** dùng đúng giao thức chung (CE, mask 0,2, 300 epoch,
  patience 20). Không tune thêm; nêu là quan sát, có thể dẫn Klenitskiy &
  Vasilev (2023) / Betello et al. (2024) về độ nhạy của BERT4Rec với thiết lập.
- **BPR/Pop:** đổi `eval_batch_size` giữa chừng S3 (chỉ thay đổi tốc độ; valid
  giống tới 6 chữ số, test lệch ≤ 1e-5). Không cần nêu chi tiết, chỉ cần không mâu thuẫn.
- **Biến thể `id_only`** (h = e_id): ngoài kế hoạch ban đầu, thêm làm dòng ablation
  "− thuộc tính" và dùng để kiểm tra wrapper AGF tương đương SASRec (valid/test
  khớp SASRec: test trong std, valid thấp hơn khoảng 1 std; 3 seed, số ở
  `results/runs/scientific/AGF-SASRec/d0.2+id_only/`).
- **SASRecF + text:** cài bằng một lớp con của SASRecF (thêm text qua 1 lớp
  linear), dùng cấu hình SASRecF đã chọn, không tune riêng.
- **Độ dài chuỗi 10:** thiết kế chỉ yêu cầu cặp SASRec; Table 4 có thêm cặp GRU
  (chạy để chốt cấu hình cho pipeline).
- **Latency của SASRec và GRU4Rec ở L = 50** đo trên model khởi tạo mới (checkpoint
  S3 không còn); latency chỉ phụ thuộc kiến trúc. Caption Table 4 đã ghi.
- **Phần cứng:** mọi run dùng cho paper chạy trên RTX 5090 + i9-12900K (2 instance
  thuê cùng cấu hình; máy mới tái lập SASRec của S3 đúng 6 chữ số thập phân).

## 7. Hạn chế (cho mục Limitations / Threats to validity)

- Leave-one-out có rò rỉ theo thời gian toàn cục (Ji et al., 2023).
- 3 seed; std nhỏ (thường ≤ 0,0005) nhưng không đủ cho khoảng tin cậy chặt.
- 2 dataset cùng nguồn Amazon, cùng cỡ catalog (~25K item); chưa kiểm tra dataset
  dày hơn hay lĩnh vực khác.
- Lưới tuning nhỏ (2 cấu hình/model) và cố định cho mọi model: công bằng nhưng
  không phải hiệu năng tốt nhất của từng model.
- Ablation chỉ trên Scientific, backbone SASRec.
- Encoder text đóng băng, một model (MiniLM); chưa thử fine-tune hay encoder khác.
- Phân tích cổng là trung bình theo chiều; chưa có phân tích đóng góp theo độ lớn.

## 8. Trạng thái paper (cập nhật 2026-11-14)

- **Fig. 1 (kiến trúc AGF)**: đã vẽ — `paper/fig1_agf.{pdf,png}`. Fig. 2–3 bản
  tiếng Việt sinh bởi `paper/make_figs_vi.py`.
- **Related Work**: đã phân biệt AGF với TASIF (TASIF dùng thuộc tính để dẫn
  dắt attention, "guide-not-mix"; AGF trộn thuộc tính vào biểu diễn item và
  dùng ở cả đầu vào lẫn lớp scoring). Còn ghi trong Hạn chế: chưa rà soát đầy
  đủ side-information fusion 2024–2026.
- **Trích dẫn**: đã kiểm tra lại 2026-11-14 — TASIF đã được WSDM 2026 nhận;
  Betello et al. là IEEE Access vol. 13 (2025); thêm số trang DIF-SR, RecBole.
- **Hội nghị**: SSRC-II'2026, template IEEEtran, tiếng Việt, tối đa 6 trang
  (bản hiện tại 6 trang). Hạn nộp 15/11/2026, sau khi TS. Bùi Thanh Hùng duyệt.
