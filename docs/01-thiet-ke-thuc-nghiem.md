# Thiết kế thực nghiệm

> v2.0 — 2026-11-03, bản tối giản, chốt trước khi có bất kỳ kết quả nào. Mọi
> thay đổi sau thời điểm này ghi vào `docs/05-nhat-ky-thay-doi.md` theo dạng
> `ngày | thay đổi | lý do`.

Tên làm việc của paper: *When Do Item Attributes Help Sequential
Recommendation? A Controlled Study and a Lightweight Gated Fusion Module.*

## 1. Mục tiêu và đóng góp

Pipeline hiện tại dùng GRU4Rec chỉ dựa trên ID, nên không có thông tin gì về
item hiếm hoặc item mới. Thực nghiệm này nhằm ba mục tiêu:

1. **Benchmark có kiểm soát** các model tuần tự chỉ dùng ID và các model có
   dùng thuộc tính item trên Amazon Reviews 2023, với cùng giao thức, cùng
   ngân sách tuning, nhiều seed và có kiểm định thống kê.
2. **AGF**: module trộn ID với thuộc tính bằng một cổng có nhận tín hiệu độ phổ
   biến của item. Biểu diễn đã trộn được dùng ở **cả đầu vào lẫn lớp chấm điểm
   đầu ra**. Đây là điểm khác SASRecF và FDSA: hai model này chỉ trộn ở đầu
   vào, còn lúc chấm điểm vẫn dùng ID (đã kiểm tra trong mã nguồn RecBole).
3. **Phân tích** lợi ích theo độ phổ biến của item, rồi **chọn model** đưa vào
   pipeline.

## 2. Câu hỏi nghiên cứu

| RQ | Câu hỏi | Giả thuyết |
|---|---|---|
| RQ1 | Các model xếp hạng thế nào dưới giao thức thống nhất? | SASRec là baseline chỉ-ID mạnh nhất; model có thuộc tính hơn nhưng không đều giữa các dataset |
| RQ2 | AGF có vượt backbone và các baseline có thuộc tính không? | AGF-SASRec vượt SASRec và SASRecF/FDSA có ý nghĩa thống kê trên ít nhất 1 dataset |
| RQ3 | Thành phần nào của AGF quan trọng? | Trộn ở đầu ra và text đóng góp nhiều nhất |
| RQ4 | Lợi ích đến từ đâu? | Lợi ích tập trung ở item hiếm; cổng nghiêng về ID khi item càng phổ biến |

## 3. Dữ liệu

### 3.1 Dataset

Dùng Amazon Reviews 2023, bản **5-core** chính thức (số liệu từ trang dataset,
đã đối chiếu 2026-11-03):

| Tên ngắn | Category | #User | #Item | #Interaction |
|---|---|---|---|---|
| `scientific` (nhỏ) | Industrial_and_Scientific | 51,0K | 25,8K | 412,9K |
| `games` (vừa) | Video_Games | 94,8K | 25,6K | 814,6K |

Hai bộ có số item gần bằng nhau nhưng độ dày dữ liệu chênh nhau khoảng 2 lần,
nên so sánh được ảnh hưởng của độ thưa mà không bị lẫn kích thước catalog.
Cả hai đều đủ nhỏ để chạy full softmax trên GPU Kaggle. Nếu metadata của
Scientific quá thưa thì thay bằng `Musical_Instruments` (57,4K / 24,6K /
511,8K).

Nguồn: interaction lấy từ file 5-core `rating_only` (`user_id, parent_asin,
rating, timestamp`, timestamp tính bằng ms). Metadata lấy từ
`meta_<Category>.jsonl.gz`. Link tải ở https://amazon-reviews-2023.github.io/
hoặc Hugging Face `McAuley-Lab/Amazon-Reviews-2023`.

### 3.2 Tiền xử lý (áp dụng chung cho mọi model)

1. Bỏ các cặp `(user, item)` trùng, giữ lần tương tác sớm nhất.
2. Lọc lại 5-core lặp cho tới khi hội tụ.
3. Sắp xếp theo `(user, timestamp, thứ tự dòng gốc)`.
4. Coi mọi review là tương tác ngầm, bỏ rating.
5. Xuất file atomic của RecBole (`.inter`, `.item`) và `stats.json`. File
   `stats.json` là Table 1 của paper.

### 3.3 Thuộc tính item

| Thuộc tính | Nguồn | Mã hóa |
|---|---|---|
| `categories` | `categories` (lấy tối đa 3 cấp, rỗng thì dùng `main_category`) | `token_seq`; token xuất hiện dưới 5 lần → `[UNK]` |
| `store` | `store` | `token`; store có dưới 5 item → `[UNK]`; thiếu → `[MISSING]` |
| `price_bucket` | `price` | 10 bucket theo quantile của dataset; thiếu → `[MISSING]` |
| text | `title` + categories | `all-MiniLM-L6-v2` (384 chiều, đóng băng, chuẩn hóa L2), lưu `text_emb.npy`. Chỉ AGF dùng |

**Cấm dùng** `average_rating`, `rating_number`, `bought_together`. Các trường
này là thống kê trên toàn bộ lịch sử, gồm cả tương tác ở tập test, nên gây rò
rỉ. Độ phổ biến dùng trong AGF chỉ đếm trên phần train. Phải báo cáo tỉ lệ
thiếu của từng thuộc tính trong Table 1.

### 3.4 Chia dữ liệu

Leave-one-out theo thời gian: item cuối của mỗi user vào test, item kế cuối
vào validation, phần còn lại vào train. Độ dài chuỗi đầu vào tối đa là 50.
Hạn chế cần ghi trong paper: leave-one-out có rò rỉ theo thời gian toàn cục
(Ji et al., 2023).

## 4. Các model so sánh

Tất cả chạy trên RecBole 1.2.1.

| Nhóm | Model |
|---|---|
| Không tuần tự | Pop, BPR |
| Tuần tự, chỉ dùng ID | GRU4Rec, SASRec, BERT4Rec |
| Tuần tự, có thuộc tính | GRU4RecF, SASRecF, FDSA, DIF-SR* |
| Đề xuất | AGF-GRU4Rec, AGF-SASRec |

\*DIF-SR không có sẵn trong RecBole, phải port từ `AIM-SE/DIF-SR` (code gốc
cũng viết trên RecBole). Nếu không port được trong 1 ngày thì bỏ và ghi lý do
trong paper.

Các model có thuộc tính đều dùng chung `categories, store, price_bucket`. AGF
dùng thêm text, nên ablation có thêm dòng *SASRecF + text* để tách riêng phần
đóng góp của text.

Đã bỏ khỏi kế hoạch: Caser, NARM (trùng vai trò với GRU4Rec/SASRec) và S3-Rec
(cần pre-train, rất tốn GPU, đã có FDSA và DIF-SR đại diện cho nhóm có thuộc
tính).

## 5. Giao thức

| Hạng mục | Thiết lập |
|---|---|
| Loss | Cross-entropy trên toàn bộ item (BPR dùng loss BPR) |
| Optimizer | Adam, lr = 1e-3, weight_decay = 0 |
| Embedding | 64 cho mọi model |
| Tham số kiến trúc | Theo tác giả gốc: Transformer 2 lớp, 2 head; GRU 1 lớp; BERT4Rec mask 0,2 |
| Batch | 2048 cho train; giảm một nửa nếu OOM và ghi lại |
| Early stopping | Theo NDCG@10 validation, patience 10 (BERT4Rec: 20), tối đa 200 epoch (BERT4Rec: 300) |
| **Tuning** | 2 cấu hình mỗi model: dropout ∈ {0,2; 0,5} (BPR: lr ∈ {1e-3, 5e-4}); chọn trên validation với seed 2023 |
| **Seed** | 2023, 2024, 2025; báo cáo mean ± std |
| Đánh giá | Full ranking trên toàn bộ item, Recall và NDCG @10, @20. **Metric chính: NDCG@10** |
| Kiểm định | Wilcoxon signed-rank trên NDCG@10 theo từng user (lấy trung bình qua 3 seed), hiệu chỉnh Holm, α = 0,05. So sánh: AGF-X với X, và AGF-SASRec với baseline mạnh nhất còn lại |

Hai quy tắc bắt buộc:
- Mọi lựa chọn (cấu hình, epoch, model để triển khai) **chỉ dựa trên
  validation**.
- AGF dùng **đúng lưới tuning như baseline**, không có cấu hình riêng.

## 6. Ablation và phân tích

**Ablation (RQ3):** chạy trên `scientific`, backbone SASRec, dùng cấu hình tốt
nhất của AGF-SASRec, 3 seed.

| Biến thể | Thay đổi |
|---|---|
| AGF đầy đủ | Dùng lại run chính |
| − output fusion | Lớp đầu ra chấm điểm bằng ID như SASRecF |
| − gate | `h = e_id + f` |
| − popularity | Bỏ tín hiệu độ phổ biến khỏi cổng |
| − text | Bỏ text embedding |
| − thuộc tính (`fusion=id_only`) | `h = e_id`; tương đương SASRec trong wrapper AGF (thêm 2026-11-05) |
| SASRecF + text | Thêm text vào SASRecF qua một lớp linear |

**Phân tích (RQ4):** không cần train thêm, tính từ file kết quả theo user.
- NDCG@10 theo 5 nhóm độ phổ biến của item đúng (tính trên train), so sánh
  backbone với AGF.
- Giá trị cổng trung bình theo cùng các nhóm đó.

**Triển khai (cho pipeline):** chạy trên `scientific`, 3 seed.
- Độ dài chuỗi 10 so với 50 cho SASRec và AGF-SASRec. Pipeline hiện chỉ lưu 10
  item nên cần kết quả này.
- Đo số tham số, thời gian train và latency CPU (p50/p95 khi chấm toàn bộ
  item cho 1 user).

## 7. Ngân sách

| Hạng mục | Số run |
|---|---|
| Pop | 2 |
| Tuning: 10 model × 2 cấu hình × 2 dataset | 40 |
| Seed thêm: 10 × 2 × 2 | 40 |
| Ablation: 5 biến thể × 3 seed | 15 |
| Độ dài chuỗi 10: 2 model × 3 seed | 6 |
| **Tổng** | **~100** |

Ước lượng ban đầu khoảng 15 phút/run trên T4, tổng khoảng **25 GPU-giờ**.

**Thời gian thật đo ở S2** (2026-11-04, vast RTX 3060 Laptop 12 GB, 2 run song
song trên cùng GPU, `scientific`, seed 2023):

| Model | Epoch (best / chạy) | Train | Tổng |
|---|---|---|---|
| Pop | 0 / 1 | 0,9 phút | 3,1 phút |
| BPR | 27 / 39 | 14,4 phút | 15,1 phút |
| GRU4Rec | 16 / 28 | 2,0 phút | 2,1 phút |
| SASRec | 5 / 17 | 4,4 phút | 4,6 phút |

Ước lượng lại: run tuần tự trên `scientific` 2–15 phút (BPR chậm nhất vì đánh
giá full-ranking của model không tuần tự trong RecBole chậm); `games` gấp
khoảng 2 lần. Với ~100 run, tổng khoảng **15–20 GPU-giờ**, tức khoảng 8–10 giờ
thực khi chạy 2 run song song. Số này sẽ đo lại khi có model có thuộc tính và
BERT4Rec (S3). Mọi run phải resume được vì phiên Kaggle
tối đa 12 giờ. Nếu thiếu GPU thì bỏ BERT4Rec trước. Không giảm seed hoặc lưới
tuning.

## 8. Đầu ra cho paper

| | Nội dung |
|---|---|
| Table 1 | Thống kê dataset và tỉ lệ thiếu thuộc tính |
| Table 2 | Kết quả chính (mean ± std, kèm % cải thiện và ký hiệu ý nghĩa thống kê †) |
| Table 3 | Ablation |
| Table 4 | Độ dài chuỗi, số tham số, thời gian train, latency |
| Fig. 1 | Kiến trúc AGF |
| Fig. 2 | NDCG@10 theo nhóm độ phổ biến của item |
| Fig. 3 | Giá trị cổng theo nhóm độ phổ biến |

Tất cả bảng và hình sinh bằng script từ `results/`.

## 9. Lịch (khoảng 5 tuần)

| Tuần | Việc |
|---|---|
| 1 | S0–S2: môi trường, dữ liệu, sanity |
| 2 | S3: baseline |
| 3 | S4: AGF |
| 4 | S5: ablation, phân tích, bảng và hình |
| 5 | S6: chọn model; viết paper |

## 10. Rủi ro

| Rủi ro | Xử lý |
|---|---|
| RecBole lỗi với torch hoặc numpy mới | Ghim phiên bản hoặc vá nhẹ trong `compat.py` (xem `CLAUDE.md`) |
| Baseline thấp bất thường (SASRec NDCG@10 < 0,01 hoặc không vượt xa Pop) | Coi là lỗi: kiểm tra lại tiền xử lý, thứ tự thời gian, ánh xạ ID. Mốc tham khảo: SASRec dùng CE trên Amazon Beauty 2014 đạt NDCG@10 ≈ 0,033 |
| AGF không thắng | Không tune thêm riêng cho AGF. Chuyển trọng tâm paper sang benchmark và phân tích khi nào thuộc tính giúp ích |
| Metadata thưa | Vẫn báo cáo tỉ lệ thiếu; đổi sang Musical_Instruments nếu cả categories cũng thưa |

## 11. Tài liệu tham khảo chính

Xem `04-tai-lieu-tham-khao.md`.
