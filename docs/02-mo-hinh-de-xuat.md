# AGF — Adaptive Gated Fusion

AGF thay bảng embedding ID của item bằng một biểu diễn **trộn ID với thuộc
tính**. Biểu diễn này được dùng chung cho cả chuỗi đầu vào lẫn lớp chấm điểm
đầu ra. Backbone có thể là GRU4Rec hoặc SASRec.

## Công thức

```
f_i = LayerNorm( W_f [ meanpool(E_cat[categories_i]) ; E_store[store_i] ;
                       E_price[price_i] ; W_t · text_i ] )        ∈ R^d
π_i = log(1+n_i) / log(1+max_j n_j)          (n_i: tần suất của item trong TRAIN)
g_i = σ( W_g [ e_i^id ; f_i ; π_i ] + b_g )   ∈ (0,1)^d
h_i = g_i ⊙ e_i^id + (1 − g_i) ⊙ f_i

s_u      = Backbone( h_{i_1}, …, h_{i_L} )
score(u,i) = s_u · h_i ,   loss = CrossEntropy trên toàn bộ item
```

Ý tưởng: item phổ biến có embedding ID tốt nên cổng `g` nghiêng về ID; item
hiếm thì nghiêng về thuộc tính. Tín hiệu `π` giúp cổng học quy tắc này trực
tiếp hơn.

## Thiết lập

- `d = 64`. Text có `W_t: 384 → d`, encoder text đóng băng.
- `b_g = 0`, nên lúc khởi tạo `g ≈ 0,5`. Hàng padding của mọi bảng embedding
  bằng 0.
- Dropout tune trên lưới chung, lr = 1e-3, các tham số khác cố định.
- Backbone giống baseline: SASRec 2 lớp, 2 head; GRU4Rec 1 lớp.
- Cờ dùng cho ablation: `output_fusion` (mặc định True), `fusion ∈ {gate,
  sum, id_only}` (`id_only`: `h = e^id`, không dùng `f`; thêm 2026-11-05, xem
  nhật ký), `use_popularity` (mặc định True), `use_text` (mặc định True).

## Chi phí

- Tham số thêm khoảng 1–2M, cùng bậc với bảng ID (25K × 64).
- Lúc phục vụ, `H = [h_1..h_N]` chỉ phụ thuộc item nên **tính trước một lần**.
  Chi phí online khi đó bằng backbone.
- Item mới (chưa có trong train): đặt `e^id = 0`, `π = 0` rồi tính `h` từ
  thuộc tính. Model vẫn chấm điểm được, không phải fallback.

## Quy ước cài đặt

- `agf_core.py`: PyTorch thuần, **không import RecBole**. File này sẽ được chép
  sang `libs/` của pipeline.
- `recbole_agf.py`: wrapper `SequentialRecommender` cho RecBole. Wrapper đọc
  thuộc tính từ dataset và đọc `text_emb.npy`, căn hàng theo
  `dataset.field2id_token['item_id']` (hàng 0 là `[PAD]`).
- Kiểm tra tương đương: với `fusion=id_only`, AGF-SASRec phải cho NDCG@10
  khớp SASRec của RecBole, sai lệch nằm trong std.
