# Chọn phương pháp bàn giao (S6)

Sinh bởi `python -m expkit.analysis.select_method` (commit `87724b7`). Mọi lựa chọn chỉ dựa trên NDCG@10 **validation** (trung bình 3 seed); không đọc metric test.

## Điểm theo quy tắc 1

| Model | Điểm (chuẩn hoá theo SASRec, TB 2 dataset) | Scientific | Games | cfg | Tham số | Thuần torch |
|---|---|---|---|---|---|---|
| AGF-SASRec | 1.1998 ± 0.0076 | 1.3111 | 1.0885 | d0.2 / d0.2 | 1.87M | có |
| AGF-GRU4Rec | 1.1920 ± 0.0086 | 1.2950 | 1.0891 | d0.2 / d0.2 | 1.79M | có |
| FDSA | 1.1483 ± 0.0099 | 1.2174 | 1.0792 | d0.5 / d0.5 | 1.93M | — |
| SASRecF | 1.0955 ± 0.0060 | 1.1428 | 1.0482 | d0.2 / d0.5 | 1.83M | — |
| DIFSR | 1.0317 ± 0.0022 | 1.0450 | 1.0184 | d0.5 / d0.5 | 1.95M | — |
| SASRec | 1.0000 ± 0.0037 | 1.0000 | 1.0000 | d0.2 / d0.5 | 1.75M | — |
| GRU4RecF | 0.9877 ± 0.0112 | 1.0049 | 0.9705 | d0.2 / d0.2 | 1.79M | — |
| GRU4Rec | 0.9133 ± 0.0021 | 0.8617 | 0.9650 | d0.5 / d0.5 | 1.68M | — |
| BPR | 0.7548 ± 0.0066 | 0.7747 | 0.7349 | lr5e-4 / lr5e-4 | 6.31M | — |
| BERT4Rec | 0.7519 ± 0.0056 | 0.6718 | 0.8319 | d0.2 / d0.2 | 1.78M | — |
| Pop | 0.3113 ± 0.0000 | 0.3879 | 0.2347 | default / default | 0.00M | — |

## Quyết định

- Quy tắc 2 (train lại bằng PyTorch thuần): còn AGF-SASRec, AGF-GRU4Rec.
- Latency p95 (L = 50, CPU): AGF-SASRec 0.63 ms, AGF-GRU4Rec 0.66 ms — đều ≤ 50 ms.
- Quy tắc 1: điểm cao nhất AGF-SASRec = 1.1998 ± 0.0076.
- Quy tắc 3: AGF-GRU4Rec = 1.1920 ± 0.0086, chênh 0.0078 < 1 std của hiệu (0.0115); tham số 1.79M so với 1.87M.
- → Chọn **AGF-GRU4Rec**.

## Độ dài chuỗi (quy tắc 4)

- scientific, valid NDCG@10: L = 50 0.03214 ± 0.00034, L = 10 0.03207 ± 0.00036; chênh +0.00007, 1 std của hiệu = 0.00050 → chọn **L = 10**.
- Thời gian train TB (RTX 5090, 2 run/GPU): L = 50 5.5 phút, L = 10 2.5 phút; best epoch 9.3 / 10.0.
- Latency CPU (12th Gen Intel(R) Core(TM) i9-12900K, 1 luồng): L = 50: p50 0.64 ms, p95 0.66 ms, L = 10: p50 0.30 ms, p95 0.32 ms

## Cấu hình đã chốt

`configs/handoff/method_config.yaml`:

```yaml
model: AGF-GRU4Rec
method:
  backbone: gru4rec
  d: 64
  max_len: 10
  dropout: 0.2
  fusion: gate
  output_fusion: true
  use_popularity: true
  use_text: true
  lr: 0.001
  weight_decay: 0.0
  batch_size: 2048
  epochs: 200
  patience: 10
  gru_layers: 1
```

## Kiểm chứng gói bàn giao (môi trường không có RecBole)

- Tái tạo trên scientific, seed [2023, 2024, 2025]: valid NDCG@10 thuần torch 0.03232 ± 0.00038 so với RecBole `AGF-GRU4Rec/d0.2+len10` 0.03207 ± 0.00036; dải ± 2 std [0.03134, 0.03279] → **đạt**.
- Nhất quán train/serve: max |điểm từ item_table.npy − điểm trực tiếp| = 0.00e+00 (< 1e-5) → **đạt**.
- Thời gian train thuần torch: 0.4, 0.4, 0.4 phút/seed (NVIDIA GeForce RTX 5090); best epoch [9, 9, 10].
