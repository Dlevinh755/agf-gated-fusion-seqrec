"""AGF — Adaptive Gated Fusion: biểu diễn item trộn ID với thuộc tính + text.

PyTorch thuần, KHÔNG import RecBole (file này được chép sang `libs/` của
pipeline). Công thức (docs/02-mo-hinh-de-xuat.md):

    f_i = LayerNorm( W_f [ meanpool(E_cat[categories_i]) ; E_store[store_i] ;
                           E_price[price_i] ; W_t · text_i ] )
    π_i = log(1+n_i) / log(1+max_j n_j)          (n_i: tần suất trong TRAIN)
    g_i = σ( W_g [ e_i^id ; f_i ; π_i ] + b_g )
    h_i = g_i ⊙ e_i^id + (1 − g_i) ⊙ f_i

Cờ:
    fusion          "gate" (mặc định) | "sum" (h = e + f) | "id_only" (h = e, không dùng f)
    use_popularity  bỏ π khỏi đầu vào cổng khi False
    use_text        bỏ nhánh text khi False
`output_fusion` (chấm điểm bằng H hay bằng bảng ID) nằm ở wrapper vì nó thuộc
lớp đầu ra của backbone, không thuộc biểu diễn item.

Item lạnh (n_i = 0, chưa có trong train): e^id = 0, π = 0 → h tính từ thuộc tính
(truyền `known=False`). Hàng 0 của mọi bảng là padding và bằng 0.
"""
from __future__ import annotations

import math

import torch
from torch import nn

FUSIONS = ("gate", "sum", "id_only")


def popularity_signal(counts: torch.Tensor) -> torch.Tensor:
    """π = log(1+n) / log(1+max n) ∈ [0, 1]; `counts` đếm trên TRAIN."""
    counts = torch.as_tensor(counts, dtype=torch.float32).clamp(min=0)
    top = float(counts.max()) if counts.numel() else 0.0
    if top <= 0:
        return torch.zeros_like(counts)
    return torch.log1p(counts) / math.log1p(top)


class AGFItemEncoder(nn.Module):
    """Tính h (và g) cho một tập item từ ID + thuộc tính.

    Args:
        n_items: số hàng của bảng ID (hàng 0 = padding).
        d: kích thước biểu diễn.
        n_categories, n_stores, n_prices: kích thước từ điển (token 0 = padding).
        text_dim: kích thước text embedding đầu vào (encoder text đóng băng).
    """

    def __init__(self, n_items: int, d: int, n_categories: int, n_stores: int, n_prices: int,
                 text_dim: int = 384, fusion: str = "gate", use_popularity: bool = True,
                 use_text: bool = True, init_std: float = 0.02, layer_norm_eps: float = 1e-12):
        super().__init__()
        if fusion not in FUSIONS:
            raise ValueError(f"fusion phải thuộc {FUSIONS}, nhận '{fusion}'")
        self.d, self.fusion = d, fusion
        self.use_popularity, self.use_text = bool(use_popularity), bool(use_text)
        self.init_std = init_std

        self.id_emb = nn.Embedding(n_items, d, padding_idx=0)
        if fusion != "id_only":
            self.cat_emb = nn.Embedding(n_categories, d, padding_idx=0)
            self.store_emb = nn.Embedding(n_stores, d, padding_idx=0)
            self.price_emb = nn.Embedding(n_prices, d, padding_idx=0)
            self.text_proj = nn.Linear(text_dim, d) if self.use_text else None
            n_parts = 4 if self.use_text else 3
            self.feat_proj = nn.Linear(n_parts * d, d)
            self.feat_norm = nn.LayerNorm(d, eps=layer_norm_eps)
            if fusion == "gate":
                self.gate = nn.Linear(2 * d + (1 if self.use_popularity else 0), d)
        self.reset_parameters()

    # ------------------------------------------------------------ khởi tạo
    def reset_parameters(self) -> None:
        """Embedding/Linear ~ N(0, init_std), bias = 0 (nên b_g = 0, g ≈ 0,5 lúc đầu),
        LayerNorm = (1, 0), hàng padding = 0."""
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=self.init_std)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)
            if isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        self.zero_padding_rows()

    @torch.no_grad()
    def zero_padding_rows(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Embedding) and m.padding_idx is not None:
                m.weight[m.padding_idx].zero_()

    # ------------------------------------------------------------ thành phần
    def id_embeddings(self, item_ids: torch.Tensor, known: torch.Tensor | None = None) -> torch.Tensor:
        """e^id; bằng 0 với item lạnh (`known` False)."""
        e = self.id_emb(item_ids)
        if known is not None:
            e = e * known.to(e.dtype).unsqueeze(-1)
        return e

    def features(self, categories: torch.Tensor, store: torch.Tensor, price: torch.Tensor,
                 text: torch.Tensor | None = None) -> torch.Tensor:
        """f. `categories` [N, L] token (0 = padding) → mean-pool trên token khác 0."""
        if self.fusion == "id_only":
            raise RuntimeError("fusion=id_only không dùng thuộc tính")
        mask = (categories != 0).unsqueeze(-1).to(self.cat_emb.weight.dtype)
        cat = (self.cat_emb(categories) * mask).sum(-2) / mask.sum(-2).clamp(min=1.0)
        parts = [cat, self.store_emb(store), self.price_emb(price)]
        if self.use_text:
            if text is None:
                raise ValueError("use_text=True nhưng không có text")
            parts.append(self.text_proj(text))
        return self.feat_norm(self.feat_proj(torch.cat(parts, dim=-1)))

    def gate_values(self, e_id: torch.Tensor, f: torch.Tensor,
                    popularity: torch.Tensor | None = None) -> torch.Tensor:
        """g = σ(W_g [e ; f ; π] + b_g) ∈ (0,1)^d."""
        parts = [e_id, f]
        if self.use_popularity:
            if popularity is None:
                raise ValueError("use_popularity=True nhưng không có popularity")
            parts.append(popularity.to(e_id.dtype).unsqueeze(-1))
        return torch.sigmoid(self.gate(torch.cat(parts, dim=-1)))

    # ------------------------------------------------------------ h
    def forward(self, item_ids: torch.Tensor, categories: torch.Tensor | None = None,
                store: torch.Tensor | None = None, price: torch.Tensor | None = None,
                text: torch.Tensor | None = None, popularity: torch.Tensor | None = None,
                known: torch.Tensor | None = None, return_gate: bool = False):
        """h cho các item `item_ids` (các tensor thuộc tính cùng số hàng với item_ids).

        Item lạnh: `known=False` (e^id = 0) và `popularity=0`. Với item hoàn toàn
        mới ở lúc phục vụ, truyền item_ids bất kỳ hợp lệ kèm known=False.
        Trả về h, hoặc (h, g) nếu return_gate (g = None khi fusion != gate).
        """
        if self.fusion == "id_only":
            h = self.id_embeddings(item_ids, known)
            return (h, None) if return_gate else h
        e = self.id_embeddings(item_ids, known)
        if popularity is not None and known is not None:
            popularity = popularity * known.to(popularity.dtype)
        f = self.features(categories, store, price, text)
        if self.fusion == "sum":
            h, g = e + f, None
        else:
            g = self.gate_values(e, f, popularity)
            h = g * e + (1.0 - g) * f
        return (h, g) if return_gate else h
