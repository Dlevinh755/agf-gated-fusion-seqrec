"""Wrapper RecBole cho AGF: AGF-SASRec và AGF-GRU4Rec.

Kế thừa SASRec / GRU4Rec của RecBole 1.2.1 để giữ nguyên backbone (cùng lớp,
cùng khởi tạo), chỉ thay bảng embedding ID của item bằng H = AGF(item) — dùng
chung cho chuỗi đầu vào và (nếu `output_fusion`) lớp chấm điểm đầu ra.

Đọc từ dataset/thư mục dữ liệu (config["data_path"] = data/processed/<ds>):
    thuộc tính  dataset.get_item_feature()[categories | store | price_bucket], hàng = ID nội bộ
    text        text_emb.npy + text_emb_index.json, căn theo dataset.field2id_token['item_id']
                (hàng 0 = [PAD] → 0)
    π, known    item_popularity.json (đếm trên TRAIN, do prepare.py sinh); known = n > 0

Cờ config: fusion (gate | sum | id_only), output_fusion, use_popularity, use_text.
Thuộc tính, text, π là buffer không lưu trong checkpoint (dựng lại từ dataset).
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch
from recbole.model.sequential_recommender import GRU4Rec, SASRec
from torch import nn
from torch.nn.init import xavier_normal_

from expkit.models.agf_core import AGFItemEncoder, popularity_signal

ATTRIBUTES = ("categories", "store", "price_bucket")


def _flag(config, key, default):
    value = config[key]
    return default if value is None else value


def load_text_table(data_dir: str, id2token) -> np.ndarray:
    """Ma trận text [n_items, dim] căn theo ID nội bộ; hàng 0 ([PAD]) = 0."""
    emb = np.load(os.path.join(data_dir, "text_emb.npy"))
    with open(os.path.join(data_dir, "text_emb_index.json"), encoding="utf-8") as f:
        index = {tok: row for row, tok in enumerate(json.load(f))}
    if len(index) != emb.shape[0]:
        raise ValueError(f"text_emb.npy có {emb.shape[0]} hàng, index có {len(index)} item")
    out = np.zeros((len(id2token), emb.shape[1]), dtype=np.float32)
    missing = [tok for tok in id2token[1:] if tok not in index]
    if missing:
        raise KeyError(f"{len(missing)} item không có text embedding, vd {missing[:5]}")
    rows = np.fromiter((index[tok] for tok in id2token[1:]), dtype=np.int64, count=len(id2token) - 1)
    out[1:] = emb[rows]
    return out


def load_train_counts(data_dir: str, id2token) -> np.ndarray:
    """Số lần xuất hiện trong TRAIN theo ID nội bộ; item không có trong file = 0."""
    with open(os.path.join(data_dir, "item_popularity.json"), encoding="utf-8") as f:
        pop = json.load(f)
    counts = np.array([0] + [int(pop.get(tok, 0)) for tok in id2token[1:]], dtype=np.int64)
    return counts


class _AGFMixin:
    """Phần chung: dựng AGFItemEncoder + buffer thuộc tính, tính bảng H."""

    def _build_agf(self, config, dataset, d: int, layer_norm_eps: float = 1e-12,
                   init_std: float = 0.02) -> None:
        if config["loss_type"] != "CE":
            raise NotImplementedError("AGF chỉ hỗ trợ loss_type=CE (thiết kế mục 5)")
        self.fusion = _flag(config, "fusion", "gate")
        self.output_fusion = bool(_flag(config, "output_fusion", True))
        use_popularity = bool(_flag(config, "use_popularity", True))
        use_text = bool(_flag(config, "use_text", True))

        iid = dataset.iid_field
        id2token = list(dataset.field2id_token[iid])
        assert len(id2token) == self.n_items and id2token[0] == "[PAD]", (len(id2token), id2token[:1])
        data_dir = config["data_path"]

        counts = load_train_counts(data_dir, id2token)
        self.register_buffer("train_counts", torch.as_tensor(counts), persistent=False)
        self.register_buffer("popularity", popularity_signal(counts), persistent=False)
        known = torch.as_tensor(counts > 0)
        known[0] = False  # hàng padding
        self.register_buffer("known", known, persistent=False)

        text_dim = 384
        if self.fusion != "id_only":
            feat = dataset.get_item_feature()
            if not torch.equal(feat[iid].cpu(), torch.arange(self.n_items)):
                raise AssertionError("item_feat phải xếp theo ID nội bộ 0..n_items-1")
            cats = feat[ATTRIBUTES[0]].long()
            if cats.dim() == 1:
                cats = cats.unsqueeze(-1)
            self.register_buffer("attr_categories", cats, persistent=False)
            self.register_buffer("attr_store", feat[ATTRIBUTES[1]].long(), persistent=False)
            self.register_buffer("attr_price", feat[ATTRIBUTES[2]].long(), persistent=False)
            if use_text:
                text = torch.as_tensor(load_text_table(data_dir, id2token))
                text_dim = text.shape[1]
                self.register_buffer("text_table", text, persistent=False)
            vocab = [dataset.num(a) for a in ATTRIBUTES]
        else:
            vocab = [1, 1, 1]

        self.agf = AGFItemEncoder(
            self.n_items, d, *vocab, text_dim=text_dim, fusion=self.fusion,
            use_popularity=use_popularity, use_text=use_text, init_std=init_std,
            layer_norm_eps=layer_norm_eps,
        )
        self.loss_fct = nn.CrossEntropyLoss()

    # ------------------------------------------------------------ bảng item
    def _encode_all(self, return_gate: bool = False):
        ids = torch.arange(self.n_items, device=self.known.device)
        if self.fusion == "id_only":
            out = self.agf(ids, return_gate=return_gate)
        else:
            out = self.agf(
                ids, self.attr_categories, self.attr_store, self.attr_price,
                text=getattr(self, "text_table", None), popularity=self.popularity,
                known=self.known, return_gate=return_gate,
            )
        h, g = out if return_gate else (out, None)
        pad = torch.ones_like(h[:, :1])
        pad[0] = 0.0
        h = h * pad  # hàng [PAD] = 0
        return (h, g) if return_gate else h

    def item_tables(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(H_in, H_out): H_in cho chuỗi đầu vào; H_out cho lớp chấm điểm.
        output_fusion=False → H_out là bảng ID (e^id, item lạnh và [PAD] = 0)."""
        h = self._encode_all()
        if self.output_fusion or self.fusion == "id_only":
            return h, h
        ids = torch.arange(self.n_items, device=h.device)
        return h, self.agf.id_embeddings(ids, self.known)  # known[0] = False → [PAD] = 0

    @torch.no_grad()
    def gate_table(self) -> torch.Tensor | None:
        """g của mọi item [n_items, d] (None nếu fusion != gate) — cho phân tích S5."""
        return self._encode_all(return_gate=True)[1]

    # ------------------------------------------------------------ RecBole API
    def calculate_loss(self, interaction):
        h_in, h_out = self.item_tables()
        seq_output = self._seq_output(interaction[self.ITEM_SEQ], interaction[self.ITEM_SEQ_LEN], h_in)
        logits = torch.matmul(seq_output, h_out.transpose(0, 1))
        return self.loss_fct(logits, interaction[self.POS_ITEM_ID])

    def predict(self, interaction):
        h_in, h_out = self.item_tables()
        seq_output = self._seq_output(interaction[self.ITEM_SEQ], interaction[self.ITEM_SEQ_LEN], h_in)
        return torch.mul(seq_output, h_out[interaction[self.ITEM_ID]]).sum(dim=1)

    def full_sort_predict(self, interaction):
        h_in, h_out = self.item_tables()
        seq_output = self._seq_output(interaction[self.ITEM_SEQ], interaction[self.ITEM_SEQ_LEN], h_in)
        return torch.matmul(seq_output, h_out.transpose(0, 1))

    def forward(self, item_seq, item_seq_len):
        return self._seq_output(item_seq, item_seq_len, self.item_tables()[0])


class AGFSASRec(_AGFMixin, SASRec):
    """AGF-SASRec: backbone SASRec (2 lớp, 2 head) của RecBole."""

    def __init__(self, config, dataset):
        SASRec.__init__(self, config, dataset)
        del self.item_embedding  # thay bằng self.agf.id_emb
        self._build_agf(config, dataset, d=self.hidden_size, layer_norm_eps=self.layer_norm_eps,
                        init_std=self.initializer_range)

    def _seq_output(self, item_seq, item_seq_len, h_in):
        """Giống SASRec.forward, chỉ thay item_embedding(item_seq) bằng H[item_seq]."""
        position_ids = torch.arange(item_seq.size(1), dtype=torch.long, device=item_seq.device)
        position_ids = position_ids.unsqueeze(0).expand_as(item_seq)
        position_embedding = self.position_embedding(position_ids)
        input_emb = h_in[item_seq] + position_embedding
        input_emb = self.LayerNorm(input_emb)
        input_emb = self.dropout(input_emb)
        extended_attention_mask = self.get_attention_mask(item_seq)
        trm_output = self.trm_encoder(input_emb, extended_attention_mask, output_all_encoded_layers=True)
        output = trm_output[-1]
        return self.gather_indexes(output, item_seq_len - 1)


class AGFGRU4Rec(_AGFMixin, GRU4Rec):
    """AGF-GRU4Rec: backbone GRU4Rec (1 lớp) của RecBole."""

    def __init__(self, config, dataset):
        GRU4Rec.__init__(self, config, dataset)
        del self.item_embedding
        self._build_agf(config, dataset, d=self.embedding_size)
        # GRU4Rec khởi tạo embedding ID bằng xavier_normal_ — giữ như backbone gốc
        xavier_normal_(self.agf.id_emb.weight)
        self.agf.zero_padding_rows()

    def _seq_output(self, item_seq, item_seq_len, h_in):
        """Giống GRU4Rec.forward, chỉ thay item_embedding(item_seq) bằng H[item_seq]."""
        item_seq_emb_dropout = self.emb_dropout(h_in[item_seq])
        gru_output, _ = self.gru_layers(item_seq_emb_dropout)
        gru_output = self.dense(gru_output)
        return self.gather_indexes(gru_output, item_seq_len - 1)
