"""Ablation "SASRecF + text" (thiết kế mục 6): SASRecF của RecBole 1.2.1 cộng thêm
text embedding của item qua một lớp linear (384 → d), ghép vào bảng thuộc tính
trước concat_layer. Mọi thứ khác giữ nguyên SASRecF (trộn ở đầu vào, chấm điểm
bằng bảng ID). `use_text: false` cho lại đúng SASRecF.

Text đọc giống AGF (`recbole_agf.load_text_table`): text_emb.npy căn theo
dataset.field2id_token['item_id'], hàng 0 = [PAD] = 0; buffer không lưu checkpoint.
"""
from __future__ import annotations

import torch
from recbole.model.sequential_recommender import SASRecF
from torch import nn

from expkit.models.recbole_agf import load_text_table


class SASRecFText(SASRecF):
    def __init__(self, config, dataset):
        SASRecF.__init__(self, config, dataset)
        self.use_text = bool(config["use_text"]) if config["use_text"] is not None else True
        if not self.use_text:
            return
        id2token = list(dataset.field2id_token[dataset.iid_field])
        text = torch.as_tensor(load_text_table(config["data_path"], id2token))
        self.register_buffer("text_table", text, persistent=False)
        self.text_proj = nn.Linear(text.shape[1], self.hidden_size)
        # thêm 1 "trường" thuộc tính: concat_layer nhận (1 + số trường + 1) × d
        self.concat_layer = nn.Linear(self.hidden_size * (2 + self.num_feature_field), self.hidden_size)
        self._init_weights(self.text_proj)
        self._init_weights(self.concat_layer)

    def forward(self, item_seq, item_seq_len):
        if not self.use_text:
            return SASRecF.forward(self, item_seq, item_seq_len)
        item_emb = self.item_embedding(item_seq)
        position_ids = torch.arange(item_seq.size(1), dtype=torch.long, device=item_seq.device)
        position_ids = position_ids.unsqueeze(0).expand_as(item_seq)
        position_embedding = self.position_embedding(position_ids)

        sparse_embedding, dense_embedding = self.feature_embed_layer(None, item_seq)
        sparse_embedding = sparse_embedding["item"]
        dense_embedding = dense_embedding["item"]
        feature_table = []
        if sparse_embedding is not None:
            feature_table.append(sparse_embedding)
        if dense_embedding is not None:
            feature_table.append(dense_embedding)
        feature_table.append(self.text_proj(self.text_table[item_seq]).unsqueeze(-2))  # [B, L, 1, d]
        feature_table = torch.cat(feature_table, dim=-2)
        table_shape = feature_table.shape
        feat_num, embedding_size = table_shape[-2], table_shape[-1]
        feature_emb = feature_table.view(table_shape[:-2] + (feat_num * embedding_size,))
        input_concat = torch.cat((item_emb, feature_emb), -1)

        input_emb = self.concat_layer(input_concat)
        input_emb = input_emb + position_embedding
        input_emb = self.LayerNorm(input_emb)
        input_emb = self.dropout(input_emb)

        extended_attention_mask = self.get_attention_mask(item_seq)
        trm_output = self.trm_encoder(input_emb, extended_attention_mask, output_all_encoded_layers=True)
        output = trm_output[-1]
        return self.gather_indexes(output, item_seq_len - 1)
