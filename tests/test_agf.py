"""S4 — test AGF trước khi chạy GPU (CLAUDE.md S4).

Phần 1 (chỉ cần torch): agf_core — shape, g ∈ (0,1), item lạnh, id_only/sum,
không import RecBole.
Phần 2 (cần RecBole): wrapper trên dataset giả 200 user — căn hàng text/thuộc
tính với ID nội bộ (20 item ngẫu nhiên), shape, các cờ, id_only khớp
SASRec/GRU4Rec của RecBole, overfit thử 200 user. Có thêm kiểm tra căn hàng trên
dữ liệu thật nếu data/processed/<ds> đã có (bỏ qua nếu chưa).
"""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import expkit.compat  # noqa: F401  (phải import trước recbole)

import numpy as np
import pytest
import torch

from expkit.models import agf_core
from expkit.models.agf_core import AGFItemEncoder, popularity_signal
from expkit.run import train

D = 16


# ================================================================ phần 1: agf_core
def _inputs(n=40, n_cat=9, n_store=6, n_price=4, text_dim=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    cats = torch.randint(1, n_cat, (n, 3), generator=g)
    cats[::3, 2] = 0  # độ dài categories khác nhau
    cats[::5, 1:] = 0
    return dict(
        item_ids=torch.arange(n),
        categories=cats,
        store=torch.randint(1, n_store, (n,), generator=g),
        price=torch.randint(1, n_price, (n,), generator=g),
        text=torch.randn(n, text_dim, generator=g),
        popularity=torch.rand(n, generator=g),
        known=torch.ones(n, dtype=torch.bool),
    )


def _encoder(fusion="gate", use_popularity=True, use_text=True, n=40):
    torch.manual_seed(0)
    return AGFItemEncoder(n, D, 9, 6, 4, text_dim=32, fusion=fusion,
                          use_popularity=use_popularity, use_text=use_text)


@pytest.mark.parametrize("fusion", ["gate", "sum", "id_only"])
@pytest.mark.parametrize("use_popularity", [True, False])
@pytest.mark.parametrize("use_text", [True, False])
def test_core_shapes(fusion, use_popularity, use_text):
    enc = _encoder(fusion, use_popularity, use_text)
    x = _inputs()
    h, g = enc(**x, return_gate=True)
    assert h.shape == (40, D) and torch.isfinite(h).all()
    assert (g is None) == (fusion != "gate")
    if g is not None:
        assert g.shape == (40, D)
    # một tập con item bất kỳ (vd lúc phục vụ) cho cùng kết quả
    sub = {k: v[[3, 7, 11]] for k, v in x.items()}
    torch.testing.assert_close(enc(**sub), h[[3, 7, 11]])


def test_core_gate_in_open_interval_and_init_half():
    enc = _encoder()
    _, g = enc(**_inputs(), return_gate=True)
    assert (g > 0).all() and (g < 1).all()
    assert enc.gate.bias.abs().max() == 0  # b_g = 0
    assert abs(g.mean().item() - 0.5) < 0.05  # g ≈ 0,5 lúc khởi tạo
    # vẫn trong (0,1) sau khi trọng số lớn hơn nhiều
    with torch.no_grad():
        enc.gate.weight.mul_(20)
    _, g = enc(**_inputs(seed=1), return_gate=True)
    assert (g > 0).all() and (g < 1).all()


def test_core_padding_rows_zero():
    enc = _encoder()
    for emb in (enc.id_emb, enc.cat_emb, enc.store_emb, enc.price_emb):
        assert emb.weight[0].abs().max() == 0


def test_core_categories_meanpool_ignores_padding():
    enc = _encoder()
    a = torch.tensor([[3, 0, 0]])
    b = torch.tensor([[3, 3, 0]])
    s, p, t = torch.tensor([1]), torch.tensor([1]), torch.zeros(1, 32)
    torch.testing.assert_close(enc.features(a, s, p, t), enc.features(b, s, p, t))


@pytest.mark.parametrize("fusion", ["gate", "sum"])
def test_core_cold_item_finite_and_from_attributes(fusion):
    enc = _encoder(fusion)
    x = _inputs()
    x["known"][:5] = False
    x["popularity"][:5] = 0.0
    h, g = enc(**x, return_gate=True)
    assert torch.isfinite(h).all()
    f = enc.features(x["categories"], x["store"], x["price"], x["text"])
    expected = (1 - g[:5]) * f[:5] if fusion == "gate" else f[:5]
    torch.testing.assert_close(h[:5], expected)  # e^id = 0
    assert h[:5].abs().sum() > 0
    # π của item lạnh bị ép về 0 kể cả khi truyền khác 0
    x2 = dict(x)
    x2["popularity"] = x["popularity"].clone()
    x2["popularity"][:5] = 0.9
    torch.testing.assert_close(enc(**x2)[:5], h[:5])


def test_core_id_only_and_sum():
    x = _inputs()
    enc = _encoder("id_only")
    torch.testing.assert_close(enc(**x), enc.id_emb(x["item_ids"]))
    assert not hasattr(enc, "cat_emb")  # không có tham số thừa
    enc = _encoder("sum")
    f = enc.features(x["categories"], x["store"], x["price"], x["text"])
    torch.testing.assert_close(enc(**x), enc.id_emb(x["item_ids"]) + f)


def test_core_flags_change_inputs():
    assert _encoder(use_popularity=False).gate.in_features == 2 * D
    assert _encoder().gate.in_features == 2 * D + 1
    assert _encoder(use_text=False).text_proj is None
    assert _encoder(use_text=False).feat_proj.in_features == 3 * D
    with pytest.raises(ValueError):
        _encoder(fusion="concat")


def test_popularity_signal():
    pi = popularity_signal(torch.tensor([0, 1, 9, 99]))
    assert pi[0] == 0 and pi[-1] == pytest.approx(1.0)
    assert ((pi >= 0) & (pi <= 1)).all() and (pi.diff() > 0).all()
    assert popularity_signal(torch.zeros(3)).abs().max() == 0


def test_core_does_not_import_recbole():
    src = Path(agf_core.__file__).read_text(encoding="utf-8")
    modules = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            modules |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    assert modules <= {"__future__", "math", "torch"}, modules
    code = ("import sys; import expkit.models.agf_core; "
            "bad = [m for m in sys.modules if m.split('.')[0] == 'recbole']; "
            "assert not bad, bad")
    subprocess.run([sys.executable, "-c", code], check=True)


# ================================================================ phần 2: wrapper RecBole
N_USERS, N_ITEMS = 200, 60


def _write_fake(root: Path) -> dict:
    """Dataset giả có cấu trúc học được: item kế = (item trước + bước của user) mod 60."""
    rng = np.random.default_rng(0)
    d = root / "fake"
    d.mkdir(parents=True)
    tokens = [f"i{j:02d}" for j in range(N_ITEMS)]
    rows, train_counts = [], {}
    for u in range(N_USERS):
        start, step, length = rng.integers(N_ITEMS), rng.integers(1, 4), rng.integers(8, 13)
        seq = [(start + t * step) % N_ITEMS for t in range(length)]
        for t, j in enumerate(seq):
            rows.append(f"u{u:03d}\t{tokens[j]}\t{1_000_000 + 1000 * u + t}")
            if t < length - 2:  # train = trừ 2 tương tác cuối (valid, test)
                train_counts[tokens[j]] = train_counts.get(tokens[j], 0) + 1
    (d / "fake.inter").write_text("user_id:token\titem_id:token\ttimestamp:float\n" + "\n".join(rows) + "\n",
                                  encoding="utf-8")
    items = []
    for j, tok in enumerate(tokens):
        cats = f"c{j % 7}" if j % 4 == 0 else f"c{j % 7} c{10 + j % 5}"
        store = "[MISSING]" if j == 7 else f"s{j % 4}"
        items.append(f"{tok}\t{cats}\t{store}\tp{j % 3}")
    # thứ tự hàng của .item và text_emb khác thứ tự ID nội bộ của RecBole
    order = rng.permutation(N_ITEMS)
    (d / "fake.item").write_text(
        "item_id:token\tcategories:token_seq\tstore:token\tprice_bucket:token\n"
        + "\n".join(items[k] for k in order) + "\n", encoding="utf-8")
    text_order = [tokens[k] for k in rng.permutation(N_ITEMS)]
    emb = rng.standard_normal((N_ITEMS, 384)).astype(np.float32)
    np.save(d / "text_emb.npy", emb)
    (d / "text_emb_index.json").write_text(json.dumps(text_order), encoding="utf-8")
    train_counts.pop(tokens[5], None)  # một item lạnh (n = 0 trong train)
    (d / "item_popularity.json").write_text(json.dumps(train_counts), encoding="utf-8")
    return {"emb": emb, "text_order": text_order, "items": {t: i.split("\t") for t, i in zip(tokens, items)},
            "counts": train_counts, "cold": tokens[5]}


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    pytest.importorskip("recbole")
    root = tmp_path_factory.mktemp("agf")
    return root, _write_fake(root)


def _build(root: Path, model: str, overrides: dict | None = None, dataset: str = "fake",
           data_root: Path | None = None):
    from recbole.config import Config
    from recbole.data import create_dataset, data_preparation
    from recbole.utils import get_model, init_seed

    conf = train.build_config(dataset, model, "d0.2", 2023, overrides)
    # RecBole chọn device theo gpu_id (rỗng → CPU), không theo use_gpu
    conf.update(data_path=str(data_root or root), use_gpu=False, gpu_id="", checkpoint_dir=str(root / "ckpt"))
    ref = train.resolve_model(model)
    config = Config(model=ref, dataset=dataset, config_dict=conf)
    init_seed(config["seed"], config["reproducibility"])
    ds = create_dataset(config)
    train_data, _, _ = data_preparation(config, ds)
    init_seed(config["seed"], config["reproducibility"])
    cls = ref if not isinstance(ref, str) else get_model(ref)
    return ds, train_data, cls(config, train_data._dataset)


def _batch(train_data):
    return next(iter(train_data))


def test_wrapper_text_and_attributes_aligned(fake):
    root, info = fake
    ds, _, net = _build(root, "AGF-SASRec")
    id2token = ds.field2id_token["item_id"]
    assert id2token[0] == "[PAD]" and net.text_table[0].abs().max() == 0
    rng = np.random.default_rng(1)
    for i in rng.choice(np.arange(1, len(id2token)), size=20, replace=False):
        tok = id2token[i]
        row = info["text_order"].index(tok)
        np.testing.assert_array_equal(net.text_table[i].numpy(), info["emb"][row])
        _, cats, store, price = info["items"][tok]
        assert ds.id2token("store", net.attr_store[i].item()) == store
        assert ds.id2token("price_bucket", net.attr_price[i].item()) == price
        got = [ds.id2token("categories", c.item()) for c in net.attr_categories[i] if c.item() != 0]
        assert got == cats.split(" ")
        assert net.train_counts[i].item() == info["counts"].get(tok, 0)


def test_wrapper_popularity_and_cold(fake):
    root, info = fake
    ds, _, net = _build(root, "AGF-SASRec")
    cold = ds.token2id("item_id", info["cold"])
    assert not net.known[0] and not net.known[cold] and net.known.sum() == N_ITEMS - 1
    assert net.popularity[cold] == 0 and net.popularity.max() == pytest.approx(1.0)
    with torch.no_grad():
        h_in, h_out = net.item_tables()
    assert torch.isfinite(h_in).all() and h_in[cold].abs().sum() > 0  # item lạnh vẫn có h từ thuộc tính
    assert h_in[0].abs().max() == 0  # [PAD]


FLAG_SETS = [
    {},
    {"fusion": "sum"},
    {"output_fusion": False},
    {"use_popularity": False},
    {"use_text": False},
    {"fusion": "id_only"},
]


@pytest.mark.parametrize("model", ["AGF-SASRec", "AGF-GRU4Rec"])
@pytest.mark.parametrize("flags", FLAG_SETS, ids=lambda f: ",".join(f"{k}={v}" for k, v in f.items()) or "full")
def test_wrapper_shapes_and_flags(fake, model, flags):
    root, _ = fake
    _, train_data, net = _build(root, model, flags)
    batch = _batch(train_data)
    n_items = net.n_items
    loss = net.calculate_loss(batch)
    assert loss.dim() == 0 and torch.isfinite(loss)
    loss.backward()
    assert net.agf.id_emb.weight.grad is not None
    net.eval()
    with torch.no_grad():
        scores = net.full_sort_predict(batch)
        assert scores.shape == (len(batch), n_items) and torch.isfinite(scores).all()
        h_in, h_out = net.item_tables()
        assert h_in.shape == h_out.shape == (n_items, 64)
        if flags.get("output_fusion") is False:
            assert not torch.equal(h_in, h_out)
            assert h_out[~net.known].abs().max() == 0  # bảng ID: item lạnh và [PAD] = 0
        else:
            assert torch.equal(h_in, h_out)
        g = net.gate_table()
        if flags.get("fusion", "gate") == "gate":
            assert g.shape == (n_items, 64) and (g > 0).all() and (g < 1).all()
        else:
            assert g is None
        pos = batch[net.ITEM_ID]  # batch train: ITEM_ID = item đúng kế tiếp
        torch.testing.assert_close(net.predict(batch), scores[torch.arange(len(pos)), pos])


def test_checkpoint_excludes_data_buffers(fake):
    root, _ = fake
    _, _, net = _build(root, "AGF-SASRec")
    keys = set(net.state_dict())
    assert not any(k.startswith(("text_table", "attr_", "popularity", "known", "train_counts")) for k in keys)
    assert "agf.id_emb.weight" in keys and "item_embedding.weight" not in keys


@pytest.mark.parametrize("base, agf", [("SASRec", "AGF-SASRec"), ("GRU4Rec", "AGF-GRU4Rec")])
def test_id_only_matches_recbole_backbone(fake, base, agf):
    """fusion=id_only: cùng trọng số → cùng điểm và loss như model gốc của RecBole."""
    root, _ = fake
    _, train_data, ref = _build(root, base)
    _, _, net = _build(root, agf, {"fusion": "id_only"})
    with torch.no_grad():
        ref.item_embedding.weight[0].zero_()  # AGF giữ hàng [PAD] = 0
    state = {("agf.id_emb.weight" if k == "item_embedding.weight" else k): v
             for k, v in ref.state_dict().items()}
    net.load_state_dict(state, strict=True)  # cùng tập tham số, không thừa không thiếu
    ref.eval(), net.eval()
    batch = _batch(train_data)
    with torch.no_grad():
        torch.testing.assert_close(net.full_sort_predict(batch), ref.full_sort_predict(batch))
        torch.testing.assert_close(net.calculate_loss(batch), ref.calculate_loss(batch))
    n_ref = sum(p.numel() for p in ref.parameters())
    assert sum(p.numel() for p in net.parameters()) == n_ref


def test_id_only_same_init_as_sasrec(fake):
    """Cùng seed: id_only khởi tạo backbone giống hệt SASRec (khác bảng ID do khởi tạo lại)."""
    root, _ = fake
    _, _, ref = _build(root, "SASRec")
    _, _, net = _build(root, "AGF-SASRec", {"fusion": "id_only"})
    ref_state = ref.state_dict()
    for k, v in net.state_dict().items():
        if k != "agf.id_emb.weight":
            torch.testing.assert_close(v, ref_state[k], msg=k)


@pytest.mark.parametrize("model", ["AGF-SASRec", "AGF-GRU4Rec"])
def test_overfit_200_users(fake, model):
    """Không dropout, train lặp trên dữ liệu train của 200 user → loss phải giảm mạnh."""
    root, _ = fake
    drop = {"hidden_dropout_prob": 0.0, "attn_dropout_prob": 0.0} if "SASRec" in model else {"dropout_prob": 0.0}
    ds, train_data, net = _build(root, model, drop)
    assert ds.user_num - 1 == N_USERS
    opt = torch.optim.Adam(net.parameters(), lr=5e-3)
    batches = list(train_data)
    net.train()
    first = None
    for _ in range(150):
        for batch in batches:
            opt.zero_grad()
            loss = net.calculate_loss(batch)
            loss.backward()
            opt.step()
            first = loss.item() if first is None else first
    net.eval()
    with torch.no_grad():
        final = np.mean([net.calculate_loss(b).item() for b in batches])
        hit1 = np.mean([(net.full_sort_predict(b).argmax(1) == b[net.POS_ITEM_ID]).float().mean().item()
                        for b in batches])
        g = net.gate_table()
    assert first > np.log(N_ITEMS) - 1.0  # khởi đầu gần ngẫu nhiên
    assert final < 0.25 * first, (first, final)
    # ~1/8 ví dụ chỉ có 1 item lịch sử → không đoán được bước (tối đa ~1/3 đúng)
    assert hit1 > 0.6, hit1
    assert torch.isfinite(g).all() and (g > 0).all() and (g < 1).all()


@pytest.mark.parametrize("dataset", ["scientific", "games"])
def test_real_text_alignment(dataset, tmp_path):
    """Dữ liệu thật (nếu đã chạy prepare + text_embed): 20 item ngẫu nhiên."""
    pytest.importorskip("recbole")
    data_dir = train.DATA_DIR / dataset
    if not (data_dir / "text_emb.npy").exists():
        pytest.skip(f"chưa có {data_dir}/text_emb.npy")
    ds, _, net = _build(tmp_path, "AGF-SASRec", dataset=dataset, data_root=train.DATA_DIR)
    emb = np.load(data_dir / "text_emb.npy")
    order = json.loads((data_dir / "text_emb_index.json").read_text(encoding="utf-8"))
    pos = {t: r for r, t in enumerate(order)}
    pop = json.loads((data_dir / "item_popularity.json").read_text(encoding="utf-8"))
    id2token = ds.field2id_token["item_id"]
    assert len(emb) == len(id2token) - 1
    for i in np.random.default_rng(0).choice(np.arange(1, len(id2token)), size=20, replace=False):
        np.testing.assert_array_equal(net.text_table[i].numpy(), emb[pos[id2token[i]]])
        assert net.train_counts[i].item() == pop.get(id2token[i], 0)
