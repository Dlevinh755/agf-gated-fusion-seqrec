"""S2 — chạy một run RecBole cho (dataset, model, cấu hình lưới, seed).

    python -m expkit.run.train --dataset scientific --model SASRec --cfg d0.2 --seed 2023 [--gpu 0]

Ghi vào results/runs/<ds>/<model>/<cfg>/seed<k>/:
    config.yaml        config RecBole cuối cùng + phiên bản thư viện (ghi trước khi train)
    train.log          log của RecBole
    per_user.parquet   rank của item đúng ở test, tính lại từ full_sort_predict
    model.pth          checkpoint tốt nhất theo validation (không commit)
    metrics.json       valid, test, best epoch, thời gian — ghi CUỐI CÙNG, là dấu hiệu run đã xong
    error.json         chỉ có khi run lỗi
"""
from __future__ import annotations

import expkit.compat  # noqa: F401  (phải import trước recbole)

import argparse
import copy
import json
import logging
import platform
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = ROOT / "configs"
DATA_DIR = ROOT / "data" / "processed"
RUNS_DIR = ROOT / "results" / "runs"
TOPK = 20  # = max(topk) trong base.yaml; RecBole cũng lấy topk ở mức này
NDCG_TOL = 1e-4
# Model không có sẵn trong RecBole: tên → "module:lớp"
CUSTOM_MODELS = {
    "DIFSR": "expkit.models.difsr:DIFSR",
    "AGF-SASRec": "expkit.models.recbole_agf:AGFSASRec",
    "AGF-GRU4Rec": "expkit.models.recbole_agf:AGFGRU4Rec",
    "SASRecF-text": "expkit.models.sasrecf_text:SASRecFText",
}
# Biến thể (S5): cfg "d0.2+no_text" = cấu hình lưới d0.2 + overrides của biến thể
# no_text trong configs/variants.yaml. Thư mục run dùng nguyên tên ghép này.
VARIANT_SEP = "+"


def resolve_model(name: str):
    """Trả về lớp cho model tự viết, hoặc giữ tên để RecBole tự tra."""
    if name not in CUSTOM_MODELS:
        return name
    import importlib

    module, cls = CUSTOM_MODELS[name].split(":")
    return getattr(importlib.import_module(module), cls)


# ---------------------------------------------------------------- config
def load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def deep_merge(*dicts: dict) -> dict:
    out: dict = {}
    for d in dicts:
        for k, v in d.items():
            if isinstance(v, dict) and isinstance(out.get(k), dict):
                out[k] = deep_merge(out[k], v)
            else:
                out[k] = copy.deepcopy(v)
    return out


def model_spec(model: str) -> dict:
    return load_yaml(CONFIG_DIR / "models" / f"{model}.yaml")


def grid_names(model: str) -> list[str]:
    return list(model_spec(model)["grid"])


def split_cfg(cfg: str) -> tuple[str, str | None]:
    """"d0.2+no_text" → ("d0.2", "no_text"); "d0.2" → ("d0.2", None)."""
    base, sep, variant = cfg.partition(VARIANT_SEP)
    return base, (variant if sep else None)


def variant_overrides(name: str) -> dict:
    variants = load_yaml(CONFIG_DIR / "variants.yaml")
    if name not in variants:
        raise KeyError(f"không có biến thể '{name}' trong configs/variants.yaml (có: {list(variants)})")
    return variants[name]["set"]


def build_config(dataset: str, model: str, cfg: str, seed: int, overrides: dict | None = None) -> dict:
    """base.yaml → params của model → cấu hình lưới → biến thể (nếu cfg có "+") → overrides → seed."""
    spec = model_spec(model)
    base, variant = split_cfg(cfg)
    if base not in spec["grid"]:
        raise KeyError(f"{model} không có cấu hình '{base}' (có: {list(spec['grid'])})")
    conf = deep_merge(
        load_yaml(CONFIG_DIR / "base.yaml"),
        spec.get("params") or {},
        spec["grid"][base] or {},
        variant_overrides(variant) if variant else {},
        overrides or {},
    )
    conf["seed"] = int(seed)
    conf["data_path"] = str(DATA_DIR)
    return conf


def run_dir(dataset: str, model: str, cfg: str, seed: int, root: Path = RUNS_DIR) -> Path:
    return Path(root) / dataset / model / cfg / f"seed{seed}"


def is_done(path: Path) -> bool:
    return (Path(path) / "metrics.json").exists()


# ---------------------------------------------------------------- rank theo user
def ranks_from_scores(scores: torch.Tensor, pos_rows: torch.Tensor, pos_items: torch.Tensor,
                      k: int = TOPK) -> torch.Tensor:
    """Rank (từ 1) của item đúng trên mỗi hàng, phá hoà đúng như RecBole (torch.topk).

    `scores` đã che lịch sử và [PAD] bằng -inf. Mỗi hàng đúng một item đúng
    (leave-one-out). Ngoài top-k, rank = 1 + số item có điểm lớn hơn hẳn (≥ k+1);
    phần này không ảnh hưởng metric @10/@20.
    """
    _, topk = torch.topk(scores, k, dim=-1)
    hit = topk[pos_rows] == pos_items[:, None]
    in_topk = hit.any(dim=1)
    rank_topk = hit.int().argmax(dim=1) + 1
    pos_scores = scores[pos_rows, pos_items]
    rank_out = (scores[pos_rows] > pos_scores[:, None]).sum(dim=1) + 1
    return torch.where(in_topk, rank_topk, torch.clamp(rank_out, min=k + 1))


def ndcg_from_rank(rank: np.ndarray, k: int) -> np.ndarray:
    rank = np.asarray(rank, dtype=float)
    return np.where(rank <= k, 1.0 / np.log2(rank + 1.0), 0.0)


@torch.no_grad()
def per_user_ranks(trainer, test_data, dataset) -> pd.DataFrame:
    uid_field, iid_field = dataset.uid_field, dataset.iid_field
    trainer.model.eval()
    users, items, ranks = [], [], []
    for batch in test_data:
        interaction, scores, pos_u, pos_i = trainer._full_sort_batch_eval(batch)
        pos_u, pos_i = pos_u.to(scores.device), pos_i.to(scores.device)
        if len(pos_u) != scores.shape[0] or len(torch.unique(pos_u)) != len(pos_u):
            raise AssertionError("leave-one-out: mỗi user phải có đúng 1 item test")
        ranks.append(ranks_from_scores(scores, pos_u, pos_i).cpu().numpy())
        # interaction trả về vẫn ở CPU (RecBole chỉ chuyển bản sao lên GPU)
        users.append(interaction[uid_field].cpu()[pos_u.cpu()].numpy())
        items.append(pos_i.cpu().numpy())
    users, items, ranks = np.concatenate(users), np.concatenate(items), np.concatenate(ranks)
    return pd.DataFrame({
        "user_id": dataset.id2token(uid_field, users),
        "item_id": dataset.id2token(iid_field, items),
        "rank": ranks.astype(np.int64),
        "ndcg@10": ndcg_from_rank(ranks, 10),
    })


# ---------------------------------------------------------------- môi trường
def environment() -> dict:
    import recbole

    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        sha = None
    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "recbole": recbole.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "git_sha": sha,
    }
    return {k: None if v is None else str(v) for k, v in env.items()}


def _plain(value):
    """Đổi giá trị trong config RecBole sang kiểu ghi được YAML."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (bool, np.bool_)) or value is None:
        return None if value is None else bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    # str() cả lớp con của str (vd torch.__version__ là TorchVersion) — safe_dump từ chối chúng
    return str(value)


def _write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    tmp.replace(path)


# ---------------------------------------------------------------- chạy
def run(dataset: str, model: str, cfg: str, seed: int, gpu: str = "0",
        out_root: Path = RUNS_DIR, overrides: dict | None = None, force: bool = False) -> dict:
    out = run_dir(dataset, model, cfg, seed, out_root)
    if is_done(out) and not force:
        print(f"[skip] {out} đã xong")
        return json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    if not (DATA_DIR / dataset / f"{dataset}.inter").exists():
        raise FileNotFoundError(f"Chưa có {DATA_DIR / dataset}; chạy `python -m expkit.data.prepare --dataset {dataset}`")
    out.mkdir(parents=True, exist_ok=True)
    (out / "error.json").unlink(missing_ok=True)

    from recbole.config import Config
    from recbole.data import create_dataset, data_preparation
    from recbole.utils import get_model, get_trainer, init_logger, init_seed

    conf = build_config(dataset, model, cfg, seed, overrides)
    # RecBole tự đặt CUDA_VISIBLE_DEVICES = gpu_id, nên chọn GPU qua tham số này.
    conf.update(gpu_id=str(gpu), checkpoint_dir=str(out))
    model_ref = resolve_model(model)
    config = Config(model=model_ref, dataset=dataset, config_dict=conf)
    init_seed(config["seed"], config["reproducibility"])
    init_logger(config)
    logger = logging.getLogger()
    handler = logging.FileHandler(out / "train.log", encoding="utf-8")
    logger.addHandler(handler)

    env = environment()
    with open(out / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump({"run": {"dataset": dataset, "model": model, "cfg": cfg, "seed": seed,
                                "overrides": overrides or {}},
                        "env": env, "recbole": _plain(config.final_config_dict)},
                       f, allow_unicode=True, sort_keys=False)

    try:
        t0 = time.time()
        ds = create_dataset(config)
        logger.info(ds)  # số user/item/inter và các trường đã nạp — để kiểm tra lại thuộc tính
        train_data, valid_data, test_data = data_preparation(config, ds)
        init_seed(config["seed"] + config["local_rank"], config["reproducibility"])  # như quick_start
        model_cls = model_ref if not isinstance(model_ref, str) else get_model(config["model"])
        net = model_cls(config, train_data._dataset).to(config["device"])
        trainer = get_trainer(config["MODEL_TYPE"], config["model"])(config, net)
        trainer.saved_model_file = str(out / "model.pth")

        epochs: list[int] = []
        t1 = time.time()
        _, valid = trainer.fit(train_data, valid_data, saved=True, show_progress=False,
                               callback_fn=lambda epoch, score: epochs.append(epoch))
        t2 = time.time()
        test = trainer.evaluate(test_data, load_best_model=True, show_progress=False)
        per_user = per_user_ranks(trainer, test_data, ds)
        t3 = time.time()

        ours, theirs = float(per_user["ndcg@10"].mean()), float(test["ndcg@10"])
        if abs(ours - theirs) >= NDCG_TOL:
            raise AssertionError(f"NDCG@10 tính lại {ours:.6f} lệch RecBole {theirs:.6f}")
        per_user.to_parquet(out / "per_user.parquet", index=False)

        best_epoch = int(torch.load(out / "model.pth", map_location="cpu")["epoch"])
        metrics = {
            "dataset": dataset, "model": model, "cfg": cfg, "seed": seed,
            "overrides": overrides or {},
            "valid": {k: float(v) for k, v in valid.items()},
            "test": {k: float(v) for k, v in test.items()},
            "best_epoch": best_epoch,
            "epochs_run": (max(epochs) + 1) if epochs else 0,
            "n_params": int(sum(p.numel() for p in net.parameters() if p.requires_grad)),
            "n_test_users": len(per_user),
            "time_s": {"data": t1 - t0, "train": t2 - t1, "eval": t3 - t2, "total": t3 - t0},
            "env": env,
        }
        _write_json(out / "metrics.json", metrics)
        return metrics
    except Exception as e:
        _write_json(out / "error.json", {"error": repr(e), "traceback": traceback.format_exc()})
        raise
    finally:
        logger.removeHandler(handler)
        handler.close()


def parse_overrides(items: list[str]) -> dict:
    """--set key=value (value đọc bằng YAML, ví dụ train_batch_size=1024)."""
    out = {}
    for item in items:
        key, _, value = item.partition("=")
        out[key] = yaml.safe_load(value)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--cfg", required=True, help="tên cấu hình trong grid của configs/models/<Model>.yaml")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--out-root", type=Path, default=RUNS_DIR)
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--force", action="store_true", help="chạy lại cả khi đã có metrics.json")
    args = ap.parse_args(argv)
    m = run(args.dataset, args.model, args.cfg, args.seed, gpu=args.gpu, out_root=args.out_root,
            overrides=parse_overrides(args.overrides), force=args.force)
    print(json.dumps({k: m[k] for k in ("valid", "test", "best_epoch", "time_s")}, indent=2))


if __name__ == "__main__":
    main()
