"""Nạp lại một run đã xong (config + dataset + checkpoint) để phân tích: giá trị
cổng (S5, Fig. 3) và latency CPU (Table 4). Không train lại.

    net, ds, test_data, info = load_run(run_dir, device="cpu")
"""
from __future__ import annotations

import expkit.compat  # noqa: F401  (phải import trước recbole)

from pathlib import Path

import torch
import yaml

from expkit.run import train


def load_run(path: Path, device: str = "cpu", checkpoint: bool = True):
    """checkpoint=False: model khởi tạo mới (chỉ dùng để đo latency khi checkpoint đã mất)."""
    from recbole.config import Config
    from recbole.data import create_dataset, data_preparation
    from recbole.utils import get_model, init_seed

    path = Path(path)
    with open(path / "config.yaml", encoding="utf-8") as f:
        info = yaml.safe_load(f)["run"]
    conf = train.build_config(info["dataset"], info["model"], info["cfg"], info["seed"], info.get("overrides"))
    # RecBole chọn device theo gpu_id (rỗng → CPU), không theo use_gpu
    conf.update(use_gpu=device != "cpu", gpu_id="" if device == "cpu" else device.split(":")[-1],
                checkpoint_dir=str(path))
    ref = train.resolve_model(info["model"])
    config = Config(model=ref, dataset=info["dataset"], config_dict=conf)
    init_seed(config["seed"], config["reproducibility"])
    ds = create_dataset(config)
    train_data, _, test_data = data_preparation(config, ds)
    cls = ref if not isinstance(ref, str) else get_model(ref)
    net = cls(config, train_data._dataset).to(config["device"])
    if checkpoint:
        ckpt = torch.load(path / "model.pth", map_location=config["device"], weights_only=False)
        net.load_state_dict(ckpt["state_dict"])
        net.load_other_parameter(ckpt.get("other_parameter"))
    net.eval()
    return net, ds, test_data, info
