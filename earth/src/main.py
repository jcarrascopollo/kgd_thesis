from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import yaml
import wandb
from torch.utils.data import DataLoader

from task.earth_dataset import EarthDataset
from models.backbone_earth import EarthModel
from models.earth_drift import EuclideanDrift
from models.earth_drift_sphere import SphereDrift
from src.train import TrainConfig, train


# Paper formulation keys -> static eval fields. Per-cell hyperparameters
# (n_blocks, hidden_dim, lr, temperature, max_step, matern_kappa) live in
# configs/winners.yaml.

DATASETS = ("earthquake", "volcano", "fire", "flood")


@dataclass(frozen=True)
class Formulation:
    key: str
    model_type: str            # "euclidean" | "sphere"
    kernel_type: str           # "gaussian" | "laplace" | "matern_spectral"
    gradient_form: bool
    matern_nu: Optional[float] = None    # only for spectral
    matern_Lmax: Optional[int] = None    # only for spectral; pinned at 100 in paper sweeps


FORMULATIONS = [
    Formulation("euclidean-laplace",           "euclidean", "laplace",         False),
    Formulation("euclidean-gaussian-gradient", "euclidean", "gaussian",        True),
    Formulation("euclidean-laplace-gradient",  "euclidean", "laplace",         True),
    Formulation("sphere-laplace",              "sphere",    "laplace",         False),
    Formulation("sphere-gaussian-gradient",    "sphere",    "gaussian",        True),
    Formulation("sphere-laplace-gradient",     "sphere",    "laplace",         True),
    Formulation("sphere-matern-nu2p5",         "sphere",    "matern_spectral", True, matern_nu=2.5,      matern_Lmax=100),
    Formulation("sphere-matern-nuinf",         "sphere",    "matern_spectral", True, matern_nu=math.inf, matern_Lmax=100),
]


FORMULATIONS_BY_KEY = {f.key: f for f in FORMULATIONS}


def is_spectral(f: Formulation) -> bool:
    return f.kernel_type == "matern_spectral"


def load_config(path="configs/config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def get_device(device_cfg: str) -> str:
    if device_cfg != "auto":
        return device_cfg
    return (
        "mps"
        if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available() else "cpu"
    )


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_dataloaders(cfg):
    batch_size = cfg["data"]["batch_size"]
    num_workers = cfg["data"].get("num_workers", 0)
    pin_memory = cfg["data"].get("pin_memory", False)
    data_dir = Path(cfg["data"]["data_dir"])
    dataset_file = cfg["data"].get("dataset_file")
    expand_train = cfg["data"].get("expand_train", True)

    train_ds = EarthDataset(
        data_dir=data_dir,
        dataset_file=dataset_file,
        split="train",
        expand_train=expand_train,
    )
    val_ds = EarthDataset(
        data_dir=data_dir,
        dataset_file=dataset_file,
        split="val",
        expand_train=False,
    )
    test_ds = EarthDataset(
        data_dir=data_dir,
        dataset_file=dataset_file,
        split="test",
        expand_train=False,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "1"):
        return True
    if v.lower() in ("no", "false", "f", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")

    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        choices=["earthquake", "volcano", "flood", "fire"],
    )
    parser.add_argument("--hidden_dim", type=int, default=None)
    parser.add_argument("--n_blocks", type=int, default=None)
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--project", type=str, default=None)

    parser.add_argument(
        "--type",
        type=str,
        default=None,
        choices=["euclidean", "sphere"],
    )
    parser.add_argument(
        "--kernel_type",
        type=str,
        default=None,
        choices=["gaussian", "laplace", "matern_spectral"],
    )
    parser.add_argument("--use_grad_form", type=str2bool, default=None)
    parser.add_argument("--matern_nu", type=float, default=None)
    parser.add_argument("--matern_kappa", type=float, default=None)
    parser.add_argument("--matern_Lmax", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max_step", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)

    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)

    # init wandb first so sweep values are available
    run = wandb.init(
        project=cfg["train"].get("project", "drifting-earth"),
        config={
            "lr": cfg["train"].get("lr", 1e-4),
            "temperature": cfg["model"].get("temperature", 0.35),
            "max_step": cfg["model"].get("max_step", 1.0),
            "kernel_type": cfg["model"].get("kernel_type", "gaussian"),
            "use_grad_form": cfg["model"].get("use_grad_form", False),
        },
    )

    sweep_cfg = wandb.config

    # start from YAML / CLI
    seed = args.seed if args.seed is not None else cfg["train"].get("seed", 0)
    set_seed(seed)

    if args.dataset is not None:
        cfg["data"]["dataset_file"] = args.dataset
    if args.hidden_dim is not None:
        cfg["model"]["hidden_dim"] = args.hidden_dim
    if args.n_blocks is not None:
        cfg["model"]["n_blocks"] = args.n_blocks
    if args.type is not None:
        cfg["model"]["type"] = args.type
    if args.lr is not None:
        cfg["train"]["lr"] = args.lr
    if args.temperature is not None:
        cfg["model"]["temperature"] = args.temperature
    if args.max_step is not None:
        cfg["model"]["max_step"] = args.max_step
    if args.kernel_type is not None:
        cfg["model"]["kernel_type"] = args.kernel_type
    if args.use_grad_form is not None:
        cfg["model"]["use_grad_form"] = args.use_grad_form
    if args.matern_nu is not None:
        cfg["model"]["matern_nu"] = args.matern_nu
    if args.matern_kappa is not None:
        cfg["model"]["matern_kappa"] = args.matern_kappa
    if args.matern_Lmax is not None:
        cfg["model"]["matern_Lmax"] = args.matern_Lmax
    if args.n_blocks is not None:
        cfg["model"]["n_blocks"] = args.n_blocks
    if args.hidden_dim is not None:
        cfg["model"]["hidden_dim"] = args.hidden_dim

    # then let sweep override
    if "lr" in sweep_cfg:
        cfg["train"]["lr"] = float(sweep_cfg.lr)
    if "temperature" in sweep_cfg:
        cfg["model"]["temperature"] = float(sweep_cfg.temperature)
    if "max_step" in sweep_cfg:
        cfg["model"]["max_step"] = float(sweep_cfg.max_step)
    if "kernel_type" in sweep_cfg:
        cfg["model"]["kernel_type"] = sweep_cfg.kernel_type
    if "use_grad_form" in sweep_cfg:
        cfg["model"]["use_grad_form"] = bool(sweep_cfg.use_grad_form)
    if "matern_nu" in sweep_cfg:
        cfg["model"]["matern_nu"] = float(sweep_cfg.matern_nu)
    if "matern_kappa" in sweep_cfg:
        cfg["model"]["matern_kappa"] = float(sweep_cfg.matern_kappa)
    if "matern_Lmax" in sweep_cfg:
        cfg["model"]["matern_Lmax"] = int(sweep_cfg.matern_Lmax)
    if "type" in sweep_cfg:
        cfg["model"]["type"] = str(sweep_cfg.type)
    if "n_blocks" in sweep_cfg:
        cfg["model"]["n_blocks"] = int(sweep_cfg.n_blocks)
    if "hidden_dim" in sweep_cfg:
        cfg["model"]["hidden_dim"] = int(sweep_cfg.hidden_dim)

    device = get_device(cfg["device"])
    print(f"Using device: {device}")

    dataset_name = cfg["data"]["dataset_file"]
    hidden_dim = cfg["model"].get("hidden_dim", 128)
    n_blocks = cfg["model"].get("n_blocks", 4)
    model_type = cfg["model"].get("type", "euclidean")
    temperature = float(cfg["model"].get("temperature", 0.35))
    max_step = float(cfg["model"].get("max_step", 1.0))
    lr = float(cfg["train"]["lr"])
    kernel_type = cfg["model"].get("kernel_type", "gaussian")
    use_grad_form = cfg["model"].get("use_grad_form", False)
    matern_nu = float(cfg["model"].get("matern_nu", 1.5))
    matern_kappa = float(cfg["model"].get("matern_kappa", 1.0))
    matern_Lmax = int(cfg["model"].get("matern_Lmax", 50))

    print("Resolved config values:")
    print(f"  model.type = {model_type}")
    print(f"  model.temperature = {temperature}")
    print(f"  model.max_step = {max_step}")
    print(f"  train.lr = {lr}")
    print(f"  model.kernel_type = {kernel_type}")
    print(f"  model.use_grad_form = {use_grad_form}")

    train_loader, val_loader, test_loader = build_dataloaders(cfg)

    first = next(iter(train_loader))
    print("First batch shape:")
    print("x:", tuple(first["x"].shape))

    print(f"Dataset: {dataset_name}")
    print(f"Model type: {model_type}")
    print(f"hidden_dim: {hidden_dim}")
    print(f"n_blocks: {n_blocks}")
    print(f"temperature: {temperature}")
    print(f"max_step: {max_step}")
    print(f"lr: {lr}")

    backbone = EarthModel(
        input_dim=cfg["model"].get("dim_noise", 3),
        hidden_dim=hidden_dim,
        n_blocks=n_blocks,
        output_dim=3,
    ).to(device)

    if model_type == "euclidean":
        drift = EuclideanDrift(
            backbone=backbone,
            dim_noise=cfg["model"].get("dim_noise"),
            device=device,
            temp=temperature,
            max_step=max_step,
            kernel_type=kernel_type,
            use_grad_form=use_grad_form,
        ).to(device)
        model_variant = "euclidean"
    elif model_type == "sphere":
        drift = SphereDrift(
            backbone=backbone,
            dim_noise=cfg["model"].get("dim_noise"),
            device=device,
            temp=temperature,
            max_step=max_step,
            kernel_type=kernel_type,
            use_grad_form=use_grad_form,
            matern_nu=matern_nu,
            matern_kappa=matern_kappa,
            matern_Lmax=matern_Lmax,
        ).to(device)
        model_variant = "sphere"
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    print(f"Instantiated model:\n{drift}")

    default_run_name = f"{dataset_name}-{model_variant}-h{hidden_dim}-d{n_blocks}"

    cfg_train = TrainConfig(
        project=args.project or cfg["train"].get("project", "drifting-earth"),
        run_name=args.run_name or cfg["train"].get("run_name", default_run_name),
        epochs=cfg["train"]["epochs"],
        lr=cfg["train"]["lr"],
        warmup_steps=cfg["train"].get("warmup_steps", 1000),
        log_every=cfg["train"]["log_every"],
        eval_every=cfg["train"].get("eval_every", len(train_loader)),
        device=device,
        batch_size=cfg["data"]["batch_size"],
        grad_clip=cfg["train"].get("grad_clip", 1.0),
        weight_decay=cfg["train"].get("weight_decay", 1e-2),
        ema_decay=cfg["train"].get("ema_decay", 0.999),
        temperature=temperature,
        mmd_gamma=cfg["train"].get("mmd_gamma", 1.0),
        selection_metric=cfg["train"].get("selection_metric", "mmd"),
        selection_mode=cfg["train"].get("selection_mode", "min"),
        n_eval_repeats=cfg["train"].get("n_eval_repeats", 10),
        early_stopping_patience=cfg["train"].get("early_stopping_patience", 10),
        kernel_type=kernel_type,
        use_grad_form=use_grad_form,
    )

    train(
        model=drift,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        cfg=cfg_train,
    )


if __name__ == "__main__":
    main()
