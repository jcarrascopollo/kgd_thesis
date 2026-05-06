from __future__ import annotations

import argparse
import copy
import json
import random
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from task.earth_dataset import EarthDataset, evaluate_earth_model
from models.backbone_earth import EarthModel
from models.earth_drift import EuclideanDrift
from models.earth_drift_sphere import SphereDrift
from src.main import FORMULATIONS_BY_KEY, is_spectral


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


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "1"):
        return True
    if v.lower() in ("no", "false", "f", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def build_dataloaders(cfg, dataset_name: str):
    batch_size = cfg["data"]["batch_size"]
    num_workers = cfg["data"].get("num_workers", 0)
    pin_memory = cfg["data"].get("pin_memory", False)
    data_dir = Path(cfg["data"]["data_dir"])
    expand_train = cfg["data"].get("expand_train", True)

    train_ds = EarthDataset(
        data_dir=data_dir,
        dataset_file=dataset_name,
        split="train",
        expand_train=expand_train,
    )
    val_ds = EarthDataset(
        data_dir=data_dir,
        dataset_file=dataset_name,
        split="val",
        expand_train=False,
    )
    test_ds = EarthDataset(
        data_dir=data_dir,
        dataset_file=dataset_name,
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


def update_ema(model: nn.Module, ema_model: nn.Module, decay: float):
    with torch.no_grad():
        for p, ema_p in zip(model.parameters(), ema_model.parameters()):
            ema_p.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def is_better(new_value: float, best_value: float | None, mode: str) -> bool:
    if best_value is None:
        return True
    if mode == "min":
        return new_value < best_value
    if mode == "max":
        return new_value > best_value
    raise ValueError(f"Unknown mode: {mode}")


def averaged_eval(model, dataloader, device, gamma, n_eval_repeats):
    vals = []
    for _ in range(n_eval_repeats):
        metrics = evaluate_earth_model(
            model=model,
            dataloader=dataloader,
            device=device,
            gamma=gamma,
            return_samples=False,
        )
        vals.append(metrics)

    mean_metrics = {k: sum(v[k] for v in vals) / len(vals) for k in vals[0]}
    std_metrics = {
        k: (sum((v[k] - mean_metrics[k]) ** 2 for v in vals) / len(vals)) ** 0.5
        for k in vals[0]
    }
    return mean_metrics, std_metrics


@dataclass
class EvalConfig:
    dataset: str
    model_type: str
    kernel_type: str
    gradient_form: bool
    lr: float
    temperature: float
    max_step: float

    config_path: str = "configs/config.yaml"
    device: str = "auto"
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)

    hidden_dim: int = 128
    n_blocks: int = 4
    dim_noise: int = 3
    matern_nu: float = 1.5
    matern_kappa: float = 1.0
    matern_Lmax: int = 50

    epochs: int = 50
    warmup_steps: int = 1000
    grad_clip: float = 1.0
    weight_decay: float = 1e-2
    ema_decay: float = 0.999
    eval_every: int = -1  # if -1, evaluate once per epoch
    n_eval_repeats: int = 10
    mmd_gamma: float = 1.0
    selection_metric: str = "mmd"
    selection_mode: str = "min"
    early_stopping_patience: int = 10
    early_stopping_start_step: int = 100
    save_json: str | None = None


def build_model(cfg: EvalConfig, device: str):
    backbone = EarthModel(
        input_dim=cfg.dim_noise,
        hidden_dim=cfg.hidden_dim,
        n_blocks=cfg.n_blocks,
        output_dim=3,
    ).to(device)

    if cfg.model_type == "euclidean":
        model = EuclideanDrift(
            backbone=backbone,
            dim_noise=cfg.dim_noise,
            device=device,
            temp=cfg.temperature,
            max_step=cfg.max_step,
            kernel_type=cfg.kernel_type,
            use_grad_form=cfg.gradient_form,
        ).to(device)
    elif cfg.model_type == "sphere":
        model = SphereDrift(
            backbone=backbone,
            dim_noise=cfg.dim_noise,
            device=device,
            temp=cfg.temperature,
            max_step=cfg.max_step,
            kernel_type=cfg.kernel_type,
            use_grad_form=cfg.gradient_form,
            matern_nu=cfg.matern_nu,
            matern_kappa=cfg.matern_kappa,
            matern_Lmax=cfg.matern_Lmax,
        ).to(device)
    else:
        raise ValueError(f"Unknown model_type: {cfg.model_type}")

    return model


def run_one_seed(cfg: EvalConfig, seed: int):
    base_cfg = load_config(cfg.config_path)
    device = get_device(cfg.device if cfg.device != "auto" else base_cfg["device"])

    set_seed(seed)
    train_loader, val_loader, test_loader = build_dataloaders(base_cfg, cfg.dataset)

    model = build_model(cfg, device)
    ema_model = copy.deepcopy(model)
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ema_model.eval()

    optim = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        betas=(0.9, 0.95),
        weight_decay=cfg.weight_decay,
    )

    def lr_lambda(step):
        if cfg.warmup_steps <= 0:
            return 1.0
        if step < cfg.warmup_steps:
            return float(step) / float(max(1, cfg.warmup_steps))
        return 1.0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda)

    use_amp = device.startswith("cuda")
    amp_dtype = torch.bfloat16

    steps_per_epoch = len(train_loader)
    eval_every = steps_per_epoch if cfg.eval_every == -1 else cfg.eval_every

    best_metric = None
    best_step = None
    best_epoch = None
    best_val_mean = None
    best_val_std = None
    best_ema_state = copy.deepcopy(ema_model.state_dict())

    global_step = 0
    evals_without_improvement = 0
    should_stop = False

    model.train()

    for epoch in range(1, cfg.epochs + 1):
        for batch in train_loader:
            global_step += 1
            x_pos = batch["x"].float().to(device)

            with torch.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                loss, _ = model.get_loss(X_pos=x_pos)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss at seed={seed}, step={global_step}"
                )

            optim.zero_grad(set_to_none=True)
            loss.backward()

            if cfg.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

            optim.step()
            scheduler.step()
            update_ema(model, ema_model, cfg.ema_decay)

            do_eval = (global_step % eval_every == 0) or (
                epoch == cfg.epochs and global_step % steps_per_epoch == 0
            )

            if global_step % 50 == 0:
                print(
                    f"Seed {seed} | Step {global_step} | Epoch {epoch} | Loss: {loss.item():.6f}"
                )

            if do_eval:
                val_mean, val_std = averaged_eval(
                    model=ema_model,
                    dataloader=val_loader,
                    device=device,
                    gamma=cfg.mmd_gamma,
                    n_eval_repeats=cfg.n_eval_repeats,
                )

                current_metric = val_mean[cfg.selection_metric]
                improved = is_better(current_metric, best_metric, cfg.selection_mode)

                if improved:
                    best_metric = current_metric
                    best_step = global_step
                    best_epoch = epoch
                    best_val_mean = copy.deepcopy(val_mean)
                    best_val_std = copy.deepcopy(val_std)
                    best_ema_state = copy.deepcopy(ema_model.state_dict())
                    evals_without_improvement = 0
                else:
                    if global_step >= cfg.early_stopping_start_step:
                        evals_without_improvement += 1
                    if evals_without_improvement >= cfg.early_stopping_patience:
                        should_stop = True
                        break

                print(
                    f"Seed {seed} | Step {global_step} | Epoch {epoch} | "
                    f"Val {cfg.selection_metric}: {current_metric:.6f} | "
                    f"Best {cfg.selection_metric}: {best_metric:.6f} at step {best_step} (epoch {best_epoch})"
                )

        if should_stop:
            break

    ema_model.load_state_dict(best_ema_state)
    ema_model.eval()

    test_mean, test_std = averaged_eval(
        model=ema_model,
        dataloader=test_loader,
        device=device,
        gamma=cfg.mmd_gamma,
        n_eval_repeats=cfg.n_eval_repeats,
    )

    return {
        "seed": seed,
        "best_step": best_step,
        "best_epoch": best_epoch,
        "best_val_mean": best_val_mean,
        "best_val_std": best_val_std,
        "test_mean": test_mean,
        "test_std": test_std,
    }


def aggregate_seed_results(
    results: list[dict],
    metric_names: tuple[str, ...] = ("mmd", "sinkhorn_geo", "nn1_acc"),
):
    def summarize(xs):
        xs = np.asarray(xs, dtype=float)
        return {
            "mean": float(xs.mean()),
            "std": float(xs.std(ddof=0)),
            "se": float(xs.std(ddof=0) / np.sqrt(len(xs))),
            "n": int(len(xs)),
            "values": [float(x) for x in xs],
        }

    out = {}
    for metric_name in metric_names:
        vals = [r["test_mean"][metric_name] for r in results]
        out[metric_name] = summarize(vals)

    return out


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["earthquake", "volcano", "flood", "fire"],
    )

    parser.add_argument("--winners", type=str, default="configs/winners.yaml",
                        help="path to the winners YAML (default: configs/winners.yaml)")
    parser.add_argument("--formulation", type=str, default=None,
                        help="key into the winners YAML (e.g. sphere-laplace-gradient)")

    parser.add_argument(
        "--model_type", type=str, default=None, choices=["euclidean", "sphere"]
    )
    parser.add_argument(
        "--kernel_type", type=str, default=None,
        choices=["gaussian", "laplace", "matern_spectral"],
    )
    parser.add_argument("--gradient_form", type=str2bool, default=None)
    parser.add_argument("--matern_nu", type=float, default=None)
    parser.add_argument("--matern_kappa", type=float, default=None)
    parser.add_argument("--matern_Lmax", type=int, default=None)

    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max_step", type=float, default=None)

    parser.add_argument("--config_path", type=str, default="configs/config.yaml")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])

    parser.add_argument("--hidden_dim", type=int, default=None)
    parser.add_argument("--n_blocks", type=int, default=None)

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--warmup_steps", type=int, default=2500)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--ema_decay", type=float, default=0.999)
    parser.add_argument("--eval_every", type=int, default=200)
    parser.add_argument("--n_eval_repeats", type=int, default=3)
    parser.add_argument("--mmd_gamma", type=float, default=1.0)
    parser.add_argument("--selection_metric", type=str, default="mmd")
    parser.add_argument(
        "--selection_mode", type=str, default="min", choices=["min", "max"]
    )
    parser.add_argument("--early_stopping_patience", type=int, default=10)
    parser.add_argument("--early_stopping_start_step", type=int, default=100)

    parser.add_argument("--save_json", type=str, default=None)

    return parser.parse_args()


def _resolve_from_winners(args):
    """If --winners + --formulation are set, fill in any unset eval fields
    from the YAML cell + the formulation registry. Explicit CLI flags win.
    """
    if args.formulation is None:
        return

    formulation = FORMULATIONS_BY_KEY.get(args.formulation)
    if formulation is None:
        raise SystemExit(
            f"unknown formulation '{args.formulation}'. "
            f"choices: {sorted(FORMULATIONS_BY_KEY)}"
        )

    with open(args.winners) as f:
        winners = yaml.safe_load(f) or {}
    cell = winners.get(args.formulation, {}).get(args.dataset)
    if cell is None:
        raise SystemExit(
            f"winners YAML has no entry for {args.formulation}/{args.dataset}"
        )

    if args.model_type    is None: args.model_type    = formulation.model_type
    if args.kernel_type   is None: args.kernel_type   = formulation.kernel_type
    if args.gradient_form is None: args.gradient_form = formulation.gradient_form
    if formulation.matern_nu is not None and args.matern_nu is None:
        args.matern_nu = formulation.matern_nu
    if formulation.matern_Lmax is not None and args.matern_Lmax is None:
        args.matern_Lmax = formulation.matern_Lmax

    for k in ("n_blocks", "hidden_dim", "lr", "max_step"):
        if getattr(args, k) is None and k in cell:
            setattr(args, k, cell[k])
    if is_spectral(formulation):
        if args.matern_kappa is None and "matern_kappa" in cell:
            args.matern_kappa = cell["matern_kappa"]
    else:
        if args.temperature is None and "temperature" in cell:
            args.temperature = cell["temperature"]


def _validate(args):
    """Ensure every eval-time field is populated, and apply final defaults
    for fields that are formulation-independent (matern_kappa, matern_Lmax).
    """
    required = {
        "model_type":    args.model_type,
        "kernel_type":   args.kernel_type,
        "gradient_form": args.gradient_form,
        "lr":            args.lr,
        "max_step":      args.max_step,
        "hidden_dim":    args.hidden_dim,
        "n_blocks":      args.n_blocks,
    }
    if args.kernel_type != "matern_spectral":
        required["temperature"] = args.temperature
    missing = [k for k, v in required.items() if v is None]
    if missing:
        raise SystemExit(
            f"missing required fields: {missing}. Pass them on the CLI or via "
            "--winners/--formulation."
        )

    if args.matern_nu    is None: args.matern_nu    = 1.5
    if args.matern_kappa is None: args.matern_kappa = 1.0
    if args.matern_Lmax  is None: args.matern_Lmax  = 50
    if args.temperature  is None: args.temperature  = 0.0  # ignored for spectral


def main():
    args = parse_args()
    _resolve_from_winners(args)
    _validate(args)

    cfg = EvalConfig(
        dataset=args.dataset,
        model_type=args.model_type,
        kernel_type=args.kernel_type,
        gradient_form=args.gradient_form,
        lr=args.lr,
        temperature=args.temperature,
        max_step=args.max_step,
        config_path=args.config_path,
        device=args.device,
        seeds=tuple(args.seeds),
        hidden_dim=args.hidden_dim,
        n_blocks=args.n_blocks,
        matern_nu=args.matern_nu,
        matern_kappa=args.matern_kappa,
        matern_Lmax=args.matern_Lmax,
        epochs=args.epochs,
        warmup_steps=args.warmup_steps,
        grad_clip=args.grad_clip,
        weight_decay=args.weight_decay,
        ema_decay=args.ema_decay,
        eval_every=args.eval_every,
        n_eval_repeats=args.n_eval_repeats,
        mmd_gamma=args.mmd_gamma,
        selection_metric=args.selection_metric,
        selection_mode=args.selection_mode,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_start_step=args.early_stopping_start_step,
        save_json=args.save_json,
    )

    print("Running evaluation with validation-based model selection.")
    print(asdict(cfg))

    per_seed_results = []
    for seed in cfg.seeds:
        print(f"\n===== Seed {seed} =====")
        result = run_one_seed(cfg, seed)
        per_seed_results.append(result)

        print(
            f"Seed {seed} | best val {cfg.selection_metric}: "
            f"{result['best_val_mean'][cfg.selection_metric]:.6f} | "
            f"test {cfg.selection_metric}: {result['test_mean'][cfg.selection_metric]:.6f} "
            f"+/- {result['test_std'][cfg.selection_metric]:.6f}"
        )

    summary = aggregate_seed_results(
        per_seed_results,
        metric_names=("mmd", "sinkhorn_geo", "nn1_acc"),
    )

    print("\n===== Aggregated across seeds =====")
    print(f"mmd: {summary['mmd']['mean']:.3f} \\pm {summary['mmd']['std']:.3f}")
    print(
        f"sinkhorn: {summary['sinkhorn_geo']['mean']:.3f} \\pm {summary['sinkhorn_geo']['std']:.3f}"
    )
    print(f"nn1: {summary['nn1_acc']['mean']:.3f} \\pm {summary['nn1_acc']['std']:.3f}")

    payload = {
        "config": asdict(cfg),
        "per_seed_results": per_seed_results,
        "summary": summary,
    }

    if cfg.save_json is not None:
        out_path = Path(cfg.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
