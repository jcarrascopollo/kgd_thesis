import yaml
import os
import argparse
import torch
from pathlib import Path
from torch.utils.data import DataLoader

from task.promoter_task import PromoterDataset, evaluate_promoter_model
from models.backbone_promoter import PromoterModel
from models.dna_drift import DNADrift
from models.dna_drift_sphere import DNADriftSphere
from src.train import TrainConfig, train


# Registry of paper formulations with committed hyperparameters in
# configs/winners.yaml. Each entry pins the static eval-time fields
# (model_type, kernel_type, use_grad_form); the per-cell scalars
# (eta, sigma, max_step, lr) are loaded from the winners YAML.
FORMULATIONS_BY_KEY = {
    "sphere-laplace":           {"model_type": "sphere", "kernel_type": "laplace",  "use_grad_form": False},
    "sphere-gaussian-gradient": {"model_type": "sphere", "kernel_type": "gaussian", "use_grad_form": True},
    "sphere-laplace-gradient":  {"model_type": "sphere", "kernel_type": "laplace",  "use_grad_form": True},
}


def load_config(path="configs/config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def get_device(device_cfg):
    if device_cfg != "auto":
        return device_cfg
    return (
        "mps"
        if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available() else "cpu"
    )


def parse_args():

    def str2bool(v):
        if isinstance(v, bool):
            return v
        if v.lower() in ("yes", "true", "t", "1"):
            return True
        if v.lower() in ("no", "false", "f", "0"):
            return False
        raise argparse.ArgumentTypeError("Boolean value expected.")

    parser = argparse.ArgumentParser()
    parser.add_argument("--formulation", type=str, default=None,
                        choices=sorted(FORMULATIONS_BY_KEY),
                        help="Load a paper recipe from configs/winners.yaml.")
    parser.add_argument("--winners", type=str, default="configs/winners.yaml")
    parser.add_argument("--model_type", type=str, choices=["euclidean", "sphere"], default=None)
    parser.add_argument("--kernel_type", type=str, choices=["gaussian", "laplace"], default=None)
    parser.add_argument("--use_grad_form", type=str2bool, default=None)
    parser.add_argument("--loss_form", type=str, choices=["clip", "unit"], default=None)
    parser.add_argument("--kernel_norm", type=str, choices=["ratio", "softmax"], default=None)
    parser.add_argument("--loss_reduction", type=str, choices=["sum", "mean"], default=None)
    parser.add_argument("--sigma", type=float, default=None)
    parser.add_argument("--eta", type=float, default=None)
    parser.add_argument("--max_step", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument(
        "--temperatures",
        type=str,
        default=None,
        help=(
            "Comma-separated temperature list, e.g. '0.02,0.05,0.2'. "
            "When set with >1 entry, V_τ is RMS-normalized per τ then summed (App. A.6). "
            "Pass '' to clear and fall back to model.sigma."
        ),
    )
    return parser.parse_args()


def _apply_formulation(args):
    """If --formulation is set, fill any unset arg with the registry's static
    field or the per-cell hyperparameter from --winners. Explicit CLI flags
    still win.
    """
    if args.formulation is None:
        return
    static = FORMULATIONS_BY_KEY[args.formulation]
    with open(args.winners) as f:
        winners = yaml.safe_load(f) or {}
    cell = winners.get(args.formulation)
    if cell is None:
        raise SystemExit(f"{args.winners} has no entry for {args.formulation}")
    for k, v in static.items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    for k in ("eta", "sigma", "max_step", "lr"):
        if getattr(args, k) is None and k in cell:
            setattr(args, k, cell[k])


def main():
    args = parse_args()
    _apply_formulation(args)
    cfg = load_config()
    device = get_device(cfg["device"])

    def pick(arg_value, cfg_value):
        return arg_value if arg_value is not None else cfg_value

    model_type     = pick(args.model_type,     cfg["model"].get("type"))
    sigma          = pick(args.sigma,          cfg["model"].get("sigma"))
    max_step       = pick(args.max_step,       cfg["model"].get("max_step"))
    lr             = pick(args.lr,             cfg["train"]["lr"])
    eta            = pick(args.eta,            cfg["model"].get("eta"))
    kernel_type    = pick(args.kernel_type,    cfg["model"].get("kernel_type"))
    use_grad_form  = pick(args.use_grad_form,  cfg["model"].get("use_grad_form"))
    loss_form      = pick(args.loss_form,      cfg["model"].get("loss_form"))
    kernel_norm    = pick(args.kernel_norm,    cfg["model"].get("kernel_norm"))
    loss_reduction = pick(args.loss_reduction, cfg["model"].get("loss_reduction"))

    if args.temperatures is not None:
        s = args.temperatures.strip()
        temperatures = [float(t) for t in s.split(",") if t.strip()] if s else None
    else:
        temperatures = cfg["model"].get("temperatures", None)
    if temperatures is not None and not isinstance(temperatures, list):
        raise ValueError(
            f"model.temperatures must be a list of floats or null, got {temperatures!r}"
        )
    if temperatures is not None and len(temperatures) == 0:
        temperatures = None

    required = {
        "model_type": model_type, "sigma": sigma, "max_step": max_step,
        "eta": eta, "kernel_type": kernel_type, "use_grad_form": use_grad_form,
        "loss_form": loss_form, "kernel_norm": kernel_norm,
        "loss_reduction": loss_reduction,
    }
    missing = [k for k, v in required.items() if v is None]
    if missing:
        raise ValueError(
            f"missing required fields: {missing}. Set them in configs/config.yaml or pass via CLI."
        )

    print(f"Device: {device}")
    print(f"Model: {model_type} | kernel: {kernel_type} | grad: {use_grad_form} | norm: {kernel_norm}")
    print(f"sigma={sigma}  eta={eta}  max_step={max_step}  lr={lr}")
    print(f"loss_form={loss_form}  loss_reduction={loss_reduction}")
    print(f"temperatures: {temperatures if temperatures is not None else f'[{sigma}] (single)'}")

    data_dir = Path(cfg["data"]["data_dir"])
    batch_size = cfg["data"]["batch_size"]
    seq_len = cfg["data"]["seq_len"]
    n_tsses = cfg["data"]["n_tsses"]
    signal_key = cfg["data"].get("signal_key", "signal_1c")
    num_workers = cfg["data"].get("num_workers", 0)
    pin_memory = cfg["data"].get("pin_memory", False)

    train_ds = PromoterDataset(
        data_dir=data_dir,
        split="train",
        seqlength=seq_len,
        n_tsses=n_tsses,
        rand_offset=cfg["data"].get("train_rand_offset", 10),
    )
    val_ds = PromoterDataset(
        data_dir=data_dir,
        split="valid",
        seqlength=seq_len,
        n_tsses=n_tsses,
        rand_offset=0,
    )
    test_ds = PromoterDataset(
        data_dir=data_dir,
        split="test",
        seqlength=seq_len,
        n_tsses=n_tsses,
        rand_offset=0,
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

    first = next(iter(train_loader))
    dim_signal = first[signal_key].shape[-1]
    print(f"signal key: {signal_key}  dim_signal={dim_signal}")

    backbone = PromoterModel(
        dim_noise=cfg["model"]["dim_noise"],
        dim_signal=dim_signal,
        hidden_dim=cfg["model"].get("hidden_dim", 256),
        alphabet_size=4,
    ).to(device)

    if model_type == "sphere":
        drift = DNADriftSphere(
            backbone=backbone,
            seq_len=seq_len,
            dim_noise=cfg["model"]["dim_noise"],
            device=device,
            sigma=sigma,
            max_step=max_step,
            eta=eta,
            kernel_type=kernel_type,
            use_grad_form=use_grad_form,
            loss_form=loss_form,
            kernel_norm=kernel_norm,
            temperatures=temperatures,
            loss_reduction=loss_reduction,
        ).to(device)
    elif model_type == "euclidean":
        drift = DNADrift(
            backbone=backbone,
            seq_len=seq_len,
            dim_noise=cfg["model"]["dim_noise"],
            device=device,
            sigma=sigma,
            max_step=max_step,
            eta=eta,
            kernel_type=kernel_type,
            use_grad_form=use_grad_form,
            loss_form=loss_form,
            kernel_norm=kernel_norm,
            temperatures=temperatures,
            loss_reduction=loss_reduction,
        ).to(device)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    print(f"Instantiated model:\n{drift}")

    cfg_train = TrainConfig(
        project=cfg["train"].get("project", "drifting-dna"),
        run_name=(None if os.environ.get("WANDB_SWEEP_ID") is not None else cfg["train"].get("run_name", None)),
        epochs=cfg["train"]["epochs"],
        lr=lr,
        warmup_steps=cfg["train"].get("warmup_steps", 1000),
        log_every=cfg["train"]["log_every"],
        eval_every=cfg["train"].get("eval_every", len(train_loader)),
        device=device,
        batch_size=batch_size,
        grad_clip=cfg["train"].get("grad_clip", 1.0),
        weight_decay=cfg["train"].get("weight_decay", 1e-2),
        ema_decay=cfg["train"].get("ema_decay", 0.999),
        signal_key=signal_key,
        sigma=sigma,
        eta=eta,
        max_step=max_step,
        model_type=model_type,
        kernel_type=kernel_type,
        use_grad_form=use_grad_form,
        loss_form=loss_form,
        kernel_norm=kernel_norm,
        temperatures=temperatures,
        loss_reduction=loss_reduction,
        early_stop_patience=cfg["train"].get("early_stop_patience", 3),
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
