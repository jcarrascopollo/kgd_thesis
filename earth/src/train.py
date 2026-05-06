from dataclasses import dataclass
from typing import Optional
import time
import math
import copy
import wandb
import torch
import matplotlib
from pathlib import Path

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from torch import nn

from task.earth_dataset import evaluate_earth_model


@dataclass
class TrainConfig:
    project: str = "drifting-earth"
    run_name: Optional[str] = None
    epochs: int = 50
    lr: float = 1e-4
    warmup_steps: int = 1000
    log_every: int = 50
    eval_every: int = 100
    device: str = "cpu"
    batch_size: int = 256
    grad_clip: Optional[float] = 1.0
    weight_decay: float = 1e-2
    ema_decay: float = 0.999
    temperature: float = 0.02
    mmd_gamma: float = 1.0
    kernel_type: str = "gaussian"  # "gaussian" or "laplace"
    use_grad_form: bool = False

    # model selection
    selection_metric: str = "mmd"
    selection_mode: str = "min"  # "min" or "max"
    n_eval_repeats: int = 10

    # visualization
    log_eval_figure: bool = True
    viz_max_points: int = 10000
    viz_every_eval: int = 1
    save_eval_frames: bool = False
    eval_frames_dir: str = "wandb_eval_frames"
    eval_gif_name: str = "earth_progress.gif"
    gif_fps: int = 8

    # early stopping
    early_stopping_start_step: int = 100
    early_stopping_patience: int = 10


def update_ema(model: nn.Module, ema_model: nn.Module, decay: float):
    with torch.no_grad():
        for param, ema_param in zip(model.parameters(), ema_model.parameters()):
            ema_param.data.mul_(decay).add_(param.data, alpha=1.0 - decay)


def is_better(new_value: float, best_value: float | None, mode: str) -> bool:
    if best_value is None:
        return True
    if mode == "min":
        return new_value < best_value
    if mode == "max":
        return new_value > best_value
    raise ValueError(f"Unknown selection_mode: {mode}")


def averaged_eval(model, dataloader, cfg, return_samples=False):
    vals = []
    viz_payload = None

    for k in range(cfg.n_eval_repeats):
        want_samples = return_samples and (k == 0)
        out = evaluate_earth_model(
            model=model,
            dataloader=dataloader,
            device=cfg.device,
            gamma=cfg.mmd_gamma,
            return_samples=want_samples,
        )

        if want_samples:
            metrics, viz_payload = out
        else:
            metrics = out

        vals.append(metrics)

    mean_metrics = {k: sum(v[k] for v in vals) / len(vals) for k in vals[0]}
    std_metrics = {
        k: (sum((v[k] - mean_metrics[k]) ** 2 for v in vals) / len(vals)) ** 0.5
        for k in vals[0]
    }
    return mean_metrics, std_metrics, viz_payload


def train(
    model: nn.Module,
    train_loader,
    val_loader,
    test_loader,
    cfg: TrainConfig,
) -> None:
    model.to(cfg.device)
    model.train()

    ema_model = copy.deepcopy(model)
    for param in ema_model.parameters():
        param.requires_grad_(False)
    ema_model.eval()

    optim = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        betas=(0.9, 0.95),
        weight_decay=cfg.weight_decay,
    )

    total_steps = cfg.epochs * len(train_loader)

    def lr_lambda(step):
        if cfg.warmup_steps <= 0:
            return 1.0
        if step < cfg.warmup_steps:
            return float(step) / float(max(1, cfg.warmup_steps))
        return 1.0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda)

    use_amp = cfg.device.startswith("cuda")
    amp_dtype = torch.bfloat16

    steps_per_epoch = len(train_loader)
    print(f"Starting training: {steps_per_epoch} steps per epoch.")

    t0 = time.time()
    global_step = 0

    best_metric = None
    best_step = None
    best_epoch = None
    best_val_metrics = None
    best_ema_state = copy.deepcopy(ema_model.state_dict())
    evals_without_improvement = 0
    should_stop = False

    for epoch in range(1, cfg.epochs + 1):
        for batch in train_loader:
            global_step += 1

            X_pos = batch["x"].float().to(cfg.device)

            with torch.autocast(
                device_type=cfg.device, dtype=amp_dtype, enabled=use_amp
            ):
                loss, stats = model.get_loss(X_pos=X_pos)

            if not torch.isfinite(loss):
                raise RuntimeError("Loss is not finite")

            optim.zero_grad(set_to_none=True)
            loss.backward()

            if cfg.grad_clip is not None:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), cfg.grad_clip
                )
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float("inf")
                )

            optim.step()
            scheduler.step()
            update_ema(model, ema_model, cfg.ema_decay)

            do_log = (global_step % cfg.log_every == 0) or (global_step == 1)
            do_eval = (global_step % cfg.eval_every == 0) or (
                epoch == cfg.epochs and global_step % steps_per_epoch == 0
            )

            if do_log or do_eval:
                log_dict = {
                    "step": global_step,
                    "epoch": epoch,
                }

                if do_log:
                    dt = time.time() - t0
                    log_dict["train/loss"] = loss.item()
                    log_dict["train/lr"] = optim.param_groups[0]["lr"]
                    log_dict["train/grad_norm"] = float(grad_norm)
                    log_dict["train/time_sec"] = dt

                    for k, v in stats.items():
                        if isinstance(v, torch.Tensor) and v.numel() == 1:
                            log_dict[f"train/{k}"] = v.item()

                    if not do_eval:
                        print(
                            f"Step {global_step}/{total_steps} | "
                            f"Loss: {loss.item():.4f} | "
                            f"LR: {log_dict['train/lr']:.2e} | "
                            f"time: {dt:.2f}s"
                        )

                if do_eval:
                    print(f"\n--- Validation at step {global_step}, epoch {epoch} ---")

                    val_mean, val_std, viz_payload = averaged_eval(
                        model=ema_model,
                        dataloader=val_loader,
                        cfg=cfg,
                        return_samples=cfg.log_eval_figure,
                    )

                    print(
                        "Val -> "
                        + " | ".join(f"{k}_mean: {v:.4f}" for k, v in val_mean.items())
                        + " | "
                        + " | ".join(f"{k}_std: {v:.4f}" for k, v in val_std.items())
                    )

                    log_dict.update({f"val/{k}_mean": v for k, v in val_mean.items()})
                    log_dict.update({f"val/{k}_std": v for k, v in val_std.items()})

                    if cfg.selection_metric not in val_mean:
                        raise KeyError(
                            f"selection_metric='{cfg.selection_metric}' not found in "
                            f"validation metrics: {list(val_mean.keys())}"
                        )

                    current_metric = val_mean[cfg.selection_metric]
                    log_dict["val/selection_metric"] = current_metric

                    improved = is_better(
                        current_metric,
                        best_metric,
                        cfg.selection_mode,
                    )

                    if improved:
                        best_metric = current_metric
                        best_step = global_step
                        best_epoch = epoch
                        best_val_metrics = copy.deepcopy(val_mean)
                        best_ema_state = copy.deepcopy(ema_model.state_dict())
                        evals_without_improvement = 0

                        print(
                            f"New best model at step {best_step}, epoch {best_epoch}: "
                            f"{cfg.selection_metric}={best_metric:.6f}"
                        )

                        wandb.summary["best_step"] = best_step
                        wandb.summary["best_epoch"] = best_epoch
                        wandb.summary[f"best_val/{cfg.selection_metric}"] = best_metric

                        for k, v in best_val_metrics.items():
                            wandb.summary[f"best_val/{k}"] = v
                    else:
                        if global_step >= cfg.early_stopping_start_step:
                            evals_without_improvement += 1

                        print(
                            f"No improvement in {cfg.selection_metric}. "
                            f"Patience: {evals_without_improvement}/"
                            f"{cfg.early_stopping_patience}"
                        )

                        if evals_without_improvement >= cfg.early_stopping_patience:
                            print(
                                f"Early stopping triggered at step {global_step}, epoch {epoch}."
                            )
                            should_stop = True

                    log_dict["early_stop/patience_used"] = evals_without_improvement
                    log_dict["early_stop/patience_left"] = (
                        cfg.early_stopping_patience - evals_without_improvement
                    )

                wandb.log(log_dict)
                t0 = time.time()
                if should_stop:
                    break
        if should_stop:
            break

    ema_model.load_state_dict(best_ema_state)
    ema_model.eval()

    final_test_metrics, final_test_std, _ = averaged_eval(
        model=ema_model,
        dataloader=test_loader,
        cfg=cfg,
        return_samples=False,
    )

    print("\nFinal evaluation on test set using BEST validation checkpoint:")
    print(f"Best checkpoint: epoch={best_epoch}, step={best_step}")
    for k, v in final_test_metrics.items():
        print(f"{k}: {v:.4f} ± {final_test_std[k]:.4f}")

    log_dict = {
        "best/step": best_step,
        "best/epoch": best_epoch,
    }
    log_dict.update({f"best_val/{k}": v for k, v in best_val_metrics.items()})
    log_dict.update({f"test/{k}_mean": v for k, v in final_test_metrics.items()})
    log_dict.update({f"test/{k}_std": v for k, v in final_test_std.items()})

    wandb.log(log_dict)

    for k, v in log_dict.items():
        wandb.summary[k] = v

    wandb.finish()


def _subsample_points(x: torch.Tensor, max_points: int) -> torch.Tensor:
    if x.shape[0] <= max_points:
        return x
    idx = torch.randperm(x.shape[0])[:max_points]
    return x[idx]


def make_earth_figure(
    real_x: torch.Tensor,
    gen_x: torch.Tensor,
    title: str | None = None,
    max_points: int = 2000,
    plot_real: bool = True,
    plot_generated: bool = True,
):
    real_x = real_x.numpy()
    gen_x = gen_x.numpy()

    fig = plt.figure(figsize=(5, 5), facecolor="white")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("white")

    u = np.linspace(0.0, 2.0 * np.pi, 80)
    v = np.linspace(0.0, np.pi, 40)
    xs = np.outer(np.cos(u), np.sin(v))
    ys = np.outer(np.sin(u), np.sin(v))
    zs = np.outer(np.ones_like(u), np.cos(v))

    ax.plot_wireframe(
        xs,
        ys,
        zs,
        rstride=3,
        cstride=3,
        color="lightgray",
        linewidth=0.6,
        alpha=0.8,
    )

    if plot_real:
        ax.scatter(
            real_x[:, 0],
            real_x[:, 1],
            real_x[:, 2],
            s=6,
            alpha=0.55,
            depthshade=False,
            color="blue",
        )

    if plot_generated:
        ax.scatter(
            gen_x[:, 0],
            gen_x[:, 1],
            gen_x[:, 2],
            s=6,
            alpha=0.85,
            depthshade=False,
            color="green",
        )

    lim = 1.02
    ax.set_xlim([-lim, lim])
    ax.set_ylim([-lim, lim])
    ax.set_zlim([-lim, lim])
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()
    ax.view_init(elev=18, azim=35)

    try:
        ax.dist = 7
    except Exception:
        pass

    if title is not None:
        fig.suptitle(title, y=0.93)

    plt.tight_layout(pad=0)
    return fig


def save_eval_figure(fig, frames_dir: str, global_step: int):
    frames_path = Path(frames_dir)
    frames_path.mkdir(parents=True, exist_ok=True)
    frame_path = frames_path / f"frame_{global_step:07d}.png"
    fig.savefig(frame_path, dpi=160, bbox_inches="tight")
    return frame_path
