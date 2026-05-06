from dataclasses import dataclass
from typing import Optional, List
import time
import math
import copy
import wandb
import torch
from torch import nn
from pathlib import Path

from task.promoter_task import evaluate_promoter_model


@dataclass
class TrainConfig:
    project: str = "drifting-dna"
    run_name: Optional[str] = None
    epochs: int = 50
    lr: float = 1e-4
    warmup_steps: int = 1000
    log_every: int = 50
    eval_every: int = 500
    device: str = "cpu"
    batch_size: int = 128
    grad_clip: Optional[float] = 1.0
    weight_decay: float = 1e-2
    ema_decay: float = 0.999
    signal_key: str = "signal_1c"
    sigma: float = 0.35
    data_dir: Optional[str] = None
    eta: float = 1.0
    max_step: float = 1.0
    model_type: str = "sphere"
    kernel_type: str = "gaussian"
    use_grad_form: bool = False
    loss_form: str = "clip"
    kernel_norm: str = "ratio"
    temperatures: Optional[List[float]] = None
    loss_reduction: str = "sum"

    early_stop_metric: str = "kmer_corr_k6"
    early_stop_patience: int = 3
    early_stop_min_delta: float = 1e-4


def update_ema(model: nn.Module, ema_model: nn.Module, decay: float):
    with torch.no_grad():
        for param, ema_param in zip(model.parameters(), ema_model.parameters()):
            ema_param.data.mul_(decay).add_(param.data, alpha=1.0 - decay)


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
        if step < cfg.warmup_steps:
            return float(step) / float(max(1, cfg.warmup_steps))
        return 1.0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda)

    use_amp = cfg.device.startswith("cuda")

    wandb.init(project=cfg.project, config=vars(cfg), name=cfg.run_name)

    steps_per_epoch = len(train_loader)
    print(f"Starting training: {steps_per_epoch} steps per epoch.")

    t0 = time.time()
    global_step = 0

    best_val_metric = float("-inf")
    best_val_step = 0
    num_bad_evals = 0
    stop_training = False

    best_ema_state = None
    best_val_metrics = None

    for epoch in range(1, cfg.epochs + 1):
        for batch in train_loader:
            global_step += 1

            target_x = batch["sequence"].float().to(cfg.device)
            signal = batch[cfg.signal_key].float().to(cfg.device)

            loss, stats = model.get_loss(target_x=target_x, signal=signal)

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
                    log_dict["loss"] = loss.item()
                    log_dict["lr"] = optim.param_groups[0]["lr"]
                    log_dict["grad_norm"] = float(grad_norm)
                    log_dict["time_sec"] = dt

                    for k, v in stats.items():
                        if isinstance(v, torch.Tensor) and v.numel() == 1:
                            log_dict[k] = v.item()

                    if not do_eval:
                        def _g(key, default=float("nan")):
                            v = stats.get(key, default)
                            return v.item() if isinstance(v, torch.Tensor) else v

                        print(
                            f"Step {global_step}/{total_steps} | "
                            f"Loss: {loss.item():.4e} | "
                            f"d+: {_g('dist_pos_mean'):.4f} | "
                            f"d-: {_g('dist_neg_mean'):.4f} | "
                            f"k+: {_g('k_pos_mean'):.3e} | "
                            f"k-: {_g('k_neg_mean'):.3e} | "
                            f"k-/k+: {_g('k_neg_over_k_pos_mean'):.2f} | "
                            f"V+: {_g('V_pos_norm_mean'):.3e} | "
                            f"V-: {_g('V_neg_norm_mean'):.3e} | "
                            f"cos(V+,V-): {_g('V_pos_neg_cos_mean'):.3f} | "
                            f"V_pre: {_g('V_norm_before_mean'):.3e} | "
                            f"V_post: {_g('V_norm_after_mean'):.3e} | "
                            f"|grad|: {float(grad_norm):.3e} | "
                            f"LR: {log_dict['lr']:.2e}"
                        )

                if do_eval:
                    print(f"\n--- Eval at step {global_step}, epoch {epoch} ---")

                    val_metrics = evaluate_promoter_model(
                        model=ema_model.net,
                        dataloader=val_loader,
                        device=cfg.device,
                        forward_fn=lambda net, batch: net(
                            torch.randn(
                                batch[cfg.signal_key].shape[0],
                                batch[cfg.signal_key].shape[1],
                                ema_model.dim_noise,
                                device=batch[cfg.signal_key].device,
                            ),
                            batch[cfg.signal_key],
                        ),
                    )

                    log_dict.update({f"val/{k}": v for k, v in val_metrics.items()})

                    print(
                        "Val -> "
                        + " | ".join(f"{k}: {v:.4f}" for k, v in val_metrics.items())
                    )

                    metric_name = cfg.early_stop_metric
                    if metric_name not in val_metrics:
                        raise KeyError(
                            f"Early stop metric '{metric_name}' not found in val_metrics. "
                            f"Available keys: {list(val_metrics.keys())}"
                        )

                    current_val_metric = float(val_metrics[metric_name])
                    improved = current_val_metric > (
                        best_val_metric + cfg.early_stop_min_delta
                    )

                    if improved:
                        best_val_metric = current_val_metric
                        best_val_step = global_step
                        num_bad_evals = 0

                        best_ema_state = {
                            k: v.detach().cpu().clone()
                            for k, v in ema_model.state_dict().items()
                        }
                        best_val_metrics = dict(val_metrics)

                        print(
                            f"New best val/{metric_name}: {best_val_metric:.6f} "
                            f"at step {best_val_step}"
                        )
                    else:
                        num_bad_evals += 1
                        print(
                            f"No improvement in val/{metric_name}. "
                            f"Best: {best_val_metric:.6f} at step {best_val_step} | "
                            f"Current: {current_val_metric:.6f} | "
                            f"Patience: {num_bad_evals}/{cfg.early_stop_patience}"
                        )

                    log_dict["best_val_metric"] = best_val_metric
                    log_dict["best_val_step"] = best_val_step
                    log_dict["early_stop/patience_used"] = num_bad_evals
                    log_dict["early_stop/patience_left"] = (
                        cfg.early_stop_patience - num_bad_evals
                    )

                    if num_bad_evals >= cfg.early_stop_patience:
                        print(
                            f"Early stopping triggered: no improvement in "
                            f"val/{metric_name} for {cfg.early_stop_patience} evals."
                        )
                        log_dict["early_stop/triggered"] = 1
                        stop_training = True
                    else:
                        log_dict["early_stop/triggered"] = 0

                wandb.log(log_dict)
                t0 = time.time()

            if stop_training:
                break

        if stop_training:
            break


    # Final test evaluation using best validation EMA model.
    if test_loader is not None and best_ema_state is not None:
        print(
            f"\n--- Final test evaluation using best EMA model "
            f"from step {best_val_step} ---"
        )

        ema_model.load_state_dict(best_ema_state)
        ema_model.to(cfg.device)
        ema_model.eval()

        test_metrics = evaluate_promoter_model(
            model=ema_model.net,
            dataloader=test_loader,
            device=cfg.device,
            forward_fn=lambda net, batch: net(
                torch.randn(
                    batch[cfg.signal_key].shape[0],
                    batch[cfg.signal_key].shape[1],
                    ema_model.dim_noise,
                    device=batch[cfg.signal_key].device,
                ),
                batch[cfg.signal_key],
            ),
        )

        print(
            "Test -> "
            + " | ".join(f"{k}: {v:.4f}" for k, v in test_metrics.items())
        )

        log_dict = {
            "best_val_metric": best_val_metric,
            "best_val_step": best_val_step,
        }

        if best_val_metrics is not None:
            log_dict.update({f"best_val/{k}": v for k, v in best_val_metrics.items()})

        log_dict.update({f"test/{k}": v for k, v in test_metrics.items()})

        wandb.log(log_dict)

    elif test_loader is not None:
        print("\nNo best EMA state was saved, so test evaluation was skipped.")

    wandb.finish()
