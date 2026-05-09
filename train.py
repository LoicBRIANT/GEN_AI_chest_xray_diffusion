from __future__ import annotations
import argparse
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from src.dataset import ChestXrayDataset, NUM_CLASSES, labels_to_one_hot, cfg_label_drop
from src.unet import UNet
from src.diffusion import GaussianDiffusion, DiffusionConfig
from src.ema import EMA
from src.visualize import save_grid, plot_loss


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_lr(step: int, base_lr: float, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.1) -> float:
    """Warmup lineaire puis cosine annealing."""
    if step < warmup_steps:
        return base_lr * step / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, progress)
    return base_lr * (min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main(config_path: str = "config.yaml") -> None:
    cfg = load_config(config_path)
    set_seed(cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    # ----- DATA -----
    train_root = Path(cfg["paths"]["data_root"]) / "train"
    train_ds = ChestXrayDataset(train_root, image_size=cfg["data"]["image_size"], train=True)
    print(f"[data] train: {len(train_ds)} images, classes: {train_ds.class_counts}")

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=True,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=cfg["data"]["pin_memory"] and device.type == "cuda",
        drop_last=True,
        persistent_workers=cfg["data"]["num_workers"] > 0,
    )

    # ----- MODEL -----
    model = UNet(
        in_channels=cfg["data"]["in_channels"],
        base_channels=cfg["model"]["base_channels"],
        channel_mults=tuple(cfg["model"]["channel_mults"]),
        num_res_blocks=cfg["model"]["num_res_blocks"],
        attn_resolutions=tuple(cfg["model"]["attn_resolutions"]),
        num_classes=cfg["data"]["num_classes"],
        time_emb_dim=cfg["model"]["time_emb_dim"],
        dropout=cfg["model"]["dropout"],
        image_size=cfg["data"]["image_size"],
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[model] {n_params:.2f}M parametres")

    diffusion = GaussianDiffusion(
        DiffusionConfig(
            timesteps=cfg["diffusion"]["timesteps"],
            schedule=cfg["diffusion"]["schedule"],
        )
    ).to(device)

    ema = EMA(model, decay=cfg["training"]["ema_decay"])

    # ----- OPTIM -----
    optim = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"],
        betas=(0.9, 0.999),
    )

    use_amp = cfg["training"]["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    print(f"[amp] {use_amp}")

    # ----- TRAIN LOOP -----
    ckpt_dir = Path(cfg["paths"]["checkpoints"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    graph_dir = Path(cfg["paths"]["graphes"])
    graph_dir.mkdir(parents=True, exist_ok=True)

    total_steps = len(train_loader) * cfg["training"]["epochs"]
    losses_per_step: list[float] = []
    global_step = 0
    best_loss = float("inf")
    t0 = time.time()

    for epoch in range(cfg["training"]["epochs"]):
        model.train()
        epoch_losses = []
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            cond = labels_to_one_hot(y, NUM_CLASSES)
            cond = cfg_label_drop(cond, p_uncond=cfg["training"]["cfg_label_drop_prob"])

            t = torch.randint(0, diffusion.num_timesteps, (x.size(0),), device=device, dtype=torch.long)

            # update LR (per-step)
            lr = get_lr(global_step, cfg["training"]["lr"], cfg["training"]["warmup_steps"], total_steps)
            for g in optim.param_groups:
                g["lr"] = lr

            optim.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = diffusion.training_loss(model, x, t, cond=cond)
                scaler.scale(loss).backward()
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["grad_clip"])
                scaler.step(optim)
                scaler.update()
            else:
                loss = diffusion.training_loss(model, x, t, cond=cond)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["grad_clip"])
                optim.step()

            ema.update(model)
            epoch_losses.append(loss.item())
            losses_per_step.append(loss.item())

            if global_step % cfg["training"]["log_every_steps"] == 0:
                elapsed = time.time() - t0
                print(
                    f"[ep {epoch:3d} step {global_step:6d}] loss={loss.item():.4f} "
                    f"lr={lr:.2e} elapsed={elapsed:.0f}s"
                )
            global_step += 1

        mean_loss = float(np.mean(epoch_losses))
        print(f"[ep {epoch:3d}] mean loss = {mean_loss:.4f}")

        # ----- save checkpoints -----
        if (epoch + 1) % cfg["training"]["save_every_epochs"] == 0 or epoch == cfg["training"]["epochs"] - 1:
            torch.save(
                {
                    "epoch": epoch,
                    "global_step": global_step,
                    "model": model.state_dict(),
                    "ema": ema.state_dict(),
                    "optim": optim.state_dict(),
                    "config": cfg,
                },
                ckpt_dir / f"ckpt_ep{epoch:03d}.pt",
            )
            torch.save(
                {"model": model.state_dict(), "ema": ema.state_dict(), "config": cfg},
                ckpt_dir / "last.pt",
            )

        if mean_loss < best_loss:
            best_loss = mean_loss
            torch.save(
                {"model": model.state_dict(), "ema": ema.state_dict(), "config": cfg},
                ckpt_dir / "best.pt",
            )

        # ----- sample preview -----
        if (epoch + 1) % cfg["training"]["sample_every_epochs"] == 0 or epoch == cfg["training"]["epochs"] - 1:
            ema.ema_model.eval()
            with torch.no_grad():
                cls = torch.full((cfg["sampling"]["num_samples"],), cfg["sampling"]["default_class"], device=device, dtype=torch.long)
                cond_eval = labels_to_one_hot(cls, NUM_CLASSES)
                samples, _ = diffusion.p_sample_ddim(
                    ema.ema_model,
                    shape=(cfg["sampling"]["num_samples"], cfg["data"]["in_channels"], cfg["data"]["image_size"], cfg["data"]["image_size"]),
                    num_steps=cfg["sampling"]["ddim_steps"],
                    eta=cfg["sampling"]["ddim_eta"],
                    cond=cond_eval,
                    cfg_scale=cfg["sampling"]["cfg_scale"],
                    device=device,
                )
            save_grid(samples, graph_dir / f"samples_ep{epoch:03d}.png", nrow=8, title=f"Epoch {epoch}")
            plot_loss(losses_per_step, graph_dir / "loss_curve.png")

    print(f"[done] training finished in {(time.time() - t0)/60:.1f} min")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()
    main(args.config)
