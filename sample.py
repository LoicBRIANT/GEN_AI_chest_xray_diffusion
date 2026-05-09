from __future__ import annotations
import argparse
from pathlib import Path

import torch

from src.dataset import NUM_CLASSES, labels_to_one_hot
from src.unet import UNet
from src.diffusion import GaussianDiffusion, DiffusionConfig
from src.visualize import save_grid, make_diffusion_gif


def load_from_checkpoint(path: str, device: torch.device, use_ema: bool = True):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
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
    state = ckpt["ema"] if (use_ema and "ema" in ckpt) else ckpt["model"]
    model.load_state_dict(state)
    model.eval()

    diffusion = GaussianDiffusion(
        DiffusionConfig(
            timesteps=cfg["diffusion"]["timesteps"],
            schedule=cfg["diffusion"]["schedule"],
        )
    ).to(device)
    return model, diffusion, cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--n", type=int, default=32, help="number of samples")
    parser.add_argument("--cls", type=int, default=0, help="0=NORMAL, 1=PNEUMONIA")
    parser.add_argument("--ddim_steps", type=int, default=50)
    parser.add_argument("--cfg_scale", type=float, default=2.0)
    parser.add_argument("--out", type=str, default="eval/graphes/samples.png")
    parser.add_argument("--gif", action="store_true")
    parser.add_argument("--use_ddpm", action="store_true", help="use DDPM instead of DDIM (slower)")
    parser.add_argument("--no_ema", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, diffusion, cfg = load_from_checkpoint(args.ckpt, device, use_ema=not args.no_ema)

    cls = torch.full((args.n,), args.cls, device=device, dtype=torch.long)
    cond = labels_to_one_hot(cls, NUM_CLASSES)
    shape = (args.n, cfg["data"]["in_channels"], cfg["data"]["image_size"], cfg["data"]["image_size"])

    save_every = 50 if args.gif else None
    if args.use_ddpm:
        samples, intermediates = diffusion.p_sample_ddpm(
            model, shape=shape, cond=cond, cfg_scale=args.cfg_scale, device=device, save_every=save_every,
        )
    else:
        samples, intermediates = diffusion.p_sample_ddim(
            model, shape=shape, num_steps=args.ddim_steps, eta=0.0,
            cond=cond, cfg_scale=args.cfg_scale, device=device,
            save_every=max(1, args.ddim_steps // 20) if args.gif else None,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_grid(samples, out_path, nrow=8, title=f"class={args.cls} cfg={args.cfg_scale}")
    print(f"saved {out_path}")
    if args.gif and intermediates:
        gif_path = out_path.with_suffix(".gif")
        make_diffusion_gif(intermediates, gif_path)
        print(f"saved {gif_path}")


if __name__ == "__main__":
    main()
