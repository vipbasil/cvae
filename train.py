#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

from src.multitex_cvae import TrainerConfig, train_model


def main():
    parser = argparse.ArgumentParser(description="Train the multi-head conditional texture VAE")
    parser.add_argument("data_root", help="Path to the dataset containing mat_* folders")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--beta", type=float, default=5e-4)
    parser.add_argument("--img-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", type=str, default=None, help="Force device (cuda|cpu|mps)")
    parser.add_argument("--out", type=str, default="checkpoints/multitex_cvae.pth")
    parser.add_argument("--z-dim", type=int, default=128, help="Latent dimension size")
    parser.add_argument(
        "--base-channels",
        type=int,
        default=96,
        help="Base channel count for the encoder/decoder (64 matches the original notebook)",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=0,
        help="Save a checkpoint every N epochs (0 disables mid-run saves)",
    )
    args = parser.parse_args()

    cfg = TrainerConfig(
        data_root=args.data_root,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        beta=args.beta,
        img_size=args.img_size,
        num_workers=args.num_workers,
        device=args.device,
        out_path=args.out,
        z_dim=args.z_dim,
        base_channels=args.base_channels,
        save_every=args.save_every,
    )
    train_model(cfg)


if __name__ == "__main__":
    main()
