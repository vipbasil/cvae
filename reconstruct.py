#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torchvision.utils as vutils

from src.multitex_cvae.data import TextureBundleDataset, condition_vocab_from_dict
from src.multitex_cvae.model import MultiTexCVAE


def parse_args():
    parser = argparse.ArgumentParser(
        description="Reconstruct dataset samples with the trained MultiTexCVAE."
    )
    parser.add_argument("checkpoint", help="Path to the saved .pth file")
    parser.add_argument("data_root", help="Dataset root containing mat_* folders")
    parser.add_argument(
        "--img-size",
        type=int,
        default=64,
        help="Resize used when the model was trained (default: 64)",
    )
    parser.add_argument(
        "--indices",
        type=int,
        nargs="*",
        help="Specific dataset indices to reconstruct (falls back to --count)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=8,
        help="Number of samples starting from zero if --indices is not supplied",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Force device (cuda|mps|cpu); auto-detected when omitted",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="recon_dbg",
        help="Directory to write comparison images",
    )
    return parser.parse_args()


def resolve_device(force: str | None) -> str:
    if force:
        return force
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading checkpoint:", args.checkpoint)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    vocab = condition_vocab_from_dict(ckpt["vocab"])
    cfg = ckpt.get("config", {})
    img_size = cfg.get("img_size", args.img_size)
    z_dim = cfg.get("z_dim", 64)
    base_channels = cfg.get("base_channels", 64)

    dataset = TextureBundleDataset(args.data_root, img_size=img_size, vocab=vocab)
    model = MultiTexCVAE(cond_dim=vocab.total_dim, z_dim=z_dim, base_channels=base_channels, image_size=img_size)
    model.load_state_dict(ckpt["model_state"])

    device = resolve_device(args.device)
    model.to(device)
    model.eval()

    if args.indices:
        indices = args.indices
    else:
        indices = list(range(min(args.count, len(dataset))))

    print(f"Reconstructing {len(indices)} samples on {device}")

    for idx in indices:
        sample = dataset[idx]
        x = sample["input"].unsqueeze(0).to(device)
        cond = sample["cond"].unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(x, cond)
        recon = out["albedo"][0].cpu()
        target = sample["albedo"]
        l1 = torch.mean(torch.abs(recon - target)).item()
        grid = torch.stack([target, recon])
        save_path = out_dir / f"{sample['folder']}_orig_recon.png"
        vutils.save_image(grid, save_path, nrow=2, normalize=True)
        print(
            f"idx {idx:04d} | folder {sample['folder']} | biome {sample['meta'].get('biome')} | L1 {l1:.4f} -> {save_path}"
        )


if __name__ == "__main__":
    main()
