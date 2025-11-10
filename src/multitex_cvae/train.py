from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .data import (
    TextureBundleDataset,
    build_condition_vector,
    condition_vocab_from_dict,
    load_condition_vocab,
)
from .model import MultiTexCVAE


@dataclass
class TrainerConfig:
    data_root: str
    epochs: int = 800
    batch_size: int = 32
    lr: float = 2e-4
    beta: float = 5e-4
    img_size: int = 64
    num_workers: int = 2
    device: Optional[str] = None
    out_path: str = "checkpoints/multitex_cvae.pth"
    z_dim: int = 128
    base_channels: int = 96
    save_every: int = 0  # epochs; 0 disables periodic checkpointing


def kl_loss(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())


def l1(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.abs(a - b))


def train_model(cfg: TrainerConfig) -> str:
    device = cfg.device or (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
        else "cpu"
    )
    vocab = load_condition_vocab()
    dataset = TextureBundleDataset(cfg.data_root, img_size=cfg.img_size, vocab=vocab)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)

    model = MultiTexCVAE(
        in_channels=6,
        z_dim=cfg.z_dim,
        cond_dim=vocab.total_dim,
        image_size=cfg.img_size,
        base_channels=cfg.base_channels,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    for epoch in range(cfg.epochs):
        model.train()
        total = 0.0
        for batch in tqdm(loader, desc=f"epoch {epoch+1}/{cfg.epochs}"):
            x_in = batch["input"].to(device)
            cond = batch["cond"].to(device)
            out = model(x_in, cond)

            loss_albedo = l1(out["albedo"], batch["albedo"].to(device))
            loss_pattern = l1(out["pattern"], batch["pattern"].to(device))
            loss_rough = l1(out["roughness"], batch["roughness"].to(device))
            loss_ao = l1(out["ao"], batch["ao"].to(device))
            loss_k = kl_loss(out["mu"], out["logvar"])
            loss = loss_albedo * 3.0 + loss_pattern + loss_rough + loss_ao + cfg.beta * loss_k

            opt.zero_grad()
            loss.backward()
            opt.step()

            total += loss.item()

        avg_loss = total / len(loader)
        print(f"Epoch {epoch+1}/{cfg.epochs} - Loss: {avg_loss:.4f}")
        if cfg.save_every and (epoch + 1) % cfg.save_every == 0:
            _save_checkpoint(
                model,
                vocab,
                cfg,
                Path(cfg.out_path),
                suffix=f"_epoch{epoch+1}",
            )

    final_path = _save_checkpoint(model, vocab, cfg, Path(cfg.out_path))
    print("Saved weights to", final_path)
    return str(final_path)


def _save_checkpoint(model, vocab, cfg, out_path: Path, suffix: str | None = None) -> Path:
    if suffix:
        stem = out_path.stem + suffix
        out_path = out_path.with_name(stem + out_path.suffix)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": cfg.__dict__,
            "vocab": vocab.to_dict(),
        },
        out_path,
    )
    return out_path


def sample_to_disk(
    checkpoint_path: str,
    *,
    biome: str,
    color: Optional[str] = None,
    micro: Optional[str] = None,
    topo: Optional[str] = None,
    context: Optional[str] = None,
    finish: Optional[str] = None,
    out_dir: str = "samples",
    seed: Optional[int] = None,
):
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    vocab = condition_vocab_from_dict(ckpt["vocab"])
    cfg = ckpt.get("config", {})
    z_dim = cfg.get("z_dim", 64)
    base_channels = cfg.get("base_channels", 64)
    img_size = cfg.get("img_size", 64)

    model = MultiTexCVAE(
        cond_dim=vocab.total_dim,
        z_dim=z_dim,
        base_channels=base_channels,
        image_size=img_size,
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    if seed is not None:
        torch.manual_seed(seed)

    meta = {
        "biome": biome,
        "color": color,
        "micro": micro,
        "topo": topo,
        "context": context,
        "finish": finish,
    }
    cond = build_condition_vector(meta, vocab).unsqueeze(0).to(device)
    z = torch.randn(1, 64, device=device)
    maps = model.decode(z, cond)

    import torchvision.utils as vutils

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    vutils.save_image(maps["albedo"], out_path / f"{biome}_albedo.png", normalize=True)
    vutils.save_image(maps["pattern"], out_path / f"{biome}_pattern.png", normalize=True)
    vutils.save_image(maps["roughness"], out_path / f"{biome}_roughness.png", normalize=True)
    vutils.save_image(maps["ao"], out_path / f"{biome}_ao.png", normalize=True)
    print("Samples written to", out_path)
