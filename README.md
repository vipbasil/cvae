# Multi-head Conditional Texture VAE (Conda project)

This directory turns the original Colab notebook into a reusable training project that you can run locally (CPU, Apple Silicon MPS, or CUDA). It reproduces the conditional VAE that reconstructs albedo/pattern/roughness/AO maps conditioned on biome labels extracted from `meta.json`.

## Setup

```bash
conda create -n multitex python=3.10 -y
conda activate multitex
pip install torch torchvision pillow opencv-python tqdm
```

## Dataset

Point the trainer at your texture bundle directory (e.g. `planet_dataset64_big`) where each `mat_XXXX` folder contains:

- `albedo.png` (RGB)
- `pattern.png`, `roughness.png`, `ao.png` (single-channel)
- `meta.json` with `biome`, `color`, `micro`, `topo`, `context`, `finish` (the trainer builds a conditioning vector that concatenates all of these attributes)

Optional files like `normal.png` are ignored for now.

## Training

```bash
python train.py /Users/vasilibraga/Downloads/cvae/planet_dataset64_big \
  --epochs 800 --batch-size 32 --lr 2e-4 --beta 5e-4 --device mps \
  --z-dim 128 --base-channels 96 --save-every 50
```

The trained weights land in `checkpoints/multitex_cvae.pth`, and with `--save-every 50` you’ll also get rolling checkpoints such as `multitex_cvae_epoch50.pth`. Adjust the `--device` flag if you want to force `cpu` or `cuda`.

> Note: 800 epochs on MPS can take several hours. Feel free to dial `--epochs` back down or tweak `--base-channels`/`--z-dim` for faster experiments; `--base-channels 64` reproduces the original notebook architecture.

## Sampling

After training you can generate texture maps by biome name:

```python
from src.multitex_cvae.train import sample_to_disk
sample_to_disk(
    "checkpoints/multitex_cvae.pth",
    biome="frozen",
    color="pale cyan arctic",
    micro="layered snow",
    topo="ice cracks",
    context="glacial biome ground",
    finish="snow matte",
    out_dir="samples/frozen",
    seed=42,
)
```

All conditioning arguments are optional (biome is required); unset fields fall back to a zero vector. The sampler writes four PNGs (`albedo`, `pattern`, `roughness`, `ao`) into the target folder.

## Reconstructions

To verify how well the model reproduces training samples, run:

```bash
python reconstruct.py checkpoints/multitex_cvae_mps.pth planet_dataset64_big --count 8
```

The script saves side-by-side original/reconstructed albedo maps (first row = ground truth, second = reconstruction) inside `recon_dbg/`, along with L1 stats for each sample.

## Interactive UI (FastAPI)

Launch the built-in FastAPI app, then open `http://127.0.0.1:8000` in your browser:

```bash
pip3 install -r requirements.txt
python3 app.py checkpoints/multitex_cvae_mps_long.pth --device mps --host 127.0.0.1 --port 8000
```

Pick attributes from the dropdowns, optionally set a seed and sample count (default 8), and click **Generate** to preview that many albedo renders inline.
