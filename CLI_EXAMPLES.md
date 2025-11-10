# CLI Examples

Quick reference for the commands you'll run most often with this CVAE project. All commands assume you're in the repo root (`/Users/vasilibraga/Downloads/cvae`) and have Conda available.

## Environment Setup

```bash
conda create -n cvae python=3.10 -y
conda activate cvae
pip3 install -r requirements.txt
pip3 install "numpy<2.0"
```

## Training Runs

### Fast sanity run (original-style model)

```bash
python3 train.py planet_dataset64_big \
  --epochs 40 --batch-size 32 --lr 2e-4 --beta 1e-3 --device mps \
  --z-dim 64 --base-channels 64 --num-workers 0 \
  --out checkpoints/multitex_cvae_fast.pth
```

### Long run with higher capacity + periodic checkpoints

```bash
python3 train.py planet_dataset64_big \
  --epochs 800 --batch-size 32 --lr 2e-4 --beta 5e-4 --device mps \
  --z-dim 128 --base-channels 96 --num-workers 0 \
  --save-every 50 \
  --out checkpoints/multitex_cvae_mps_long.pth
```

### Resume from a saved checkpoint (continue training)

```bash
python3 train.py planet_dataset64_big \
  --epochs 200 --batch-size 32 --lr 1e-4 --beta 5e-4 --device mps \
  --z-dim 128 --base-channels 96 --num-workers 0 \
  --out checkpoints/multitex_cvae_resume.pth \
  --save-every 25
```
*(Before running, copy the previous checkpoint to `checkpoints/multitex_cvae_resume.pth` so training appends new epochs and keeps mid-run saves.)*

## Sampling

### Single biome with full metadata

```python
python3 - <<'PY'
from src.multitex_cvae.train import sample_to_disk
sample_to_disk(
    "checkpoints/multitex_cvae_mps_long.pth",
    biome="frozen",
    color="pale cyan arctic",
    micro="layered snow",
    topo="ice cracks",
    context="glacial biome ground",
    finish="snow diffuse",
    seed=7,
    out_dir="samples/frozen_variant",
)
PY
```

### Batch of biome variants

```python
python3 - <<'PY'
from src.multitex_cvae.train import sample_to_disk

ckpt = "checkpoints/multitex_cvae_mps_long.pth"
variants = [
    dict(biome="volcanic", color="lava orange and black", micro="porous lava rock",
         topo="basalt cracks", context="volcanic biome terrain", finish="rough matte rock", seed=1),
    dict(biome="crystal", color="opal pastel crystal", micro="shattered glassy surface",
         topo="radial crystal pattern", context="gem biome terrain", finish="iridescent", seed=5),
    dict(biome="frozen", color="pale cyan arctic", micro="layered snow",
         topo="ice cracks", context="glacial biome ground", finish="snow diffuse", seed=7),
    dict(biome="tropical", color="green jungle colors", micro="leafy layered surface",
         topo="branching veins", context="lush jungle biome surface", finish="wet glossy", seed=9),
    dict(biome="desert", color="sand beige and ochre", micro="dusty porous soil",
         topo="sand ripples", context="arid desert biome surface", finish="dry matte", seed=11),
    dict(biome="synthetic", color="neon magenta and cyan", micro="geometric foam cells",
         topo="tech hex grid", context="synthetic biome surface", finish="plastic glossy", seed=13),
    dict(biome="aquatic", color="deep sea teal", micro="rippled gel surface",
         topo="water ripples", context="aquatic biome floor", finish="wet reflective", seed=15),
    dict(biome="metallic", color="steel silver", micro="brushed micro grooves",
         topo="panel seams", context="industrial biome surface", finish="polished metal", seed=17),
]

for spec in variants:
    out_dir = f"samples_batch/{spec['biome']}_seed{spec['seed']}"
    sample_to_disk(ckpt, out_dir=out_dir, **spec)
PY
```

## Reconstructions

Compare originals vs. reconstructions for quick quality checks:

```bash
python3 reconstruct.py checkpoints/multitex_cvae_mps_long.pth planet_dataset64_big \
  --count 8 --device mps --out-dir recon_dbg
```

Or pick specific indices (handy for periodic validation):

```bash
python3 reconstruct.py checkpoints/multitex_cvae_mps_long.pth planet_dataset64_big \
  --indices 0 50 100 150 --device mps --out-dir recon_dbg_epoch150
```

## Interactive UI (FastAPI)

```bash
python3 app.py checkpoints/multitex_cvae_mps_long.pth --device mps --host 127.0.0.1 --port 8000
```

Open the printed URL (default `http://127.0.0.1:8000`), choose attributes, set seed/count if desired (default 8 samples), and click **Generate** to view the albedo thumbnails.
