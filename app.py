#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import json
import os
from dataclasses import dataclass
from io import BytesIO
from typing import Optional

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from starlette.middleware.cors import CORSMiddleware
import uvicorn

from src.multitex_cvae.data import (
    ConditionVocab,
    build_condition_vector,
    condition_vocab_from_dict,
)
from src.multitex_cvae.model import MultiTexCVAE


@dataclass
class ModelState:
    model: MultiTexCVAE
    vocab: ConditionVocab
    device: str
    z_dim: int


app = FastAPI(title="Multi-head Texture CVAE")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATE: Optional[ModelState] = None
ENV_CHECKPOINT = "CVAE_CHECKPOINT"
ENV_DEVICE = "CVAE_DEVICE"


class GeneratePayload(BaseModel):
    biome: str
    color: str
    micro: str
    topo: str
    context: str
    finish: str
    seed: Optional[int] = None
    count: Optional[int] = 1


def select_device(preferred: Optional[str]) -> str:
    if preferred:
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def tensor_to_image(t: torch.Tensor) -> np.ndarray:
    t = t.detach().cpu().clamp(0, 1)
    if t.size(0) == 1:
        t = t.repeat(3, 1, 1)
    return (t.permute(1, 2, 0).numpy() * 255).astype("uint8")


def image_to_data_url(img: np.ndarray) -> str:
    from PIL import Image

    pil = Image.fromarray(img)
    buffer = BytesIO()
    pil.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def load_model(checkpoint: str, device: str) -> ModelState:
    ckpt = torch.load(checkpoint, map_location="cpu")
    vocab = condition_vocab_from_dict(ckpt["vocab"])
    cfg = ckpt.get("config", {})
    z_dim = int(cfg.get("z_dim", 64))
    base_channels = int(cfg.get("base_channels", 64))
    image_size = int(cfg.get("img_size", 64))

    model = MultiTexCVAE(
        cond_dim=vocab.total_dim,
        z_dim=z_dim,
        base_channels=base_channels,
        image_size=image_size,
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return ModelState(model=model, vocab=vocab, device=device, z_dim=z_dim)


def ensure_state() -> ModelState:
    global STATE
    if STATE is None:
        raise HTTPException(status_code=500, detail="Model not initialized on this worker.")
    return STATE


@app.on_event("startup")
async def _load_state():
    global STATE
    checkpoint = os.environ.get(ENV_CHECKPOINT)
    if not checkpoint:
        raise RuntimeError("Environment variable CVAE_CHECKPOINT is not set.")
    device_pref = os.environ.get(ENV_DEVICE)
    device = select_device(device_pref if device_pref else None)
    STATE = load_model(checkpoint, device)


@app.get("/", response_class=HTMLResponse)
async def index():
    state = ensure_state()
    vocab_json = json.dumps(
        {
            "biome": state.vocab.biome.tokens,
            "color": state.vocab.color.tokens,
            "micro": state.vocab.micro.tokens,
            "topo": state.vocab.topo.tokens,
            "context": state.vocab.context.tokens,
            "finish": state.vocab.finish.tokens,
        }
    )
    html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Multi-head Texture CVAE</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 2rem; }}
    label {{ display:block; margin-top: 1rem; font-weight: bold; }}
    select, input {{ width: 300px; padding: 0.4rem; }}
    .images {{ display: grid; grid-template-columns: repeat(2, 300px); gap: 1rem; margin-top: 2rem; }}
    img {{ width: 300px; border: 1px solid #ccc; }}
    button {{ margin-top: 1.5rem; padding: 0.5rem 1.5rem; }}
  </style>
</head>
<body>
  <h1>Multi-head Texture CVAE</h1>
  <p>Select biome attributes, optionally set a random seed and sample count, then click Generate to preview multiple albedo maps.</p>
  <div id="controls"></div>
  <button id="generate">Generate</button>
  <p id="status"></p>
  <div>
    <strong>Albedo Samples</strong>
    <div class="images" id="albedo-grid"></div>
  </div>
  <script>
    const vocab = {vocab_json};
    const fields = ["biome","color","micro","topo","context","finish"];
    const controls = document.getElementById('controls');
    fields.forEach(field => {{
      const label = document.createElement('label');
      label.textContent = field.charAt(0).toUpperCase() + field.slice(1);
      const select = document.createElement('select');
      select.id = field;
      vocab[field].forEach(option => {{
        const opt = document.createElement('option');
        opt.value = option;
        opt.textContent = option;
        select.appendChild(opt);
      }});
      controls.appendChild(label);
      controls.appendChild(select);
    }});
    const seedLabel = document.createElement('label');
    seedLabel.textContent = 'Random Seed (optional integer)';
    const seedInput = document.createElement('input');
    seedInput.type = 'number';
    seedInput.id = 'seed';
    seedInput.placeholder = 'Leave blank for random';
    controls.appendChild(seedLabel);
    controls.appendChild(seedInput);

    const countLabel = document.createElement('label');
    countLabel.textContent = 'Number of samples (1-16)';
    const countInput = document.createElement('input');
    countInput.type = 'number';
    countInput.id = 'count';
    countInput.min = '1';
    countInput.max = '16';
    countInput.value = '8';
    controls.appendChild(countLabel);
    controls.appendChild(countInput);

    document.getElementById('generate').addEventListener('click', async () => {{
      document.getElementById('status').textContent = 'Generating...';
      const payload = {{
        biome: document.getElementById('biome').value,
        color: document.getElementById('color').value,
        micro: document.getElementById('micro').value,
        topo: document.getElementById('topo').value,
        context: document.getElementById('context').value,
        finish: document.getElementById('finish').value,
        seed: seedInput.value ? parseInt(seedInput.value) : null,
        count: countInput.value ? parseInt(countInput.value) : 1,
      }};
      try {{
        const res = await fetch('/generate', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify(payload),
        }});
        if (!res.ok) throw new Error(await res.text());
        const data = await res.json();
        const grid = document.getElementById('albedo-grid');
        grid.innerHTML = '';
        data.albedo.forEach(url => {{
          const img = document.createElement('img');
          img.src = url;
          grid.appendChild(img);
        }});
        document.getElementById('status').textContent = '';
      }} catch (err) {{
        document.getElementById('status').textContent = 'Error: ' + err;
        console.error(err);
      }}
    }});
  </script>
</body>
</html>
"""
    return HTMLResponse(content=html)


@app.post("/generate")
async def generate(payload: GeneratePayload):
    state = ensure_state()
    meta = {
        "biome": payload.biome,
        "color": payload.color,
        "micro": payload.micro,
        "topo": payload.topo,
        "context": payload.context,
        "finish": payload.finish,
    }
    cond = build_condition_vector(meta, state.vocab).unsqueeze(0).to(state.device)
    count = max(1, min(payload.count or 1, 16))
    images = []
    for i in range(count):
        if payload.seed is not None:
            seed = payload.seed + i
            torch.manual_seed(seed)
            np.random.seed(seed)
        z = torch.randn(1, state.z_dim, device=state.device)
        maps = state.model.decode(z, cond)
        images.append(image_to_data_url(tensor_to_image(maps["albedo"][0])))
    return JSONResponse({"albedo": images})


def parse_args():
    parser = argparse.ArgumentParser(description="Launch FastAPI UI for the CVAE sampler.")
    parser.add_argument("checkpoint", help="Path to the trained checkpoint (.pth)")
    parser.add_argument("--device", type=str, default=None, help="Device override (cuda|mps|cpu)")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true", help="Enable uvicorn auto-reload")
    return parser.parse_args()


def main():
    args = parse_args()
    os.environ[ENV_CHECKPOINT] = os.path.abspath(args.checkpoint)
    if args.device:
        os.environ[ENV_DEVICE] = args.device
    elif ENV_DEVICE in os.environ:
        del os.environ[ENV_DEVICE]
    uvicorn.run(
        "app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        factory=False,
    )


if __name__ == "__main__":
    main()
