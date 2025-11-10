from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T


PLANET_PALETTES = {
    "tropical": ["green jungle colors", "turquoise tropical", "moss green and brown"],
    "volcanic": ["lava orange and black", "dark basalt red glow", "ash grey and ember"],
    "crystal": ["purple blue crystal", "cyan violet crystal", "opal pastel crystal"],
    "toxic": ["neon green toxic", "radioactive cyan and purple", "acid yellow and teal"],
    "frozen": ["ice blue and white", "pale cyan arctic", "cold blue and grey"],
    "desert": ["sand beige and ochre", "warm terracotta", "dusty brown and tan"],
    "nebular": ["space purple and gold", "magenta and cyan nebula", "deep blue space glow"],
    "fungal": ["moss green and violet", "brown and pale green", "glowing spores colors"],
    "aquatic": ["aqua blue ocean", "deep sea teal", "cyan water and coral"],
    "metallic": ["steel silver", "rust orange metal", "bronze and iron"],
    "lush": ["fresh leaf green", "forest green and brown", "bright plant colors"],
    "artic": ["pale ice blue", "snow white and grey", "cold steel blue"],
    "synthetic": ["neon magenta and cyan", "grey and orange sci-fi", "black with green lights"],
}

PLANET_MICROSTRUCTURES = {
    "tropical": ["fibrous plant strands", "porous soft tissue", "leafy layered surface"],
    "volcanic": ["porous lava rock", "rough granular slag", "cracked molten crust"],
    "crystal": ["angular crystal facets", "tessellated crystal plates", "shattered glassy surface"],
    "toxic": ["slimy gel bubbles", "foamy cells", "wet membrane surface"],
    "frozen": ["compacted ice grains", "frost crystal surface", "layered snow"],
    "desert": ["fine sand grains", "dusty porous soil", "wind-smoothed sediment"],
    "nebular": ["soft cloudy particles", "filament gas", "foggy dust clusters"],
    "fungal": ["porous sponge tissue", "gill-like ridges", "organic honeycomb"],
    "aquatic": ["smooth wet film", "rippled gel surface", "bubble texture"],
    "metallic": ["brushed micro grooves", "pitted oxidized metal", "layered alloy surface"],
    "lush": ["spongy plant tissue", "matted roots", "leaf cell texture"],
    "artic": ["coarse snow grains", "frozen sediment", "frosted ice film"],
    "synthetic": ["geometric foam cells", "polymer lattice", "fabric micro-grid"],
}

PLANET_TOPOLOGIES = {
    "tropical": ["branching veins", "curved organic flow", "root network pattern"],
    "volcanic": ["basalt cracks", "polygon fracture", "radial fissures"],
    "crystal": ["hex grid", "faceted tiling", "radial crystal pattern"],
    "toxic": ["bubble cells", "fluid streaks", "capillary network"],
    "frozen": ["horizontal layers", "ice cracks", "snow ripples"],
    "desert": ["sand ripples", "sediment bands", "dried mud cracks"],
    "nebular": ["swirling filaments", "vortex cloud", "soft cell pockets"],
    "fungal": ["radial gills", "mycelium web", "clustered pods"],
    "aquatic": ["water ripples", "wave interference", "concentric rings"],
    "metallic": ["panel seams", "brushed lines", "hex plating"],
    "lush": ["leaf veins", "overlapping leaves", "branching roots"],
    "artic": ["ice polygon cracks", "wind ripples", "frost bands"],
    "synthetic": ["tech hex grid", "circuit lines", "modular panels"],
}

PLANET_FINISHES = {
    "tropical": ["matte organic", "wet glossy", "soft translucent"],
    "volcanic": ["rough matte rock", "molten semi-gloss", "obsidian glossy"],
    "crystal": ["clear glossy", "shiny reflective", "iridescent"],
    "toxic": ["wet slimy", "gel glossy", "oily reflective"],
    "frozen": ["frosted matte", "icy glossy", "snow diffuse"],
    "desert": ["dry matte", "dusty rough", "compacted sand"],
    "nebular": ["glowing glossy", "soft emission", "plasma shine"],
    "fungal": ["moist matte", "slimy gloss", "spore velvet"],
    "aquatic": ["water glossy", "wet reflective", "smooth liquid"],
    "metallic": ["brushed metal", "rust matte", "polished metal"],
    "lush": ["leaf glossy", "moist diffuse", "soft organic"],
    "artic": ["snow matte", "ice semi-gloss", "frosty"],
    "synthetic": ["plastic glossy", "matte coated", "anodized"],
}

BIOME_CONTEXT = {
    "tropical": ["humid tropical biome ground", "lush jungle biome surface", "dense rainforest terrain"],
    "volcanic": ["volcanic biome terrain", "molten biome surface", "smoldering lava ground"],
    "crystal": ["crystalline biome surface", "gem biome terrain", "mineral crystal ground"],
    "toxic": ["toxic biome surface", "acidic swamp terrain", "radioactive biome ground"],
    "frozen": ["frozen biome landscape", "glacial biome ground", "icy biome surface"],
    "desert": ["arid desert biome surface", "sandy biome terrain", "dry dune ground"],
    "nebular": ["nebular biome surface", "gaseous biome terrain", "cosmic cloud ground"],
    "fungal": ["fungal biome surface", "spore biome terrain", "organic mushroom ground"],
    "aquatic": ["aquatic biome floor", "underwater biome surface", "marine terrain ground"],
    "metallic": ["metallic biome ground", "industrial biome surface", "forged alloy terrain"],
    "lush": ["lush biome surface", "green forest biome terrain", "overgrown biome ground"],
    "artic": ["arctic biome surface", "polar biome ground", "frozen tundra terrain"],
    "synthetic": ["synthetic biome surface", "artificial biome terrain", "machine biome ground"],
}


@dataclass(frozen=True)
class FieldVocab:
    tokens: Sequence[str]
    lookup: Dict[str, int]

    def to_dict(self) -> Dict[str, Sequence[str]]:
        return {"tokens": list(self.tokens)}

    @property
    def size(self) -> int:
        return len(self.tokens)


@dataclass(frozen=True)
class ConditionVocab:
    biome: FieldVocab
    color: FieldVocab
    micro: FieldVocab
    topo: FieldVocab
    context: FieldVocab
    finish: FieldVocab

    @property
    def total_dim(self) -> int:
        return sum(field.size for field in self.fields)

    @property
    def fields(self):
        return [self.biome, self.color, self.micro, self.topo, self.context, self.finish]

    def to_dict(self) -> Dict[str, List[str]]:
        return {
            "biome": list(self.biome.tokens),
            "color": list(self.color.tokens),
            "micro": list(self.micro.tokens),
            "topo": list(self.topo.tokens),
            "context": list(self.context.tokens),
            "finish": list(self.finish.tokens),
        }


def _flatten_dict_values(d: Dict[str, Sequence[str]]) -> List[str]:
    seen: List[str] = []
    for values in d.values():
        for v in values:
            if v not in seen:
                seen.append(v)
    return seen


def _build_field_vocab(token_list: List[str]) -> FieldVocab:
    return FieldVocab(tokens=token_list, lookup={t: i for i, t in enumerate(token_list)})


def load_condition_vocab() -> ConditionVocab:
    biome_tokens = list(PLANET_PALETTES.keys())
    return ConditionVocab(
        biome=_build_field_vocab(biome_tokens),
        color=_build_field_vocab(_flatten_dict_values(PLANET_PALETTES)),
        micro=_build_field_vocab(_flatten_dict_values(PLANET_MICROSTRUCTURES)),
        topo=_build_field_vocab(_flatten_dict_values(PLANET_TOPOLOGIES)),
        context=_build_field_vocab(_flatten_dict_values(BIOME_CONTEXT)),
        finish=_build_field_vocab(_flatten_dict_values(PLANET_FINISHES)),
    )


def condition_vocab_from_dict(data: Dict[str, Sequence[str]]) -> ConditionVocab:
    return ConditionVocab(
        biome=_build_field_vocab(list(data["biome"])),
        color=_build_field_vocab(list(data["color"])),
        micro=_build_field_vocab(list(data["micro"])),
        topo=_build_field_vocab(list(data["topo"])),
        context=_build_field_vocab(list(data["context"])),
        finish=_build_field_vocab(list(data["finish"])),
    )


def _one_hot(index: int | None, size: int) -> torch.Tensor:
    vec = torch.zeros(size, dtype=torch.float32)
    if index is not None and 0 <= index < size:
        vec[index] = 1.0
    return vec


def build_condition_vector(meta: Dict[str, str], vocab: ConditionVocab) -> torch.Tensor:
    biome = meta.get("biome", meta.get("planet", "tropical"))
    color = meta.get("color")
    micro = meta.get("micro")
    topo = meta.get("topo")
    context = meta.get("context")
    finish = meta.get("finish")
    segments = [
        _one_hot(vocab.biome.lookup.get(biome), vocab.biome.size),
        _one_hot(vocab.color.lookup.get(color), vocab.color.size),
        _one_hot(vocab.micro.lookup.get(micro), vocab.micro.size),
        _one_hot(vocab.topo.lookup.get(topo), vocab.topo.size),
        _one_hot(vocab.context.lookup.get(context), vocab.context.size),
        _one_hot(vocab.finish.lookup.get(finish), vocab.finish.size),
    ]
    return torch.cat(segments, dim=0)


class TextureBundleDataset(Dataset):
    """Loads texture bundles (albedo, pattern, roughness, AO) plus biome labels."""

    def __init__(
        self,
        root: os.PathLike[str] | str,
        img_size: int = 64,
        vocab: ConditionVocab | None = None,
    ):
        self.root = Path(root)
        self.folders = sorted(p for p in self.root.iterdir() if p.is_dir() and p.name.startswith("mat_"))
        self.vocab = vocab or load_condition_vocab()
        self.img_size = img_size
        self.t_rgb = T.Compose([T.Resize((img_size, img_size)), T.ToTensor()])
        self.t_gray = T.Compose([T.Resize((img_size, img_size)), T.Grayscale(num_output_channels=1), T.ToTensor()])

    def __len__(self) -> int:
        return len(self.folders)

    def __getitem__(self, idx: int):
        folder = self.folders[idx]
        albedo = self.t_rgb(Image.open(folder / "albedo.png").convert("RGB"))
        pattern = self.t_gray(Image.open(folder / "pattern.png"))
        roughness = self.t_gray(Image.open(folder / "roughness.png"))
        ao = self.t_gray(Image.open(folder / "ao.png"))
        x_in = torch.cat([albedo, pattern, roughness, ao], dim=0)

        with open(folder / "meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        cond = build_condition_vector(meta, self.vocab)

        return {
            "input": x_in,
            "albedo": albedo,
            "pattern": pattern,
            "roughness": roughness,
            "ao": ao,
            "cond": cond,
            "meta": meta,
            "folder": folder.name,
        }
