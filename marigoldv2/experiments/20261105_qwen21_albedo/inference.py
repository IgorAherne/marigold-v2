"""Load a Qwen-Image 2.1 add-on by its training config and run it on single pictures;
shared by ``scripts/qwen21/infer_albedo.py`` and ``scripts/qwen21/infer_material.py``."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from marigoldv2.core.builder import build_transforms, register_experiment_modules
from marigoldv2.core.registry import REGISTRY
from marigoldv2.util.config_resolvers import recursive_load_config

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def _components():
    """The built network components (the registry also holds their loader classes)."""
    return [
        (name, module)
        for name, module in REGISTRY["network_components"].items()
        if isinstance(module, torch.nn.Module)
    ]


def _load_trainables(checkpoint: Path) -> None:
    state = load_file(str(checkpoint / "trainables.safetensors"), device="cpu")
    for name, module in _components():
        prefix = f"{name}."
        part = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
        if not part:
            continue
        result = module.load_state_dict(part, strict=False)
        if result.unexpected_keys:
            raise RuntimeError(f"{name}: unexpected keys {result.unexpected_keys[:5]}")
        print(f"[load] {name}: {len(part)} tensors from {checkpoint}")


def load_addon(config, checkpoint=None, model_dir=None):
    """The network graph of ``config`` with the trainables of ``checkpoint`` (none:
    the base model), on the Qwen-Image 2.1 folder ``model_dir`` (default: the
    config's)."""
    cfg = recursive_load_config(config)
    # The config keeps its paths in paths.<use_paths_from>: an override of a top-level
    # paths key is dropped here, so the model folder is printed and settable directly.
    if "use_paths_from" in cfg.paths:
        cfg.paths = cfg.paths[cfg.paths.use_paths_from]
    if model_dir:
        cfg.paths.ckpt_qwen_image21 = model_dir
    print(f"[model] {cfg.paths.ckpt_qwen_image21}")
    REGISTRY["cfg"] = cfg
    register_experiment_modules(cfg)
    build_transforms(cfg.network_components, registry_category="network_components")({})
    if checkpoint:
        _load_trainables(Path(checkpoint))
    for _, module in _components():
        module.eval().requires_grad_(False)
    return build_transforms(cfg.network_graph, registry_category="network_graph")


def pictures(image_dir):
    return sorted(
        p for p in Path(image_dir).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS
    )


def over_black(image):
    """The picture composited over black, and its alpha (None if it has none)."""
    alpha = image.getchannel("A") if image.mode in ("RGBA", "LA") else None
    rgb = Image.new("RGB", image.size)
    rgb.paste(image.convert("RGB"), mask=alpha)
    return rgb, alpha


def _size(width: int, height: int, long_side: int) -> tuple[int, int]:
    scale = long_side / max(width, height)
    return (
        max(32, round(width * scale / 32) * 32),
        max(32, round(height * scale / 32) * 32),
    )


def run(graph, image, long_side, output_key):
    """``graph`` on ``image`` over black, resized so its long side is ``long_side``
    (sides rounded to multiples of 32). Returns the output [3, h, w] in [0, 1] on the
    model's device, the picture's alpha (or None) and the size it ran at."""
    rgb, alpha = over_black(image)
    size = _size(*image.size, long_side)
    x = np.asarray(rgb.resize(size, Image.LANCZOS), dtype=np.float32) / 127.5 - 1
    batch = {"rgb_norm": torch.from_numpy(x).permute(2, 0, 1)[None], "out": {}}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        graph(batch)
    return batch["out"][output_key][0].float().clamp(0, 1), alpha, size


def to_picture(values, size, alpha=None):
    """[C, h, w] values in [0, 1] (C = 3, or 1 for grey) as 8-bit codes, resized to
    ``size``, with ``alpha`` if given."""
    pixels = (values.permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)
    picture = Image.fromarray(pixels[..., 0] if pixels.shape[-1] == 1 else pixels)
    picture = picture.resize(size, Image.LANCZOS)
    if alpha is not None:
        picture.putalpha(alpha)
    return picture
