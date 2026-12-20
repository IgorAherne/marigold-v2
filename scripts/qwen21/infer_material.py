#!/usr/bin/env python3
"""Run a Qwen-Image 2.1 material checkpoint on a folder of lit pictures.

Writes per picture ``<name>_roughness.png`` and ``<name>_metallic.png`` (grey and
linear: a code is the value times 255, as glTF and game engines read these maps) and
``<name>_sheet.png`` with the picture beside both maps. A picture with an alpha
channel is composited over black and its alpha is copied to the maps. Each picture
runs resized so its long side is ``--long_side`` (sides rounded to multiples of 32),
then back.
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

inference = importlib.import_module(
    "marigoldv2.experiments.20261105_qwen21_albedo.inference"
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG = (
    REPO_ROOT
    / "marigoldv2"
    / "experiments"
    / "20261218_qwen21_material"
    / "training_material_qwen21.yaml"
)
TITLE_HEIGHT = 28


def _sheet(panels):
    """``(title, picture)`` pairs side by side over black, each titled."""
    width, height = panels[0][1].size
    sheet = Image.new("RGB", (width * len(panels), height + TITLE_HEIGHT), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=18)
    for index, (title, picture) in enumerate(panels):
        sheet.paste(inference.over_black(picture)[0], (index * width, TITLE_HEIGHT))
        draw.text((index * width + 8, 4), title, fill="black", font=font)
    return sheet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--checkpoint",
        help="Folder with trainables.safetensors (none: the base model).",
    )
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument(
        "--model_dir",
        help="Qwen-Image 2.1 folder to run on (default: the config's, Turbo).",
    )
    parser.add_argument("--long_side", type=int, default=1024)
    args = parser.parse_args()

    graph = inference.load_addon(args.config, args.checkpoint, args.model_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in inference.pictures(args.image_dir):
        image = Image.open(path)
        material, alpha, size = inference.run(
            graph, image, args.long_side, "material_pred"
        )
        panels = [("Input", image)]
        for channel, name in enumerate(("roughness", "metallic")):
            picture = inference.to_picture(
                material[channel : channel + 1], image.size, alpha
            )
            picture.save(out_dir / f"{path.stem}_{name}.png")
            panels.append((name.capitalize(), picture))
        _sheet(panels).save(out_dir / f"{path.stem}_sheet.png")
        print(f"{path.name} -> {out_dir / path.stem}_*.png ({size[0]}x{size[1]})")


if __name__ == "__main__":
    main()
