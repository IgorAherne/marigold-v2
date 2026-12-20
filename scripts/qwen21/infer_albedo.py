#!/usr/bin/env python3
"""Run a Qwen-Image 2.1 albedo checkpoint on a folder of pictures.

Writes ``<name>.png`` per picture into the output folder: the albedo in sRGB
(Marigold V2's gamma 2.2). A picture with an alpha channel is composited over
black and its alpha is copied to the output. Each picture runs resized so its
long side is ``--long_side`` (sides rounded to multiples of 32), then back.
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

from PIL import Image

inference = importlib.import_module(
    "marigoldv2.experiments.20261105_qwen21_albedo.inference"
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG = (
    REPO_ROOT
    / "marigoldv2"
    / "experiments"
    / "20261105_qwen21_albedo"
    / "training_albedo_qwen21.yaml"
)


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
        albedo, alpha, size = inference.run(graph, image, args.long_side, "albedo_pred")
        picture = inference.to_picture(albedo.pow(1 / 2.2), image.size, alpha)
        picture.save(out_dir / f"{path.stem}.png")
        print(f"{path.name} -> {out_dir / path.stem}.png ({size[0]}x{size[1]})")


if __name__ == "__main__":
    main()
