#!/usr/bin/env python3
"""Average the trained weights of several checkpoints of one Qwen-Image 2.1 add-on run.

Writes ``<output_dir>/trainables.safetensors``: every tensor the mean of its values in
the checkpoint folders given (summed in float32, stored in its own dtype). A LoRA's A
and B matrices are averaged each on its own, which is not the mean of their products:
validate the result as a checkpoint of its own (the material experiment's README says
how) before trusting it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from safetensors.torch import load_file, save_file

NAME = "trainables.safetensors"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "checkpoints", nargs="+", help="Checkpoint folders, each with " + NAME
    )
    args = parser.parse_args()
    folders = [Path(folder).resolve() for folder in args.checkpoints]
    if len(set(folders)) != len(folders):
        raise SystemExit("A checkpoint is named twice: it would count twice in the mean.")

    total, dtypes = None, None
    for folder in args.checkpoints:
        tensors = load_file(str(Path(folder) / NAME))
        if total is None:
            total = {key: value.float() for key, value in tensors.items()}
            dtypes = {key: value.dtype for key, value in tensors.items()}
            continue
        if tensors.keys() != total.keys():
            raise SystemExit(f"{folder}: other tensors than {args.checkpoints[0]}'s")
        for key, value in tensors.items():
            total[key] += value.float()

    count = len(args.checkpoints)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mean = {key: (value / count).to(dtypes[key]) for key, value in total.items()}
    save_file(mean, str(out_dir / NAME))
    print(f"{out_dir / NAME}: {len(mean)} tensors, the mean of {count} checkpoints")


if __name__ == "__main__":
    main()
