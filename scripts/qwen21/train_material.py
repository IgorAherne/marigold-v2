#!/usr/bin/env python3
"""Train the roughness + metallic add-on for Qwen-Image 2.1 (the experiment
``marigoldv2/experiments/20261218_qwen21_material``): a first run, a continued one
(``--config`` its ``training_material_qwen21_continue.yaml``) or a stopped one resumed
(``--resume_run``).

Before anything is loaded, a start says what each material set brings and asks which one
to train on: Arb-Objaverse (the default) or G-buffer TexVerse instead. ``--dataset``
answers in advance; with nobody to answer, nothing starts. A resumed run keeps the
set it was started with and is not asked. The chosen set's manifests (and a continued
run's starting weights) must exist; then ``train.py`` runs in this process with
``material_dataset=<set>``. Every argument not listed below goes to ``train.py``
(``--output_dir``, ``--no_wandb``, ``key=value`` settings, ...).
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

from omegaconf import OmegaConf

from marigoldv2.util.config_resolvers import (
    recursive_load_config,
    register_omegaconf_resolvers,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN = REPO_ROOT / "marigoldv2" / "script" / "train" / "train.py"
CONFIG = (
    REPO_ROOT
    / "marigoldv2"
    / "experiments"
    / "20261218_qwen21_material"
    / "training_material_qwen21.yaml"
)

# material_dataset value -> (name, the command that prepares its manifests)
SETS = {
    "arb_objaverse": (
        "Arb-Objaverse",
        "python scripts/arb_objaverse/prepare_arb_objaverse.py",
    ),
    "texverse": ("G-buffer TexVerse", "python scripts/texverse/prepare_texverse.py"),
}
DEFAULT = "arb_objaverse"
SETTING = re.compile(r"[A-Za-z_][\w.]*=")  # a key=value setting for train.py
# The yaml's ``dataset``: the train / val / vis sets of the chosen material set.
CHOSEN_SETS = "${material_datasets.${material_dataset}}"
OTHER_SETS = (
    "The config's `dataset` is no longer the chosen material set's (a `dataset.*` "
    "setting, or a yaml with a `dataset` section of its own): the run would train on "
    "other sets than the one named above, so nothing started. Change the sets under "
    "`material_datasets` instead."
)

EXPLANATION = """\
Which material set should this run train on?

  Arb-Objaverse (the default): only objects whose authors released them under CC-BY
  or CC0 (credits.csv lists whom to credit), rendered at 512 px.

  G-buffer TexVerse: larger and sharper (more objects, rendered at 2048-4096 px). Its
  renders are released as CC0, but the 3D models they show keep their own licences,
  non-commercial and share-alike ones among them, and nothing here filters them out:
  whoever trains on it and distributes the result answers for those licences.
"""
QUESTION = "Train on G-buffer TexVerse instead of Arb-Objaverse? [y/N] "
FLAG = (
    "--dataset answers in advance: --dataset arb_objaverse (the default: CC-BY / CC0 "
    "objects only) or --dataset texverse (G-buffer TexVerse, whose models keep their "
    "own licences: see the experiment's README)."
)


def ask() -> str:
    print(EXPLANATION, flush=True)
    while True:
        try:
            answer = input(QUESTION).strip().lower()
        except EOFError:
            sys.exit("\nNo answer, so nothing started. " + FLAG)
        if answer in ("", "n", "no"):
            return DEFAULT
        if answer in ("y", "yes"):
            return "texverse"
        print("Please answer y or n (Enter is n).")


def can_ask() -> bool:
    """Whether someone can answer: standard input and output are a terminal (a question
    written into a log would wait unseen), and this process is not a background job of
    it (which would be stopped by reading it)."""
    streams = (sys.stdin, sys.stdout)
    if not all(stream is not None and stream.isatty() for stream in streams):
        return False
    try:
        return os.getpgrp() == os.tcgetpgrp(sys.stdin.fileno())
    except (AttributeError, OSError):  # no process groups (Windows)
        return True


def choose(dataset: str | None) -> str:
    """The set given by ``--dataset``, else the person's answer."""
    if dataset is not None:
        print(
            f"Training on {SETS[dataset][0]} (--dataset {dataset} given: not asking)."
        )
        return dataset
    if not can_ask():
        sys.exit(
            "train_material.py asks at every start which material set to train on, "
            "and nobody can answer here (no terminal, or a background job). " + FLAG
        )
    dataset = ask()
    print(f"Training on {SETS[dataset][0]}.", flush=True)
    return dataset


def manifests(cfg) -> list[Path]:
    """The manifest files of the config's train / val / vis sets."""
    found = []
    for split in cfg.dataset.values():
        for spec in split.values():
            for step in spec.manifest_cfg.manifest_graph:
                for kwargs in step.values():
                    if "manifest" in kwargs:
                        found.append(Path(kwargs.base_dir) / kwargs.manifest)
    return found


def start_weights(cfg) -> Path | None:
    """The weights a run that starts from a checkpoint loads, if the config names one."""
    paths = cfg.paths
    if "use_paths_from" in paths:
        paths = paths[paths.use_paths_from]
    folder = paths.get("checkpoint")
    return Path(folder) / "trainables.safetensors" if folder else None


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--dataset",
        choices=sorted(SETS),
        help="The material set, answered in advance: nothing is asked.",
    )
    parser.add_argument("--config", default=str(CONFIG), help="The training yaml.")
    parser.add_argument(
        "--resume_run",
        help="Checkpoint folder of a stopped run to resume; it keeps its set.",
    )
    args, train_args = parser.parse_known_args()
    register_omegaconf_resolvers()

    if args.resume_run is not None:
        if args.dataset is not None:
            parser.error("a resumed run keeps the set it started with: no --dataset")
        run_dir = Path(args.resume_run).resolve().parent.parent
        cfg = OmegaConf.load(run_dir / "config.yaml")
        dataset = cfg.get("material_dataset")
        known = f", {SETS[dataset][0]}" if dataset in SETS else ""
        print(
            f"Resuming {args.resume_run} on the set it started with{known} (not asking)."
        )
        train_args = ["--resume_run", args.resume_run, *train_args]
    else:
        dataset = choose(args.dataset)
        # The config as train.py will build it: the yaml, the key=value settings given,
        # then the set.
        settings = [arg for arg in train_args if SETTING.match(arg)]
        settings.append(f"material_dataset={dataset}")
        cfg = OmegaConf.merge(
            recursive_load_config(args.config), OmegaConf.from_dotlist(settings)
        )
        if OmegaConf.to_container(cfg, resolve=False).get("dataset") != CHOSEN_SETS:
            sys.exit(OTHER_SETS)
        train_args = ["--config", args.config, *train_args, settings[-1]]

    missing = [f"  {path}" for path in manifests(cfg) if not path.is_file()]
    if missing and dataset in SETS:
        missing.append(f"  (the {SETS[dataset][0]} manifests: {SETS[dataset][1]})")
    weights = None if args.resume_run is not None else start_weights(cfg)
    if weights is not None and not weights.is_file():
        missing.append(
            f"  {weights} (the weights this run starts from: copy a checkpoint's "
            "trainables.safetensors there)"
        )
    if missing:
        sys.exit("Missing, so nothing started:\n" + "\n".join(missing))

    sys.argv = [str(TRAIN), *train_args]
    from marigoldv2.script.train import train

    train.main()


if __name__ == "__main__":
    main()
