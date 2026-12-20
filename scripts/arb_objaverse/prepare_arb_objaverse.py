#!/usr/bin/env python3
"""Download a slice of Arb-Objaverse and build the albedo and material training sets.

Per group (``data/000-XXX.zip`` of ``lizb6626/Arb-Objaverse``, 9-12 GB, 390-540
objects): keep only the objects whose Objaverse licence is CC-BY or CC0 (from
``allenai/objaverse`` metadata), extract their lit pictures, albedo and orm maps
(not the normals; about 70 % of the zip) and delete the zip. ``credits.csv`` lists
every kept object with its author and page, which CC-BY asks to credit. Then split
by object into train/val/vis manifests of ``<color png> <albedo png>`` lines.

The material set: one line of statistics per object over its orm maps
(``material_stats.tsv``); objects whose labels are mostly a default, or one constant
value, are left out by the material experiment's rule (``labels.py``, shared with the
G-buffer TexVerse script; ``material_left_out.txt`` says which and why), the rest split
the same way into ``<color png> <orm png>`` manifests.
``--material_manifests`` rewrites only those, from the statistics, in seconds.
Finished groups are skipped on rerun.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib
import json
import os
import re
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image

labels = importlib.import_module(
    "marigoldv2.experiments.20261218_qwen21_material.labels"
)

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = Path(os.environ.get("DEPTH_ASSETS_DIR", REPO_ROOT / "assets")).expanduser()
LICENCES = {"by", "cc0"}
DOWNLOAD_ATTEMPTS = 3
COLOR = re.compile(r"^color_(\d+)_(\d+)\.png$")
ALBEDO = re.compile(r"^albedo_(\d+)\.png$")
ORM = re.compile(r"^orm_(\d+)\.png$")
# The orm PNGs are lossless: render noise of about one code.
LABEL_TOLERANCE = 2


def _metadata(group: str, work: Path) -> dict:
    path = hf_hub_download(
        "allenai/objaverse",
        f"metadata/{group}.json.gz",
        repo_type="dataset",
        local_dir=str(work),
    )
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _download_zip(group: str, work: Path) -> Path:
    """One group's zip into ``work``. huggingface_hub 2.x never resumes a partial
    file, so a killed attempt's leftover is deleted and the next one starts over."""
    partials = work / ".cache" / "huggingface" / "download"
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        if partials.is_dir():
            for stale in partials.rglob("*.incomplete"):
                stale.unlink()
        try:
            return Path(
                hf_hub_download(
                    "lizb6626/Arb-Objaverse",
                    f"data/{group}.zip",
                    repo_type="dataset",
                    local_dir=str(work),
                )
            )
        except Exception as exc:
            if attempt == DOWNLOAD_ATTEMPTS:
                raise
            print(f"[retry] {group}.zip after: {exc}", flush=True)
            time.sleep(2**attempt)


def extract_group(zip_path: Path, meta: dict, out_dir: Path) -> list[dict]:
    """Extract the allowed objects' colour/albedo/orm PNGs; return their credit rows."""
    kept = {}
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            parts = info.filename.split("/")
            if len(parts) != 3 or not parts[2]:
                continue
            group, uid, name = parts
            m = meta.get(uid)
            if (
                m is None
                or m.get("license") not in LICENCES
                or m.get("isAgeRestricted")
            ):
                continue
            if not (COLOR.match(name) or ALBEDO.match(name) or ORM.match(name)):
                continue
            target = out_dir / group / uid / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as src, open(target, "wb") as dst:
                dst.write(src.read())
            if uid not in kept:
                user = m.get("user") or {}
                kept[uid] = {
                    "group": group,
                    "uid": uid,
                    "licence": m.get("license"),
                    "name": m.get("name", ""),
                    "author": user.get("username", ""),
                    "url": m.get("viewerUrl", ""),
                }
    return list(kept.values())


def _pairs(object_dir: Path, base: Path, dropped: list[str], label: str) -> list[str]:
    """``<color png> <label png>`` lines, ``label`` naming the view's ``<label>_XX.png``."""
    names = {p.name for p in object_dir.iterdir()}
    out = []
    for name in sorted(names):
        m = COLOR.match(name)
        target = f"{label}_{m.group(2)}.png" if m else None
        if target not in names:
            continue
        # The model takes sides in multiples of 32 and the pair must line up; an
        # odd render would stop the training hours in, so it stays out.
        sizes = {Image.open(object_dir / f).size for f in (name, target)}
        if len(sizes) != 1 or any(side % 32 for side in sizes.pop()):
            dropped.append((object_dir / name).relative_to(base).as_posix())
            continue
        color = (object_dir / name).relative_to(base).as_posix()
        out.append(f"{color} {(object_dir / target).relative_to(base).as_posix()}")
    return out


def _write_split(
    out_dir: Path,
    objects: list[Path],
    val_objects: int,
    vis_objects: int,
    label: str,
    prefix: str,
    dropped_name: str,
) -> None:
    """``<prefix>_{train,val,vis}.txt``, split by object in an order fixed by a hash
    of each object's id."""
    rank = sorted(objects, key=lambda p: hashlib.sha1(p.name.encode()).hexdigest())
    vis, val = (
        set(rank[:vis_objects]),
        set(rank[vis_objects : vis_objects + val_objects]),
    )
    split = {"train": [], "val": [], "vis": []}
    dropped = []
    for obj in objects:
        pairs = _pairs(obj, out_dir, dropped, label)
        if obj in vis:
            split["vis"] += pairs[:1]
        elif obj in val:
            # The first and last pairs: one under the first HDRI, one under the
            # point lights, which leave the most of an object in the dark.
            split["val"] += pairs[:1] + pairs[-1:]
        else:
            split["train"] += pairs
    for name, lines in split.items():
        (out_dir / f"{prefix}_{name}.txt").write_text("\n".join(lines) + "\n")
        print(f"[manifest] {prefix}_{name}: {len(lines)} pairs")
    if dropped:
        (out_dir / dropped_name).write_text("\n".join(dropped) + "\n")
        print(f"[manifest] {len(dropped)} pairs of odd size left out: {dropped_name}")


CREDITS = ["group", "uid", "licence", "name", "author", "url"]


def write_manifests(out_dir: Path, val_objects: int, vis_objects: int) -> None:
    rows = []
    for part in sorted((out_dir / ".work").glob("credits-*.csv")):
        with part.open(newline="", encoding="utf-8") as handle:
            rows += list(csv.DictReader(handle))
    with (out_dir / "credits.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, CREDITS)
        writer.writeheader()
        writer.writerows(rows)
    objects = sorted(p for p in out_dir.glob("000-*/*") if p.is_dir())
    _write_split(
        out_dir,
        objects,
        val_objects,
        vis_objects,
        label="albedo",
        prefix="arb_objaverse",
        dropped_name="dropped_pairs.txt",
    )


STATS = ["object", "views", "pixels", *labels.COLUMNS]


def _material_stats(obj: Path, base: Path) -> dict | None:
    """One object's orm maps over the pixels its lit pictures fully cover, measured by
    ``labels.material_stats``."""
    rough, metal, views = [], [], 0
    for orm_path in sorted(obj.glob("orm_*.png")):
        m = ORM.match(orm_path.name)
        colours = sorted(obj.glob(f"color_*_{m.group(1)}.png")) if m else []
        if not colours:
            continue
        alpha = np.asarray(Image.open(colours[0]).convert("RGBA"))[..., 3]
        orm = np.asarray(Image.open(orm_path).convert("RGB"))
        if orm.shape[:2] != alpha.shape:
            continue
        covered = alpha >= 250
        rough.append(orm[..., 1][covered])
        metal.append(orm[..., 2][covered])
        views += 1
    if not views:
        return None
    rough = np.concatenate(rough).astype(np.int16)
    metal = np.concatenate(metal).astype(np.int16)
    if not rough.size:
        return None
    row = {"object": obj.relative_to(base).as_posix(), "views": views}
    row["pixels"] = rough.size
    row.update(labels.material_stats(rough, metal, LABEL_TOLERANCE))
    return row


def write_material_stats(group_dir: Path, path: Path) -> None:
    """The statistics of every object of a group, read from the extracted files (on
    the processor's cores: tens of thousands of pictures are decoded)."""
    objects = sorted(p for p in group_dir.glob("*") if p.is_dir())
    with ProcessPoolExecutor() as pool:
        rows = pool.map(_material_stats, objects, repeat(group_dir.parent), chunksize=8)
        rows = [row for row in rows if row]
    partial = path.with_suffix(".partial")
    with partial.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, STATS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(path)
    print(f"[material] {group_dir.name}: statistics of {len(rows)} objects", flush=True)


def write_material_manifests(out_dir: Path, val_objects: int, vis_objects: int) -> None:
    """The material manifests from the statistics: objects whose labels say nothing
    about their surface (``labels.left_out``) stay out, the rest split like the albedo
    set."""
    rows = []
    for part in sorted((out_dir / ".work").glob("material-stats-*.tsv")):
        with part.open(newline="", encoding="utf-8") as handle:
            rows += list(csv.DictReader(handle, delimiter="\t"))
    with (out_dir / "material_stats.tsv").open("w", newline="", encoding="utf-8") as h:
        writer = csv.DictWriter(h, STATS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    if rows and not set(STATS) <= set(rows[0]):
        raise SystemExit(
            "[material] the statistics lack a column this script reads: "
            "delete .work/material-stats-*.tsv and rerun to measure it"
        )
    left_out = {row["object"]: labels.left_out(row) for row in rows}
    objects = sorted(p for p in out_dir.glob("000-*/*") if p.is_dir())
    kept = [p for p in objects if left_out.get(p.relative_to(out_dir).as_posix()) == ""]
    lines = sorted(f"{name}\t{why}" for name, why in left_out.items() if why)
    (out_dir / "material_left_out.txt").write_text("\n".join(lines) + "\n")
    count = {
        why: sum(w == why for w in left_out.values()) for why in ("default", "constant")
    }
    print(
        f"[material] {len(rows)} objects measured; left out: {count['default']} with "
        f"default labels, {count['constant']} with one constant label "
        "(material_left_out.txt)"
    )
    if len(objects) > len(rows):
        print(
            f"[material] {len(objects) - len(rows)} objects without orm statistics "
            "(left out; a group extracted before orm maps were kept: delete its "
            ".work/<group>.done and rerun)"
        )
    _write_split(
        out_dir,
        kept,
        val_objects,
        vis_objects,
        label="orm",
        prefix="arb_objaverse_material",
        dropped_name="material_dropped_pairs.txt",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", type=int, default=15, help="Zips 000-000 onward.")
    parser.add_argument(
        "--output_dir", default=str(ASSETS_DIR / "datasets" / "arb_objaverse")
    )
    parser.add_argument(
        "--zip_dir", help="Use zips already here instead of downloading them."
    )
    parser.add_argument("--val_objects", type=int, default=100)
    parser.add_argument("--vis_objects", type=int, default=8)
    parser.add_argument(
        "--material_manifests",
        action="store_true",
        help="Only rewrite the material manifests from the statistics (after "
        "changing what labels.left_out leaves out).",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    if args.material_manifests:
        write_material_manifests(out_dir, args.val_objects, args.vis_objects)
        return
    work = out_dir / ".work"
    work.mkdir(parents=True, exist_ok=True)
    for index in range(args.groups):
        group = f"000-{index:03d}"
        done = work / f"{group}.done"
        if done.exists():
            continue
        meta = _metadata(group, work)
        if args.zip_dir:
            zip_path = Path(args.zip_dir) / f"{group}.zip"
        else:
            print(f"[download] {group}.zip", flush=True)
            zip_path = _download_zip(group, work)
        rows = extract_group(zip_path, meta, out_dir)
        with (work / f"credits-{group}.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, CREDITS)
            writer.writeheader()
            writer.writerows(rows)
        # The marker goes first: a crash between the two must not cost a re-download.
        done.touch()
        if not args.zip_dir:
            zip_path.unlink()
        print(f"[group] {group}: {len(rows)} objects kept", flush=True)
    # From the extracted files, so a deleted statistics file is measured again.
    for index in range(args.groups):
        group = f"000-{index:03d}"
        stats = work / f"material-stats-{group}.tsv"
        if not stats.exists():
            write_material_stats(out_dir / group, stats)
    write_manifests(out_dir, args.val_objects, args.vis_objects)
    write_material_manifests(out_dir, args.val_objects, args.vis_objects)


if __name__ == "__main__":
    main()
