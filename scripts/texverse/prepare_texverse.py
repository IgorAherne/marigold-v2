#!/usr/bin/env python3
"""Build a roughness + metallic training set from G-buffer TexVerse.

G-buffer TexVerse (``YiboZhang2001/G-buffer-TexVerse``, canonical split) is 256 buckets
``canonical/bsdf/<00..ff>.zip`` of about 16 GB, each a stored zip of per-asset zips. An
asset has six views (four sides, then top and bottom) rendered at 2048 or 4096 px as
WebP: lit under three HDRIs (``render_<0..2>``, Blender's Standard view) and, for about
44 % of the assets, its ``roughness_metallic`` map (R = 1, G = roughness, B = metallic,
raw: value = code / 255; lossy WebP, binary alpha).

Bucket by bucket, only what is needed is read, by HTTP range requests (or from bucket
zips already on disk, ``--bucket_dir``): every asset's own directory, then the lit
renders and the map of those that have one, about a quarter of a bucket. On every core,
per asset and view: a square crop around the object (a small margin, never under the
master's side, the same for the lit pictures and the label) resized to a 1024-px master:
each lit picture over black as a JPEG, and one lossless PNG with R = roughness,
G = metallic, B = the object's coverage. The object's statistics over its fully covered
master pixels decide, by the material experiment's rule (``labels.py``, shared with the
Arb-Objaverse script), whether it is kept; only kept objects' pictures are written. Then
``material_stats.tsv``, ``material_left_out.txt`` and the train / val / vis manifests of
``<lit jpg> <material png>`` lines, split by object.

A finished bucket is skipped on rerun; in an unfinished one, the assets already measured
are. ``--manifests`` rewrites the manifests from the statistics in seconds.

Licences: the dataset's renders are released as CC0, but the 3D models they show keep
the licences they carry where they came from, non-commercial and share-alike ones among
them. Nothing here filters by licence: every asset the rule keeps is written. The
material training uses this set only when chosen (``scripts/qwen21/train_material.py``).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import io
import os
import shutil
import struct
import time
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import requests
from huggingface_hub import hf_hub_url
from huggingface_hub.utils import build_hf_headers
from PIL import Image

labels = importlib.import_module(
    "marigoldv2.experiments.20261218_qwen21_material.labels"
)

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = Path(os.environ.get("DEPTH_ASSETS_DIR", REPO_ROOT / "assets")).expanduser()
REPO_ID = "YiboZhang2001/G-buffer-TexVerse"
BUCKETS = [f"{index:02x}" for index in range(256)]
VIEWS = ("000", "001", "002", "003", "004", "005")
SIDE_VIEWS = VIEWS[:4]
LIGHTS = ("render_0", "render_1", "render_2")
LABEL = "roughness_metallic"

MASTER = 1024
MARGIN = 0.04  # of the object's longest side, on each side of the crop
FULL = 250  # coverage code from which a master pixel counts as fully covered
# A view whose master has fewer fully covered pixels (an object seen edge-on) is left
# out: it would teach almost nothing.
MIN_VIEW_PIXELS = 4096
JPEG_QUALITY = 95
# Lossy WebP's noise on the masters: 95 % of the pixels of a flat label within 2 codes
# of its value, 92 % within 3.
LABEL_TOLERANCE = 3
STATS = ["object", "views", "pixels", *labels.COLUMNS]

READ_ATTEMPTS = 6
READ_ALONG = 1 << 16  # bytes between two wanted members read rather than skipped
RESOLVE_EVERY = 30 * 60  # seconds; the Hub's signed links last an hour


_OWN: dict = {}


def _own(key, make):
    """One ``make()`` per process: an open file or a connection pool must not be shared
    with the processes forked from this one."""
    key = (os.getpid(), key)
    if key not in _OWN:
        _OWN[key] = make()
    return _OWN[key]


class LocalBucket:
    """A bucket zip on disk. ``read_bytes`` counts what this object (in a worker, the
    task's copy) has read."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.size = self.path.stat().st_size
        self.read_bytes = 0

    def read(self, offset: int, size: int) -> bytes:
        handle = _own(self.path, lambda: open(self.path, "rb"))
        handle.seek(offset)
        data = handle.read(size)
        if len(data) != size:
            raise EOFError(f"{self.path}: {size} bytes at {offset}, got {len(data)}")
        self.read_bytes += size
        return data


class HubBucket:
    """A bucket on the Hub, read by HTTP range requests against its resolved link (a
    signed CDN address that expires: resolved again when refused or old)."""

    _resolved: dict = {}

    def __init__(self, bucket: str):
        self.path = f"canonical/bsdf/{bucket}.zip"
        self.size = self._resolve()[1]
        self.read_bytes = 0

    @staticmethod
    def _http():
        return _own("http", requests.Session)

    def _resolve(self, again=False):
        hit = self._resolved.get(self.path)
        if again or hit is None or time.time() - hit[2] > RESOLVE_EVERY:
            url = hf_hub_url(REPO_ID, self.path, repo_type="dataset")
            reply = self._http().head(
                url, headers=build_hf_headers(), allow_redirects=True, timeout=60
            )
            reply.raise_for_status()
            hit = (reply.url, int(reply.headers["Content-Length"]), time.time())
            self._resolved[self.path] = hit
        return hit

    def read(self, offset: int, size: int) -> bytes:
        again = False
        for attempt in range(READ_ATTEMPTS):
            try:
                url = self._resolve(again)[0]
                reply = self._http().get(
                    url,
                    headers={"Range": f"bytes={offset}-{offset + size - 1}"},
                    timeout=(30, 120),
                )
                again = reply.status_code in (401, 403)
                if reply.status_code == 206 and len(reply.content) == size:
                    self.read_bytes += size
                    return reply.content
                problem = f"HTTP {reply.status_code}, {len(reply.content)} bytes"
            except requests.RequestException as exc:
                problem = str(exc)
            if attempt + 1 < READ_ATTEMPTS:
                time.sleep(2**attempt)
        raise OSError(f"{self.path}: {size} bytes at {offset}: {problem}")


class _Span(io.RawIOBase):
    """A read-only file over ``size`` bytes of a bucket from ``start``; its last ``tail``
    bytes are read at once (a zip keeps its directory there)."""

    def __init__(self, bucket, start: int, size: int, tail: int):
        self.bucket, self.start, self.size, self.pos = bucket, start, size, 0
        self.tail_at = max(0, size - tail)
        self.tail = bucket.read(start + self.tail_at, size - self.tail_at)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def readinto(self, buffer):
        n = min(len(buffer), self.size - self.pos)
        if n <= 0:
            return 0
        if self.pos >= self.tail_at:
            data = self.tail[self.pos - self.tail_at : self.pos - self.tail_at + n]
        else:
            data = self.bucket.read(self.start + self.pos, n)
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


def _directory(bucket, start: int, size: int, tail: int):
    """The members of the zip at ``start``, and where its directory starts."""
    with zipfile.ZipFile(_Span(bucket, start, size, tail)) as archive:
        return archive.infolist(), archive.start_dir


def _read_members(bucket, start, infos, end, names) -> dict:
    """The data of the named stored (or deflated) members of the zip at ``start``, read
    in one request per run of them (small gaps, such as folder entries, read along)."""
    order = sorted(infos, key=lambda info: info.header_offset)
    ends = [info.header_offset for info in order[1:]] + [end]
    spans = [
        (info, info.header_offset, stop)
        for info, stop in zip(order, ends)
        if info.filename in names
    ]
    runs = []
    for span in spans:
        if runs and span[1] - runs[-1][-1][2] <= READ_ALONG:
            runs[-1].append(span)
        else:
            runs.append([span])
    data = {}
    for run in runs:
        first = run[0][1]
        blob = bucket.read(start + first, run[-1][2] - first)
        for info, at, _ in run:
            at -= first
            if blob[at : at + 4] != b"PK\x03\x04":
                raise zipfile.BadZipFile(f"no local header for {info.filename}")
            name_length, extra_length = struct.unpack("<HH", blob[at + 26 : at + 30])
            at += 30 + name_length + extra_length
            raw = blob[at : at + info.compress_size]
            if info.compress_type == zipfile.ZIP_DEFLATED:
                raw = zlib.decompress(raw, -15)
            elif info.compress_type != zipfile.ZIP_STORED:
                raise zipfile.BadZipFile(
                    f"{info.filename}: compression {info.compress_type}"
                )
            data[info.filename] = raw
    return data


def _assets(bucket) -> list[tuple[str, int, int]]:
    """``(asset id, local header offset, size)`` of every per-asset zip of a bucket."""
    infos, _ = _directory(bucket, 0, bucket.size, tail=1 << 19)
    return [
        (info.filename[: -len(".zip")], info.header_offset, info.compress_size)
        for info in infos
        if info.filename.endswith(".zip") and info.compress_type == zipfile.ZIP_STORED
    ]


def _decode(data: bytes) -> np.ndarray:
    """A WebP with alpha as OpenCV gives it, BGRA codes (twice as fast as Pillow, the
    same pixels)."""
    picture = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if picture is None or picture.ndim != 3 or picture.shape[2] != 4:
        raise ValueError("not a WebP with alpha")
    return picture


def _crop_box(alpha: np.ndarray):
    """``(top, left, side)`` of the square crop around what ``alpha`` covers: the
    object's longest side plus the margins, never under ``MASTER`` (nothing is
    enlarged) nor over the frame, shifted into the frame; None if nothing is covered."""
    rows, cols = alpha.any(axis=1), alpha.any(axis=0)
    if not rows.any():
        return None
    height, width = alpha.shape
    y0, y1 = rows.argmax(), height - rows[::-1].argmax()
    x0, x1 = cols.argmax(), width - cols[::-1].argmax()
    side = int(np.ceil(max(y1 - y0, x1 - x0) * (1 + 2 * MARGIN)))
    side = min(max(side, MASTER), height, width)
    top = int(np.clip(round((y0 + y1 - side) / 2), 0, height - side))
    left = int(np.clip(round((x0 + x1 - side) / 2), 0, width - side))
    return top, left, side


def _to_master(picture: np.ndarray) -> np.ndarray:
    if picture.shape[0] == MASTER:
        return picture
    return cv2.resize(picture, (MASTER, MASTER), interpolation=cv2.INTER_AREA)


def _master_view(lit: list[bytes], label: bytes):
    """One view's masters: the lit pictures over black (``MASTER`` x ``MASTER`` x 3
    codes each) and the material picture (roughness, metallic, coverage), or None when
    the object is missing from the view or its pictures disagree."""
    first = _decode(lit[0])
    alpha = first[..., 3]
    box = _crop_box(alpha > 0)
    material = _decode(label)
    if box is None or material.shape != first.shape:
        return None
    top, left, side = box
    window = (slice(top, top + side), slice(left, left + side))
    pictures = []
    for index, data in enumerate(lit):
        bgra = first if index == 0 else _decode(data)
        if not np.array_equal(bgra[..., 3], alpha):
            return None
        # Over black = colour times alpha (whatever the colour order), then the area
        # average.
        over_black = _to_master(cv2.cvtColor(bgra[window], cv2.COLOR_RGBA2mRGBA))
        pictures.append(cv2.cvtColor(over_black, cv2.COLOR_BGRA2RGB))
    # The label is averaged over the pixels it covers (its alpha is 0 or 255), in
    # floats: a pixel on the silhouette keeps the surface's value instead of a blend
    # with the zeros around it.
    premultiplied = cv2.cvtColor(material[window], cv2.COLOR_RGBA2mRGBA)
    label = _to_master(premultiplied.astype(np.float32))
    support = np.maximum(label[..., 3], 1e-3) / 255
    master = np.empty((MASTER, MASTER, 3), np.uint8)
    master[..., 0] = np.clip(np.round(label[..., 1] / support), 0, 255)  # G: roughness
    master[..., 1] = np.clip(np.round(label[..., 0] / support), 0, 255)  # B: metallic
    master[..., 2] = _to_master(alpha[window])
    return pictures, master


def process_asset(bucket, name, asset, header_offset, size, out_dir):
    """One asset of bucket ``name``: ``("row", statistics, bytes read)`` if it has the
    map (its masters written when the rule keeps it), else ``("skipped", reason, bytes
    read)``."""
    before = bucket.read_bytes
    kind, result = _measure_asset(bucket, name, asset, header_offset, size, out_dir)
    return kind, result, bucket.read_bytes - before


def _measure_asset(bucket, name, asset, header_offset, size, out_dir):
    head = bucket.read(header_offset, 30)
    name_length, extra_length = struct.unpack("<HH", head[26:30])
    start = header_offset + 30 + name_length + extra_length
    try:
        infos, end = _directory(bucket, start, size, tail=1 << 15)
    except zipfile.BadZipFile as exc:
        return "skipped", f"unreadable zip: {exc}"
    present = {info.filename for info in infos}
    member = "{}/{}/{}.webp".format
    views = [
        view
        for view in VIEWS
        if all(member(asset, kind, view) in present for kind in (*LIGHTS, LABEL))
    ]
    if not views:
        return "skipped", "no roughness_metallic map"
    wanted = {member(asset, kind, view) for view in views for kind in (*LIGHTS, LABEL)}
    data = _read_members(bucket, start, infos, end, wanted)
    masters, roughness, metallic = {}, [], []
    for view in views:
        try:
            result = _master_view(
                [data[member(asset, light, view)] for light in LIGHTS],
                data[member(asset, LABEL, view)],
            )
        except (OSError, ValueError) as exc:
            return "skipped", f"unreadable picture in view {view}: {exc}"
        if result is None:
            continue
        full = result[1][..., 2] >= FULL
        if full.sum() < MIN_VIEW_PIXELS:
            continue
        masters[view] = result
        roughness.append(result[1][..., 0][full])
        metallic.append(result[1][..., 1][full])
    if not masters:
        return "skipped", "no view shows enough of the object"
    rough, metal = np.concatenate(roughness), np.concatenate(metallic)
    row = {"object": f"{name}/{asset}", "views": len(masters), "pixels": rough.size}
    row.update(labels.material_stats(rough, metal, LABEL_TOLERANCE))
    if not labels.left_out(row):
        _write_masters(out_dir / name, asset, masters)
    return "row", row


def _write_masters(bucket_dir: Path, asset: str, masters: dict) -> None:
    """``<view>_<light>.jpg`` and ``<view>_material.png`` into ``<asset>/``, which
    appears whole or not at all."""
    partial = bucket_dir / f"{asset}.partial"
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    for view, (pictures, material) in masters.items():
        for light, picture in enumerate(pictures):
            Image.fromarray(picture).save(
                partial / f"{view}_{light}.jpg", quality=JPEG_QUALITY, subsampling=0
            )
        Image.fromarray(material).save(partial / f"{view}_material.png")
    final = bucket_dir / asset
    shutil.rmtree(final, ignore_errors=True)
    partial.rename(final)


def _worker_init():
    cv2.setNumThreads(1)


def _rows(path: Path) -> list[dict]:
    """The rows of a tab-separated file that a killed run may have cut short: a last
    line without its end is dropped, from the file too, so that rows appended later
    start on a line of their own."""
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    if not text.endswith("\n"):
        text = text[: text.rfind("\n") + 1]
        path.write_text(text, encoding="utf-8", newline="")
    return list(csv.DictReader(io.StringIO(text, newline=""), delimiter="\t"))


def _seen(path: Path) -> set[str]:
    return {next(iter(row.values())).rsplit("/", 1)[-1] for row in _rows(path)}


def prepare_bucket(name: str, bucket, out_dir: Path, pool) -> None:
    """Every asset of one bucket not measured yet, on every core; rows are appended as
    they come, so a killed run loses only the assets in flight."""
    work = out_dir / ".work"
    stats_path, skipped_path = work / f"{name}.tsv", work / f"{name}.skipped.tsv"
    seen = _seen(stats_path) | _seen(skipped_path)
    assets = [a for a in _assets(bucket) if a[0] not in seen]
    started = time.time()
    counts = {"row": 0, "skipped": 0, "kept": 0, "bytes": bucket.read_bytes}
    with (
        stats_path.open("a", newline="", encoding="utf-8") as stats_file,
        skipped_path.open("a", newline="", encoding="utf-8") as skipped_file,
    ):
        stats = csv.DictWriter(stats_file, STATS, delimiter="\t", lineterminator="\n")
        skipped = csv.writer(skipped_file, delimiter="\t", lineterminator="\n")
        if stats_file.tell() == 0:
            stats.writeheader()
        if skipped_file.tell() == 0:
            skipped.writerow(["asset", "reason"])
        futures = {
            pool.submit(process_asset, bucket, name, *asset, out_dir): asset[0]
            for asset in assets
        }
        try:
            for future in as_completed(futures):
                kind, result, read_bytes = future.result()
                counts[kind] += 1
                counts["bytes"] += read_bytes
                if kind == "row":
                    stats.writerow(result)
                    stats_file.flush()
                    counts["kept"] += not labels.left_out(result)
                else:
                    skipped.writerow([futures[future], result])
                    skipped_file.flush()
        except BaseException:
            # A read that failed every attempt stops the run; a rerun continues here.
            for future in futures:
                future.cancel()
            raise
    (work / f"{name}.done").touch()
    print(
        f"[bucket] {name}: {len(assets)} assets in {time.time() - started:.0f} s, "
        f"{counts['bytes'] / 1e9:.2f} GB read: {counts['row']} with the map, "
        f"{counts['kept']} kept; {counts['skipped']} without the map or unreadable "
        f"(.work/{name}.skipped.tsv)",
        flush=True,
    )


def _pairs(object_dir: Path, base: Path) -> list[tuple[str, str]]:
    """``(view, "<lit jpg> <material png>")`` of an object, by view, then light."""
    pairs = []
    for view in VIEWS:
        label = object_dir / f"{view}_material.png"
        if not label.is_file():
            continue
        for light in range(len(LIGHTS)):
            lit = object_dir / f"{view}_{light}.jpg"
            if lit.is_file():
                line = f"{lit.relative_to(base).as_posix()} {label.relative_to(base).as_posix()}"
                pairs.append((view, line))
    return pairs


def _left_out(rows: list[dict]) -> dict:
    """Why each object stays out of the set ('' for those kept): the material
    experiment's rule, then repeats. The catalogue holds series of one model uploaded
    again and again with another picture on it (five identical frames in a sample of
    225): an object whose views, covered pixels and label statistics all equal an
    earlier one's (in the hash order) is a ``repeat``."""
    why = {row["object"]: labels.left_out(row) for row in rows}
    first = {}
    for row in sorted(rows, key=lambda r: _rank(r["object"])):
        if why[row["object"]]:
            continue
        key = tuple(row[column] for column in STATS[1:])
        if key in first:
            why[row["object"]] = "repeat"
        first.setdefault(key, row["object"])
    return why


def _rank(name: str) -> str:
    """The split's order: a hash of the asset id."""
    return hashlib.sha1(name.rsplit("/", 1)[-1].encode()).hexdigest()


def write_manifests(out_dir: Path, val_objects: int, vis_objects: int) -> None:
    """``material_stats.tsv``, ``material_left_out.txt`` and the manifests from the
    statistics: objects left out stay out; the rest split by object in an order fixed
    by a hash of each id. Validation takes two side views under two lights per object,
    the visualisation one."""
    rows = []
    for part in sorted((out_dir / ".work").glob("??.tsv")):
        rows += _rows(part)
    with (out_dir / "material_stats.tsv").open("w", newline="", encoding="utf-8") as h:
        writer = csv.DictWriter(h, STATS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    left_out = _left_out(rows)
    lines = sorted(f"{name}\t{why}" for name, why in left_out.items() if why)
    (out_dir / "material_left_out.txt").write_text("\n".join(lines) + "\n")
    kept = [out_dir / name for name, why in left_out.items() if not why]
    missing = [path for path in kept if not path.is_dir()]
    kept = [path for path in kept if path.is_dir()]
    count = {
        why: sum(w == why for w in left_out.values())
        for why in ("default", "constant", "repeat")
    }
    print(
        f"[material] {len(rows)} objects measured; left out: {count['default']} with "
        f"default labels, {count['constant']} with one constant label, "
        f"{count['repeat']} repeats (material_left_out.txt); {len(kept)} kept"
    )
    if missing:
        print(
            f"[material] {len(missing)} objects the rule keeps have no pictures (left "
            "out when their bucket was prepared under a stricter rule): delete their "
            "buckets' lines in .work/<bucket>.tsv and .work/<bucket>.done, and rerun"
        )
    rank = sorted(kept, key=lambda path: _rank(path.name))
    vis, val = rank[:vis_objects], rank[vis_objects : vis_objects + val_objects]
    split = {"train": [], "val": [], "vis": []}
    for obj in rank:
        pairs = _pairs(obj, out_dir)
        sides = [line for view, line in pairs if view in SIDE_VIEWS]
        pairs = [line for _, line in pairs]
        sides = sides or pairs
        if obj in vis:
            split["vis"] += sides[:1]
        elif obj in val:
            # The first side view under the first light, the last under the last.
            split["val"] += sides[:1] + sides[-1:]
        else:
            split["train"] += pairs
    for name, pair_lines in split.items():
        path = out_dir / f"texverse_material_{name}.txt"
        path.write_text("\n".join(pair_lines) + "\n")
        print(f"[manifest] {path.name}: {len(pair_lines)} pairs")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--buckets",
        type=int,
        default=64,
        help="Buckets 00 onward (about 520 objects kept each).",
    )
    parser.add_argument(
        "--output_dir", default=str(ASSETS_DIR / "datasets" / "texverse")
    )
    parser.add_argument(
        "--bucket_dir",
        help="Read the <bucket>.zip files in this folder instead of the Hub's.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count(),
        help="Processes (default: every core; each takes about 0.7 GB of RAM).",
    )
    parser.add_argument("--val_objects", type=int, default=100)
    parser.add_argument("--vis_objects", type=int, default=8)
    parser.add_argument(
        "--manifests",
        action="store_true",
        help="Only rewrite the manifests from the statistics (after changing what "
        "labels.left_out leaves out).",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    if not args.manifests:
        (out_dir / ".work").mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(args.workers, initializer=_worker_init) as pool:
            for name in BUCKETS[: args.buckets]:
                if (out_dir / ".work" / f"{name}.done").exists():
                    continue
                if args.bucket_dir:
                    bucket = LocalBucket(Path(args.bucket_dir) / f"{name}.zip")
                else:
                    bucket = HubBucket(name)
                prepare_bucket(name, bucket, out_dir, pool)
    write_manifests(out_dir, args.val_objects, args.vis_objects)


if __name__ == "__main__":
    main()
