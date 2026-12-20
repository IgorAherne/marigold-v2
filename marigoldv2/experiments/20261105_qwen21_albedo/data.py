"""Arb-Objaverse (IDArb, ICLR 2025): single objects under seven lightings each, with
their albedo, as RGB/albedo pairs composited over black like Spellcast3D's views.

Both PNGs went through Blender 3.3's Filmic view (white albedo is code 206), which
``blender33_filmic_inverse.txt`` undoes. The albedo becomes linear in [0, 1] like
Hypersim's; the lit picture is shown either as rendered (Filmic) or re-encoded as
plain sRGB with clipped highlights, so the model sees both tone curves.
The lit picture's reading (``read_lit_picture``, ``put_lit_picture``,
``coverage_masks``) is shared with the material experiment's readers, and the manifest
loader reads any ``<picture> <label>`` manifest.
"""

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from marigoldv2.core.registry import register

_FILMIC_TO_LINEAR = np.loadtxt(
    Path(__file__).with_name("blender33_filmic_inverse.txt"), dtype=np.float64
)


def _linear_to_srgb(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


_FILMIC_TO_SRGB = np.round(
    _linear_to_srgb(np.clip(_FILMIC_TO_LINEAR, 0.0, 1.0)) * 255.0
).astype(np.uint8)


@register("manifest_transform")
class LoadArbObjaverseManifest:
    """Read ``<manifest>`` lines ``<color picture> <label picture>`` relative to
    ``base_dir``; the label's path goes under ``label_key`` (Arb-Objaverse's albedo or
    orm map, or a G-buffer TexVerse material picture)."""

    def __init__(self, base_dir, manifest, verify_files=False, label_key="albedo_path"):
        self.base_dir = Path(base_dir)
        self.manifest = self.base_dir / manifest
        self.verify_files = bool(verify_files)
        self.label_key = str(label_key)

    def __call__(self, manifest):
        if not self.manifest.is_file():
            raise FileNotFoundError(f"Arb-Objaverse manifest missing: {self.manifest}")
        lines = self.manifest.read_text(encoding="utf-8").split("\n")
        for line in filter(None, (s.strip() for s in lines)):
            color, label = line.split()
            rgb_path, label_path = self.base_dir / color, self.base_dir / label
            if self.verify_files and not (rgb_path.is_file() and label_path.is_file()):
                raise FileNotFoundError(f"{self.manifest}: missing files for {line}")
            key = f"arb_{color.replace('/', '_')}"
            if key in manifest:
                raise ValueError(f"Duplicate manifest key: {key}")
            manifest[key] = {
                "rgb_path": str(rgb_path),
                self.label_key: str(label_path),
                # The object id names the visualisation files: every object's first
                # picture is called color_0_00.png.
                "scene": rgb_path.parent.name,
            }
        if not manifest:
            raise ValueError(f"No samples in {self.manifest}")
        return manifest


def put_lit_picture(sample, rgb):
    """A lit picture over black (H x W x 3 codes) -> ``rgb_int`` / ``rgb_norm``."""
    rgb = torch.from_numpy(rgb.transpose(2, 0, 1).copy())
    sample["rgb_int"] = rgb.int()
    sample["rgb_norm"] = rgb.float() / 255.0 * 2.0 - 1.0
    sample["orig_rgb"] = sample["rgb_int"]
    sample.setdefault("meta", {})["orig_res"] = list(rgb.shape[-2:])


def coverage_masks(alpha, codes, min_code):
    """The pixels an object covers at all, and the loss mask, both [1, H, W], from its
    coverage (``alpha``, 0-255) and its lit picture's ``codes`` as rendered.

    Pixels whose brightest channel is under ``min_code`` say nothing about their
    surface, so the loss mask (fully covered and lit) leaves them out: some lights
    leave much of an object in the dark. Labels stay on every covered pixel, lit or
    not, because the DINOv3 loss reads the whole picture and would otherwise learn the
    shadows as black holes; only the uncovered background is zeroed.
    """
    lit = codes.max(axis=-1) >= min_code
    covered = torch.from_numpy(alpha > 0)[None]
    return covered, torch.from_numpy((alpha >= 250) & lit)[None]


def read_lit_picture(sample, srgb_p, min_code):
    """The lit RGBA picture at ``annotation["rgb_path"]`` over black -> ``rgb_norm`` /
    ``rgb_int``; returns ``coverage_masks``. ``srgb_p`` is the chance the picture is
    re-encoded as plain sRGB (0 keeps it as rendered, for validation)."""
    rgba = np.asarray(Image.open(sample["annotation"]["rgb_path"]).convert("RGBA"))
    codes, alpha = rgba[..., :3], rgba[..., 3:].astype(np.float32) / 255.0
    masks = coverage_masks(rgba[..., 3], codes, min_code)
    if srgb_p > 0 and random.random() < srgb_p:
        codes = _FILMIC_TO_SRGB[codes]
    put_lit_picture(sample, np.round(codes.astype(np.float32) * alpha).astype(np.uint8))
    return masks


@register("dataset_transform")
class ReadArbObjaversePair:
    """Lit picture per ``read_lit_picture``; Filmic albedo PNG -> linear
    ``albedo_gt``; fully covered pixels the light reached -> ``valid_mask``."""

    def __init__(
        self, srgb_p=0.5, min_code=8, output_key="albedo_gt", mask_key="valid_mask"
    ):
        self.srgb_p = float(srgb_p)
        self.min_code = int(min_code)
        self.output_key = str(output_key)
        self.mask_key = str(mask_key)

    def __call__(self, sample):
        covered, valid = read_lit_picture(sample, self.srgb_p, self.min_code)
        albedo = np.asarray(
            Image.open(sample["annotation"]["albedo_path"]).convert("RGB")
        )
        linear = np.clip(_FILMIC_TO_LINEAR[albedo], 0.0, 1.0).astype(np.float32)
        albedo = torch.from_numpy(linear.transpose(2, 0, 1).copy())
        sample[self.output_key] = torch.where(covered, albedo, torch.zeros_like(albedo))
        sample[self.mask_key] = valid
        return sample


@register("dataset_transform")
class RandomSizeRGBAlbedo:
    """Square resize to a side drawn per sample from ``sizes``, so the 512-px objects
    are also seen at the scale of Spellcast3D's 1024-px views. Unlike ResizeRGBAlbedo
    the albedo is not zeroed outside the mask (unlit pixels keep their colour for
    DINOv3); the mask keeps only pixels whose every bilinear source was valid.
    """

    def __init__(
        self,
        sizes=(512, 768, 1024),
        rgb_keys=("rgb_norm", "rgb_int"),
        albedo_key="albedo_gt",
        mask_key="valid_mask",
    ):
        self.sizes = [int(s) for s in sizes]
        if not self.sizes or any(s <= 0 or s % 16 for s in self.sizes):
            raise ValueError(f"sizes must be positive multiples of 16, got {sizes}")
        self.rgb_keys = list(rgb_keys)
        self.albedo_key = str(albedo_key)
        self.mask_key = str(mask_key)

    def __call__(self, sample):
        h, w = sample[self.albedo_key].shape[-2:]
        if h != w:
            raise ValueError(f"RandomSizeRGBAlbedo expects square pictures, got {h}x{w}")
        side = random.choice(self.sizes)
        if side == h:
            return sample

        def resize(value):
            return F.interpolate(
                value[None].float(), size=(side, side), mode="bilinear",
                align_corners=False, antialias=side < h,
            )[0]

        for key in self.rgb_keys + [self.albedo_key]:
            value = sample.get(key)
            if value is None:
                continue
            out = resize(value)
            sample[key] = (
                out.to(value.dtype)
                if torch.is_floating_point(value)
                else out.round().clamp(0, 255).to(value.dtype)
            )
        sample[self.mask_key] = resize(sample[self.mask_key]) >= 0.999
        return sample
