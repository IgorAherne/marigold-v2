"""Objects with their roughness and metallic maps, as ``material_gt`` (R = roughness,
G = metallic, B = 0; linear in [0, 1], zero outside the object) and the loss mask.

Arb-Objaverse (the default set): ``orm_<view>.png`` shares the cameras of the lit
pictures, so it lines up with every ``color_<light>_<view>.png``. Unlike the lit picture
and the albedo, Blender wrote it through its 'Raw' view: a code is the value times 255
(roughness reaches code 255, which Filmic never does). R is unused, G is roughness, B is
metallic.

G-buffer TexVerse (chosen explicitly): ``scripts/texverse/prepare_texverse.py`` stores
each view as 1024-px masters cropped to the object: the lit picture over black as it was
rendered (Blender's Standard view, plain sRGB), and one lossless PNG with R = roughness,
G = metallic (raw: value = code / 255, as glTF stores them) and B = the object's
coverage.
"""

import importlib

import numpy as np
import torch
from PIL import Image

from marigoldv2.core.registry import register

_albedo_data = importlib.import_module(
    "marigoldv2.experiments.20261105_qwen21_albedo.data"
)


def put_material(sample, roughness, metallic, masks, output_key, mask_key):
    """Roughness and metallic codes (H x W) -> ``output_key``, zero where ``masks``'
    first (the pixels covered at all) is not; the loss mask, ``masks``' second ->
    ``mask_key``."""
    covered, valid = masks
    material = np.zeros((3, *roughness.shape), dtype=np.float32)
    material[0] = roughness / np.float32(255)
    material[1] = metallic / np.float32(255)
    material = torch.from_numpy(material)
    sample[output_key] = torch.where(covered, material, torch.zeros_like(material))
    sample[mask_key] = valid
    return sample


@register("dataset_transform")
class ReadTexVerseMaterial:
    """A G-buffer TexVerse master pair: the lit JPEG (over black, shown as rendered) and
    the material PNG -> ``material_gt``; fully covered pixels the light reached ->
    ``valid_mask``."""

    def __init__(self, min_code=8, output_key="material_gt", mask_key="valid_mask"):
        self.min_code = int(min_code)
        self.output_key = str(output_key)
        self.mask_key = str(mask_key)

    def __call__(self, sample):
        annotation = sample["annotation"]
        codes = np.asarray(Image.open(annotation["rgb_path"]).convert("RGB"))
        label = np.asarray(Image.open(annotation["material_path"]).convert("RGB"))
        coverage = label[..., 2]
        # The background is black: only JPEG noise lies outside the object.
        over_black = np.where(coverage[..., None] > 0, codes, 0)
        _albedo_data.put_lit_picture(sample, over_black)
        masks = _albedo_data.coverage_masks(coverage, codes, self.min_code)
        return put_material(
            sample, label[..., 0], label[..., 1], masks, self.output_key, self.mask_key
        )


@register("dataset_transform")
class ReadArbObjaverseMaterial:
    """Lit picture per ``read_lit_picture``; orm PNG -> ``material_gt``; fully covered
    pixels the light reached -> ``valid_mask``."""

    def __init__(
        self, srgb_p=0.5, min_code=8, output_key="material_gt", mask_key="valid_mask"
    ):
        self.srgb_p = float(srgb_p)
        self.min_code = int(min_code)
        self.output_key = str(output_key)
        self.mask_key = str(mask_key)

    def __call__(self, sample):
        masks = _albedo_data.read_lit_picture(sample, self.srgb_p, self.min_code)
        orm = np.asarray(Image.open(sample["annotation"]["orm_path"]).convert("RGB"))
        return put_material(
            sample, orm[..., 1], orm[..., 2], masks, self.output_key, self.mask_key
        )
