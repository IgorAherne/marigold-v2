"""Arb-Objaverse objects with their roughness and metallic maps.

``orm_<view>.png`` shares the cameras of the lit pictures, so it lines up with every
``color_<light>_<view>.png``. Unlike the lit picture and the albedo, Blender wrote it
through its 'Raw' view: a code is the value times 255 (roughness reaches code 255,
which Filmic never does). R is unused, G is roughness, B is metallic.
"""

import importlib

import numpy as np
import torch
from PIL import Image

from marigoldv2.core.registry import register

read_lit_picture = importlib.import_module(
    "marigoldv2.experiments.20261105_qwen21_albedo.data"
).read_lit_picture


@register("dataset_transform")
class ReadArbObjaverseMaterial:
    """Lit picture per ``read_lit_picture``; orm PNG -> ``material_gt`` (R = roughness,
    G = metallic, B = 0; linear in [0, 1], zero outside the object); fully covered
    pixels the light reached -> ``valid_mask``."""

    def __init__(
        self, srgb_p=0.5, min_code=8, output_key="material_gt", mask_key="valid_mask"
    ):
        self.srgb_p = float(srgb_p)
        self.min_code = int(min_code)
        self.output_key = str(output_key)
        self.mask_key = str(mask_key)

    def __call__(self, sample):
        covered, valid = read_lit_picture(sample, self.srgb_p, self.min_code)
        orm = np.asarray(Image.open(sample["annotation"]["orm_path"]).convert("RGB"))
        material = np.zeros(orm.shape, dtype=np.float32)
        material[..., :2] = orm[..., 1:] / np.float32(255)
        material = torch.from_numpy(material.transpose(2, 0, 1).copy())
        sample[self.output_key] = torch.where(
            covered, material, torch.zeros_like(material)
        )
        sample[self.mask_key] = valid
        return sample
