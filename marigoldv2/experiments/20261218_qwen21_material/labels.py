"""Which objects' roughness and metallic maps are worth training on: one rule for every
dataset, called by each dataset's prepare script.

An object is measured over the pixels its pictures fully cover, from its maps' codes
(value = code / 255, linear; each script turns its own files into such codes). Labels
that say nothing about the surface teach the network to answer a flat grey, so two kinds
of object are left out:
- *default*: half or more of the surface at a value that exporters and hosting sites
  write when an asset's author set none;
- *constant*: both maps one value all over, whatever it is (a value typed in for the
  whole asset), unless the object is metal: one made of a single metal says so.
"""

import numpy as np

# (roughness, metallic) defaults. The pairs lie far more than two tolerances apart, so
# their shares add up to the share at any of them.
DEFAULT_MATERIALS = ((0.6, 0.0), (1.0, 0.0), (0.5, 0.0), (1.0, 1.0))
FLAT_SHARE = 0.5
CONSTANT_SPREAD = 0.02
METAL_MEAN = 0.5


def default_column(roughness: float, metallic: float) -> str:
    return f"at_r{roughness:g}_m{metallic:g}"


COLUMNS = [
    *(default_column(*pair) for pair in DEFAULT_MATERIALS),
    "roughness_mean",
    "roughness_std",
    "metallic_mean",
    "metallic_std",
    "metallic_over_half",
]


def material_stats(roughness: np.ndarray, metallic: np.ndarray, tolerance: int) -> dict:
    """The ``COLUMNS`` of one object from the codes of its fully covered pixels: the share
    within ``tolerance`` codes of each default pair (the dataset's noise decides it), each
    channel's mean and spread, the share of metal."""
    roughness = roughness.astype(np.int16)
    metallic = metallic.astype(np.int16)
    row = {}
    for r, m in DEFAULT_MATERIALS:
        at = (np.abs(roughness - round(r * 255)) <= tolerance) & (
            np.abs(metallic - round(m * 255)) <= tolerance
        )
        row[default_column(r, m)] = f"{at.mean():.4f}"
    for name, codes in (("roughness", roughness), ("metallic", metallic)):
        values = codes / 255.0
        row[f"{name}_mean"] = f"{values.mean():.4f}"
        row[f"{name}_std"] = f"{values.std():.4f}"
    row["metallic_over_half"] = f"{(metallic / 255.0 > 0.5).mean():.4f}"
    return row


def left_out(row: dict) -> str:
    """Why an object's statistics keep it out of the material set, '' when they do not."""
    at_default = sum(float(row[default_column(*pair)]) for pair in DEFAULT_MATERIALS)
    if at_default >= FLAT_SHARE:
        return "default"
    constant = all(
        float(row[f"{name}_std"]) < CONSTANT_SPREAD
        for name in ("roughness", "metallic")
    )
    return "constant" if constant and float(row["metallic_mean"]) < METAL_MEAN else ""
